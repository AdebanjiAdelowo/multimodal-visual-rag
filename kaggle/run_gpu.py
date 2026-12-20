"""Run the GPU-tier experiments on a Kaggle T4 (or any CUDA machine).

Setup (see kaggle/README.md):
  1. `make kaggle-bundle` and upload kaggle/mmrag-src.zip as a private Kaggle dataset.
  2. New notebook: accelerator "GPU T4 x2", internet on, attach the dataset.
  3. Paste this file into a cell, set STAGES, run.

The script installs the package from the uploaded source, downloads the public
benchmark from Hugging Face, runs the selected stages and writes
/kaggle/working/mmrag_results.zip after every stage, so a session that times
out still leaves an archive of what finished. The archive holds metric JSON
files and per-query records (rankings, model outputs, and the benchmark's
CC-BY-4.0 questions and reference answers) and, once a captioner has finished,
its captions under captions/, so the captioning work survives any later failure.
It never contains page images, OCR text or parser text. Captions are imported
into the Git-ignored data/ tree and are never committed.

Results are written under results_<tag>/ and artifacts/runs_<tag>/ (tag "t4" by
default), never under results/, so unpacking the archive over the repository
cannot overwrite results measured on another machine.

Environment overrides (all optional):
  MMRAG_STAGES      comma-separated subset of stages (see ALL_STAGES)
  MMRAG_GENERATORS  comma-separated subset of: smolvlm_500m,qwen3vl_2b,qwen3vl_4b,qwen3vl_8b_4bit
  MMRAG_N_QUERIES   answerable questions per generator (default 60; 0 = all 215)
  MMRAG_N_OOD       out-of-domain questions (default 30)
  MMRAG_TAG         suffix of the result directories (default t4)
  MMRAG_BUDGET_HOURS  wall-clock budget; commands that would start after it are
                      skipped and recorded, so the session ends cleanly (default 10.5)
                      Caption evaluations are exempt, so the session that writes the
                      captions also scores them.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

SOURCE = Path(os.environ.get("MMRAG_SOURCE", "/kaggle/input"))  # searched for the source tree
WORK = Path(os.environ.get("MMRAG_WORK", "/kaggle/working"))
# Order is priority order: later stages are the first to be skipped if time runs out.
ALL_STAGES = ["data", "retrieval", "captions", "generation", "ablations", "generation_8b"]
STAGES = [s for s in os.environ.get("MMRAG_STAGES", ",".join(ALL_STAGES)).split(",") if s]
ALL_GENERATORS = ["smolvlm_500m", "qwen3vl_2b", "qwen3vl_4b"]
GENERATORS = [
    g for g in os.environ.get("MMRAG_GENERATORS", ",".join(ALL_GENERATORS)).split(",") if g
]
MODEL_WEIGHTS_GB = {
    "clip_vit_b32": 0.6,
    "siglip2": 1.4,
    "colsmol": 0.5,
    "colqwen2": 8.3,
    "smolvlm_500m": 1.0,
    "qwen3vl_2b": 4.0,
    "qwen3vl_4b": 8.3,
    "qwen3vl_8b_4bit": 16.3,
}
TAG = os.environ.get("MMRAG_TAG", "t4")
BUDGET_S = float(os.environ.get("MMRAG_BUDGET_HOURS", "10.5")) * 3600
T_START = time.time()
# Scratch space for the source copy, the benchmark and model weights. On Kaggle it is
# outside /kaggle/working, so page images and page text never enter the notebook output.
SCRATCH = Path(os.environ.get("MMRAG_SCRATCH", "/kaggle/temp"))
RESULTS, RUNS = f"results_{TAG}", f"artifacts/runs_{TAG}"
RESOURCE_PREFLIGHT: dict = {}


def selected_models() -> set[str]:
    """Model families the selected stages may download."""
    models: set[str] = set()
    if "retrieval" in STAGES:
        models.update({"clip_vit_b32", "siglip2", "colsmol", "colqwen2"})
    if "captions" in STAGES:
        models.update({"smolvlm_500m", "qwen3vl_4b"})
    if "generation" in STAGES:
        models.update(GENERATORS)
    if "ablations" in STAGES:
        models.add("qwen3vl_4b")
    if "generation_8b" in STAGES:
        models.add("qwen3vl_8b_4bit")
    return models


def expected_scratch_gb() -> float:
    """Approximate benchmark and model downloads plus a 2 GB working margin."""
    models = selected_models()
    data_gb = 0.5 if "data" in STAGES else 0.0
    weights_gb = sum(MODEL_WEIGHTS_GB[name] for name in models)
    return round(data_gb + weights_gb + 2.0, 1)


def runtime_preflight() -> dict:
    """Check scratch space and one T4's free VRAM before data/model downloads."""
    if not STAGES or STAGES[0] != "data":
        raise SystemExit("Each new Kaggle session must include the data stage first.")

    scratch_usage = shutil.disk_usage(SCRATCH)
    working_usage = shutil.disk_usage(WORK)
    scratch_free_gb = scratch_usage.free / (1024**3)
    working_free_gb = working_usage.free / (1024**3)
    required_scratch_gb = expected_scratch_gb()
    print(
        f"resource preflight: scratch free {scratch_free_gb:.1f} GB; "
        f"estimated need {required_scratch_gb:.1f} GB; "
        f"working free {working_free_gb:.1f} GB",
        flush=True,
    )
    if scratch_free_gb < required_scratch_gb:
        raise SystemExit(
            "Insufficient scratch disk for the selected stages; no data or models were downloaded."
        )
    if working_free_gb < 1.0:
        raise SystemExit("Insufficient /kaggle/working space for the result archive.")

    gpu_lines = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if gpu_lines.returncode != 0:
        raise SystemExit("Could not query CUDA GPU memory; no data or models were downloaded.")
    gpu_lines = gpu_lines.stdout.splitlines()
    if not gpu_lines:
        raise SystemExit("No CUDA GPU was detected; no data or models were downloaded.")
    stats = []
    for line in gpu_lines:
        name, total_mib, free_mib = [part.strip() for part in line.split(",")]
        stats.append(
            {"name": name, "memory_total_mib": int(total_mib), "memory_free_mib": int(free_mib)}
        )
    models = selected_models()
    if {"qwen3vl_4b", "colqwen2"} & models:
        min_free_mib = 12 * 1024
    elif "qwen3vl_8b_4bit" in models:
        min_free_mib = 9 * 1024
    else:
        min_free_mib = 6 * 1024
    enough_gpu_memory = any(
        gpu["memory_total_mib"] >= 14 * 1024 and gpu["memory_free_mib"] >= min_free_mib
        for gpu in stats
    )
    if not enough_gpu_memory:
        raise SystemExit(
            "No GPU has enough memory for the selected models; no data or models were downloaded."
        )
    print("GPU preflight: " + "; ".join(gpu_lines), flush=True)
    return {
        "scratch_free_gb": round(scratch_free_gb, 2),
        "working_free_gb": round(working_free_gb, 2),
        "estimated_scratch_need_gb": required_scratch_gb,
        "gpus": stats,
    }


CORPUS = "data/processed/vidore_v3_computer_science"
RET = "configs/retrieval"
GEN = "configs/generation"
# The text hybrid is used for generation: adding ColSmol changed nDCG@10 by
# +0.007 [-0.011, +0.024] locally, which does not justify a second index.
BEST_RETRIEVAL = f"{RET}/hybrid_text.yaml"
# Defaults reproduce the local protocol (60 answerable, 30 out-of-domain, seed 13),
# so every generator on every machine answers the same examples.
N_QUERIES = os.environ.get("MMRAG_N_QUERIES", "60")
N_OOD = os.environ.get("MMRAG_N_OOD", "30")
RET_OUT = ["--out", f"{RESULTS}/retrieval", "--runs", f"{RUNS}/retrieval"]
GEN_OUT = ["--out", f"{RESULTS}/generation", "--runs", f"{RUNS}/generation"]


def generation_command(model: str) -> list[str]:
    return [
        "mmrag", "eval-generation", "-c", CORPUS, "--retrieval", BEST_RETRIEVAL,
        "--n-queries", N_QUERIES, "--n-ood", N_OOD, "--oracle", *GEN_OUT,
        *[f"{GEN}/{model}_{t}.yaml"
          for t in ("closed_book", "text_rag", "image_rag", "image_text_rag")],
    ]  # fmt: skip


COMMANDS: dict[str, list[list[str]]] = {
    "data": [
        ["mmrag", "hw"],
        ["mmrag", "fetch-vidore", "--domain", "computer_science", "--drop-raw"],
        ["mmrag", "ocr", "-c", CORPUS, "--workers", "4"],
        ["mmrag", "fetch-ood", "-c", CORPUS],
    ],
    # Every first-stage and hybrid strategy on the full corpus, on one machine,
    # so the latency column is comparable across rows.
    "retrieval": [
        ["mmrag", "eval-retrieval", "-c", CORPUS, *RET_OUT]
        + [
            f"{RET}/{n}.yaml"
            for n in (
                "bm25_ocr",
                "bm25_parser",
                "dense_ocr",
                "dense_parser",
                "visual_clip",
                "visual_siglip",
                "late_colsmol",
                "late_colqwen2",
                "hybrid_text",
                "hybrid_bm25_siglip",
                "hybrid_text_siglip",
                "hybrid_text_siglip_w025",
                "hybrid_text_colsmol",
                "hybrid_text_rerank",
                "hybrid_text_siglip_rerank",
                "hybrid_text_colsmol_rerank",
            )
        ],  # fmt: skip
    ],
    # Captions for all 1,360 pages with two captioners, then caption retrieval.
    "captions": [
        ["mmrag", "caption", "-c", CORPUS, "--config", f"{GEN}/caption_smolvlm_500m.yaml"],
        ["mmrag", "caption", "-c", CORPUS, "--config", f"{GEN}/caption_qwen3vl_4b.yaml"],
        ["mmrag", "eval-retrieval", "-c", CORPUS, *RET_OUT]
        + [
            f"{RET}/{n}.yaml"
            for n in ("bm25_caption", "dense_caption", "bm25_caption_qwen", "dense_caption_qwen")
        ],  # fmt: skip
    ],
    # Small vs larger generators, all four evidence modes, identical evidence.
    "generation": [generation_command(m) for m in GENERATORS],
    # The 8B generator in 4-bit: slowest and least certain to fit, so it runs last.
    "generation_8b": [generation_command("qwen3vl_8b_4bit")],
    # Number of pages, image resolution and text budget, with the 4B generator.
    "ablations": [
        *[
            [
                "mmrag",
                "eval-generation",
                "-c",
                CORPUS,
                "--retrieval",
                BEST_RETRIEVAL,
                "--n-queries",
                N_QUERIES,
                "--n-ood",
                "0",
                "--max-pages",
                k,
                *GEN_OUT,
                f"{GEN}/qwen3vl_4b_image_rag.yaml",
            ]
            for k in ("1", "2", "5")
        ],
        *[
            [
                "mmrag",
                "eval-generation",
                "-c",
                CORPUS,
                "--retrieval",
                BEST_RETRIEVAL,
                "--n-queries",
                N_QUERIES,
                "--n-ood",
                "0",
                "--image-max-side",
                s,
                *GEN_OUT,
                f"{GEN}/qwen3vl_4b_image_rag.yaml",
            ]
            for s in ("512", "768", "1536")
        ],
        *[
            [
                "mmrag",
                "eval-generation",
                "-c",
                CORPUS,
                "--retrieval",
                BEST_RETRIEVAL,
                "--n-queries",
                N_QUERIES,
                "--n-ood",
                "0",
                "--max-chars",
                c,
                *GEN_OUT,
                f"{GEN}/qwen3vl_4b_text_rag.yaml",
            ]
            for c in ("800", "5000")
        ],
    ],  # fmt: skip
}


def reads_session_captions(cmd: list[str]) -> bool:
    """An evaluation whose inputs include captions generated earlier in this session."""
    return cmd[1] == "eval-retrieval" and any(
        Path(a).name.startswith(("bm25_caption", "dense_caption")) for a in cmd[2:]
    )


def start_limit(cmd: list[str]) -> float:
    """Elapsed seconds after which the command is skipped rather than started.

    An evaluation that reads captions written in this session always starts, so that a
    long captioning run is scored in the same session. The session timeout must leave
    room for it (about 5 minutes on a T4). Finished captions are also archived, so a
    failed evaluation can be repeated elsewhere.
    """
    return float("inf") if reads_session_captions(cmd) else BUDGET_S


def sh(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def find_source() -> Path:
    """Locate the uploaded source tree (unpacked directory or zip) under SOURCE."""
    for p in SOURCE.rglob("pyproject.toml"):
        if (p.parent / "src" / "mmrag").exists():
            return p.parent
    for z in SOURCE.rglob("mmrag-src.zip"):
        shutil.unpack_archive(z, WORK / "src_unpacked")
        return WORK / "src_unpacked" / "multimodal-visual-rag"
    sys.exit(
        f"No mmrag source found under {SOURCE}. Attach the dataset made by `make kaggle-bundle`."
    )


def source_commit(src: Path) -> str:
    """Commit the source bundle was built from (written next to it by `make kaggle-kernel`)."""
    for p in [src / "COMMIT", *SOURCE.rglob("COMMIT")]:
        if p.is_file():
            return p.read_text().strip()
    return "unknown"


def main() -> None:
    global RESOURCE_PREFLIGHT
    SCRATCH.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(SCRATCH / "hf"))
    src = find_source()
    commit = source_commit(src)
    print(f"source commit: {commit}", flush=True)
    repo = SCRATCH / "multimodal-visual-rag"
    if not repo.exists():
        shutil.copytree(src, repo)  # /kaggle/input is read-only
    resources = runtime_preflight()
    RESOURCE_PREFLIGHT = resources
    gpu_info = [
        f"{gpu['name']}, {gpu['memory_total_mib']} MiB total, {gpu['memory_free_mib']} MiB free"
        for gpu in resources["gpus"]
    ]
    subprocess.run(["apt-get", "update", "-qq"], check=False, capture_output=True)
    sh(["apt-get", "install", "-y", "-qq", "tesseract-ocr"])
    # The hosted Python may be newer than the range the package declares.
    sh([sys.executable, "-m", "pip", "install", "-q", "--ignore-requires-python",
        "-e", ".[models,late,quant]"], cwd=repo)  # fmt: skip

    log = []
    archive = ""
    for stage in STAGES:
        entry = {
            "stage": stage, "status": "completed", "commands": [],
            "failed_commands": [], "skipped_commands": [],
        }  # fmt: skip
        t0 = time.perf_counter()
        for cmd in COMMANDS[stage]:
            if time.time() - T_START > start_limit(cmd):
                print(f"SKIPPED (time budget): {' '.join(cmd)}", flush=True)
                if entry["status"] != "failed":
                    entry["status"] = "partial" if entry["commands"] else "skipped"
                entry["skipped_commands"].append(" ".join(cmd))
                continue
            t_cmd = time.perf_counter()
            try:
                sh(cmd, cwd=repo)
                entry["commands"].append(
                    {"command": " ".join(cmd), "seconds": round(time.perf_counter() - t_cmd, 1)}
                )
            except subprocess.CalledProcessError as e:
                # A failed command is recorded and the stage moves on, so one generator
                # running out of memory does not cost the others. Its results are absent.
                print(f"COMMAND FAILED in stage {stage}: {e}", flush=True)
                entry["status"] = "failed"
                entry["failed_commands"].append(" ".join(cmd))
                if stage == "data":
                    break
            checkpoint = {**entry, "seconds": None}
            if checkpoint["status"] == "completed":
                checkpoint["status"] = "partial"
            archive = write_archive(repo, [*log, checkpoint], commit, gpu_info)
        entry["seconds"] = round(time.perf_counter() - t0, 1)
        log.append(entry)
        archive = write_archive(repo, log, commit, gpu_info)
        if stage == "data" and entry["status"] == "failed":
            sys.exit("The data stage failed; nothing else can run.")

    print(f"\nresults archive: {archive}")
    if archive:
        print(f"sha256: {hashlib.sha256(Path(archive).read_bytes()).hexdigest()}")
    for e in log:
        print(f"  {e['stage']:<14} {e['status']:<10} {e['seconds']:>9.1f} s")


def model_revisions() -> dict[str, str]:
    """Commit of every Hugging Face model in the cache, for the session record."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    out = {}
    for model_dir in sorted(hub.glob("models--*")):
        name = model_dir.name.removeprefix("models--").replace("--", "/")
        snapshots = sorted(p.name for p in (model_dir / "snapshots").glob("*") if p.is_dir())
        main_ref = model_dir / "refs" / "main"
        if len(snapshots) == 1:
            out[name] = snapshots[0]
        elif main_ref.is_file():
            out[name] = main_ref.read_text().strip()
    return out


def caption_coverage(repo: Path) -> dict[str, dict]:
    """Record caption coverage for the session record."""
    coverage = {}
    for model in ("smolvlm_500m", "qwen3vl_4b"):
        path = repo / CORPUS / "text" / f"caption_{model}.jsonl"
        if not path.is_file():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        ids = sorted(row["page_id"] for row in rows)
        coverage[model] = {
            "records": len(rows),
            "unique_pages": len(set(ids)),
            "nonempty": sum(bool(row["text"].strip()) for row in rows),
            "page_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "caption_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return coverage


def archive_captions(repo: Path, out: Path) -> None:
    """Copy finished caption files (and their metadata) into the archive."""
    for model in ("smolvlm_500m", "qwen3vl_4b"):
        for suffix in (".jsonl", ".meta.json"):
            path = repo / CORPUS / "text" / f"caption_{model}{suffix}"
            if path.is_file():
                (out / "captions").mkdir(exist_ok=True)
                shutil.copy2(path, out / "captions" / path.name)


def write_archive(repo: Path, log: list[dict], commit: str, gpu_info: list[str]) -> str:
    """Compile the report and zip everything produced so far. Called after every command."""
    out = WORK / "mmrag_results"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    if (repo / RESULTS).exists():
        sh(["mmrag", "report", "--results", RESULTS, "--runs", RUNS,
            "--out", f"{RESULTS}/SUMMARY.md"], cwd=repo)  # fmt: skip
        shutil.copytree(repo / RESULTS, out / RESULTS)
    if (repo / RUNS).exists():
        shutil.copytree(repo / RUNS, out / RUNS)
    archive_captions(repo, out)
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
    ).stdout.splitlines()
    corpus = repo / CORPUS
    corpus_meta = corpus / "meta.json"
    inputs = (
        "pages.jsonl", "queries.jsonl", "qrels.jsonl", "ood_queries.jsonl",
        "text/ocr_tesseract.jsonl", "text/parser_markdown.jsonl",
    )  # fmt: skip
    session = {
        "tag": TAG,
        "source_commit": commit,
        "gpus": gpu_info,
        "resource_preflight": RESOURCE_PREFLIGHT,
        "elapsed_hours": round((time.time() - T_START) / 3600, 2),
        "stages": log,
        "n_queries": N_QUERIES,
        "n_ood": N_OOD,
        "generation_retrieval": BEST_RETRIEVAL,
        "model_revisions": model_revisions(),
        "corpus": json.loads(corpus_meta.read_text()) if corpus_meta.is_file() else None,
        "corpus_inputs_sha256": {
            name: hashlib.sha256((corpus / name).read_bytes()).hexdigest()
            for name in inputs
            if (corpus / name).is_file()
        },
        "caption_coverage": caption_coverage(repo),
        "packages": freeze,
    }
    (out / f"session_{TAG}.json").write_text(json.dumps(session, indent=2))
    # Checksums of every file, so the archive can be verified after download.
    lines = [
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(out).as_posix()}"
        for f in sorted(out.rglob("*"))
        if f.is_file()
    ]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    archive = shutil.make_archive(str(out), "zip", out)
    shutil.rmtree(out)  # keep only the archive in the notebook output
    return archive


if __name__ == "__main__":
    main()
