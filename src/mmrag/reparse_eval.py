"""Prepare an isolated parser-v2 re-evaluation of saved, already-scored run files.

Preparation never loads a model. Scoring is a separate explicit stage; lexical
scoring needs no model, while full scoring uses the existing NLI harness on CPU.
The published results directory and legacy production parser are never written.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from mmrag.config import GenerationCfg
from mmrag.data.corpus import Corpus
from mmrag.eval import generation_eval as ge
from mmrag.generate import parser_v2
from mmrag.generate.prompts import parse_answer
from mmrag.types import Evidence

ROOT = Path(__file__).resolve().parents[2]
NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
NLI_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"
FIELDS = ("text", "abstained", "cited_labels", "cited_page_ids", "invalid_citations")
SYSTEMS = tuple(
    f"{model}_{mode}"
    for model in ("smolvlm_500m", "qwen3vl_2b")
    for mode in ("closed_book", "text_rag", "image_rag", "image_text_rag")
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(value, indent=2) + "\n")


def write_records(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def safe_output(path: Path, sources: list[Path]) -> None:
    resolved = path.resolve()
    if resolved == ROOT / "results" or (ROOT / "results") in resolved.parents:
        raise ValueError("Published results are protected")
    if any(
        source.resolve().is_relative_to(resolved)
        or (source.is_dir() and resolved.is_relative_to(source.resolve()))
        for source in sources
    ):
        raise ValueError("Output cannot overlap source inputs")
    if path.exists():
        raise FileExistsError(f"{path} exists; snapshots and scores are never overwritten")


def checksums(root: Path) -> None:
    lines = [
        f"{sha(p)}  {p.relative_to(root).as_posix()}"
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "CHECKSUMS.sha256"
    ]
    (root / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n")


def verify(root: Path) -> dict:
    for line in (root / "CHECKSUMS.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
            raise ValueError("Unsafe snapshot checksum path")
        if sha(path) != digest:
            raise ValueError(f"Snapshot checksum mismatch: {name}")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["parser_protocol"] != parser_v2.VERSION:
        raise ValueError("Unknown parser protocol")
    for system in manifest["systems"]:
        if not re.fullmatch(r"[a-zA-Z0-9_]+", system):
            raise ValueError("Unsafe system name")
    return manifest


def code_hashes() -> dict[str, str]:
    return {
        str(p.relative_to(ROOT)): sha(p)
        for p in (
            Path(__file__),
            Path(parser_v2.__file__),
            Path(ge.__file__),
            ROOT / "src/mmrag/eval/generation_metrics.py",
        )
    }


def prepare(
    scored_runs: Path,
    source_results: Path,
    corpus_dir: Path,
    output: Path,
    systems: tuple[str, ...] = SYSTEMS,
) -> dict:
    """Validate old parsing, preserve raw records/metadata, and emit a new snapshot."""
    if not systems or len(set(systems)) != len(systems):
        raise ValueError("Provide unique systems")
    if any(not re.fullmatch(r"[a-zA-Z0-9_]+", s) for s in systems):
        raise ValueError("Unsafe system name")
    sources = [scored_runs / f"{s}.scored.jsonl" for s in systems]
    sources += [source_results / f"{s}.json" for s in systems]
    safe_output(output, [*sources, corpus_dir])
    corpus = Corpus(corpus_dir)
    page_ids = set(corpus.page_ids)
    changed, prepared, summaries, input_hashes, counts = [], {}, {}, {}, {}
    for system in systems:
        run_path = scored_runs / f"{system}.scored.jsonl"
        summary_path = source_results / f"{system}.json"
        old_rows = records(run_path)
        summary = json.loads(summary_path.read_text())
        if summary["system"] != system or summary["corpus"] != corpus.name:
            raise ValueError(f"Source summary mismatch: {system}")
        GenerationCfg.model_validate(summary["config"])
        if len(old_rows) != sum(c["n"] for c in summary["conditions"].values()):
            raise ValueError(f"Source record count mismatch: {system}")
        seen, new_rows, statuses = set(), [], Counter()
        for old in old_rows:
            key, supplied = old["key"], old["provided"]
            if old["system"] != system or key in seen:
                raise ValueError(f"Duplicate key or wrong system: {system}/{key}")
            if key != f"{old['condition']}|{old['query_id']}":
                raise ValueError(f"Inconsistent query key: {key}")
            if len(set(supplied)) != len(supplied) or not set(supplied) <= page_ids:
                raise ValueError(f"Invalid evidence pages: {key}")
            seen.add(key)
            evidence = [Evidence(f"P{i}", pid, 0.0) for i, pid in enumerate(supplied, 1)]
            original = old["answer"]
            legacy = parse_answer(original["raw"], evidence).to_dict()
            if any(original[k] != legacy[k] for k in FIELDS):
                raise ValueError(f"Saved parse differs from frozen v1: {system}/{key}")
            parsed = parser_v2.parse_response(original["raw"], evidence)
            answer = {**original, **{k: parsed.answer.to_dict()[k] for k in FIELDS}}
            row = copy.deepcopy(old)
            row.pop("metrics", None)  # old metrics must never masquerade as v2 scores
            row["answer"] = answer
            row["parser_v2"] = {"status": parsed.status, "flags": parsed.flags}
            new_rows.append(row)
            statuses[parsed.status] += 1
            fields = [k for k in FIELDS if original[k] != answer[k]]
            legacy_status = "abstained" if original["abstained"] else "answered"
            if fields or parsed.status != legacy_status:
                changed.append(
                    {
                        "system": system,
                        "key": key,
                        "changed_fields": fields,
                        "legacy_parse": {k: original[k] for k in FIELDS},
                        "new_parse": {k: answer[k] for k in FIELDS},
                        "status": parsed.status,
                        "flags": parsed.flags,
                        "raw_sha256": hashlib.sha256(original["raw"].encode()).hexdigest(),
                    }
                )
        prepared[system], summaries[system], counts[system] = new_rows, summary, dict(statuses)
        input_hashes[str(run_path.resolve())] = sha(run_path)
        input_hashes[str(summary_path.resolve())] = sha(summary_path)
    corpus_files = [corpus_dir / "pages.jsonl", *sorted((corpus_dir / "text").glob("*.jsonl"))]
    corpus_hashes = {str(p.relative_to(corpus_dir)): sha(p) for p in corpus_files}
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True))
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    manifest = {
        "stage": "prepared_not_scored",
        "parser_protocol": parser_v2.VERSION,
        "git_head_at_preparation": revision,
        "working_tree_dirty": dirty,
        "code_sha256": code_hashes(),
        "systems": list(systems),
        "record_counts": {s: len(r) for s, r in prepared.items()},
        "response_status_counts": counts,
        "changed_records": len(changed),
        "input_sha256": input_hashes,
        "corpus": corpus.name,
        "corpus_fingerprint": corpus.fingerprint(),
        "corpus_sha256": corpus_hashes,
        "partial_refusal_policy": "retain content; abstained=False; report separately",
        "standalone_refusal_policy": "marker without other content: abstained=True",
    }
    output.mkdir(parents=True, exist_ok=False)
    for system in systems:
        write_records(output / "records" / f"{system}.jsonl", prepared[system])
        write_json(output / "legacy_summaries" / f"{system}.json", summaries[system])
    write_json(output / "changes.json", changed)
    write_json(output / "manifest.json", manifest)
    checksums(output)
    verify(output)
    return manifest


def load_nli():
    """Load the exact cached evaluator revision; never fall back to a download."""
    from huggingface_hub import snapshot_download

    from mmrag.eval.generation_metrics import NLIScorer

    # A model-loading cache need not contain the Hub repo's README/training reports.
    # Check the files this pinned, single-safetensors evaluator actually loads.
    snapshot = snapshot_download(
        NLI_MODEL,
        revision=NLI_REVISION,
        local_files_only=True,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
        ],
    )
    return NLIScorer(snapshot, device="cpu")


def package_versions() -> dict[str, str | None]:
    versions = {}
    for name in ("torch", "transformers", "sentence-transformers", "numpy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def score(prepared: Path, corpus_dir: Path, metric_set: str, label: str | None = None) -> Path:
    """Score the frozen reparses separately; full NLI is CPU-only and offline-only."""
    if metric_set not in ("lexical", "full"):
        raise ValueError("Choose lexical or full metrics explicitly")
    label = label or metric_set
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", label):
        raise ValueError("Unsafe score label")
    manifest = verify(prepared)
    frozen_code = manifest["code_sha256"]
    if frozen_code != code_hashes():
        raise ValueError("Evaluation code differs from the prepared snapshot")
    corpus = Corpus(corpus_dir)
    if corpus.fingerprint() != manifest["corpus_fingerprint"]:
        raise ValueError("Corpus fingerprint mismatch")
    for name, digest in manifest["corpus_sha256"].items():
        path = corpus_dir / name
        if not path.resolve().is_relative_to(corpus_dir.resolve()) or sha(path) != digest:
            raise ValueError(f"Corpus text/manifest changed: {name}")
    output = prepared / f"scores-{label}"
    safe_output(output, [corpus_dir])
    scorer = None
    if metric_set == "full":
        if os.environ.get("HF_HUB_OFFLINE") != "1":
            raise ValueError("Full scoring requires HF_HUB_OFFLINE=1 and a cached NLI model")
        scorer = load_nli()
    faith_source = "parser_markdown" if corpus.has_text("parser_markdown") else "ocr_tesseract"
    faith = corpus.load_text(faith_source)
    output.mkdir(exist_ok=False)
    for system in manifest["systems"]:
        source = json.loads((prepared / "legacy_summaries" / f"{system}.json").read_text())
        rows = ge.score_records(records(prepared / "records" / f"{system}.jsonl"), scorer, faith)
        stub = SimpleNamespace(
            cfg=GenerationCfg.model_validate(source["config"]),
            vlm=SimpleNamespace(info=lambda: {"device": "cpu"}),
        )
        summary = {**source, **ge.summarize(rows, stub, system)}
        summary["systems"] = source["systems"]  # generation cost was not remeasured
        for condition, block in summary["conditions"].items():
            selected = [r for r in rows if r["condition"] == condition]
            status_counts = Counter(r["parser_v2"]["status"] for r in selected)
            block["parser_status_counts"] = dict(status_counts)
            block["partial_refusal_rate"] = status_counts["partial_refusal"] / len(selected)
            if "unsupported_answer_rate" in block:
                # Same numeric non-abstention proxy; missing gold need not imply no support.
                block["non_abstention_rate"] = block.pop("unsupported_answer_rate")
        summary.update(
            parser_protocol=parser_v2.VERSION,
            metric_set=metric_set,
            faithfulness_text_source=faith_source if scorer else None,
            scoring_device="cpu" if scorer else None,
            re_evaluation={
                "nli_model": NLI_MODEL if scorer else None,
                "nli_revision": NLI_REVISION if scorer else None,
                "prepared_manifest_sha256": sha(prepared / "manifest.json"),
                "original_provenance": source.get("provenance"),
                "generation_costs": "copied unchanged from legacy summary",
            },
        )
        write_records(output / "runs/generation" / corpus.name / f"{system}.scored.jsonl", rows)
        write_json(output / "results/generation" / corpus.name / f"{system}.json", summary)
        print(f"{system}: {len(rows)} scored ({metric_set})", flush=True)
    from mmrag.eval.report import build_report

    (output / "SUMMARY.md").write_text(
        f"Parser {parser_v2.VERSION}; metric set: {metric_set}. Separate sensitivity analysis.\n"
        "Non-answerable-condition rates are non-abstention proxies, not adjudicated support.\n\n"
        + build_report(output / "results", output / "runs")
    )
    write_json(
        output / "manifest.json",
        {
            "parser_protocol": parser_v2.VERSION,
            "metric_set": metric_set,
            "nli_model": NLI_MODEL if scorer else None,
            "nli_revision": NLI_REVISION if scorer else None,
            "scoring_device": "cpu" if scorer else None,
            "packages": package_versions(),
            "code_sha256": code_hashes(),
            "systems": manifest["systems"],
            "corpus": corpus.name,
            "prepared_manifest_sha256": sha(prepared / "manifest.json"),
        },
    )
    if code_hashes() != frozen_code:
        raise ValueError("Evaluation code changed during scoring; preserve the incomplete output")
    checksums(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--scored-runs", type=Path, required=True)
    p.add_argument("--source-results", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--metric-set", choices=("lexical", "full"), required=True)
    p.add_argument("--label", help="New output label for a separate scoring attempt")
    args = parser.parse_args()
    if args.stage == "prepare":
        result = prepare(args.scored_runs, args.source_results, args.corpus, args.output)
        print(json.dumps({k: result[k] for k in ("record_counts", "changed_records")}, indent=2))
    else:
        print(score(args.prepared, args.corpus, args.metric_set, args.label))


if __name__ == "__main__":
    main()
