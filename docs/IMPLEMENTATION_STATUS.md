# Implementation status and handoff

Last updated: 2026-12-13. Branch `main`, tracking the public remote `origin` (github.com/AdebanjiAdelowo/multimodal-visual-rag). Last verified push: `fc11731` (2026-12-13, merge of pull request 1), CI run `49099260740` passed. The table below is current; the dated entries further down describe historical states.

Start with [experiments.md](experiments.md) for experiment status, commands and the Kaggle session log. [SESSION_HANDOFF.md](SESSION_HANDOFF.md) and [COLAB_HANDOFF.md](COLAB_HANDOFF.md) cover the Colab generation study, and [KAGGLE_HANDOFF.md](KAGGLE_HANDOFF.md) records the earlier Kaggle attempts. Measured numbers are in [../results/SUMMARY.md](../results/SUMMARY.md) and in the `SUMMARY.md` of each `results_kaggle_*` directory, all generated from result JSON files.

## Status by area

Statuses: COMPLETE AND VERIFIED, IMPLEMENTED BUT NOT VERIFIED, PARTIALLY IMPLEMENTED, NOT STARTED, BLOCKED, PENDING GPU.

| Area | Status | Evidence | Next action |
|---|---|---|---|
| Repository setup | COMPLETE AND VERIFIED | `pyproject.toml`, `uv.lock`, `.venv` (Python 3.12), 87 offline tests pass (2026-12-13), Ruff clean | none |
| Dataset ingestion | COMPLETE AND VERIFIED | ViDoRe v3 computer science: 1,360 pages, 215 English queries, 1,049 qrels (`data/processed/`, gitignored); PDF and image ingestion tested | none |
| OCR | COMPLETE AND VERIFIED | Tesseract text for all pages; OCR vs parser text compared | none |
| Text retrieval | COMPLETE AND VERIFIED | BM25, dense, text hybrid in `results/retrieval/` | none |
| Visual retrieval | COMPLETE AND VERIFIED | SigLIP2 and ColSmol-256M (local), CLIP (`results_kaggle_retrieval/`), ColQwen2 (`results_kaggle_colqwen/`) | none |
| Hybrid retrieval | COMPLETE AND VERIFIED | text, SigLIP and ColSmol hybrids evaluated with paired tests | none |
| Reranking | COMPLETE AND VERIFIED | cross-encoder on three hybrids | none |
| Caption-based retrieval | COMPLETE AND VERIFIED | SmolVLM-500M and Qwen3-VL-4B captions for all 1,360 pages (`results_kaggle_smol_captions/`, `results_kaggle_qwen_captions/`) | none |
| Grounded generation | SmolVLM-500M evaluated; Qwen3-VL-2B GPU run and CPU scoring COMPLETE; 4B/8B PENDING GPU | `results/generation/`; 240 answers reproduced exactly in a repeat run | Kaggle stages `generation`, `generation_8b` |
| Citation verification | IMPLEMENTED; not informative for SmolVLM-500M | parser and metrics unit-tested; the model cites a page in at most 10% of answers | re-assess with imported Qwen3-VL-2B results |
| Retrieval evaluation | COMPLETE AND VERIFIED | metrics, strata (modality, query origin), bootstrap, paired tests | none |
| Generation evaluation | COMPLETE AND VERIFIED | three-condition harness run end to end; paired tests between evidence modes in the report | none |
| Ablation experiments | PARTIALLY COMPLETE | retrieval ablations done; generation ablations (pages, resolution, text budget, model size) PENDING GPU | Kaggle stage `ablations` |
| FastAPI | COMPLETE AND VERIFIED | `tests/test_api.py`, manual endpoint check in session 2 | none |
| Streamlit | IMPLEMENTED BUT NOT VERIFIED | loaded headless with AppTest in session 2; no test in the suite | optional AppTest-based test |
| Docker | COMPLETE AND VERIFIED in CI | CI run 49099260740: image built and API smoke test passed (mock generator); never built locally | none |
| CI | COMPLETE AND VERIFIED | run 49099260740 on `fc11731`: Ruff lint and format, offline tests on Python 3.11 and 3.12, Docker job all passed | none |
| Kaggle runner | COMPLETE AND VERIFIED for `data`, `retrieval` and `captions`; `generation` and `ablations` only dry-run tested | imported sessions in [experiments.md](experiments.md); `tests/test_kaggle_runner.py` runs the control flow with stubbed commands | run the generation stages |
| README/documentation | COMPLETE for all imported results | README, architecture, datasets, evaluation, research audit, experiments | add 4B/8B generation and ablation findings after import |

## Session history

| Session | Ended | What happened |
|---|---|---|
| 1 | 2026-10-09 | Research, scaffold, corpus, OCR, indexes, first retrieval runs. Hit the usage limit. |
| 2 | 2026-10-10 morning | Generation layer, evaluation harness, API, UI, Docker, CI, Kaggle runner, docs, tests. All work committed (`2b9616d` to `a59df54`). Stopped at the usage limit with a clean working tree and every model experiment except text retrieval still pending, because the machine was under heavy load. |
| 3 | 2026-10-10 to 2026-10-11 | Audit and environment repair; resumable late-interaction index (`add3358`); SigLIP and ColSmol results (`a18db67`, `41a4640`); MPS memory fix (`f66d4fc`); report additions (`2b8fd03`); SmolVLM-500M generation results (`434515d`); Kaggle runner (`1d251d3`, `564cd25`) and first Kaggle submission. |

## Architectural decisions worth knowing

- The page is the retrieval unit; dense text indexes chunk internally and max-pool to pages.
- Exact search over NumPy arrays; no vector database at 1,360 pages.
- Every index directory is keyed by a hash of its parameters and the corpus fingerprint (`src/mmrag/index/store.py`).
- One VLM serves all four evidence modes so that evidence modality is the only variable.
- Result JSON files in `results/` are the only source for reported numbers; `artifacts/` (indexes, per-query runs) and `data/` are gitignored.
- The benchmark is used zero-shot. Nothing is trained or tuned on it, so there is no train/dev/test split; the fusion weights (1.0 and 0.25) were fixed in the configs before the runs and both are reported.

## Known issues

- **iCloud eviction.** `~/Documents` is iCloud-synced with Optimize Mac Storage on. When the disk is nearly full (13 to 19 GB free during session 3) macOS evicts file contents inside this repository, including `.git` objects, source files and `.venv` files. Symptoms: `git status` hangs for minutes, pytest fails with `ModuleNotFoundError: No module named 'mmrag'`. See "Resume commands" for the repair.
- **Hidden `.pth` files.** macOS sets the hidden flag on `.venv/lib/python3.12/site-packages/*.pth`, which makes Python skip the editable install. `chflags nohidden` fixes it only until the flag is set again; prefixing commands with `PYTHONPATH=src` always works.
- **Broken IPv6 route.** Python downloads hang; set `MMRAG_FORCE_IPV4=1 HF_HUB_DISABLE_XET=1`.
- **Latency numbers are single-run.** Local retrieval timings come from one process at a load average of about 6.
- **`pad_token_id` warning from transformers (harmless).** Loading SmolVLM or ColSmol prints `Model config: pad_token_id must be None or an integer within the vocabulary (between 0 and 31999), got 128002`. Traced on 2026-10-11: it is raised inside `PretrainedConfig.to_diff_dict`, which builds a default `SmolVLMConfig` (class default `pad_token_id=128002`, inherited from Idefics3, and a default 32,000-token text config) only to print a config diff. The loaded model is not affected: `text_config.pad_token_id` is 2, `text_config.vocab_size` is 49,280, the generation config uses pad 2 and end-of-sequence 49,279, the tokenizer agrees, and the model code reads the padding index from `text_config`. Generation runs with batch size 1, so no padding is applied in any case. No configuration change is needed.
- **MPS allocator cache growth (fixed).** Before the fix in `TransformersVLM.generate`, the MPS buffer cache grew with every distinct prompt length and reached 15.4 GB after about 170 prompts with SmolVLM-500M. The cache is now released after each generation; the same run holds at 3.6 GB.
- Only the Qwen3-VL-2B generation configs pin a model revision. The Kaggle runner records the commit of every model it used.

## Resume commands

```bash
cd ~/Documents/GitHub/multimodal-visual-rag

# 1. Repair iCloud eviction and the hidden .pth flag if tools hang or imports fail
find .git src tests configs docs app kaggle results artifacts data .venv -type f -flags +dataless -print0 | xargs -0 -n 100 brctl download
chflags nohidden .venv/lib/python3.12/site-packages/*.pth

# 2. Verify
PYTHONPATH=src make test && make lint   # expect 87 passed, ruff clean
git status --short && git log --oneline -5

# 3. Check resources before any model run
uptime; sysctl -n vm.swapusage; df -h /System/Volumes/Data | tail -1

# 4. Follow docs/KAGGLE_HANDOFF.md: retrieve, verify and import the GPU results
```

All models needed for the pending local runs are already in the Hugging Face cache (bge-small, MiniLM reranker, SigLIP2, ColSmol-256M, SmolVLM-500M, Qwen3-VL-2B, nli-deberta-v3-xsmall), so the runs work with `HF_HUB_OFFLINE=1`.

## Colab smoke-test preparation (2026-10-12)

An isolated Qwen3-VL-2B Colab notebook and CUDA-only runner are prepared.
See [COLAB_HANDOFF.md](COLAB_HANDOFF.md) for source checksums, persistent outputs,
manual execution and estimated stage feasibility. No full suite or new Kaggle
submission is authorized by this work. Colab execution remains unverified.

Colab browser attempt: notebook uploaded; T4 requested; diagnostic cell remained
queued at runtime allocation. No remote GPU measurements. Local checks: 45 tests
and Ruff pass. The exact notebook link and checksummed bundle are in COLAB_HANDOFF.md.

Colab status check (2026-10-19): smoke test BLOCKED, not run. No signed-in browser
was available to the agent and the Drive mount needs the owner's authorization. The
bundle checksum and the pinned 2B revision were re-verified, and the feasibility table
was revised with Hub-measured download sizes. Two gaps were found: generation configs do
not pin model revisions, and the notebook omits `--extra quant` for 8B NF4. Recommended
first experiment: Qwen3-VL-2B generation, prepared only after a passing smoke test.
See the 2026-10-19 section of COLAB_HANDOFF.md.

Colab attempt 1 (2026-10-20): FAILED at model loading on a Tesla T4 (14.56 GiB),
because `torchvision` was missing from the `models` extra. It is now declared there;
the processor load was verified locally with a models-only package set. Retry with a
new bundle. Details are in COLAB_HANDOFF.md.

Colab attempt 2 (2026-10-20): smoke test PASSED on a Tesla T4 (source `4e27669`).
Qwen3-VL-2B float16 loaded in 65.0 s; both synthetic answers were correct; peak
memory was 4.04 GiB allocated. Checksums were verified locally. Next: prepare the
Qwen3-VL-2B generation experiment (not launched). Details are in COLAB_HANDOFF.md.

Qwen3-VL-2B experiment preparation (2026-10-20): IMPLEMENTED, NOT RUN. Resumable Colab runner
(`src/mmrag/colab_generation.py`), gated notebook, 13 offline tests. The 2B configs are pinned to
`89644892`. Evidence is frozen from the SmolVLM-500M runs, and the 60/60/30 question set is
verified identical. The corpus archive (385 MiB, SHA-256 `aedb0646…`) is built locally but not
uploaded. Next: the owner uploads the corpus and source to Drive, then approves the memory check.
See COLAB_HANDOFF.md.

Qwen3-VL-2B results imported and scored (2026-10-25): 540 records validated, all
checksums and paired inputs verified. Answerable F1: closed book 0.342, text 0.395,
image 0.353, image + text 0.390. Citation recall improves, but NLI faithfulness
is not uniformly better than SmolVLM. Summary regenerated; paired comparison and
import audit saved in results/analysis/. 58 offline tests and Ruff pass.
The full-run reserved VRAM peak was 14.28 GiB, exceeding the memory-check peak;
one allocator warning was logged, with all records completed.

Diagnostic audit completed (2026-10-29): 27 saved responses reviewed (24 targeted
questions plus three parser follow-ups), with eight decisive source images inspected.
See QWEN3VL_2B_FAILURE_AUDIT.md and results/analysis/qwen3vl_2b_failure_audit.json.
Findings include four responses whose content after citations is dropped by parsing,
residual answer evidence after annotated-gold removal, and low-NLI supported answers.
No parser or metric changes, GPU runs or rescoring were performed. Next: define
parser/refusal semantics with regression tests and plan a versioned re-evaluation;
ColQwen2 remains the next GPU candidate. Do not rerun completed generation.

Parser-v2 preparation (2026-10-29): opt-in `interleaved-v2` parser and isolated
`mmrag.reparse_eval` prepare/score workflow implemented. Regression tests cover
interleaved content, code literals, explicit/mixed refusals, input tampering and
output protection. The legacy production parser and published scores remain
unchanged. Both models' 1,080 saved responses are the re-evaluation input; the
separate snapshot is `artifacts/re-evaluation/interleaved-v2/`. Model-free lexical
validation preceded the full offline NLI rescore. Exact commands,
refusal semantics and recovery are in PARSER_V2_PROTOCOL.md. No GPU rerun is needed.

Parser-v2 preparation verified: implementation `bbaf4c5`, clean-tree snapshot
`artifacts/re-evaluation/interleaved-v2/`, 1,080 saved responses, 29 changed parse
or status records (17 SmolVLM / 12 Qwen). Separate lexical-only scoring is complete;
full CPU NLI scoring is recorded below. Checksums, immutable generation data and all
source hashes verified. 83 offline tests and Ruff pass. Aggregate sensitivity and
implementation hashes: results/analysis/parser_v2_preparation.json.

Full parser-v2 NLI rescore completed on 2026-11-08. All eight systems and 1,080
saved responses passed checksum and provenance checks. The Qwen text and
image-plus-text ordering on token F1 reverses between parsers, with a paired
interval spanning zero. See [protocol and comparison](PARSER_V2_PROTOCOL.md)
and [aggregate results](../results/analysis/parser_v2_full_rescore.json).
