# Experiment status

Last updated: 2026-12-13. DONE denotes a verified result in the baseline or Kaggle result directories.

`C=data/processed/vidore_v3_computer_science` in all commands. Set `MMRAG_FORCE_IPV4=1` on networks with a broken IPv6 route.

## Data preparation

| Step | Status | Notes |
|---|---|---|
| Materialise ViDoRe v3 computer science | DONE | 1,360 pages, 215 English queries, 1,049 qrels, revision `d5cc7588` |
| Tesseract OCR | DONE | 1,360 pages in 5 min 6 s with 8 workers; 2 pages have no text |
| Out-of-domain probe queries | DONE | 318 English queries from the ViDoRe v3 HR domain (query text only) |
| Page captions | DONE | SmolVLM-500M and Qwen3-VL-4B on Kaggle T4, all 1,360 pages; see below |

## Retrieval (full corpus)

| Strategy | Status | Result |
|---|---|---|
| `bm25_ocr`, `bm25_parser`, `dense_ocr`, `dense_parser`, `hybrid_text`, `hybrid_text_rerank` | DONE | `results/retrieval/vidore_v3_computer_science/` |
| `visual_siglip`, `hybrid_bm25_siglip`, `hybrid_text_siglip`, `hybrid_text_siglip_w025`, `hybrid_text_siglip_rerank` | DONE | same directory; run on 2026-10-10 with lowercased queries |
| `late_colsmol`, `hybrid_text_colsmol`, `hybrid_text_colsmol_rerank` | DONE | same directory; the page index took 29 minutes to build on MPS (1,139 patch vectors per page, 398 MB on disk) |
| `visual_clip` | DONE (Kaggle T4) | [12 verified retrieval strategies](../results_kaggle_retrieval/SUMMARY.md) |
| `late_colqwen2` | DONE (Kaggle T4) | [Verified full-corpus run](../results_kaggle_colqwen/SUMMARY.md) |

Commands:

```bash
# SigLIP strategies (index cached; about 1.5 GB of accelerator memory, 1 to 2 minutes)
mmrag eval-retrieval configs/retrieval/{visual_siglip,hybrid_bm25_siglip,hybrid_text_siglip,hybrid_text_siglip_w025,hybrid_text_siglip_rerank}.yaml -c $C

# ColSmol strategies (index cached; needs the `late` extra; about 3.4 GB of accelerator memory)
mmrag eval-retrieval configs/retrieval/{late_colsmol,hybrid_text_colsmol,hybrid_text_colsmol_rerank}.yaml -c $C

# Clean latency pass on an idle machine: re-run every strategy, then rebuild the tables
mmrag eval-retrieval configs/retrieval/*.yaml -c $C
mmrag report
```

A SigLIP run made before query lowercasing was added (nDCG@10 0.087 alone, 0.550 in the equal-weight hybrid) is kept in `artifacts/preliminary/` and is not reported; the committed results (0.094 and 0.556) replace it.

## Caption-based retrieval

Status: DONE (Kaggle T4) for [SmolVLM-500M](../results_kaggle_smol_captions/SUMMARY.md) and [Qwen3-VL-4B](../results_kaggle_qwen_captions/SUMMARY.md) captions. Captioning was measured at 15 to 19 s per page with SmolVLM-500M on the shared local machine, which is about six hours for the full corpus, so both captioners ran on the GPU over all 1,360 pages (Kaggle stage `captions`). Each session also scored the OCR and SigLIP2 baselines on the full corpus and the full query set, in the same result directory.

```bash
# Kaggle (see kaggle/README.md)
MMRAG_STAGES=data,retrieval,captions
```

A 400-page pool corpus for a smaller local version of this experiment can be built with `mmrag make-pool -c $C --n-queries 60 --n-pages 400`; it keeps every relevant page of 60 sampled queries (245 pages) plus random distractors. It is not used for any reported result.

## Generation

| Experiment | Status | Where |
|---|---|---|
| SmolVLM-500M, four evidence modes + oracle, 60 answerable, 60 evidence-withheld, 30 out-of-domain | DONE (local, MPS) | `results/generation/vidore_v3_computer_science/` |
| Qwen3-VL-2B, four evidence modes + oracle, matched to the SmolVLM questions and retrieved pages | DONE (Colab T4) | [540 verified generations and offline scoring](COLAB_HANDOFF.md#benchmark-run-imported-2026-10-25) |
| Same-hardware comparison of SmolVLM-500M, Qwen3-VL-2B and Qwen3-VL-4B on a T4 | DONE | [`results_kaggle_generation/`](../results_kaggle_generation/SUMMARY.md); Qwen3-VL-4B image+text in [`results_kaggle_ablations/`](../results_kaggle_ablations/SUMMARY.md), split over two T4s |
| Qwen3-VL-8B in 4-bit, same design | DONE | [`results_kaggle_generation_8b/`](../results_kaggle_generation_8b/SUMMARY.md), split over two T4s |

Local command:

```bash
mmrag eval-generation configs/generation/smolvlm_500m_{closed_book,text_rag,image_rag,image_text_rag}.yaml -c $C --retrieval configs/retrieval/hybrid_text.yaml --n-queries 60 --n-ood 30 --oracle
```

Notes on the local run. It took about 20 minutes of generation and about 25 minutes of NLI scoring on the CPU. The first attempt was stopped after 181 generations because the MPS buffer cache had grown to 15.4 GB; it was resumed after the fix in `TransformersVLM.generate`. Closed-book and text-RAG were then repeated from scratch: all 240 answers were identical, and the text-RAG records were replaced by the repeat so that their latency is not affected by the swapping of the first attempt.

The [paired comparison](../results/analysis/qwen3vl_2b_vs_smolvlm_500m.json) uses the same questions and evidence across models. Its latency and memory measurements come from different hardware (Apple MPS and Colab T4). The same-hardware comparison remains open.

## Ablations

| Ablation | Status | Where |
|---|---|---|
| OCR vs dataset parser text | DONE | `bm25_ocr` vs `bm25_parser`, `dense_ocr` vs `dense_parser` |
| Lexical vs dense vs hybrid text | DONE | results summary |
| Reranking on/off (text hybrid) | DONE | results summary |
| OCR vs captions | DONE | `results_kaggle_smol_captions`, `results_kaggle_qwen_captions` |
| Text vs visual embeddings; single-vector vs late interaction | DONE | `dense_ocr` vs `visual_siglip` vs `late_colsmol` |
| Fusion weight of the visual component | DONE | `hybrid_text_siglip` vs `hybrid_text_siglip_w025` |
| Reranking on/off (multimodal hybrid) | DONE | `hybrid_text_colsmol` vs `hybrid_text_colsmol_rerank`, `hybrid_text_siglip` vs `hybrid_text_siglip_rerank` |
| Number of pages given to the generator | DONE (Qwen3-VL-4B) | `__k1`, `__k2`, `__k5` in [`results_kaggle_ablations/`](../results_kaggle_ablations/SUMMARY.md) |
| Image resolution | DONE for 512 and 768 px; 1,536 px out of memory on two T4s | `__s512`, `__s768` in [`results_kaggle_ablations/`](../results_kaggle_ablations/SUMMARY.md) |
| Text context budget | DONE (Qwen3-VL-4B) | `__c800`, `__c5000` in [`results_kaggle_ablations/`](../results_kaggle_ablations/SUMMARY.md) |
| Direct model vs RAG | DONE for SmolVLM-500M and Qwen3-VL-2B | `*_closed_book` vs `*_rag` systems in the [results summary](../results/SUMMARY.md) |
| SmolVLM-500M vs Qwen3-VL-2B, matched questions and evidence | DONE | [Paired results](../results/analysis/qwen3vl_2b_vs_smolvlm_500m.json) |
| Comparison including Qwen3-VL-4B and 8B | DONE | [`results_kaggle_generation/`](../results_kaggle_generation/SUMMARY.md), [`results_kaggle_ablations/`](../results_kaggle_ablations/SUMMARY.md), [`results_kaggle_generation_8b/`](../results_kaggle_generation_8b/SUMMARY.md); paired 8B vs 4B table under the 8B session below |
| Query origin (human vs synthetic) | DONE | origin table in the results summary |
| Qualitative failure cases with source references | DONE for the Colab study | [Raw-answer and source-page audit](QWEN3VL_2B_FAILURE_AUDIT.md); Kaggle cases require verified outputs |

## Why runs are pending

The one remaining experiment is the 1,536-pixel image-resolution ablation, which ran out of memory on GPU 0 even with Qwen3-VL-4B split over two T4s. They need a CUDA GPU: the 4B and 8B generators do not fit in 18 GB of unified memory alongside other work. `kaggle/run_gpu.py` runs them and writes to `results_<tag>/`, leaving the local `results/` untouched.

## Generation closeout preflight, 2026-12-14

No generation or ablation job is recorded in the Kaggle account. The old
`multimodal-visual-rag-gpu` kernel returns 404. The private
`multimodal-visual-rag-src` dataset is present (477 KB; last updated 2026-12-05).
Its source commit is `3cb7c0`; the current code adds two caption-pair comparisons
to `src/mmrag/eval/report.py`. Build and upload a new private dataset version
from the closeout commit so the archived summary uses the current report code.
The imported retrieval and caption results remain reusable; no retrieval or
captioning rerun is needed.

The remaining work uses the existing runner and the default matched protocol
(60 answerable questions, 60 evidence-withheld, 30 out-of-domain, seed 13,
text-hybrid retrieval, greedy decoding). Split it into these sessions so the
8B run has its own time and disk budget:

| Session | `STAGES` in the Kaggle runner copy | Work |
|---|---|---|
| Generation and ablations | `["data", "generation", "ablations"]` | Rebuild benchmark/OCR, run the three-model matched T4 comparison, then eight Qwen3-VL-4B ablations. |
| 8B comparison | `["data", "generation_8b"]` | Rebuild benchmark/OCR, then run Qwen3-VL-8B in 4-bit. |

Build the source and kernel folders with `make kaggle-kernel`, upload the
private source dataset using
`python kaggle/kaggle_ipv4.py datasets version -p kaggle/build/dataset -m "source at <commit>"`,
prepare a private stage-specific kernel runner, and submit with
`kaggle kernels push -p <kernel-folder> --accelerator NvidiaTeslaT4`. The runner's
command-start budget defaults to 10.5 hours; Kaggle's batch-session limit is
12 hours. The output archive is checkpointed after every command. Validate the
archive and provenance before importing any results, following `kaggle/README.md`.

Resource preflight on 2026-12-14: the CLSD job completed and Kaggle reported
14.19 GPU-hours remaining. The private source dataset version now records
commit `e43298ce8e6c49e248def23b1c57bda7e8dd3fb4`. The generation/ablation
kernel `adebanjiadelowo/multimodal-visual-rag-generation-and-ablations` was
launched. Its startup preflight measured 2,513.1 GB free scratch, 19.5 GB free
working space, and two Tesla T4 GPUs with 14,912 MiB free each; `mmrag hw`
reported 31.3 GB RAM.

That session ended as `CANCEL_ACKNOWLEDGED` after 0.06 hours, during OCR (page
300 of 1,360). Its checksum-verified archive holds only the session record, with
the data stage `partial`. No generation ran, and the log gives no cause.

### Generation session, 2026-12-19

Kaggle reported 30.00 GPU-hours after the refresh. The source dataset version
was downloaded and is identical to the tree of `e43298c`. The session
`adebanjiadelowo/mmrag-generation-closeout/1` runs the runner from `e43298c`
with a session patch: tag `kaggle_generation`, stages `data,generation`, one
`eval-generation` command per system so each finished system is archived before
the next starts, and `OMP_THREAD_LIMIT=1` for OCR. It covers SmolVLM-500M,
Qwen3-VL-2B and Qwen3-VL-4B in all four evidence modes plus the image oracle,
with the matched protocol above. It requests `NvidiaTeslaT4`, with a 3.75-hour
command-start budget and a 16,200-second API timeout. Runner SHA-256:
`c6cf5794c7049d18717497e584d2c0f1395fd94662632f4aa3f2484dd37f6a1c`. The
ablations and the 8B comparison run in later sessions, sized from this
session's measured 4B timings.

Result: the kernel finished `COMPLETE` after 2.79 hours of session time on a
Tesla T4 (two were attached; the runner uses one). The archive SHA-256 is
`810ba336c3c3c1d546341e0e014bd5d5dbdb7f61a028d3b90d634244fd4b08f1`, all 45
entries of its `SHA256SUMS` pass, and `mmrag report` rebuilt locally from the
imported files reproduces its `SUMMARY.md` byte for byte. Eleven of the twelve
systems and the three image oracles completed with 150 records each.
`qwen3vl_4b_image_text_rag` failed on its first record with
`torch.OutOfMemoryError`: 13.60 GiB was allocated on the 14.56 GiB GPU 0
during attention over three 1,024-pixel pages plus 7,500 characters of OCR
text, and no records were written. The results are in
[`results_kaggle_generation/`](../results_kaggle_generation/SUMMARY.md) with
[provenance](../results_kaggle_generation/provenance.json); the per-question
runs are in the ignored `artifacts/runs_kaggle_generation/`.

Measured minutes per system (150 records, including model loading):

| Generator | Closed book | Text RAG | Image RAG (+ oracle) | Image + text RAG |
|---|---|---|---|---|
| SmolVLM-500M | 5.6 | 9.5 | 11.2 | 11.0 |
| Qwen3-VL-2B | 6.5 | 11.4 | 22.4 | 22.9 |
| Qwen3-VL-4B | 3.8 | 11.4 | 28.8 | out of memory |

The data stage took 21 minutes. Headline paired differences in token F1 on
the 60 answerable questions (candidate minus closed book, 95% bootstrap
interval): text RAG +0.115 [+0.047, +0.188] for Qwen3-VL-4B, +0.043
[-0.001, +0.086] for Qwen3-VL-2B and +0.093 [+0.031, +0.160] for SmolVLM-500M;
image RAG +0.112 [+0.049, +0.179] for Qwen3-VL-4B, with intervals that include
zero for the two smaller generators. Text and image evidence are not
distinguishable for any of the three generators. Qwen3-VL-4B abstains more
than the smaller models when evidence is withheld (0.550 for both text and
image RAG, against 0.150 to 0.250 for Qwen3-VL-2B and at most 0.017 for
SmolVLM-500M).

The SmolVLM-500M closed-book and text-RAG token F1 (0.252 and 0.345) match
the local MPS run (0.251 and 0.343) to within 0.002.

### Ablation session, 2026-12-19

`adebanjiadelowo/mmrag-ablations-closeout/1` runs the runner from `c7bafca`
with a session patch: tag `kaggle_ablations`, stages
`data,generation,ablations`, and `MMRAG_VLM_DEVICE_MAP=balanced`, which splits
Qwen3-VL-4B over the two attached T4s with unchanged weights, dtype and
inputs. The generation stage repeats only `qwen3vl_4b_image_text_rag` on the
matched protocol. The ablation stage runs the eight Qwen3-VL-4B variants
(1, 2 and 5 pages; 512, 768 and 1,536 pixels; 800 and 5,000 characters) on
60 answerable and 60 evidence-withheld questions, then repeats the 3-page,
1,024-pixel image-RAG baseline under the same placement so that latency is
comparable within the session. It is last, so the budget check drops it
first. Budget 4.5 hours, API timeout 19,800 seconds, estimated 3.5 to 4 hours
from the measured 4B timings. Runner SHA-256:
`e97dfd2b73f2d4f5b5987b5b1094e8fced9461cf2d62dee5d5595f26a07028a2`.
The source dataset was updated to `c7bafca` and checked after upload. The
Qwen3-VL-8B session follows once this one is imported.

Result: the kernel finished `COMPLETE` after 2.57 hours of session time. The
archive SHA-256 is
`46097589254487b4eb55754a039b337551c31f48e54a0037d72ec3269817e96a`, all 30
entries of its `SHA256SUMS` pass, and `mmrag report` rebuilt locally from the
imported files reproduces its tables (the committed `SUMMARY.md` adds the
ablation comparisons below). Every system records `device_map: balanced` over
two devices. The 120 answerable and evidence-withheld answers of the repeated
`qwen3vl_4b_image_rag` baseline are identical to the single-T4 answers from
`mmrag-generation-closeout/1`, so splitting the model did not change its
output. `qwen3vl_4b_image_text_rag` completed all 150 records (33.5 minutes).
Nine of ten commands completed; `--image-max-side 1536` failed on its first
record with `torch.OutOfMemoryError` on GPU 0 (13.18 GiB allocated), where the
vision encoder runs, so that point remains open. The results are in
[`results_kaggle_ablations/`](../results_kaggle_ablations/SUMMARY.md) with
[provenance](../results_kaggle_ablations/provenance.json); the per-question
runs are in the ignored `artifacts/runs_kaggle_ablations/`.

Paired differences in token F1 on the 60 answerable questions (candidate
minus baseline, 95% bootstrap interval). Baselines are Qwen3-VL-4B with 3 pages
at 1,024 px (image) or 2,500 characters per page (text):

| Change | All | Visual | Text-only |
|---|---|---|---|
| 3 -> 1 page | -0.156 [-0.221, -0.093] | -0.144 [-0.216, -0.079] | -0.171 [-0.292, -0.059] |
| 3 -> 2 pages | -0.047 [-0.090, -0.009] | -0.039 [-0.085, -0.004] | -0.056 [-0.136, +0.013] |
| 3 -> 5 pages | +0.033 [+0.007, +0.062] | +0.016 [-0.008, +0.040] | +0.055 [+0.009, +0.111] |
| 1,024 -> 512 px | -0.032 [-0.068, +0.003] | +0.014 [-0.030, +0.059] | -0.088 [-0.140, -0.039] |
| 1,024 -> 768 px | -0.029 [-0.059, -0.002] | -0.028 [-0.075, +0.013] | -0.030 [-0.064, +0.001] |
| 2,500 -> 800 characters | -0.188 [-0.265, -0.117] | -0.084 [-0.155, -0.022] | -0.315 [-0.447, -0.188] |
| 2,500 -> 5,000 characters | +0.027 [-0.003, +0.066] | +0.026 [+0.001, +0.058] | +0.028 [-0.024, +0.105] |
| text RAG -> image + text RAG | +0.007 [-0.038, +0.054] | -0.027 [-0.077, +0.017] | +0.049 [-0.030, +0.136] |
| image RAG -> image + text RAG | +0.010 [-0.034, +0.059] | -0.043 [-0.098, +0.008] | +0.076 [+0.019, +0.157] |

The 2,500-character and text-RAG baselines come from the single-T4 session,
so those four rows pair answers across the two sessions; the image rows pair
within this session. Mean generation time per answer rises with context: 2.4 s
for 1 page, 7.7 s for 3 pages and 14.9 s for 5 pages, and 3.4, 4.4 and 7.7 s
at 512, 768 and 1,024 px (split over two T4s).

### Qwen3-VL-8B session, 2026-12-19

`adebanjiadelowo/mmrag-generation-8b/1` runs the runner from `c7bafca` (the
source dataset is unchanged since the ablation session) with a session patch:
tag `kaggle_generation_8b`, stages `data,generation_8b`, one `eval-generation`
command per system, and `MMRAG_VLM_DEVICE_MAP=balanced`, so the 4-bit NF4
model is split over the two T4s as Qwen3-VL-4B was. It covers all four
evidence modes plus the image oracle on the matched protocol. Budget 4.5
hours, API timeout 19,800 seconds, estimated about 3 hours; 4-bit loading has
not run on Kaggle before. Runner SHA-256:
`e1be0c71e32e06fff63d564ac682cd5b6869b8af8ddf6f55a3c206a4aeed7ad4`.

Result: the kernel finished `COMPLETE` after 1.98 hours of session time. The
archive SHA-256 is
`0c6fc91f874285af10c94561e45edd15cec2097d66dc1239cbe9db239c58f6cc`, all 17
entries of its `SHA256SUMS` pass, and `mmrag report` rebuilt locally from the
imported files reproduces its `SUMMARY.md` byte for byte. All four systems and
the image oracle completed with 150 records each (closed book 6.8, text RAG
14.9, image RAG with oracle 35.3 and image + text RAG 40.9 minutes), at
Qwen3-VL-8B-Instruct revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
Peak accelerator memory was 9.4 GB for image + text RAG. The results are in
[`results_kaggle_generation_8b/`](../results_kaggle_generation_8b/SUMMARY.md)
with [provenance](../results_kaggle_generation_8b/provenance.json); the
per-question runs are in the ignored `artifacts/runs_kaggle_generation_8b/`.

Within the 8B generator, text RAG adds +0.183 [+0.122, +0.247] token F1 over
the closed book and image RAG +0.217 [+0.155, +0.281]; image and text evidence
are not distinguishable overall (+0.033 [-0.017, +0.083]). Qwen3-VL-8B (4-bit)
minus Qwen3-VL-4B (fp16), paired on the same 60 answerable questions and the
same retrieved pages:

| Evidence | All | Visual | Text-only |
|---|---|---|---|
| Closed book | -0.066 [-0.108, -0.025] | -0.061 [-0.115, -0.004] | -0.072 [-0.133, -0.017] |
| Text RAG | +0.002 [-0.037, +0.041] | +0.011 [-0.049, +0.072] | -0.008 [-0.057, +0.043] |
| Image RAG | +0.039 [+0.001, +0.078] | +0.041 [-0.003, +0.092] | +0.037 [-0.020, +0.103] |
| Image + text RAG | +0.023 [-0.012, +0.061] | +0.039 [-0.006, +0.087] | +0.003 [-0.050, +0.065] |

The 4B image + text answers come from the ablation session (split over two
T4s); the other 4B answers come from the single-T4 generation session. The
8B model differs from 4B in both size and precision, so these rows do not
separate the two. With the evidence withheld, the 8B model abstains on 0.367
to 0.417 of questions against 0.550 to 0.600 for 4B.

Approximate downloads on a fresh Kaggle cache are 0.5 GB for the corpus plus
1.0, 4.0 and 8.3 GB of weights for the 500M/2B/4B session (about 13.8 GB
total), or 0.5 GB plus 16.3 GB of Qwen3-VL-8B weights for the separate 8B
session (about 16.8 GB total). The 8B model uses about 6 GB of T4 VRAM in
4-bit, with additional activation memory; the T4 has 16 GB. Recheck Kaggle
temporary disk availability before downloading. These estimates exclude
packages and intermediate outputs.

## Kaggle workload audit, 2026-12-04

Kaggle reported 4.50 of 30 GPU-hours remaining, with the next refresh listed
as 2026-12-05 00:00 in the quota response. The full remaining suite was
estimated at 8–14 single-T4 GPU-hours for planning. Kaggle documents a
[12-hour CPU/GPU batch limit](https://www.kaggle.com/docs/notebooks#technical-specifications).
The runner's budget check applies before each command starts. The API job
timeout applies to the whole session.

The existing project kernel returned HTTP 404. The first closeout job uses
source `5d5693f0390f5cbd3b391deb6e8fba59d08738f6` and the existing runner with
`data,retrieval`, tag `kaggle_retrieval`, a 1.8-hour command-start budget, and a
7,200-second API timeout. The requested accelerator is `NvidiaTeslaT4`. The
actual GPU count and elapsed time must come from the job log and archive.

| Session | Settings and output |
|---|---|
| `adebanjiadelowo/mmrag-retrieval-closeout/1` | All 16 retrieval strategies, including CLIP and ColQwen2. Output `/kaggle/working/mmrag_results.zip`, with metrics in `results_kaggle_retrieval/`. |
| Captions | SmolVLM-500M and Qwen3-VL-4B over all 1,360 pages, followed by four caption retrieval strategies over the same 215 queries. |
| Matched generation | Default 60 answerable and 30 out-of-domain questions, seed 13, with withheld-gold and oracle variants. Validate 90 closed-book, 150 per RAG mode and 60 oracle records per model. The Colab run covers the four non-oracle modes. |
| 8B and ablations | Run the 8B 4-bit comparison in a separate session. The eight 4B ablations have 120 records each, with 60 answerable and 60 evidence-withheld. |

Version 1 reached Kaggle's 7,200-second timeout with two Tesla T4s
(15,360 MiB each). The last logged command was Tesseract OCR. Kaggle returned
`CANCEL_ACKNOWLEDGED`. The recovered checkpoint had valid internal checksums
and the expected source commit, but zero ranking files and no model revisions.
Its data-stage entry has `seconds: null` and lists only hardware inspection and
benchmark materialization. The entry's optimistic status flag does not
establish completion. Archive SHA-256:
`08be33c9a659f1fa1c1afa933bf952b239c74081dc037d3a028918e77363a261`.
Quota decreased from 4.50 to 2.37 hours between the preflight and recovery checks.
The checkpoint's 0.08 hours covers only the work it captured.

Version 2 is a modified retry with the same source commit, output path, and
timeout. The kernel wrapper sets `OMP_THREAD_LIMIT=1` for the four OCR
workers and splits retrieval into three commands so completed groups can be
recovered separately. The first group evaluates OCR, SigLIP and CLIP. The second
evaluates ColSmol and ColQwen2. The third evaluates the remaining strategies.
Runner SHA-256:
`8ac742f5023ee2255c72a2f73a33af8cb6b564b5640a3db317d34579a3f6c988`.

Version 2 reached Kaggle `COMPLETE` after 0.48 hours of runner wall time on
two Tesla T4s. Data took 1,241.9 s and retrieval 432.4 s. The verified archive
contains 12 strategies with all 215 unique query IDs and matching benchmark
page IDs. The runner reported completion at the command level. Four strategies
were skipped because Kaggle's TorchAO 0.10.0 was incompatible with the installed
Transformers. See the [archive digest, model revisions and skips](../results_kaggle_retrieval/provenance.json).

Two private follow-up sessions use source
`39b4f17a78a8f31cdaa517a81e62a470e2c2badb`. Both request `NvidiaTeslaT4` and
write `/kaggle/working/mmrag_results.zip`.

| Session | Workload | API timeout | Runner SHA-256 |
|---|---|---:|---|
| `adebanjiadelowo/mmrag-smol-captions-closeout/1` | SmolVLM captions, BM25 and dense caption evaluation, plus matched OCR and visual baselines | 3,900 s | `e25d6c8c56a17e3da80f26b4e5c2bfb352e128bc2f049fa0d998b41390a614bb` |
| `adebanjiadelowo/mmrag-colqwen-closeout/1` | ColQwen2 and ColSmol, with TorchAO 0.17.0, using page images and skipping unused OCR and OOD preparation | 2,400 s | `c9b45200a3137c7a11080a2e66e52195a343ee9f8796c6f2789090eb4850a3d6` |

### Recovery and caption retries, 2026-12-05

The 2,400-second ColQwen2 session was cancelled while building the ColSmol
index (1,024/1,360 pages). Its checkpoint contains a completed ColQwen2
command and all 215 unique rankings, with verified checksums, source commit,
model revisions and nDCG@10. The checkpoint was saved at 0.38 hours on two T4s.
The [paired quality comparisons](../results_kaggle_colqwen/SUMMARY.md) use the
committed MPS ColSmol and separate Kaggle dense OCR run.

The 3,900-second SmolVLM session was cancelled during captioning. The log shows
700 of 1,360 pages at 3.7 s/page. The checksum-verified archive contains the
data-stage checkpoint only, with SHA-256
`135e8379504edb36fc8a3a90298443c6a5b78872e27f511e4bcfb178782550ea`.
The caption text was in session scratch and could not be recovered.

Kaggle reported 30.00 GPU quota hours after the refresh. Both caption jobs
below use source `39b4f17a78a8f31cdaa517a81e62a470e2c2badb`, request
`NvidiaTeslaT4`, and have a 12,600-second API timeout. Each evaluates its own
BM25 and dense caption strategies plus matched OCR and SigLIP2 baselines.
The output is `/kaggle/working/mmrag_results.zip`.

| Session | Runner SHA-256 |
|---|---|
| `adebanjiadelowo/mmrag-smol-captions-full/1` | `540aa6297db18413c10c768be8662c3fc4874724f2127b7677cee715b8d4f5c3` |
| `adebanjiadelowo/mmrag-qwen-captions-full/1` | `abe8b134f39e3de56373ddc34a499187b072d6a4aba01519c63c437d40d2e202` |

Both sessions reached Kaggle `COMPLETE`.

**SmolVLM-500M: complete.** All commands finished in 1.85 hours on two T4s.
Captioning took 5,311.6 s, and all 1,360 pages received non-empty captions.
The archive (SHA-256
`484617d10a3e56c1292d854570e778fcf6cd40da335e205c51860a85bdb63cd8`) passed
all 12 checksums. Its [results, provenance and comparisons](../results_kaggle_smol_captions/SUMMARY.md)
are imported. nDCG@10 over 215 queries:

| Strategy | nDCG@10 |
|---|---|
| `dense_ocr` | 0.664 [0.631, 0.698] |
| `bm25_ocr` | 0.633 [0.594, 0.673] |
| `dense_caption` | 0.335 [0.295, 0.374] |
| `bm25_caption` | 0.283 [0.243, 0.322] |
| `visual_siglip` | 0.095 [0.072, 0.119] |

SmolVLM captions trail OCR by 0.329 (dense) and 0.350 (BM25), with p < 0.001
in both cases. The gap holds on queries with non-text gold evidence (dense
-0.291 [-0.348, -0.234]). The OCR and SigLIP2 baselines match the committed
`results_kaggle_retrieval` values to three decimals.

**Qwen3-VL-4B: no retrieval results.** All 1,360 pages were captioned at 7.7 s per
page in 10,629.0 s, with none empty (caption file SHA-256
`af48817bf6f7dfbd1f48e39399a491657fa179ea3b8d1b65b86747ae04168002`). The
session runner set `MMRAG_BUDGET_HOURS=3.25`. Evaluation was due to start at
3.31 hours, so it was skipped, and the captions stage was recorded as
`partial`. The archive (SHA-256
`202943833951b44cbdb4aebb68645046b52b9cebb646b6667663473f2b5ec06d`) holds
only the session record. The caption text was in session scratch and was lost.
SmolVLM's evaluation of the same five strategies took about 2 minutes, so
evaluation would have fitted inside the 3.5-hour timeout.

The runner now allows caption evaluations to start within `MMRAG_RESERVE_HOURS`
(default 0.25) after the budget. Caption evaluations are the only commands
whose input exists only in session scratch. Status: Qwen3-VL-4B caption
retrieval is **PENDING**. A retry needs about 3.4 hours of T4 time, which is
0.34 hours of data preparation, 2.95 hours of captioning and about 0.05 hours
of evaluation. The API timeout should be at least the budget plus the reserve
plus that evaluation time, for example 14,400 s with the 3.25-hour budget.

Retry launched 2026-12-05 as `adebanjiadelowo/mmrag-qwen-captions-full/2`. It
uses dataset source `3cb7c0ffa00bd3bd95b6277d82b11adb6a5e5abf`, whose `src/`
and `configs/` are identical to those of the runner commit, and the runner from
`9c18624` with the same session patch as version 1. It requests
`NvidiaTeslaT4`, with a 3.25-hour budget, a 0.25-hour caption-evaluation
reserve and a 14,400-second API timeout. Runner SHA-256:
`ddb7c66ec860d9e4c9382b42b17673114d1db6719ac9c955cf3ff6f6f10bf97c`.

Version 2 reached Kaggle `COMPLETE` but produced no retrieval results either.
Captioning ran at 8.8 s per page instead of 7.7 and took 12,116.1 s, so the
caption evaluation was due to start at 3.71 hours. That was past the 3.5-hour
budget plus reserve, and it was skipped. The 14,400-second timeout would have
left room for it. The archive (SHA-256
`29e4b02a3e56993bf55742fba0933985708cd3c82b382d65792e3601420988c7`) holds
only the session record. The caption file hash is identical to version 1
(`af48817b…`), so Qwen3-VL-4B captioning is byte-for-byte deterministic
across sessions at this model revision (`ebb281ec`).

A fixed reserve cannot absorb this variation in captioning speed. The runner
now exempts caption evaluations from the budget altogether, so only the
session timeout limits them. Qwen3-VL-4B caption retrieval remains
**PENDING**. A retry needs a timeout of at least about 13,800 s (setup, 1,223 s
of data preparation, up to 12,000 s of captioning and about 300 s of
evaluation). 15,600 s allows a margin.

The runner also archives each finished caption file under `captions/` in
`mmrag_results.zip`, so captioning work survives any later failure in the
session. Captions are imported into the Git-ignored corpus directory and are
not committed (see [data handling](datasets.md#data-handling)).

Version 3 launched 2026-12-06. It uses the same dataset source (`3cb7c0f`,
with `src/`, `configs/` and `pyproject.toml` identical to the runner commit) and
the runner from `ea3cbc9` with the same session patch. It requests
`NvidiaTeslaT4`, with a 3.25-hour budget, caption evaluation exempt from the
budget, caption archiving and a 15,600-second API timeout. Runner SHA-256:
`c075b974886b24ff41b383f05b31666acde696b1e0d1e610f7e0de6800d2f128`.

**Version 3: complete.** Kaggle reported `COMPLETE` on 2026-12-07. Both stages
completed with no failed or skipped commands, in 3.39 hours on two T4s.
Captioning took 10,903.0 s (8.0 s per page), so the caption evaluation started
past the 3.25-hour budget. Under the new rule it ran anyway and took 115.3 s.
All 1,360 pages received non-empty captions. The caption file hash is again
`af48817b…`, identical to versions 1 and 2. The archive (SHA-256
`750ab5f75abda04ed0f2c587f967617a202f8d95f83804d2839852ad80481979`) passed
all 14 checksums. Its [results, provenance and comparisons](../results_kaggle_qwen_captions/SUMMARY.md)
are imported. The captions are in the Git-ignored corpus directory. nDCG@10
over 215 queries:

| Strategy | nDCG@10 |
|---|---|
| `dense_ocr` | 0.664 [0.631, 0.698] |
| `bm25_ocr` | 0.633 [0.594, 0.673] |
| `dense_caption_qwen` | 0.522 [0.484, 0.563] |
| `bm25_caption_qwen` | 0.465 [0.420, 0.508] |
| `visual_siglip` | 0.095 [0.072, 0.119] |

The OCR and SigLIP2 baselines match the SmolVLM caption session exactly, so the
paired comparisons below use the SmolVLM caption runs from
`mmrag-smol-captions-full/1` and the committed MPS ColSmol run on the same
queries.

- Qwen3-VL-4B captions beat SmolVLM-500M captions by +0.188 (dense) and +0.181
  (BM25), p < 0.001 in both cases.
- They still trail OCR by 0.142 (dense) and 0.168 (BM25), p < 0.001. On queries
  with non-text gold evidence the dense gap narrows to -0.055 [-0.107, -0.006]
  (p = 0.022). On text-only queries it is -0.249.
- Dense Qwen captions trail ColSmol by 0.086 overall, but on visual queries
  they are level with it (+0.004 [-0.050, +0.058], p = 0.86).

Qwen3-VL-4B caption retrieval is **DONE**.
