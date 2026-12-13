# Parser-v2 protocol and versioned re-evaluation

Defined 2026-10-29, following the diagnostic audit. Protocol ID:
`interleaved-v2`. This is a post hoc sensitivity analysis. It does not replace the
published v1 study, prove that a model improved, or adjudicate answer support.
The production `parse_answer` and existing prompts remain unchanged. The new
`mmrag.generate.parser_v2.parse_response` is explicitly opt-in.

## Structural rules

1. Recognize case-insensitive `ANSWER:`, `CITATION:` and `CITATIONS:` at the start
   of a line, outside fenced code. Keep every answer block and subsequent prose;
   remove only the control headers and citation-only lines. Normalize line endings
   to LF, retain paragraph separation, and strip outer whitespace.
2. Read citation-label lists on the header or following lines. Accept `P1`, `[P1]`,
   `P 1`, commas, semicolons and `and`; deduplicate in first-occurrence order.
   Merge explicit fields with inline bracketed citations. A terminal same-line
   citation-list suffix after sentence punctuation is accepted and flagged.
   Map labels only to the supplied page order; unknown labels remain diagnostics.
3. Preserve unrecognized prose in a malformed citation field and flag it. A
   truncated label-only fragment (such as `P1, P`) is flagged without adding it to
   answer prose. Never assume unknown XML-like wrappers or arbitrary inline
   `ANSWER:` text are control syntax. These can remain in extracted text.
4. Fenced backtick/tilde blocks shield headers, citation labels and refusal tokens.
   Inline backtick spans shield inline citations/refusal tokens too. An unclosed
   fence is preserved and flagged. This parser is not a complete Markdown parser;
   indented code blocks and arbitrary quoting conventions are not inferred.
5. Recognize a standalone `INSUFFICIENT_EVIDENCE` or `insufficient evidence`
   (case-insensitive, optional terminal `.`/`!`), also in an answer/citation field.
   A marker followed by a colon is structural; retain its trailing explanation.
   The explicit underscore token embedded in prose outside code is structural
   too. Other mentions of the spaced phrase in prose are flagged for review and
   are not automatically interpreted as a semantic refusal.

## Refusal and scoring policy

| Status | Structural definition | `answer.abstained` | Scoring treatment |
|---|---|---|---|
| `answered` | Other text, no structural refusal | false | Score extracted text normally |
| `abstained` | Refusal marker with no other text | true | Empty answer; no valid citations; answer-quality metrics zero as in the original harness |
| `partial_refusal` | Marker plus other content | false | Preserve content/citations; score it; count partial status separately |
| `empty` | No substantive text or refusal | true | Empty answer, separately identifiable |

`partial_refusal` is a structural label, not proof that the remaining text answers
part of the question: it may be a refusal explanation, an unsupported claim, or
an incomplete answer. Standalone markers are removed from extracted prose;
embedded underscore tokens remain visible in their surrounding sentences. Raw
output is always preserved. Invalid citation labels remain diagnostics even on
abstention, matching the existing representation.

Full abstentions and partial refusals are **not** combined into a single success
rate. Each condition gets status counts and a separate partial-refusal rate.
The existing metric harness is reused, but its non-answerable-condition field
`unsupported_answer_rate` is renamed to `non_abstention_rate` in v2 summaries;
its numeric definition does not change. Missing annotated gold does not prove
that every remaining page is non-supporting. No dataset labels are changed.

## Isolation and provenance

Preparation validates that every saved v1 parse is reproduced by the unchanged
v1 parser. It rejects duplicate keys, mismatched systems/counts, unknown evidence
pages, changed v1 parsed fields and unsafe output paths. It preserves question,
reference, supplied page order, raw output, token counts, log-probabilities and
original generation timings. It drops old per-record metrics before reparsing.

The snapshot binds source file hashes, corpus manifest/text hashes, parser and
metric implementation hashes, Git HEAD and dirty-state metadata, record counts,
status counts, and a field-by-field change log. Scoring verifies the snapshot,
corpus text and implementation again; changed evaluation code requires a fresh
snapshot. Published `results/` paths and source-input overlaps are refused.
All snapshots and scoring attempts refuse to overwrite existing directories.

Generation cost/hardware metadata is copied from original summaries and labelled
as such; it is not remeasured on the scoring machine. `lexical` mode loads no
model and has no NLI scores. `full` mode requires `HF_HUB_OFFLINE=1`, uses the
cached NLI evaluator on **CPU**, and recomputes the original NLI metrics for both
models. The evaluator is pinned to:

- `cross-encoder/nli-deberta-v3-xsmall`
- revision `a150876415327c80daeff35ca6f68f5ed8cf5c24`

Missing cache files stop the full stage; downloads are not a fallback. The score
manifest records evaluator identity, packages, implementation hashes and the
prepared-manifest checksum. An interrupted scoring attempt is kept; choose a
new `--label` (for example `full-attempt2`) rather than overwriting it. The full
stage does not currently resume individual scoring records.

## Execution and recovery

From the repository root, prepare both models' four comparable evidence modes
(540 responses each). The SmolVLM oracle-only system is outside this comparison.

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m mmrag.reparse_eval prepare \
  --scored-runs artifacts/runs/generation/vidore_v3_computer_science \
  --source-results results/generation/vidore_v3_computer_science \
  --corpus data/processed/vidore_v3_computer_science \
  --output artifacts/re-evaluation/interleaved-v2
```

A prepared snapshot already exists at that path after this implementation task;
do not run preparation again there. Use a new path after any code change.

The model-free stage was validated locally:

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
VECLIB_MAXIMUM_THREADS=2 .venv/bin/python -m mmrag.reparse_eval score \
  --prepared artifacts/re-evaluation/interleaved-v2 \
  --corpus data/processed/vidore_v3_computer_science --metric-set lexical
```

Full CPU NLI scoring completed on 2026-11-08. For a fresh attempt, check disk space
and memory pressure first and choose a new score label. The run reuses the cached
evaluator and may take tens of minutes. The command used was:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
.venv/bin/python -m mmrag.reparse_eval score \
  --prepared artifacts/re-evaluation/interleaved-v2-runtimefix-2026-11-07 \
  --corpus data/processed/vidore_v3_computer_science --metric-set full
```

Outputs are isolated in `scores-lexical/` or `scores-full/` under the snapshot,
including results, scored records, `SUMMARY.md` and `CHECKSUMS.sha256`. The
published `results/SUMMARY.md` is not regenerated by this workflow. Preserve
both original and v2 outputs. Independent adjudication is still needed to assess
correctness/support and the mixed-refusal policy; the new parsing is not NLI
calibration or an automatic correction of benchmark references.

## Verified preparation and lexical sensitivity (2026-10-29)

The final snapshot was built from clean implementation commit `bbaf4c5` and
reparsed all 1,080 responses. Both checksum sets verify, all source file hashes
still match, and every raw output, question, reference, evidence page order, token
count, log-probability and generation timing was checked against its source.
The change log contains 29 records: 17 SmolVLM and 12 Qwen. Changes overlap:
23 records change extracted text, 7 change binary abstention, and 1 changes
citation lists; some records only acquire a separate partial-refusal status.
These are not 29 independently adjudicated model errors.

| System | Published v1 token F1 | v2 lexical check | Difference |
|---|---:|---:|---:|
| smolvlm_500m_closed_book | 0.250740 | 0.267976 | +0.017236 |
| smolvlm_500m_text_rag | 0.343348 | 0.356634 | +0.013287 |
| smolvlm_500m_image_rag | 0.299290 | 0.299185 | -0.000105 |
| smolvlm_500m_image_text_rag | 0.289795 | 0.292209 | +0.002414 |
| qwen3vl_2b_closed_book | 0.342219 | 0.342219 | +0.000000 |
| qwen3vl_2b_text_rag | 0.394839 | 0.393238 | -0.001601 |
| qwen3vl_2b_image_rag | 0.353151 | 0.349754 | -0.003397 |
| qwen3vl_2b_image_text_rag | 0.390412 | 0.397250 | +0.006838 |

The check includes protocol effects beyond the four audited content losses:
for example, retaining malformed wrappers and exposing mixed refusals formerly
collapsed into abstention. Increased or decreased F1 is not new model capability.
This lexical check preceded full NLI scoring. The machine-readable preparation record is
[parser_v2_preparation.json](../results/analysis/parser_v2_preparation.json).

Verification: 83 offline tests pass; Ruff lint/format checks pass. The 25 new
cases cover parser behavior and snapshot/scoring integrity, using synthetic data
and a fake NLI scorer for the full-stage control flow.

## Offline loader repair (2026-11-07)

The initial full-stage attempt stopped before scoring: Hub cache validation
required ancillary README/training-report files despite complete runtime assets.
The loader now checks only the seven runtime files of the same pinned evaluator,
still offline and CPU-only. The real cache lookup succeeds without downloads;
84 offline tests and Ruff lint/format pass. No parser or metric rule changed.
The failed log and prior snapshots are preserved. A fresh snapshot at
`artifacts/re-evaluation/interleaved-v2-runtimefix-2026-11-07` binds the repaired
implementation at `b00d727`. Its record files and parse-change log are byte-for-byte
identical to those of the earlier snapshot.

## Full offline rescore (2026-11-08)

All eight systems and 1,080 responses completed on CPU with the pinned evaluator
and two threads. The prepared and scored checksums verify. All source and corpus
hashes still match, every raw generation record and its metadata were preserved,
and the full run reproduces the earlier v2 lexical scores. For unchanged parsed
inputs, the largest absolute NLI difference from v1 was below 0.000002. The
aggregate artifact includes per-condition counts, original and v2 means, and
descriptive paired bootstrap intervals on queries eligible under both versions.
[Machine-readable rescore](../results/analysis/parser_v2_full_rescore.json)

| System | Token F1 v1 → v2 | Answer entailment v1 → v2 | Faithfulness v1 → v2 |
|---|---:|---:|---:|
| smolvlm_500m_closed_book | 0.2507 → 0.2680 | 0.0992 → 0.1175 | — |
| smolvlm_500m_text_rag | 0.3433 → 0.3566 | 0.2490 → 0.2493 | 0.4162 → 0.4226 |
| smolvlm_500m_image_rag | 0.2993 → 0.2992 | 0.2110 → 0.1983 | 0.3653 → 0.3683 |
| smolvlm_500m_image_text_rag | 0.2898 → 0.2922 | 0.2854 → 0.2854 | 0.3849 → 0.3844 |
| qwen3vl_2b_closed_book | 0.3422 → 0.3422 | 0.1743 → 0.1743 | — |
| qwen3vl_2b_text_rag | 0.3948 → 0.3932 | 0.3529 → 0.3677 | 0.3472 → 0.3408 |
| qwen3vl_2b_image_rag | 0.3532 → 0.3498 | 0.3082 → 0.3087 | 0.3694 → 0.3667 |
| qwen3vl_2b_image_text_rag | 0.3904 → 0.3972 | 0.3529 → 0.3529 | 0.3715 → 0.3736 |

Qwen image plus text moved from 0.0044 behind text RAG to 0.0040 ahead on token
F1. The v2 paired 95% interval for that gap spans −0.0544 to +0.0561 across 60
answerable queries, so the ordering is sensitive to parser choice and uncertain
under query resampling. Qwen text RAG had the highest v2 answer entailment.
Answerable citation precision means stayed the same where defined. Qwen image
plus text citation recall fell from 0.6026 to 0.5912 as its eligible denominator
increased from 52 to 53. V2 flagged 14 partial refusals across both models and
all conditions. Those cases are candidates for independent review of answer
correctness and evidence support.
