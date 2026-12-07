# Qwen3-VL-2B diagnostic answer audit

Reviewed 2026-10-29. This audit explains failure modes in the completed study; it
does not revise the published scores or estimate a population failure rate.

## Scope and reproducibility

A Codex assistant qualitatively reviewed 24 deterministically selected responses
(24 different questions), then three additional responses found by a parser scan.
The selection targets four token-cap cases (one per mode), six lowest-faithfulness
cited answers (two per RAG mode), six non-abstaining missing-gold cases (two per
RAG mode), four largest lexical/entailment disagreements (two in each direction),
two highest-faithfulness cited controls and two out-of-domain abstention controls.
Queries are excluded once selected; ties use system name and record key.
Source material: ViDoRe v3 computer-science benchmark, derived from OpenStax
textbooks (Rice University/OpenStax, CC-BY-4.0); corpus fingerprint `ed29ca4d367565dd`.
This is a targeted review, not independent human adjudication or a random sample.
No inter-rater agreement was measured. Category counts cannot estimate prevalence.

Rebuild the local review packet without models, network or GPU:

```bash
python3 scripts/prepare_qwen_failure_audit.py
```

The packet contains the saved raw answer, reference, metrics, exact 2,500-character
OCR prefix per page, and full parser text for cross-checks. It stays under
`artifacts/failure_audit/` (gitignored). The committed
[case annotations and input hashes](../results/analysis/qwen3vl_2b_failure_audit.json)
identify all 27 responses and source files. Study source: `d40a96f`; published
results: `20a9c1f`. Eight decisive original source images were inspected: p632,
p666, p817, p804, p760, p686, p589 and p1015 (all `computer_science-*`).
This is not an exhaustive visual audit. Images were resized to max side 1024 in
the experiment; legibility in the original does not prove the model used the detail.

## Findings

1. **Token budget and citation completion interact.** Across all 172 non-abstaining
   answerable RAG responses, 41/49 at the 160-token cap have no parsed citation;
   below the cap, 1/123 has none. The four deliberately selected cap examples end
   unfinished; three RAG examples include two without citations and one with
   surviving inline citations. This association is not a causal intervention and
   cannot show that every capped output is incomplete. Keep the original budget
   for the existing comparison; predeclare any future compact-format/budget ablation.
2. **The parser drops answer content following the first citation line.** A scan of
   all 540 Qwen outputs finds four with alphabetic narrative on subsequent lines
   (A19, A25–A27), all manually inspected. Only two have repeated citation headers,
   so scanning repeated headers alone misses two affected responses. In A19 the
   raw response answers both subquestions, but scoring omits the snake-case part.
   A26 loses a partial refusal and its trailing insufficient-evidence marker.
   A25 and A27 also contain generator errors; extracting the missing text will not
   make all affected responses correct. Define partial-refusal semantics explicitly.
3. **Missing annotated gold is not the same as no answer evidence.** A11–A13 retain
   enough non-gold information for the core answer; A15 retains the signature half
   of a compound question. A11 still gets the operation wrong. A12 answers correctly
   from surviving review pages. A13 combines surviving XML and relational evidence,
   although its one citation covers only part of the contrast. Do not label every
   non-abstention in this condition an unsupported answer. Four of six targeted
   cases show at least partial residual evidence; this is not a leakage-rate estimate.
4. **Automatic proxies can disagree with inspected support.** A05 closely follows
   its cited page but has faithfulness 0.012. A20 is supported by its tuple/number
   pages at faithfulness 0.034, including an unjudged supporting citation. A17 is a
   reasonable short type name listed in the reference but gets F1 zero because
   punctuation deletion joins the slash-separated type names. A18 answers the
   yes/no question correctly at F1 0.047. Conversely, A16 copies the wrong topic
   from supplied evidence and gets faithfulness 0.530: support-like similarity is
   not correctness for the question. These examples do not calibrate the evaluator
   or justify replacing its scores with these judgments.
5. **Some failures are genuine and distinct.** A06 cites a review page instead of
   the supplied explanatory page. A07 asserts a memory comparison absent from its
   cited source. A09 fails to state definitions visible in its cited image; A10 adds
   an efficiency rationale not established by its pages. A04 includes an unsupported
   sorting explanation and an ambiguous reference bound. These require different
   remedies; a stronger retriever alone cannot resolve all of them.

## Case-by-case record

Notes are paraphrases; full raw context remains in the local packet. `qNNN` means
`computer_science-qNNN`; `pNNN` means `computer_science-pNNN`. Conditions and page
IDs are fully specified in the JSON. The two HR controls use `hr-*` question IDs.

| Case | Mode / condition | Question | Assessment |
|---|---|---|---|
| A01 | closed_book / answerable | q101 | Stops mid-sentence in the first historical phase; the requested comparison across phases is unfinished. Closed book has no citation obligation. |
| A02 | text_rag / answerable | q1183 | The OR definition and precedence order agree with P1, but the example claims an AND is evaluated in an expression containing no AND. Ends mid-example without citations. |
| A03 | image_rag / answerable | q1198 | The authentication-to-authorization-to-enforcement explanation agrees with the diagram on p632 and the review on p645. Ends with an unfinished phrase; inline citations survive parsing. |
| A04 | image_text_rag / answerable | q1188 | The BFS advantage agrees with p454. The sorting explanation about already-sorted inputs and linear comparisons is not supported by the supplied pages. The reference also calls O(N log N) a lower bound while using upper-bound notation. Ends mid-explanation. |
| A05 | text_rag / answerable | q168 | The cited p932 explicitly links GDPR privacy controls, regional regulations, sensitive-data handling and cybersecurity. Both answer sentences are supported despite faithfulness 0.012. |
| A06 | text_rag / answerable | q147 | p551 supports the compatibility explanation and approval/revision history. The answer instead cites p582, a chapter-exercise page that does not provide this explanation. Broad final generalizations extend the short reference. |
| A07 | image_rag / answerable | q6 | The cited p666 supports the speed advantage but makes no memory-use comparison. The lower-memory claim is unsupported there and reverses the reference; this is not a universal claim about real compiler/interpreter memory usage. |
| A08 | image_rag / answerable | q98 | The UML communication and relationships claims are supported by p817 and its diagram. The answer is less specific than the reference about cohesion/coupling, but faithfulness 0.023 alone does not establish hallucination. |
| A09 | image_text_rag / answerable | q64 | The answer never states the three functional differences. The cited p804 image contains all three definitions near the bottom, beyond the 2500-character OCR prefix. This is not simply missing retrieval evidence. |
| A10 | image_text_rag / answerable | q40 | The compact list-construction example supports conciseness. The efficiency/function-call-overhead explanation is not established by the supplied pages. Do not treat either all claims as supported or the whole answer as wrong. |
| A11 | text_rag / missing_evidence | q103 | Even without gold p306, supplied p308, p319 and p348 explain that fillna replaces nulls. Answering 5% ignores the operation; evidence was available for the reference answer of 0%. |
| A12 | text_rag / missing_evidence | q104 | Surviving p473 links heapsort to a binary heap, and cited p467 describes heap-based sorting. The identifying answer remains supported although the linear-construction detail is absent. Non-abstention is not automatically a failure. |
| A13 | image_rag / missing_evidence | q106 | Unannotated p744 supplies rows/columns and p760 supplies nested flexible document/XML structures. The core contrast is available; citing only p760 does not cover the relational half. |
| A14 | image_rag / missing_evidence | q118 | No supplied page establishes the default behavior of tail; p347 discusses head instead. A bare No conflicts with the reference, but the question wording is ambiguous. Evidence-grounded abstention would be safer; do not label an unambiguous factual error. |
| A15 | image_text_rag / missing_evidence | q1182 | The exact payEmp signature is visible at the bottom of surviving p686, beyond the OCR prefix. The answer omits the mixed-loops half entirely, and cited p718 does not substantiate the signature. Do not assume all evidence was removed. |
| A16 | image_text_rag / missing_evidence | q1187 | Copies the operating-system design properties from the p589 table as if they were computational-integrity proof properties and chooses the wrong pillar. NLI faithfulness 0.530 measures similarity to irrelevant context, not correctness for the question. |
| A17 | closed_book / answerable | q169 | ValueError is explicitly one of the types listed in the reference. SQuAD punctuation deletion joins IndexError/ValueError into one token, yielding token F1 zero for this reasonable short response; it is not an exhaustive restatement of the reference. |
| A18 | image_text_rag / answerable | q56 | No matches the reference polarity. The algorithm descriptions on supplied p615 distinguish fairness from waiting-time objectives, but the answer cites p614/p644 instead. F1 0.047 penalizes brevity despite entailment 0.976. |
| A19 | text_rag / answerable | q1191 | Raw output includes the textbook print code and the snake-case answer, supported by p113 and p157. The first CITATIONS line causes the parser to drop the second subanswer. Existing scores refer to that shortened parsed text. |
| A20 | text_rag / answerable | q129 | p410 establishes tuple immutability, p80 string immutability, and cited p405 explicitly includes numbers/strings. Unjudged p405 supports the added integer example despite annotation-based citation precision 0.5 and faithfulness 0.034. |
| A21 | text_rag / answerable | q143 | The municipal broadband/minimum-spanning-tree connection is explicit on p446 and the reduction discussion on p448. Concise answer and citations agree with the evidence. |
| A22 | image_rag / answerable | q187 | The p1015 image explicitly describes React Native as building native applications for mobile devices. It is less specific than the iOS/Android reference but directly answers the question despite answer-entailment 0.015. |
| A23 | text_rag / out_of_domain | hr-q109 | The supplied computer-science review pages do not provide the requested country-specific regional-income comparison. The model correctly refuses to invent it. |
| A24 | image_rag / out_of_domain | hr-q115 | The source pages do not contain the EU report regression findings. The raw answer abstains but adds a citation line contrary to the exact-output instruction; the existing parser clears citations on abstention. |
| A25 | image_rag / answerable | q1191 | The first print example lacks the requested separator/end settings. A later raw paragraph correctly names snake case from p157, but the parser discards that paragraph after the first citation line. |
| A26 | text_rag / answerable | q1182 | The raw answer addresses the function signature, then explicitly states the mixed-loops information is missing and ends with INSUFFICIENT_EVIDENCE. The parser retains only the first part and marks it non-abstaining. Partial-refusal semantics need an explicit protocol. |
| A27 | text_rag / missing_evidence | q1191 | The raw response gives the target string instead of executable print code and a second ANSWER block describing lowercase naming. The parser drops the second block; fixing extraction would not by itself make the response correct. |

## Baseline retrieval and answer review

Page and query prefixes follow the case table above. In the committed
`hybrid_text` rankings, **q2** received p632, p586 and p631 in its first three
positions. Its sole annotated relevant page, p645, was outside that context.
The source text on p632 discusses authentication and authorization, while
p645 summarizes the single-factor and two-factor distinction requested by q2.
This is a top-three miss against the annotations.

In the Kaggle retrieval runs, **computer_science-q0** asks if a Python
variable name can start with a digit. CLIP missed the relevant page in its top
ten. Its first three pages, p176, p34 and p216, cover dictionaries, conditional
statements and classes. Dense OCR ranked p157 first. Its variable naming section
explicitly rules out a leading digit.

The saved Colab answers show different errors after retrieval:

| Question | Evidence supplied | Raw-answer finding |
|---|---|---|
| q147 | p551, p582, p586 as OCR | The ASCII compatibility explanation is supported by p551; the answer cites p582, a chapter review with exercises. |
| q6 | p706, p666, p713 as images | The answer claims compilers use less memory and cites p666. The cited page supports the speed comparison and supplies no memory comparison. |
| q118 | p347, p306, p348 as images, with gold p300 withheld | The answer says “No” and cites p347, which describes `head`. The supplied pages leave the requested default behavior of `tail` unsupported. |

## Next actions, in order

1. Add synthetic regression tests for interleaved answer/citation blocks and mixed
   answer/refusal outputs. Specify extraction and abstention semantics before
   changing `parse_answer`; this audit does not change it.
2. If the protocol is approved, reparse the saved raw outputs for **both** generators
   into a separate versioned evaluation directory. No GPU generation is needed.
   Preserve the original scores and report changed cases and metric sensitivity.
3. Have an independent reviewer adjudicate a small predeclared set for factual
   correctness, citation support and actual answerability after withholding.
   Treat the NLI unsupported rate as a proxy until its behavior is checked.
4. Keep ColQwen2 retrieval as the next GPU candidate: compare it on the same full
   retrieval corpus/query set and original retrieval metrics. It addresses a
   different research question; do not attribute parser or generation-format
   improvements to retrieval. Prepare its pinned model/environment and resumable
   index separately, then validate memory before any full run.

No model downloads, generation, NLI rescoring, prompt tuning, dataset relabeling
or metric changes were performed for this audit. Source images and completed
result files are preserved.

## Validation

The packet and selection manifest were rebuilt twice and were byte-identical.
All input hashes and the 27 unique record identities were checked. A synthetic
two-answer/two-citation response reproduced the existing parser truncation without
loading a model. The existing 58 offline tests pass; Ruff lint and format checks
pass, including the new packet builder. Production source, original generation
results and generated summary were not changed.
