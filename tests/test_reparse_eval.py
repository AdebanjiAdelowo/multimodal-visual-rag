import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from mmrag.config import GenerationCfg, VLMCfg
from mmrag.eval import generation_eval as ge
from mmrag.generate.prompts import parse_answer
from mmrag.reparse_eval import prepare, score, verify
from mmrag.types import Evidence

SYSTEMS = ("alpha_text_rag", "beta_text_rag")


@pytest.fixture()
def saved(corpus, tmp_path):
    runs, summaries = tmp_path / "saved", tmp_path / "source-results"
    runs.mkdir()
    summaries.mkdir()
    for system in SYSTEMS:
        rows = []
        for cond, raw in [
            ("answerable", "ANSWER: No.\nCITATIONS: P1\n\nSecond part [P2]."),
            ("missing_evidence", "ANSWER: A partial answer.\nCITATIONS: P1\nINSUFFICIENT_EVIDENCE"),
            ("out_of_domain", "INSUFFICIENT_EVIDENCE"),
        ]:
            ev = [Evidence("P1", "doc-p0", 1.0), Evidence("P2", "doc-p1", 0.5)]
            answer = parse_answer(raw, ev).to_dict()
            answer.update(mean_logprob=-0.2, input_tokens=123, output_tokens=20)
            rows.append(
                {
                    "system": system,
                    "key": f"{cond}|q0",
                    "query_id": "q0",
                    "condition": cond,
                    "question": "Can a name start with a digit?",
                    "reference": "No.",
                    "is_visual": False,
                    "content_types": ["Text"],
                    "gold": {"doc-p0": 2},
                    "provided": [e.page_id for e in ev],
                    "answer": answer,
                    "timings_s": {"generation": 1.5},
                }
            )
        cfg = GenerationCfg(name=system, vlm=VLMCfg(backend="mock", model="mock"))
        stub = SimpleNamespace(cfg=cfg, vlm=SimpleNamespace(info=lambda: {"device": "cpu"}))
        rows = ge.score_records(rows, None, corpus.load_text("ocr_tesseract"))
        summary = ge.summarize(rows, stub, system)
        summary.update(corpus=corpus.name, hardware={"device": "test"}, seed=13)
        (runs / f"{system}.scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (summaries / f"{system}.json").write_text(json.dumps(summary))
    return runs, summaries


def test_prepare_preserves_raw_metadata_and_drops_stale_scores(corpus, saved, tmp_path):
    runs, summaries = saved
    original = {p: p.read_bytes() for p in [*runs.iterdir(), *summaries.iterdir()]}
    output = tmp_path / "v2"
    m = prepare(runs, summaries, corpus.root, output, SYSTEMS)
    assert m["record_counts"] == {s: 3 for s in SYSTEMS}
    assert m["response_status_counts"][SYSTEMS[0]]["partial_refusal"] == 1
    old = json.loads((runs / f"{SYSTEMS[0]}.scored.jsonl").read_text().splitlines()[0])
    new = json.loads((output / "records" / f"{SYSTEMS[0]}.jsonl").read_text().splitlines()[0])
    assert "Second part" in new["answer"]["text"] and "metrics" not in new
    for k in ("raw", "mean_logprob", "input_tokens", "output_tokens"):
        assert new["answer"][k] == old["answer"][k]
    for k in ("question", "reference", "provided", "gold", "timings_s"):
        assert new[k] == old[k]
    assert verify(output) == m
    assert all(p.read_bytes() == b for p, b in original.items())
    with pytest.raises(FileExistsError):
        prepare(runs, summaries, corpus.root, output, SYSTEMS)


def test_lexical_scores_are_separate_and_keep_generation_costs(corpus, saved, tmp_path):
    output = tmp_path / "v2"
    prepare(*saved, corpus.root, output, SYSTEMS)
    scored = score(output, corpus.root, "lexical")
    result = json.loads(
        (scored / "results/generation" / corpus.name / f"{SYSTEMS[0]}.json").read_text()
    )
    old = json.loads((saved[1] / f"{SYSTEMS[0]}.json").read_text())
    assert result["systems"] == old["systems"]
    assert result["metric_set"] == "lexical" and result["scoring_device"] is None
    missing = result["conditions"]["missing_evidence"]
    assert missing["partial_refusal_rate"] == 1.0
    assert missing["abstain_rate"]["mean"] == 0
    assert missing["non_abstention_rate"]["mean"] == 1
    assert "unsupported_answer_rate" not in missing
    assert (scored / "SUMMARY.md").exists()
    assert verify(output)["stage"] == "prepared_not_scored"
    with pytest.raises(FileExistsError):
        score(output, corpus.root, "lexical")


def test_duplicate_records_fail_before_any_output(corpus, saved, tmp_path):
    p = saved[0] / f"{SYSTEMS[0]}.scored.jsonl"
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0], lines[0], lines[2]]) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        prepare(*saved, corpus.root, tmp_path / "v2", SYSTEMS)
    assert not (tmp_path / "v2").exists()


def test_changed_v1_parse_or_invalid_evidence_is_rejected(corpus, saved, tmp_path):
    p = saved[0] / f"{SYSTEMS[0]}.scored.jsonl"
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    old = copy.deepcopy(rows)
    rows[0]["answer"]["text"] = "tampered"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="frozen v1"):
        prepare(*saved, corpus.root, tmp_path / "v2", SYSTEMS)
    old[0]["provided"] = ["not-a-page"]
    p.write_text("".join(json.dumps(r) + "\n" for r in old))
    with pytest.raises(ValueError, match="Invalid evidence"):
        prepare(*saved, corpus.root, tmp_path / "v2", SYSTEMS)


def test_snapshot_tampering_and_corpus_text_changes_are_rejected(corpus, saved, tmp_path):
    output = tmp_path / "v2"
    prepare(*saved, corpus.root, output, SYSTEMS)
    p = output / "records" / f"{SYSTEMS[0]}.jsonl"
    old = p.read_bytes()
    p.write_text("bad data")
    with pytest.raises(ValueError, match="checksum"):
        score(output, corpus.root, "lexical")
    p.write_bytes(old)
    with corpus.text_path("ocr_tesseract").open("a") as f:
        f.write("\n")
    with pytest.raises(ValueError, match="Corpus text"):
        score(output, corpus.root, "lexical")


def test_no_publication_path_traversal_or_implicit_model_download(corpus, saved, tmp_path):
    from mmrag.reparse_eval import ROOT

    with pytest.raises(ValueError, match="protected"):
        prepare(*saved, corpus.root, ROOT / "results" / "v2", SYSTEMS)
    with pytest.raises(ValueError, match="Unsafe"):
        prepare(*saved, corpus.root, tmp_path / "v2", ("../escape",))
    with pytest.raises(ValueError, match="overlap"):
        prepare(*saved, corpus.root, corpus.root / "v2", SYSTEMS)
    output = tmp_path / "v2"
    prepare(*saved, corpus.root, output, SYSTEMS)
    with pytest.raises(ValueError, match="Unsafe"):
        score(output, corpus.root, "lexical", "../escape")
    with pytest.raises(ValueError, match="Choose"):
        score(output, corpus.root, "unknown")


def test_full_score_requires_explicit_offline_cache(corpus, saved, tmp_path, monkeypatch):
    output = tmp_path / "v2"
    prepare(*saved, corpus.root, output, SYSTEMS)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(ValueError, match="HF_HUB_OFFLINE"):
        score(output, corpus.root, "full")
    assert not (output / "scores-full").exists()


def test_evaluation_code_drift_is_detected(corpus, saved, tmp_path, monkeypatch):
    import mmrag.reparse_eval as reparse

    output = tmp_path / "v2"
    prepare(*saved, corpus.root, output, SYSTEMS)
    monkeypatch.setattr(
        reparse, "code_hashes", lambda: {"changed": hashlib.sha256(b"x").hexdigest()}
    )
    with pytest.raises(ValueError, match="code differs"):
        score(output, corpus.root, "lexical")


def test_full_scoring_reuses_harness_with_an_explicit_cpu_evaluator(
    corpus, saved, tmp_path, monkeypatch
):
    import mmrag.reparse_eval as reparse

    class FakeNLI:
        def answer_entailment(self, question, prediction, reference):
            return 0.75

        def faithfulness(self, answer, texts):
            return 0.8

    output = tmp_path / "v2"
    prepare(*saved, corpus.root, output, SYSTEMS)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(reparse, "load_nli", FakeNLI)
    scored = score(output, corpus.root, "full")
    path = scored / "results/generation" / corpus.name / f"{SYSTEMS[0]}.json"
    summary = json.loads(path.read_text())
    answerable = summary["conditions"]["answerable"]
    assert answerable["faithfulness"]["mean"] == 0.8
    assert answerable["answer_entailment"]["mean"] == 0.75
    assert summary["scoring_device"] == "cpu"
    assert summary["re_evaluation"]["nli_revision"] == reparse.NLI_REVISION
    assert not (output / "scores-lexical").exists()


def test_offline_nli_loader_requires_runtime_files_not_readme_or_training_reports(monkeypatch):
    import sys

    import mmrag.eval.generation_metrics as metrics
    import mmrag.reparse_eval as reparse

    calls = []

    def snapshot(repo, **kwargs):
        calls.append((repo, kwargs))
        assert kwargs["local_files_only"] is True
        assert set(kwargs["allow_patterns"]) == {
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "spm.model",
        }
        return "/cached/pinned-snapshot"

    def scorer(model, device):
        assert model == "/cached/pinned-snapshot" and device == "cpu"
        return "cpu-evaluator"

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot))
    monkeypatch.setattr(metrics, "NLIScorer", scorer)
    assert reparse.load_nli() == "cpu-evaluator"
    assert calls[0][0] == reparse.NLI_MODEL
    assert calls[0][1]["revision"] == reparse.NLI_REVISION
