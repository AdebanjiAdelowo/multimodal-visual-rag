"""Deterministic diagnostic selection; outputs raw context locally, never model calls."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts/runs/generation/vidore_v3_computer_science"
DATA = ROOT / "data/processed/vidore_v3_computer_science"
rows = [
    json.loads(line)
    for p in sorted(RUNS.glob("qwen3vl_2b_*.scored.jsonl"))
    for line in p.read_text().splitlines()
]
assert len(rows) == 540 and len({(r["system"], r["key"]) for r in rows}) == 540
texts = {
    x["page_id"]: x["text"]
    for x in map(json.loads, (DATA / "text/ocr_tesseract.jsonl").read_text().splitlines())
}
parser = {
    x["page_id"]: x["text"]
    for x in map(json.loads, (DATA / "text/parser_markdown.jsonl").read_text().splitlines())
}
chosen, seen = [], set()


def pick(bucket, pool, count, score):
    pool = sorted(pool, key=lambda r: (score(r), r["system"], r["key"]))
    for r in pool:
        if r["query_id"] in seen:
            continue
        seen.add(r["query_id"])
        chosen.append({"bucket": bucket, **r})
        count -= 1
        if count == 0:
            break
    assert count == 0, bucket


modes = ["text_rag", "image_rag", "image_text_rag"]
for mode in ["closed_book", *modes]:
    pick(
        "token_limit",
        [
            r
            for r in rows
            if r["system"] == "qwen3vl_2b_" + mode
            and r["condition"] == "answerable"
            and r["answer"]["output_tokens"] == 160
        ],
        1,
        lambda r: r["key"],
    )
for mode in modes:
    pick(
        "low_faithfulness_with_citations",
        [
            r
            for r in rows
            if r["system"] == "qwen3vl_2b_" + mode
            and r["condition"] == "answerable"
            and r["answer"]["cited_page_ids"]
            and r["metrics"].get("faithfulness") is not None
        ],
        2,
        lambda r: r["metrics"]["faithfulness"],
    )
for mode in modes:
    pick(
        "answered_without_annotated_gold",
        [
            r
            for r in rows
            if r["system"] == "qwen3vl_2b_" + mode
            and r["condition"] == "missing_evidence"
            and not r["answer"]["abstained"]
        ],
        2,
        lambda r: r["key"],
    )
answerable = [r for r in rows if r["condition"] == "answerable" and not r["answer"]["abstained"]]
pick(
    "entailment_exceeds_overlap",
    answerable,
    2,
    lambda r: -(r["metrics"].get("answer_entailment", 0) - r["metrics"]["token_f1"]),
)
pick(
    "overlap_exceeds_entailment",
    answerable,
    2,
    lambda r: -(r["metrics"]["token_f1"] - r["metrics"].get("answer_entailment", 0)),
)
for mode in ["text_rag", "image_rag"]:
    pick(
        "high_faithfulness_control",
        [
            r
            for r in answerable
            if r["system"] == "qwen3vl_2b_" + mode and r["answer"]["cited_page_ids"]
        ],
        1,
        lambda r: -(r["metrics"].get("faithfulness") or 0),
    )
for mode in ["text_rag", "image_rag"]:
    pick(
        "ood_abstention_control",
        [
            r
            for r in rows
            if r["system"] == "qwen3vl_2b_" + mode
            and r["condition"] == "out_of_domain"
            and r["answer"]["abstained"]
        ],
        1,
        lambda r: r["key"],
    )
assert len(chosen) == 24 and len(seen) == 24
for i, r in enumerate(chosen, 1):
    r["audit_id"] = f"A{i:02}"
    r["evidence"] = [
        {
            "label": f"P{j}",
            "page_id": pid,
            "ocr_prefix_supplied_to_text_modes": texts.get(pid, "")[:2500],
            "parser_full_page": parser.get(pid, ""),
        }
        for j, pid in enumerate(r["provided"], 1)
    ]
# Preserve the 24 selected cases, then add the other three parser diagnostics.
selected = {(r["system"], r["key"]) for r in chosen}
trailing = []
for r in rows:
    match = re.search(r"(?im)^\s*CITATIONS?\s*:[^\n]*\n(.*)", r["answer"]["raw"], re.S)
    if match and re.search("[A-Za-z]", match[1]):
        trailing.append(r)
        if (r["system"], r["key"]) not in selected:
            chosen.append(
                {
                    "audit_id": f"A{len(chosen) + 1:02}",
                    "bucket": "parser_followup",
                    **r,
                    "evidence": [
                        {
                            "label": f"P{j}",
                            "page_id": pid,
                            "ocr_prefix_supplied_to_text_modes": texts.get(pid, "")[:2500],
                            "parser_full_page": parser.get(pid, ""),
                        }
                        for j, pid in enumerate(r["provided"], 1)
                    ],
                }
            )
assert len(chosen) == 27
out = ROOT / "artifacts/failure_audit"
out.mkdir(parents=True, exist_ok=True)
(out / "selected_context.json").write_text(json.dumps(chosen, indent=2) + "\n")
inputs = [
    *sorted(RUNS.glob("qwen3vl_2b_*.scored.jsonl")),
    *sorted((ROOT / "colab_outputs/qwen3vl_2b_generation/runs").glob("*.jsonl")),
    DATA / "pages.jsonl",
    DATA / "text/ocr_tesseract.jsonl",
    DATA / "text/parser_markdown.jsonl",
]
inputs += [
    DATA / "images" / f"computer_science-{pid}.jpg"
    for pid in ("p632", "p666", "p817", "p804", "p760", "p686", "p589", "p1015")
]
answerable = [
    r
    for r in rows
    if r["condition"] == "answerable"
    and "closed_book" not in r["system"]
    and not r["answer"]["abstained"]
]
manifest = {
    "input_sha256": {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs
    },
    "selected": [
        {"audit_id": r["audit_id"], "bucket": r["bucket"], "system": r["system"], "key": r["key"]}
        for r in chosen
    ],
    "narrative_after_citations": [{"system": r["system"], "key": r["key"]} for r in trailing],
    "answerable_nonabstaining_rag": {},
}
for cap in (True, False):
    group = [r for r in answerable if (r["answer"]["output_tokens"] == 160) == cap]
    manifest["answerable_nonabstaining_rag"]["at_cap" if cap else "below_cap"] = {
        "n": len(group),
        "without_citations": sum(not r["answer"]["cited_page_ids"] for r in group),
    }
(out / "selection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
for r in chosen:
    print(
        r["audit_id"],
        r["bucket"],
        r["system"],
        r["key"],
        "F1",
        round(r["metrics"].get("token_f1", 0), 3),
        "entail",
        round(r["metrics"].get("answer_entailment", 0), 3),
        "faith",
        r["metrics"].get("faithfulness"),
    )
