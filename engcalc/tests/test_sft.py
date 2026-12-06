"""Rejection-sampled SFT rows: only graded-correct, untruncated replies, shortest first, in Halo's message shape."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engcalc import make_split  # noqa: E402
from engcalc.sft import build, load_runs  # noqa: E402

ITEMS = make_split("train-test", 1, ["beam", "pump_packet"], ["easy"])


def reply(it, right=True):
    if "parts" in it:
        vals = [p["answer"] * (1 if right else 1.5) for p in it["parts"]]
        return " ".join(f"\\boxed{{{v:.6g}}}" for v in vals)
    return f"\\boxed{{{it['answer'] * (1 if right else 1.5):.6g}}}"


def write_run(path, effort, rows):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"effort": effort, "model": "glimmer", "seed": 7}))
    with open(path / "preds.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


@pytest.fixture
def runs(tmp_path):
    beam, pump = ITEMS
    write_run(tmp_path / "a", "high", [
        {"id": beam["id"], "completion": reply(beam), "reasoning": "long " * 50, "completion_tokens": 900,
         "finish_reason": "stop"},
        {"id": pump["id"], "completion": reply(pump, right=False), "reasoning": "x", "completion_tokens": 100,
         "finish_reason": "stop"},
    ])
    write_run(tmp_path / "b", "high", [
        {"id": beam["id"], "completion": reply(beam), "reasoning": "short", "completion_tokens": 300,
         "finish_reason": "stop"},
        {"id": pump["id"], "completion": reply(pump), "reasoning": "cut", "completion_tokens": 16384,
         "finish_reason": "length"},
        {"id": beam["id"], "error": "timeout"},
    ])
    return load_runs([tmp_path / "a", tmp_path / "b"])


def test_keeps_shortest_correct_only(runs):
    rows = build(ITEMS, runs)
    assert len(rows) == 1  # pump: one wrong, one truncated
    row = rows[0]
    assert row["id"] == ITEMS[0]["id"]
    assert row["messages"][1]["reasoning_content"] == "short"
    assert row["messages"][0] == {"role": "user", "content": ITEMS[0]["prompt"]}
    assert row["reasoning_effort"] == "high" and "glimmer" in row["sampled_by"]


def test_all_and_relabel(runs):
    rows = build(ITEMS, runs, how="all", label_effort="medium")
    assert len(rows) == 2 and {r["reasoning_effort"] for r in rows} == {"medium"}


def test_token_cap(runs):
    assert [r["messages"][1]["reasoning_content"] for r in build(ITEMS, runs, how="all", max_completion_tokens=500)] == [
        "short"]


def test_refuses_items_that_overlap_the_eval(runs):
    with pytest.raises(ValueError, match="share a question"):
        build(ITEMS, runs, exclude=[ITEMS[1]["question"]])
