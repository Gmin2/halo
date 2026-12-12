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


def test_careful_prefers_a_high_trace_on_hard_packets(tmp_path):
    hard = make_split("train-test", 1, ["pump_packet", "beam"], ["hard"])
    pump, beam = hard
    for name, effort, toks in (("low", "low", 800), ("high", "high", 6000)):
        write_run(tmp_path / name, effort, [
            {"id": it["id"], "completion": reply(it), "reasoning": effort, "completion_tokens": toks,
             "finish_reason": "stop"} for it in hard])
    runs = load_runs([tmp_path / "low", tmp_path / "high"])
    plain = {r["id"]: r["messages"][1]["reasoning_content"] for r in build(hard, runs, label_effort="low")}
    assert plain == {pump["id"]: "low", beam["id"]: "low"}
    rows = {r["id"]: r for r in build(hard, runs, label_effort="low", careful=True)}
    assert rows[pump["id"]]["messages"][1]["reasoning_content"] == "high"
    assert rows[pump["id"]]["reasoning_effort"] == "low"
    assert rows[beam["id"]]["messages"][1]["reasoning_content"] == "low"  # single formulas keep the short trace
    capped = build(hard, runs, careful=True, careful_max_tokens=5000)
    assert {r["messages"][1]["reasoning_content"] for r in capped} == {"low"}
    # no right high reply: fall back to the low one
    write_run(tmp_path / "high2", "high", [
        {"id": pump["id"], "completion": reply(pump, right=False), "reasoning": "high", "completion_tokens": 6000,
         "finish_reason": "stop"}])
    rows = build(hard, load_runs([tmp_path / "low", tmp_path / "high2"]), careful=True)
    assert {r["messages"][1]["reasoning_content"] for r in rows} == {"low"}


def test_drop_stale_traces(runs):
    assert build(ITEMS, runs, drop_traces=[("beam", "short")])[0]["messages"][1]["reasoning_content"] == "long " * 50
    assert build(ITEMS, runs, drop_traces=[("beam", "short|long")]) == []
    assert len(build(ITEMS, runs, drop_traces=[("pump_packet", "short")])) == 1


def test_trace_sub_rewrites_old_rule_text(runs):
    rows = build(ITEMS, runs, trace_subs=[("beam", "short", "brief")])
    assert rows[0]["messages"][1]["reasoning_content"] == "brief"


def test_replay_sample_keeps_task_shares():
    from engcalc.sft import replay_sample
    rows = [{"id": f"a{i}", "task": "a"} for i in range(300)] + [{"id": f"b{i}", "task": "b"} for i in range(100)]
    got = replay_sample(rows, 40)
    assert sum(r["task"] == "a" for r in got) == 30 and sum(r["task"] == "b" for r in got) == 10
    assert got == replay_sample(rows, 40)
