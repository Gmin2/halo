"""Smoke gate: one fixed item per task x level, with recorded base-model replies, replayed through the grader.

Free (no model calls), so it runs on every change. Two checks:
- the recorded replies are graded against the items they were made on (items_v1.jsonl), so a grader change that
  flips a recorded verdict fails;
- the generator still makes the eval v2 smoke items (items_v2.json holds their question hash and answer), so a
  generator change that moves an eval item fails.
The replies were recorded on eval v1. After the base run on v2, re-record them on v2 and drop items_v1.jsonl.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engcalc import TASKS, make_item, part_score, score  # noqa: E402

SMOKE = Path(__file__).parent / "smoke"
IDS = json.loads((SMOKE / "smoke_ids.json").read_text())
RECORDS = [json.loads(line) for line in open(SMOKE / "recorded.jsonl")]
RECORDED_ON = {json.loads(line)["id"]: json.loads(line) for line in open(SMOKE / "items_v1.jsonl")}
CURRENT = json.loads((SMOKE / "items_v2.json").read_text())


def item(item_id):
    name, split, diff, idx = item_id.split("/")
    return make_item(name, split, diff, int(idx))


def test_ids_cover_every_task_and_level():
    want = {(name, d) for name, spec in TASKS.items() for d in spec["difficulties"]}
    assert {tuple(i.split("/")[0:3:2]) for i in IDS} == want


@pytest.mark.parametrize("item_id", IDS)
def test_smoke_items_are_unchanged(item_id):
    it, want = item(item_id), CURRENT[item_id]
    assert hashlib.sha256(it["question"].encode()).hexdigest()[:16] == want["question_sha"]
    if isinstance(it["answer"], list):
        assert [a if isinstance(a, str) else pytest.approx(a) for a in it["answer"]] == want["answer"]
    else:
        assert it["answer"] == pytest.approx(want["answer"])


@pytest.mark.parametrize("rec", RECORDS, ids=lambda r: f"{r['effort']}:{r['id']}")
def test_recorded_verdicts_hold(rec):
    it = RECORDED_ON[rec["id"]]
    assert score(it, rec["completion"]) == rec["correct"]
    assert part_score(it, rec["completion"]) == pytest.approx(rec["part"])
