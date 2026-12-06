"""The real set: worked examples from public-domain manuals, each with its source, page and license."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engcalc import score  # noqa: E402

ROWS = [json.loads(line) for line in open(Path(__file__).resolve().parents[1] / "data" / "real.jsonl")]


def test_size_and_ids():
    assert 40 <= len(ROWS) <= 80
    assert len({r["id"] for r in ROWS}) == len(ROWS)


def test_every_row_cites_a_public_domain_source():
    for r in ROWS:
        for field in ("source", "where", "url", "license", "source_line", "question", "prompt"):
            assert r[field], (r["id"], field)
        assert r["license"].startswith("public domain"), (r["id"], r["license"])
        assert "openstax" not in (r["url"] + r["source"]).lower(), r["id"]


def test_expected_agrees_with_the_printed_value():
    """Exact recompute vs what the manual prints: within 1.2%, the worst being a spread the manual rounds to 2.7 m."""
    for r in ROWS:
        assert abs(r["answer"] - r["source_value"]) <= 0.012 * abs(r["answer"]), r["id"]


def test_rows_grade_like_eval_items():
    for r in ROWS:
        assert score(r, f"so \\boxed{{{r['answer']:.6g}}}") == 1.0
        assert score(r, f"so \\boxed{{{r['answer'] * 1.03:.6g}}}") == 0.0
