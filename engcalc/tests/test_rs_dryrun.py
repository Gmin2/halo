"""Dry run of the staged rejection sampling against a fake server, then the SFT rows built from it."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engcalc import make_split  # noqa: E402
from engcalc.rs import HINT, careful_items, gold_too_early, leans_on_hint, run_stages  # noqa: E402
from engcalc.sft import build, load_runs  # noqa: E402

ITEMS = make_split("dryrun", {"easy": 1, "medium": 1, "hard": 1, "expert": 2},
                   ["beam", "shaft", "storm_packet", "pump_packet", "feeder_packet"])
GENERAL = [
    {"id": "general/oasst2/a", "task": "general", "difficulty": "chat", "idx": 0, "prompt": "Tell me about bridges.",
     "question": "Tell me about bridges.", "answer": None, "unit": "", "rtol": 0.0, "data_source": "oasst2 a"},
    {"id": "general/oasst2/b", "task": "general", "difficulty": "chat", "idx": 1, "prompt": "Write a haiku.",
     "question": "Write a haiku.", "answer": None, "unit": "", "rtol": 0.0, "data_source": "oasst2 b"},
    {"id": "general/gsm8k/7", "task": "general", "difficulty": "math", "idx": 2, "prompt": "2 + 3? box it",
     "question": "2 + 3?", "answer": 5.0, "unit": "", "rtol": 1e-6, "data_source": "gsm8k 7"},
]
BY_PROMPT = {it["prompt"]: it for it in ITEMS + GENERAL}
LEAKY = ITEMS[-1]["id"]  # its hint retry leans on the hint and must not become a training row


def boxes(it, right):
    vals = it["answer"] if isinstance(it["answer"], list) else [it["answer"]]
    out = []
    for v in vals:
        out.append(v if isinstance(v, str) else f"{v * (1 if right else 1.5):.6g}")
    return " ".join(f"\\boxed{{{v}}}" for v in out)


def solves(it, effort, hinted):
    if it["task"] == "general":
        return effort == "medium"
    if hinted:
        return True
    d = it["difficulty"]
    if effort == "low":
        return d in ("easy", "medium")
    if effort == "medium":
        return d in ("easy", "medium", "hard")
    return d != "expert" or it["idx"] % 2 == 0  # high solves half of the expert items


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"data": [{"id": "fake"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self.reply({"count": len(body["prompt"].split())})
        prompt = body["messages"][0]["content"]
        hinted = "reviewer's calculation" in prompt
        it = BY_PROMPT[prompt.split(HINT.split("{")[0])[0]] if hinted else BY_PROMPT[prompt]
        effort = body["chat_template_kwargs"]["reasoning_effort"]
        reasoning = "work " * {"low": 5, "medium": 20, "high": 60}[effort]
        if hinted and it["id"] == LEAKY:
            reasoning += " matching the reviewer value"
        content = "Bridges carry loads." if it["answer"] is None else "so " + boxes(it, solves(it, effort, hinted))
        self.reply({"choices": [{"message": {"content": content,
                                             "reasoning": reasoning}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": len(reasoning.split()) + 5}})


def test_staged_sampling_then_sft_rows(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    items_path = tmp_path / "train.jsonl"
    items_path.write_text("".join(json.dumps(it) + "\n" for it in ITEMS))

    def run(path, effort, seed, out, extra):
        subprocess.run([sys.executable, "-m", "engcalc.evaluate", "--server", f"http://127.0.0.1:{srv.server_port}",
                        "--items", str(path), "--effort", effort, "--seed", str(seed), "--out", str(out), *extra],
                       cwd=ROOT, check=True, capture_output=True)
        return 0.0

    general_path = tmp_path / "general.jsonl"
    general_path.write_text("".join(json.dumps(it) + "\n" for it in GENERAL))
    t = run_stages(items_path, tmp_path / "rs", run, log=lambda *_: None, general_path=general_path)
    n_expert = sum(it["difficulty"] == "expert" for it in ITEMS)
    n_hard = sum(it["difficulty"] == "hard" for it in ITEMS)
    assert t["medium-s0-todo"] == n_hard + n_expert  # low solved easy and medium
    assert t["high-s0-todo"] == n_expert  # medium solved hard
    odd = sum(it["difficulty"] == "expert" and it["idx"] % 2 == 1 for it in ITEMS)
    assert t["high-s1-todo"] == odd  # each item leaves at its first pass
    assert t["hint-s0-todo"] == odd
    assert t["solved"] == len(ITEMS)
    med = [json.loads(x) for x in open(tmp_path / "rs" / "rs-medium-s0" / "preds.jsonl")]
    assert len(med) == n_hard + n_expert
    assert len(open(tmp_path / "rs" / "rs-high-s1" / "preds.jsonl").readlines()) == odd

    c = run_stages(items_path, tmp_path / "rs", run, stages=("careful",), log=lambda *_: None)
    careful = [json.loads(x) for x in open(tmp_path / "rs" / "rs-careful-s10" / "preds.jsonl")]
    assert c["careful-todo"] == len(careful) == len(careful_items(ITEMS)) > 0
    assert all(it["difficulty"] in ("hard", "expert") and "parts" in it for it in careful_items(ITEMS))

    runs = load_runs(sorted((tmp_path / "rs").glob("rs-*")) + sorted((tmp_path / "rs").glob("general-*")))
    rows = build(ITEMS + GENERAL, runs, label_effort="low", max_hint_frac=1)
    hinted = {r["id"] for r in rows if r["data_source"].startswith("hint")}
    assert hinted == {it["id"] for it in ITEMS if it["difficulty"] == "expert" and it["idx"] % 2 == 1} - {LEAKY}
    assert not any(r["data_source"].startswith("hint") for r in build(ITEMS + GENERAL, runs, max_hint_frac=0))
    capped = build(ITEMS + GENERAL, runs, max_hint_frac=0.1)
    assert sum(r["data_source"].startswith("hint") for r in capped) <= 0.1 * len(capped)
    ids = {r["id"] for r in rows}
    assert LEAKY not in ids  # its only correct reply leaned on the hint
    general = {r["id"]: r for r in rows if r["task"] == "general"}
    assert general["general/oasst2/a"]["reasoning_effort"] == "low"  # chat alternates low / medium by idx
    assert general["general/oasst2/b"]["reasoning_effort"] == "medium"
    assert general["general/gsm8k/7"]["reasoning_effort"] == "medium"  # only the medium reply was right
    assert general["general/gsm8k/7"]["data_source"] == "gsm8k 7"
    rows = [r for r in rows if r["task"] != "general"]
    assert len(rows) == len(ITEMS) - 1
    for r in rows:
        assert r["reasoning_effort"] == "low"
        assert "reviewer" not in r["messages"][0]["content"]  # trained against the plain prompt
    # shortest correct wins: easy/medium items keep their low-effort trace
    easy = next(r for r in rows if "/easy/" in r["id"])
    assert easy["messages"][1]["reasoning_content"].count("work") == 5
    srv.shutdown()


def test_hint_leak_checks():
    it = {"answer": 123.456, "unit": "kN"}
    assert gold_too_early(it, "so the answer should be about 123.5 kN, let me check. " + "load " * 400)
    assert not gold_too_early(it, "load " * 400 + " giving 123.5 kN")
    assert leans_on_hint("working backwards from the target value")
    assert leans_on_hint("The expected answer matches.")
    assert not leans_on_hint("the design load is 12 kN")
