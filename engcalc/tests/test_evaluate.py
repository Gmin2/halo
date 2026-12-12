"""End to end run of the eval runner against a fake OpenAI-compatible server."""

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engcalc import make_split, part_score  # noqa: E402

ITEMS = make_split("eval", 2)
GOLD = {it["prompt"]: (i, it) for i, it in enumerate(ITEMS)}


def answer(it, wrong):
    """Right answer, or with the first number deliverable off by 50%."""
    if "parts" not in it:
        return f"so \\boxed{{{it['answer'] * (1.5 if wrong else 1):.6g}}}"
    first = next(k for k, p in enumerate(it["parts"]) if p["kind"] != "pick")
    boxes = []
    for k, p in enumerate(it["parts"]):
        v = p["answer"] if p["kind"] == "pick" else f"{p['answer'] * (1.5 if wrong and k == first else 1):.6g}"
        boxes.append(f"\\boxed{{{v}}}")
    return "so " + " and ".join(boxes)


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
        self.reply({"data": [{"id": "fake-model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            return self.reply({"count": len(body["prompt"].split())})
        assert body["chat_template_kwargs"] == {"reasoning_effort": "low"}
        i, it = GOLD[body["messages"][0]["content"]]
        self.reply({
            "choices": [{
                "message": {"content": answer(it, i % 2 == 1), "reasoning": "one two three four"},
                "finish_reason": "stop",
            }],
            "usage": {"completion_tokens": 10},
        })


def test_runner_end_to_end(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = tmp_path / "run"
    cmd = [sys.executable, "-m", "engcalc.evaluate", "--server", f"http://127.0.0.1:{srv.server_port}/v1",
           "--effort", "low", "--n", "2", "--out", str(out)]
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1], capture_output=True)
    s = json.loads((out / "summary.json").read_text())
    assert s["ALL/all"]["n"] == len(ITEMS)
    assert s["ALL/all"]["acc"] == 0.5
    sizes = [len(it.get("parts") or [1]) for it in ITEMS]
    want = sum(part_score(it, answer(it, i % 2 == 1)) * k for (i, it), k in zip(enumerate(ITEMS), sizes)) / sum(sizes)
    assert abs(s["ALL/all"]["part_acc"] - want) < 1e-9 and want > 0.5
    assert s["ALL/all"]["reasoning_tokens_mean"] == 4
    assert s["_meta"]["model"] == "fake-model"
    # a rerun resumes and asks nothing new
    r = subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert "0 to run" in r.stderr
    srv.shutdown()


def test_time_budget_cuts_cleanly(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = tmp_path / "run"
    cmd = [sys.executable, "-m", "engcalc.evaluate", "--server", f"http://127.0.0.1:{srv.server_port}",
           "--effort", "low", "--n", "2", "--time-budget", "1e-9", "--out", str(out)]
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1], capture_output=True)
    s = json.loads((out / "summary.json").read_text())
    assert s["_meta"]["missing"] == len(ITEMS)
    # the headline counts every item, so a cut run scores what it actually got right
    assert s["ALL/all"]["n"] == len(ITEMS) and s["ALL/all"]["acc"] == 0.0 and s["ALL/all"]["missing"] == len(ITEMS)
    srv.shutdown()


class Hung(Fake):
    def do_POST(self):
        time.sleep(60)


def test_hung_requests_end_by_budget_plus_grace(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Hung)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = tmp_path / "run"
    budget, grace = 0.02, 0.03  # minutes: 1.2 s, then 1.8 s for in-flight requests
    cmd = [sys.executable, "-m", "engcalc.evaluate", "--server", f"http://127.0.0.1:{srv.server_port}",
           "--model", "m", "--effort", "low", "--n", "1", "--retries", "3",
           "--time-budget", str(budget), "--grace", str(grace), "--out", str(out)]
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=Path(__file__).resolve().parents[1], capture_output=True)
    took = time.time() - t0
    assert took < (budget + grace) * 60 + 4, took  # 4 s for python start and writing the summary
    s = json.loads((out / "summary.json").read_text())
    assert s["ALL/all"]["acc"] == 0.0 and s["ALL/all"]["missing"] == s["ALL/all"]["n"]
    srv.shutdown()
