"""The engcalc environment driven through Halo's own classes and registry, on CPU.

Needs a Halo checkout (competition branch) on HALO_DIR and its python deps, which the system python lacks:

    HALO_DIR=../../reference/halo uv run --no-project --python 3.12 --with-requirements tests/halo-requirements.txt \
        pytest -q tests/test_halo_env.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HALO_DIR = os.environ.get("HALO_DIR")
if not HALO_DIR:
    pytest.skip("HALO_DIR not set", allow_module_level=True)
sys.path[:0] = [str(Path(HALO_DIR).resolve()), str(ROOT), str(ROOT / "halo_env")]
pytest.importorskip("torch")

import engcalc_env  # noqa: E402,F401  registers "engcalc"
from halo.environments.registry import build_environment, get_registered_environments  # noqa: E402

from engcalc import make_item  # noqa: E402


def halo_rows(tmp_path, tasks, difficulty="hard"):
    out = tmp_path / "rows.jsonl"
    subprocess.run([sys.executable, "-m", "engcalc", "gen", "--split", "envtest", "--n", "2", "--halo",
                    "--tasks", *tasks, "--difficulties", difficulty, "--out", str(out)], cwd=ROOT, check=True)
    return [json.loads(line) for line in open(out)]


def run(rows, responses):
    """One episode per row, its context the non-prompt columns as the trainer hands them over."""
    env = build_environment("engcalc", {"max_turns": 3})
    contexts = [{k: v for k, v in r.items() if k != "prompt"} for r in rows]
    ids, _ = env.reset([r["prompt"] for r in rows], contexts)
    env.step(ids, responses)
    trajs = env.get_trajectories(ids)
    env.cleanup(ids)
    return trajs


def boxes(values):
    return "working ... " + " then ".join(f"\\boxed{{{v}}}" for v in values)


def test_registered():
    assert "engcalc" in get_registered_environments()


def test_single_answer_one_percent(tmp_path):
    rows = halo_rows(tmp_path, ["beam"])
    gold = rows[0]["answer"]
    trajs = run(rows[:1] * 4, [boxes([gold * 1.009]), boxes([gold * 1.011]), boxes([-gold]), "no box here"])
    assert [t.total_reward for t in trajs] == [1.0, 0.0, 0.0, 0.0]
    assert all(t.done for t in trajs)
    assert trajs[0].info["slices"] == {"task": "beam", "difficulty": "hard"}


@pytest.mark.parametrize("task", ["feeder_packet", "storm_packet", "floor_beam_packet", "pump_packet"])
def test_packet_reward_is_share_of_parts(tmp_path, task):
    row = halo_rows(tmp_path, [task])[0]
    parts = json.loads(row["parts"])
    right = [p["answer"] if p["kind"] == "pick" else f"{p['answer']:.6g}" for p in parts]
    one_off = list(right)
    one_off[0] = f"{parts[0]['answer'] * 1.5:.6g}"
    trajs = run([row] * 4, [boxes(right), boxes(one_off), boxes(right[:1]), "no answer"])
    n = len(parts)
    assert [t.total_reward for t in trajs] == pytest.approx([1.0, (n - 1) / n, 1 / n, 0.0])


def test_packet_reads_the_final_boxes_only(tmp_path):
    """Earlier scratch boxes in the reply must not shift which box grades which deliverable."""
    row = halo_rows(tmp_path, ["pump_packet"])[0]
    parts = json.loads(row["parts"])
    right = [f"{p['answer']:.6g}" for p in parts]
    (t,) = run([row], ["first try \\boxed{1} \\boxed{2}\n" + boxes(right)])
    assert t.total_reward == 1.0


def test_halo_rows_match_the_generator(tmp_path):
    row = halo_rows(tmp_path, ["floor_beam_packet"])[0]
    it = make_item("floor_beam_packet", "envtest", "hard", 0)
    assert row["prompt"] == it["prompt"] and json.loads(row["parts"]) == it["parts"]


def test_sft_row_renders_reasoning_as_its_own_segment():
    """The Glimmer effort template must put reasoning_content in the to=self segment and state the row's level."""
    from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: PLC0415  only present with the halo deps

    from engcalc.sft import to_row  # noqa: PLC0415

    def raise_exception(msg):
        raise ValueError(msg)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, **kw)
    env.globals["raise_exception"] = raise_exception
    path = Path(HALO_DIR) / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
    template = env.from_string(path.read_text())

    it = make_item("beam", "envtest", "easy", 0)
    r = {"completion": "so \\boxed{12.5}", "reasoning": "M = w L^2 / 8", "effort": "medium", "model": "g", "seed": 0}
    row = to_row(it, r)
    text = template.render(messages=row["messages"], reasoning_effort=row["reasoning_effort"], add_generation_prompt=False)
    assert "<|start|>assistant to=self<|message|>M = w L^2 / 8<|eom|>" in text
    assert "<|start|>assistant to=user<|message|>so \\boxed{12.5}<|eot|>" in text
    assert "medium" in text.split(it["prompt"][:40])[0]
