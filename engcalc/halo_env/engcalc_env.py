"""engcalc as a Halo async GRPO environment: one answer turn, graded by the engcalc numeric check.

Checked on cpu against the competition branch classes by tests/test_halo_env.py; not yet run in a training job.
Dataset rows: {"prompt", "answer", "rtol", "task", "difficulty"} from `python -m engcalc gen --halo`,
with context_fields: [rtol, task, difficulty, parts]. Packet rows also carry "parts" (json); their reward is the
share of deliverables right, so a rollout with 2 of 3 right still beats one with none.
"""

import json

from engcalc.check import extract, grade_parts, is_close
from halo.environments.episodes.episode_keys import COMPLETED_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.registry import register_environment
from halo.environments.tasks.qa import ExamQAEnvironment

SYSTEM_PROMPT = (
    "You are a careful engineer. Solve the calculation, keep track of units, and give the final answer as a "
    "single number in the requested unit inside \\boxed{}; for a project packet, box each deliverable in order."
)


class EngCalcEnvironment(ExamQAEnvironment):
    # one answer turn, plus room for a length-cutoff or empty-turn nudge
    DEFAULT_MAX_TURNS = 3

    def __init__(self, system_prompt=None, default_rtol=0.01, **kwargs):
        super().__init__(open_book=False, system_prompt=system_prompt or SYSTEM_PROMPT, **kwargs)
        self.default_rtol = float(default_rtol)

    def _reset_single(self, prompt, context=None):
        traj = super()._reset_single(prompt, context)
        ctx = context or {}
        traj.info["rtol"] = float(ctx.get("rtol") or self.default_rtol)
        traj.info["slices"] = {"task": str(ctx.get("task")), "difficulty": str(ctx.get("difficulty"))}
        if ctx.get("parts"):
            traj.info["parts"] = json.loads(ctx["parts"]) if isinstance(ctx["parts"], str) else ctx["parts"]
        return traj

    def _grade_episode(self, trajectory, context=None):
        expected = trajectory.info.get("expected_answer")
        if expected is None:
            return super()._grade_episode(trajectory, context)
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        text = trajectory.info.get("final_response") or ""
        if trajectory.info.get("parts"):
            got = grade_parts({"parts": trajectory.info["parts"]}, text)
            return EpisodeGrade(sum(got) / len(got))
        pred = extract(text)
        return EpisodeGrade(1.0 if is_close(pred, float(expected), trajectory.info["rtol"]) else 0.0)


register_environment("engcalc", lambda env_config: EngCalcEnvironment(**env_config))
