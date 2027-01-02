from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from patchcraft.eval.swebench_adapter import (
    SweBenchInstance,
    SweBenchLiteRunner,
    load_swebench_instances,
    write_swebench_predictions,
)


class _ScriptedModel:
    context_window = 64_000

    def __init__(self, actions: list[str]) -> None:
        self._actions = list(actions)
        self._idx = 0

    def query(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        cmd = self._actions[min(self._idx, len(self._actions) - 1)]
        self._idx += 1
        return {
            "role": "assistant",
            "content": f"Executing scripted step\n```bash\n{cmd}\n```",
            "extra": {
                "actions": [{"command": cmd}],
                "cost": 0.0001,
                "usage": {
                    "prompt_tokens": 500,
                    "completion_tokens": 50,
                    "prompt_tokens_details": {"cached_tokens": 400},
                },
            },
        }

    def format_message(self, **kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    def format_observation_messages(
        self,
        message: dict[str, Any],
        outputs: list[dict[str, Any]],
        template_vars: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        rendered = "\n".join(str(o.get("output", "")) for o in outputs)
        return [{"role": "user", "content": rendered}]

    def get_template_vars(self) -> dict[str, Any]:
        return {"model_name": "scripted-mock"}

    def serialize(self) -> dict[str, Any]:
        return {"model_name": "scripted-mock"}


def _init_sample_repo(repo_dir: Path) -> tuple[str, str]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Test"], cwd=str(repo_dir), check=True)

    (repo_dir / "mathlib").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8")
    (repo_dir / "mathlib" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "mathlib" / "calc.py").write_text(
        "def clamp(val: int, lo: int, hi: int) -> int:\n"
        "    if val < lo:\n"
        "        return lo\n"
        "    if val > hi:\n"
        "        return lo  # BUG: should return hi\n"
        "    return val\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_calc.py").write_text(
        "from mathlib.calc import clamp\n\n"
        "def test_clamp_lower():\n"
        "    assert clamp(-5, 0, 10) == 0\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "initial buggy repo"], cwd=str(repo_dir), check=True, capture_output=True)
    base_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), check=True, capture_output=True, text=True
    ).stdout.strip()

    # Build a SWE-bench holdout test_patch testing upper clamp
    holdout = repo_dir / "tests" / "test_calc_holdout.py"
    holdout.write_text(
        "from mathlib.calc import clamp\n\n"
        "def test_clamp_upper_holdout():\n"
        "    assert clamp(25, 0, 10) == 10\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "-N", "tests/test_calc_holdout.py"], cwd=str(repo_dir), check=True)
    test_patch = subprocess.run(
        ["git", "diff", "HEAD", "--", "tests/test_calc_holdout.py"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=str(repo_dir), check=True, capture_output=True)
    if holdout.exists():
        holdout.unlink()
    return base_commit, test_patch


def test_swebench_jsonl_loader_and_v0_vs_v3_runner(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    base_commit, test_patch = _init_sample_repo(repo)

    dataset_file = tmp_path / "mini_swebench_lite.jsonl"
    record = {
        "instance_id": "demo__mathlib-1",
        "repo": "demo/mathlib",
        "base_commit": base_commit,
        "problem_statement": "clamp() returns lo instead of hi when val > hi.",
        "test_patch": test_patch,
        "FAIL_TO_PASS": json.dumps(["tests/test_calc_holdout.py::test_clamp_upper_holdout"]),
        "PASS_TO_PASS": json.dumps(["tests/test_calc.py::test_clamp_lower"]),
        "local_repo_path": str(repo),
    }
    dataset_file.write_text(json.dumps(record) + "\n", encoding="utf-8")

    loaded = load_swebench_instances(dataset_file)
    assert len(loaded) == 1
    assert loaded[0].fail_to_pass == ["tests/test_calc_holdout.py::test_clamp_upper_holdout"]
    assert loaded[0].pass_to_pass == ["tests/test_calc.py::test_clamp_lower"]

    def model_factory(profile: str, inst: SweBenchInstance) -> _ScriptedModel:
        if profile == "v0_baseline":
            # Baseline fails to fix the bug and submits prematurely
            return _ScriptedModel(["echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])
        # v3_full fixes the bug cleanly using PatchCraft's structured editor
        fix_cmd = (
            'patchcraft-edit {"path": "mathlib/calc.py", '
            '"old_str": "return lo  # BUG: should return hi", '
            '"new_str": "return hi"}'
        )
        return _ScriptedModel([fix_cmd, "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])

    out_dir = tmp_path / "eval_out"
    runner = SweBenchLiteRunner(step_limit=5)
    summary = runner.run_dataset(
        loaded,
        profiles=["v0_baseline", "v3_full"],
        model_factory=model_factory,
        model_name="scripted-mock",
        dataset_name="mini-swebench-lite",
        output_dir=out_dir,
    )

    by_profile = {s.profile: s for s in summary.profile_summaries}
    assert by_profile["v0_baseline"].resolved_count == 0
    assert by_profile["v3_full"].resolved_count == 1
    assert by_profile["v3_full"].resolve_rate_pct == 100.0
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.md").is_file()
    pred_v3 = out_dir / "predictions_v3_full.jsonl"
    assert pred_v3.is_file()
    pred_row = json.loads(pred_v3.read_text(encoding="utf-8").strip())
    assert pred_row["instance_id"] == "demo__mathlib-1"
    assert "return hi" in pred_row["model_patch"]
    assert write_swebench_predictions(summary.results, tmp_path / "all_preds.jsonl") == 2
