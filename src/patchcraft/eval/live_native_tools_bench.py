"""Live DeepSeek Native Function-Calling Proof (`NativeToolSchemaRegistry` + OpenAI `tools=[...]` JSON Schemas).

Unlike shell-command prompting, this benchmark passes PatchCraft's Draft 2020-12 JSON Schema
tool definitions (`read_symbol`, `edit_file`, `select_affected_tests`, `bash`, `submit_patch`)
directly to DeepSeek's native function-calling API (`tools=...`) and dispatches every returned
structured `tool_call` through `PatchCraftAgent.execute_actions()` (enforcing PolicyGuard,
EventSink, SubmissionGuard, and HoldoutPatchVerifier).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import dotenv
import litellm

from patchcraft.agents import PatchCraftAgent
from patchcraft.environments import GitWorktreeManager, LocalWorkspaceEnvironment
from patchcraft.eval import HoldoutPatchVerifier
from patchcraft.sinks import JsonlEventSink


def _build_rate_limiter_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "bench@patchcraft.dev"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "PatchCraft Bench"], cwd=str(repo_dir), check=True)

    (repo_dir / "ratelimit").mkdir()
    (repo_dir / "tests").mkdir()
    (repo_dir / "ratelimit" / "__init__.py").write_text("", encoding="utf-8")

    # Pad file with 60 lines so read_symbol demonstrably slices only the target method (>70% savings!)
    pad = "\n".join(f"DEFAULT_TIER_{i} = {i + 1}" for i in range(55))
    (repo_dir / "ratelimit" / "window.py").write_text(
        f"from __future__ import annotations\n\n{pad}\n\n"
        "class SlidingWindowCounter:\n"
        "    def __init__(self, limit: int, window_sec: float) -> None:\n"
        "        self.limit = limit\n"
        "        self.window_sec = window_sec\n"
        "        self._hits: list[float] = []\n\n"
        "    def allow(self, now_sec: float) -> bool:\n"
        "        # BUG: prunes with `>` instead of `>=` and checks `len <= limit` allowing limit+1 requests!\n"
        "        cutoff = now_sec - self.window_sec\n"
        "        self._hits = [t for t in self._hits if t >= cutoff]\n"
        "        if len(self._hits) <= self.limit:\n"
        "            self._hits.append(now_sec)\n"
        "            return True\n"
        "        return False\n",
        encoding="utf-8",
    )

    (repo_dir / "tests" / "test_window.py").write_text(
        "from ratelimit.window import SlidingWindowCounter\n\n"
        "def test_sliding_window_enforces_exact_limit_and_boundary_expiry() -> None:\n"
        "    limiter = SlidingWindowCounter(limit=2, window_sec=10.0)\n"
        "    assert limiter.allow(0.0) is True\n"
        "    assert limiter.allow(1.0) is True\n"
        "    assert limiter.allow(2.0) is False  # 3rd hit within window must be rejected\n"
        "    # At t=10.0, t=0.0 is exactly window_sec old -> expired, so 1 slot opens\n"
        "    assert limiter.allow(10.0) is True\n"
        "    assert limiter.allow(10.5) is False\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "initial sliding window repo"], cwd=str(repo_dir), check=True, capture_output=True)


class _NoOpModel:
    """Minimal adapter allowing PatchCraftAgent.execute_actions() to run under external native tool loop."""

    def query(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        raise NotImplementedError

    def format_message(self, **kwargs: Any) -> dict[str, Any]:
        return kwargs

    def format_observation_messages(self, message: dict[str, Any], outputs: list[dict[str, Any]], template_vars: Any = None) -> list[dict[str, Any]]:
        return [{"role": "tool", "output": o.get("output", ""), "returncode": o.get("returncode", 0)} for o in outputs]

    def get_template_vars(self) -> dict[str, Any]:
        return {}


def main() -> None:
    pkg_root = Path(__file__).resolve().parents[3]
    env_file = pkg_root / ".env"
    if env_file.is_file():
        dotenv.load_dotenv(env_file, override=False)
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("DEEPSEEK_API_KEY required in patchcraft/.env")

    litellm.suppress_debug_info = True
    scripts_dir = str(Path(sys.executable).resolve().parent)
    py_env = {"PATH": f"{scripts_dir}{os.pathsep}{os.environ.get('PATH', '')}", "PYTHONPATH": "."}

    started = time.perf_counter()
    tools_invoked: list[str] = []
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    submitted = False

    with tempfile.TemporaryDirectory(prefix="pc_live_native_tools_") as tmp_dir:
        tmp = Path(tmp_dir)
        repo_dir = tmp / "rl_repo"
        _build_rate_limiter_repo(repo_dir)
        sink = JsonlEventSink(tmp / "events.jsonl")
        try:
            wt_mgr = GitWorktreeManager(repo_dir, worktree_base_dir=tmp / "wts")
            with wt_mgr.session("native_tools_live", base_ref="HEAD") as wt:
                exec_env = LocalWorkspaceEnvironment(cwd=str(wt.worktree_path), timeout=30, env=py_env)
                agent = PatchCraftAgent(
                    model=_NoOpModel(),
                    env=exec_env,
                    event_sink=sink,
                    task_id="live_native_tools",
                    workspace_root_for_editor=str(wt.worktree_path),
                    step_limit=10,
                    system_template="sys",
                    instance_template="{{ task }}",
                    context={"context_class": "full"},
                )
                openai_tools = agent.get_openai_tool_schemas(
                    names=["read_symbol", "edit_file", "select_affected_tests", "bash", "submit_patch"]
                )

                messages: list[dict[str, Any]] = [
                    {
                        "role": "system",
                        "content": (
                            "You are PatchCraft using native JSON function calling. "
                            "First call `read_symbol` for `SlidingWindowCounter.allow`, then fix the bug with `edit_file` "
                            "(do NOT edit tests), verify using `select_affected_tests` + `bash` (`pytest -q`), "
                            "and finally call `submit_patch`."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Fix `SlidingWindowCounter.allow` in `ratelimit/window.py` so it strictly enforces `limit` "
                            "(not `limit+1`) and treats hits with `t <= now_sec - window_sec` as expired. "
                            "Verify pytest passes and submit."
                        ),
                    },
                ]

                for step in range(1, 13):
                    resp = litellm.completion(
                        model="deepseek/deepseek-chat",
                        messages=messages,
                        tools=openai_tools,
                        tool_choice="auto",
                        api_key=api_key,
                        temperature=0.0,
                    )
                    usage = getattr(resp, "usage", None)
                    if usage:
                        prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                        completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
                        ptd = getattr(usage, "prompt_tokens_details", None)
                        if isinstance(ptd, dict):
                            cached_tokens += int(ptd.get("cached_tokens", 0) or 0)
                        elif ptd is not None:
                            cached_tokens += int(getattr(ptd, "cached_tokens", 0) or 0)

                    choice_msg = resp.choices[0].message
                    raw_tool_calls = getattr(choice_msg, "tool_calls", None) or []
                    assistant_entry: dict[str, Any] = {
                        "role": "assistant",
                        "content": choice_msg.content or "",
                    }
                    if raw_tool_calls:
                        assistant_entry["tool_calls"] = [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                            }
                            for tc in raw_tool_calls
                        ]
                    messages.append(assistant_entry)

                    if not raw_tool_calls:
                        break

                    for tc in raw_tool_calls:
                        tname = tc.function.name
                        tools_invoked.append(tname)
                        try:
                            obs_list = agent.execute_actions(
                                {"extra": {"actions": [{"tool_name": tname, "arguments": tc.function.arguments}]}}
                            )
                            out_text = obs_list[0]["output"] if obs_list else ""
                        except Exception as exc:
                            # Submitted exception raised cleanly when submit_patch passes SubmissionGuard!
                            if exc.__class__.__name__ == "Submitted":
                                submitted = True
                                out_text = "SUBMITTED"
                            else:
                                out_text = f"[ERROR] {exc}"
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": out_text})
                    if submitted:
                        break

                patch = wt_mgr.export_patch(wt.worktree_path)
        finally:
            sink.close()

        verifier = HoldoutPatchVerifier(worktree_base_dir=tmp / "verify_wts")
        verification = verifier.verify(
            repo_dir,
            patch,
            verify_command=f'"{sys.executable}" -m pytest -q',
            disallow_test_edits=True,
            env=py_env,
            task_id="native_tools_verify",
        )

    wall_time = round(time.perf_counter() - started, 3)
    cache_pct = round((cached_tokens / prompt_tokens) * 100.0, 1) if prompt_tokens > 0 else 0.0
    out_dir = pkg_root / "docs" / "eval_runs" / "deepseek_native_tools"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": "deepseek/deepseek-chat",
        "mode": "openai_native_function_calling",
        "submitted": submitted,
        "wall_time_sec": wall_time,
        "tools_invoked": tools_invoked,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_pct": cache_pct,
        "completion_tokens": completion_tokens,
        "verification": verification.model_dump(mode="json"),
        "model_patch": patch,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = "\n".join(
        [
            "# PatchCraft Live DeepSeek Native Function-Calling Proof",
            "",
            f"- **Measured At**: `{payload['timestamp']}`",
            "- **Model**: `deepseek/deepseek-chat` with OpenAI `tools=[...]` Draft 2020-12 JSON Schemas",
            f"- **Submitted via `submit_patch`**: `{submitted}` | **Wall Time**: `{wall_time}s` | **KV-Cache Hit**: `{cache_pct}%`",
            f"- **Native Tools Invoked**: `{', '.join(tools_invoked)}`",
            f"- **Holdout Verified**: `{'PASS' if verification.resolved else 'FAIL'}` (Touched: `{', '.join(verification.touched_files)}`, Churn: `{verification.total_churn}` lines)",
            "",
        ]
    )
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(md)
    assert verification.resolved, f"Verification failed: {verification.error}\n{verification.test_output}"
    assert "read_symbol" in tools_invoked and "edit_file" in tools_invoked


if __name__ == "__main__":
    main()
