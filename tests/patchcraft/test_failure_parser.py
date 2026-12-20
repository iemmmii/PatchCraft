from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from patchcraft.agents.patchcraft_agent import PatchCraftAgent
from patchcraft.cli.main import app
from patchcraft.codebase import FailureDiagnosticsParser
from patchcraft.context.externalizer import ExternalizerConfig, OutputExternalizer
from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment


def _seed_polyglot_repo(root: Path) -> None:
    (root / "src" / "shop").mkdir(parents=True)
    (root / "src" / "shop" / "pricing.py").write_text(
        "def compute_total(price: int, qty: int) -> int:\n"
        "    if qty < 0:\n"
        "        raise ValueError('negative qty')\n"
        "    return price * qty\n",
        encoding="utf-8",
    )
    (root / "src" / "com" / "shop").mkdir(parents=True)
    (root / "src" / "com" / "shop" / "OrderProcessor.java").write_text(
        "package com.shop;\n"
        "public class OrderProcessor {\n"
        "    public void cancelOrder(String id) {\n"
        "        if (id == null) throw new IllegalStateException(\"missing id\");\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    (root / "web" / "src").mkdir(parents=True)
    (root / "web" / "src" / "cart.ts").write_text(
        "export function checkout(cents: number): number {\n"
        "  return cents;\n"
        "}\n",
        encoding="utf-8",
    )


def test_failure_parser_extracts_polyglot_frames_filters_noise_and_binds_ast(tmp_path: Path) -> None:
    _seed_polyglot_repo(tmp_path)
    noisy_log = f"""\
Traceback (most recent call last):
  File "/usr/lib/python3.13/site-packages/_pytest/runner.py", line 341, in from_call
    result = func()
  File "{tmp_path / 'src' / 'shop' / 'pricing.py'}", line 3, in compute_total
    raise ValueError('negative qty')
ValueError: negative qty

[ERROR] {tmp_path / 'src' / 'com' / 'shop' / 'OrderProcessor.java'}:[4,18] cannot find symbol: variable orderId
java.lang.IllegalStateException: missing id
    at java.base/java.util.Objects.requireNonNull(Objects.java:233)
    at org.junit.jupiter.api.Assertions.fail(Assertions.java:109)
    at com.shop.OrderProcessor.cancelOrder(OrderProcessor.java:4)

web/src/cart.ts(2,10): error TS2322: Type 'string' is not assignable to type 'number'.
    at node_modules/vitest/dist/chunk.js:12:4
pkg/order/service.go:19:7: undefined: releaseStock
"""
    report = FailureDiagnosticsParser(tmp_path).parse(noisy_log)
    assert report.noise_frames_filtered >= 3
    paths = [f.file_path for f in report.frames]
    assert "src/shop/pricing.py" in paths
    assert "src/com/shop/OrderProcessor.java" in paths
    assert "web/src/cart.ts" in paths
    assert "pkg/order/service.go" in paths

    py_frame = next(f for f in report.frames if f.file_path == "src/shop/pricing.py")
    assert py_frame.in_workspace is True
    assert py_frame.enclosing_ast_symbol == "compute_total"
    assert "negative qty" in py_frame.line_preview

    java_frame = next(f for f in report.frames if f.file_path == "src/com/shop/OrderProcessor.java")
    assert java_frame.in_workspace is True
    assert java_frame.enclosing_ast_symbol == "OrderProcessor.cancelOrder"

    ts_frame = next(f for f in report.frames if f.file_path == "web/src/cart.ts")
    assert ts_frame.in_workspace is True
    assert ts_frame.enclosing_ast_symbol == "checkout"

    # CLI verification
    log_file = tmp_path / "ci.log"
    log_file.write_text(noisy_log, encoding="utf-8")
    res = CliRunner().invoke(app, ["parse-errors", str(log_file), "--repo", str(tmp_path)])
    assert res.exit_code == 0
    assert "STRUCTURED FAILURE LOCATIONS" in res.stdout
    assert "OrderProcessor.cancelOrder" in res.stdout


def test_externalizer_auto_injects_structured_failure_locations_and_virtual_cmd(tmp_path: Path) -> None:
    _seed_polyglot_repo(tmp_path)
    # Construct a 150-line noisy Maven/JUnit failure log exceeding externalizer threshold
    padding = "\n".join(f"[INFO] Downloading artifact step {i} ..." for i in range(140))
    giant_log = (
        padding
        + "\njava.lang.IllegalStateException: missing id\n"
        + "    at org.junit.jupiter.engine.execution.Test.run(Test.java:99)\n"
        + "    at com.shop.OrderProcessor.cancelOrder(OrderProcessor.java:4)\n"
        + "BUILD FAILURE\n"
    )
    ext = OutputExternalizer(ExternalizerConfig(max_chars=500, max_lines=40, head_lines=5, tail_lines=5))
    compacted, ref = ext.externalize(
        {"output": giant_log, "returncode": 1},
        step_count=2,
        workspace_root=tmp_path,
    )
    assert ref is not None
    assert compacted["extra"]["structured_failure_frames"] >= 1
    assert "STRUCTURED FAILURE LOCATIONS" in compacted["output"]
    assert "src/com/shop/OrderProcessor.java:4" in compacted["output"]
    assert "OrderProcessor.cancelOrder" in compacted["output"]

    # Also verify built-in `patchcraft-localize-error` virtual command inside PatchCraftAgent
    log_rel = ".patchcraft_outputs/out_step_0002_01.log"
    log_abs = tmp_path / log_rel
    log_abs.parent.mkdir(parents=True, exist_ok=True)
    log_abs.write_text(giant_log, encoding="utf-8")

    class _DummyModel:
        def query(self, messages):  # pragma: no cover
            raise NotImplementedError

        def format_message(self, **kwargs):
            return kwargs

        def format_observation_messages(self, message, outputs, template_vars=None):
            return [{"role": "user", "content": o["output"], "output": o["output"], "returncode": o["returncode"]} for o in outputs]

        def get_template_vars(self):
            return {}

    agent = PatchCraftAgent(
        model=_DummyModel(),
        env=LocalWorkspaceEnvironment(cwd=str(tmp_path)),
        workspace_root_for_editor=str(tmp_path),
        step_limit=5,
        system_template="sys",
        instance_template="{{task}}",
    )
    outs = agent.execute_actions({"extra": {"actions": [{"command": f"cd . && patchcraft-localize-error {log_rel}"}]}})
    assert outs[0]["returncode"] == 0
    assert "src/com/shop/OrderProcessor.java:4" in outs[0]["output"]
    assert "OrderProcessor.cancelOrder" in outs[0]["output"]

    # Review #13 regression: positional `cd . && patchcraft-edit <path> '{"old_str":...}'` syntax
    ed_outs = agent.execute_actions(
        {
            "extra": {
                "actions": [
                    {
                        "command": (
                            "cd . && patchcraft-edit src/shop/pricing.py "
                            '\'{"old_str":"return price * qty","new_str":"return int(price * qty)"}\''
                        )
                    }
                ]
            }
        }
    )
    assert ed_outs[0]["returncode"] == 0
    assert "int(price * qty)" in (tmp_path / "src" / "shop" / "pricing.py").read_text(encoding="utf-8")

    # Path escape guard
    esc = agent.execute_actions({"extra": {"actions": [{"command": "patchcraft-localize-error ../../etc/passwd"}]}})
    assert esc[0]["returncode"] == 1
    assert "Refused" in esc[0]["output"]

    # Review #13 regression: pipeline-masked returncode=0 (`pytest -s | tail -100`) & pytest `Failed: DID NOT RAISE`
    piped_pytest = (
        "\n".join(f"[AUDIT] line {i}" for i in range(60))
        + "\nsrc/shop/pricing.py:3:\nE       Failed: DID NOT RAISE <class 'ValueError'>\n"
    )
    compacted_piped, ref2 = ext.externalize({"output": piped_pytest, "returncode": 0}, step_count=3, workspace_root=tmp_path)
    assert ref2 is not None
    assert "STRUCTURED FAILURE LOCATIONS" in compacted_piped["output"]
    assert "src/shop/pricing.py:3" in compacted_piped["output"]
    assert "compute_total" in compacted_piped["output"]
