from __future__ import annotations

from pathlib import Path
from typing import Any

from minisweagent.exceptions import Submitted
from minisweagent.models.test_models import DeterministicModel, make_output

from patchcraft import (
    DoomLoopConfig,
    DoomLoopDetector,
    DoomLoopTrigger,
    EventType,
    ExternalizerConfig,
    PatchCraftAgent,
    InMemoryEventSink,
    LocalFileCheckpointStore,
    RepoMapConfig,
    RepoMapGenerator,
    check_python_syntax,
)


def test_doom_loop_detects_repeated_command_oscillation_and_repeated_error() -> None:
    # 1. Repeated identical command
    d1 = DoomLoopDetector(DoomLoopConfig(repeat_command_threshold=3))
    assert not d1.record_and_check("pytest tests/a.py", returncode=1, output_text="fail 1").triggered
    assert not d1.record_and_check("pytest  tests/a.py ", returncode=1, output_text="fail 2").triggered
    alert1 = d1.record_and_check("pytest tests/a.py", returncode=1, output_text="fail 3")
    assert alert1.triggered
    assert alert1.trigger_type == DoomLoopTrigger.REPEATED_COMMAND
    assert "REPEATED_COMMAND" in alert1.nudge_message

    # 2. A-B-A-B oscillation
    d2 = DoomLoopDetector(DoomLoopConfig(repeat_command_threshold=4, repeat_error_threshold=5))
    assert not d2.record_and_check("cat a.py", returncode=0, output_text="ok").triggered
    assert not d2.record_and_check("pytest", returncode=1, output_text="err a").triggered
    assert not d2.record_and_check("cat a.py", returncode=0, output_text="ok").triggered
    alert2 = d2.record_and_check("pytest", returncode=1, output_text="err b")
    assert alert2.triggered
    assert alert2.trigger_type == DoomLoopTrigger.OSCILLATION

    # 3. Repeated error signature despite different commands, timestamps, and memory addresses
    d3 = DoomLoopDetector(DoomLoopConfig(repeat_command_threshold=5, repeat_error_threshold=3))
    err_a = "2026-12-20T10:00:01Z ERROR AssertionError at 0x7f001234: stock mismatch"
    err_b = "2026-12-20T10:01:22Z ERROR AssertionError at 0x7f009999: stock mismatch"
    err_c = "2026-12-20T10:02:45Z ERROR AssertionError at 0x7f00abcd: stock mismatch"
    assert not d3.record_and_check("pytest -k t1", returncode=1, output_text=err_a).triggered
    assert not d3.record_and_check("pytest -k t2", returncode=1, output_text=err_b).triggered
    alert3 = d3.record_and_check("pytest -k t3", returncode=1, output_text=err_c)
    assert alert3.triggered
    assert alert3.trigger_type == DoomLoopTrigger.REPEATED_ERROR
    assert len(d3.export_error_signatures()) == 3


def test_repo_map_extracts_python_and_java_and_ranks_referenced_issue_files(tmp_path: Path) -> None:
    # Build a small mixed Java + Python repo
    (tmp_path / "src" / "main" / "java" / "com" / "shop").mkdir(parents=True)
    (tmp_path / "src" / "main" / "java" / "com" / "shop" / "InventoryLock.java").write_text(
        """
package com.shop;

public class InventoryLock {
    public boolean tryLock(String skuId) {
        return true;
    }
    public void unlock(String skuId) {}
}
""",
        encoding="utf-8",
    )
    (tmp_path / "src" / "main" / "java" / "com" / "shop" / "OrderService.java").write_text(
        """
package com.shop;

import com.shop.InventoryLock;

public class OrderService {
    private InventoryLock lock;
    public void cancelOrder(String orderId) {
        lock.tryLock(orderId);
    }
}
""",
        encoding="utf-8",
    )
    (tmp_path / "src" / "main" / "java" / "com" / "shop" / "OrderController.java").write_text(
        """
package com.shop;

import com.shop.OrderService;

public class OrderController {
    private OrderService service;
    public String handleCancel(String orderId) {
        service.cancelOrder(orderId);
        return "ok";
    }
}
""",
        encoding="utf-8",
    )
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "scripts" / "check_stock.py").write_text(
        """
class StockAuditor:
    def verify_consistency(self, sku_id):
        return True

def run_audit(sku_id):
    return StockAuditor().verify_consistency(sku_id)
""",
        encoding="utf-8",
    )
    # Ignored directory must be skipped
    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "IgnoredGen.java").write_text("public class IgnoredGen {}", encoding="utf-8")

    gen = RepoMapGenerator(RepoMapConfig(max_tokens=1000))
    outlines = gen.scan_repository(tmp_path)
    paths = [o.rel_path for o in outlines]
    assert "target/IgnoredGen.java" not in paths
    assert len(outlines) == 4

    ranked = gen.rank_outlines(outlines, query_text="Fix race condition in OrderService.cancelOrder and InventoryLock")
    top_two = {ranked[0].rel_path, ranked[1].rel_path}
    assert "src/main/java/com/shop/InventoryLock.java" in top_two
    assert "src/main/java/com/shop/OrderService.java" in top_two

    rendered = gen.render(tmp_path, query_text="Fix OrderService.cancelOrder")
    assert rendered.startswith("<repo_map>")
    assert rendered.endswith("</repo_map>")
    assert "class OrderService" in rendered
    assert "void cancelOrder(String orderId)" in rendered
    assert "class StockAuditor" in rendered
    assert "def verify_consistency(self, sku_id)" in rendered


def test_python_syntax_diagnostic_reports_exact_line(tmp_path: Path) -> None:
    bad_file = tmp_path / "broken.py"
    bad_file.write_text("def ok():\n    return 1\n\ndef broken(\n    pass\n", encoding="utf-8")
    issues = check_python_syntax(bad_file)
    assert len(issues) == 1
    assert issues[0].line >= 4


def test_patchcraft_stage1_end_to_end_externalization_doom_loop_and_repomap(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    (repo_dir / "calculator.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    huge_fail_log = "\n".join([f"log line {i}" for i in range(80)] + ["AssertionError: add(2, 3) != 5"])

    class StubEnv:
        config: dict[str, Any] = {}

        def execute(self, action: dict, cwd: str = "") -> dict[str, Any]:
            cmd = action.get("command", "")
            if cmd == "submit:fixed add":
                raise Submitted(
                    {
                        "role": "exit",
                        "content": "fixed add",
                        "extra": {"exit_status": "Submitted", "submission": "fixed add"},
                    }
                )
            if cmd == "pytest":
                return {"output": huge_fail_log, "returncode": 1, "exception_info": ""}
            return {"output": "patched", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
            return kwargs

        def serialize(self) -> dict[str, Any]:
            return {}

    model = DeterministicModel(
        outputs=[
            make_output("Run pytest 1", [{"command": "pytest"}], cost=0.05),
            make_output("Run pytest 2", [{"command": "pytest"}], cost=0.05),
            make_output("Run pytest 3", [{"command": "pytest"}], cost=0.05),
            make_output("Oh doom loop! Fix & submit", [{"command": "submit:fixed add"}], cost=0.05),
        ],
        query_text_output="Summary: pytest failed with AssertionError on calculator.add",
    )
    sink = InMemoryEventSink()
    store = LocalFileCheckpointStore(tmp_path / "ckpts")

    agent = PatchCraftAgent(
        model=model,
        env=StubEnv(),
        event_sink=sink,
        checkpoint_store=store,
        task_id="task_stage1_e2e",
        system_template="System prompt",
        instance_template="Issue: {{ task }}",
        enable_repo_map=True,
        repo_root_for_map=str(repo_dir),
        enable_output_externalization=True,
        externalizer=ExternalizerConfig(max_chars=300, max_lines=30, head_lines=5, tail_lines=5),
        enable_doom_loop_detection=True,
        doom_loop=DoomLoopConfig(repeat_command_threshold=3),
        context={
            "context_class": "patchcraft.context.hierarchical.HierarchicalContextManager",
            "token_threshold": 400,
            "keep_recent_turns": 1,
            "min_messages_to_compact": 4,
        },
    )

    result = agent.run("Fix calculator.add returning wrong value")
    assert result["exit_status"] == "Submitted"

    # 1. RepoMap was injected into initial static task message
    assert "<repo_map>" in agent.messages[1]["content"]
    assert "def add(a, b)" in agent.messages[1]["content"]

    # 2. Oversized pytest output was externalized and recorded in checkpoint
    event_types = [e.event_type for e in sink.events]
    assert EventType.OUTPUT_EXTERNALIZED in event_types
    assert EventType.DOOM_LOOP_DETECTED in event_types
    assert agent.metrics.doom_loop_triggers >= 1
    assert len(agent.externalized_outputs) >= 1

    # 3. Doom loop nudge actually reached the observation message sent to the model
    assert any("DOOM LOOP WARNING" in str(m.get("content", "")) for m in agent.messages)

    # 4. Latest checkpoint is pure-JSON COMPLETED with externalized refs + metrics
    latest = store.load_latest("task_stage1_e2e")
    assert latest is not None
    assert len(latest.externalized_outputs) >= 1
    assert latest.metrics.doom_loop_triggers >= 1
