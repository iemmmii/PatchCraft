from __future__ import annotations

from pathlib import Path

from minisweagent.models.test_models import DeterministicModel, make_output

from patchcraft import (
    EventType,
    ExternalizerConfig,
    PatchCraftAgent,
    HierarchicalContextManager,
    InMemoryEventSink,
    LocalFileCheckpointStore,
    OutputExternalizer,
)


def test_output_externalizer_passes_short_output_untouched() -> None:
    ext = OutputExternalizer(ExternalizerConfig(max_chars=500, max_lines=20))
    raw = {"output": "3 passed in 0.12s\n", "returncode": 0, "exception_info": ""}
    processed, ref = ext.externalize(raw, step_count=1)
    assert ref is None
    assert processed == raw


def test_output_externalizer_compacts_large_log_and_keeps_java_and_python_errors(tmp_path: Path) -> None:
    written_files: dict[str, str] = {}

    def fake_writer(path: str, content: str) -> None:
        written_files[path] = content

    lines = [f"INFO line {i}: compiling module step..." for i in range(1, 201)]
    lines[95] = "java.lang.NullPointerException: inventory lock was null"
    lines[96] = "    at com.forge.order.OrderService.cancelOrder(OrderService.java:84)"
    lines[110] = "AssertionError: expected stock=10 got stock=9"
    huge_text = "\n".join(lines)

    ext = OutputExternalizer(
        ExternalizerConfig(
            max_chars=1500,
            max_lines=50,
            head_lines=10,
            tail_lines=10,
            local_mirror_dir=tmp_path / "mirror",
        )
    )
    processed, ref = ext.externalize(
        {"output": huge_text, "returncode": 1, "exception_info": ""},
        step_count=4,
        sandbox_writer=fake_writer,
    )

    assert ref is not None
    assert ref.ref_id == "out_step_0004_01"
    assert ref.path_in_sandbox in written_files
    assert written_files[ref.path_in_sandbox] == huge_text
    assert (tmp_path / "mirror" / "out_step_0004_01.log").read_text(encoding="utf-8") == huge_text

    compact = processed["output"]
    assert len(compact) < len(huge_text)
    assert "[OUTPUT EXTERNALIZED: ref_id=out_step_0004_01" in compact
    assert "NullPointerException" in compact
    assert "OrderService.java:84" in compact
    assert "AssertionError" in compact
    assert "sed -n" in compact


def test_hierarchical_context_manager_preserves_prefix_and_recent_turns(tmp_path: Path) -> None:
    fast_compressor = DeterministicModel(
        outputs=[],
        query_text_output="Compacted memory: inspected OrderService.java and reproduced lock bug.",
        cost_per_call=0.01,
    )
    primary_model = DeterministicModel(outputs=[], cost_per_call=0.1)

    class StubEnv:
        config = {}

        def execute(self, action, cwd=""):
            return {"output": "ok", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs):
            return kwargs

        def serialize(self):
            return {}

    sink = InMemoryEventSink()
    agent = PatchCraftAgent(
        model=primary_model,
        env=StubEnv(),
        event_sink=sink,
        checkpoint_store=LocalFileCheckpointStore(tmp_path / "ckpts"),
        task_id="task_compact",
        system_template="STATIC SYSTEM PROMPT",
        instance_template="STATIC TASK: {{ task }}",
        context={"context_class": "full"},
    )
    ctx = HierarchicalContextManager(
        compressor_model=fast_compressor,
        token_threshold=150,
        keep_recent_turns=2,
        min_messages_to_compact=4,
    )
    agent.context = ctx

    # Seed static prefix + 4 verbose assistant/user turns
    agent.messages = [
        {"role": "system", "content": "STATIC SYSTEM PROMPT"},
        {"role": "user", "content": "STATIC TASK: fix lock bug"},
    ]
    for turn in range(1, 5):
        agent.messages.append(make_output(f"Thought turn {turn}: " + ("x" * 240), [{"command": f"cmd_{turn}"}]))
        agent.messages.append({"role": "user", "content": f"Observation turn {turn}: " + ("y" * 240)})

    selected = ctx(agent)

    # 1. Static prefix untouched for KV-Cache
    assert selected[0]["content"] == "STATIC SYSTEM PROMPT"
    assert selected[1]["content"] == "STATIC TASK: fix lock bug"

    # 2. Inserted hierarchical summary from fast compressor model
    assert len(fast_compressor.query_text_inputs) == 1
    assert "[Hierarchical Context Summary #1]" in selected[2]["content"]
    assert "reproduced lock bug" in selected[2]["content"]

    # 3. Latest 2 turns (turn 3 and turn 4 -> 4 messages) preserved verbatim starting on assistant boundary
    tail = selected[3:]
    assert len(tail) == 4
    assert tail[0]["role"] == "assistant"
    assert "Thought turn 3" in tail[0]["content"]
    assert "Observation turn 4" in tail[-1]["content"]

    # 4. Event and metrics recorded
    assert agent.metrics.compaction_count == 1
    compact_events = [e for e in sink.events if e.event_type == EventType.CONTEXT_COMPACTED]
    assert len(compact_events) == 1
    assert compact_events[0].payload["tokens_saved"] > 0


def test_local_workspace_externalizer_persists_readable_output_file(tmp_path: Path) -> None:
    import sys
    from patchcraft.environments.local_workspace import LocalWorkspaceEnvironment

    big_file = tmp_path / "big.log"
    big_file.write_text("\n".join(f"line_{i:04d} payload" for i in range(1, 201)) + "\n", encoding="utf-8")

    env = LocalWorkspaceEnvironment(cwd=str(tmp_path), timeout=20)
    read_cmd = f'"{sys.executable}" -c "print(open(\'big.log\').read())"'
    model = DeterministicModel(
        outputs=[
            make_output("Read big file", [{"command": read_cmd}], cost=0.01),
            make_output(
                "Inspect externalized slice & submit",
                [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}],
                cost=0.01,
            ),
        ]
    )
    agent = PatchCraftAgent(
        model=model,
        env=env,
        task_id="local_ext_test",
        externalizer=ExternalizerConfig(max_chars=500, max_lines=30, head_lines=5, tail_lines=5),
        system_template="sys",
        instance_template="{{ task }}",
        context={"context_class": "full"},
    )
    res = agent.run("inspect big.log")
    assert res["exit_status"] == "Submitted"
    assert len(agent.externalized_outputs) == 1
    ref = next(iter(agent.externalized_outputs.values()))
    assert ref.path_in_sandbox.startswith(".patchcraft_outputs/")
    saved_file = tmp_path / ref.path_in_sandbox
    assert saved_file.is_file()
    assert "line_0100 payload" in saved_file.read_text(encoding="utf-8")
