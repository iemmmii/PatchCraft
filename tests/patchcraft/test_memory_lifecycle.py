from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from patchcraft.cli.main import app
from patchcraft.memory import EpisodicMemoryStore, RepairLesson


def test_episodic_memory_dedup_prune_export_import_and_cli(tmp_path: Path) -> None:
    store_a = EpisodicMemoryStore(tmp_path / "mem_a.jsonl")
    l1 = RepairLesson(repo_name="repo-x", language="python", task_summary="Fix rounding bug", fix_summary="Use integer half-up", success=True)
    l1_dup = RepairLesson(repo_name="repo-x", language="python", task_summary="  fix   rounding bug ", fix_summary="use integer half-up", success=True)
    l2_fail = RepairLesson(repo_name="repo-x", language="python", task_summary="Broken experiment", fix_summary="reverted", success=False)
    l3 = RepairLesson(repo_name="repo-y", language="java", task_summary="Fix lock race", fix_summary="Use ReentrantLock", success=True)

    _, added1 = store_a.append_deduplicated(l1)
    _, added_dup = store_a.append_deduplicated(l1_dup)
    assert added1 is True and added_dup is False

    store_a.append(l2_fail)
    store_a.append(l3)
    assert store_a.stats()["total"] == 3 and store_a.stats()["failed"] == 1

    # Prune dropping failed entries -> 2 remaining
    prune_res = store_a.prune(max_lessons=10, drop_failed=True)
    assert prune_res == {"before": 3, "after": 2, "removed": 1}

    # Export and import into fresh store B -> idempotent on second import!
    bundle = tmp_path / "export.jsonl"
    assert store_a.export_bundle(bundle) == 2

    store_b = EpisodicMemoryStore(tmp_path / "mem_b.jsonl")
    imp1 = store_b.import_bundle(bundle)
    imp2 = store_b.import_bundle(bundle)
    assert imp1 == {"imported": 2, "skipped": 0}
    assert imp2 == {"imported": 0, "skipped": 2}

    cli_stats = CliRunner().invoke(app, ["memory-manage", str(tmp_path / "mem_b.jsonl"), "--action", "stats"])
    assert cli_stats.exit_code == 0
    assert json.loads(cli_stats.output)["solved"] == 2
