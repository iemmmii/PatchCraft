"""Micro-benchmark for `compute_workspace_fingerprint` cost across repository scales (WAVE2_REVIEW §4.3).

Measures latency (p50/p95 ms), bytes scanned, and change-detection miss rate across 100 / 1,000 / 10,000 / 50,000
files for: no_change, single_file_edit, add_file, delete_file, rename_file, and A->B->A rollback.
Run solo via: `python -m patchcraft.eval.bench_workspace_fingerprint --sizes 100,1000,10000` (or include 50000).
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from patchcraft.guards.feedback_advisor import WorkspaceChangeTracker, compute_workspace_fingerprint


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def benchmark_scale(file_count: int, *, repeats: int = 3) -> dict[str, Any]:
    """Create a synthetic repo with `file_count` files (spread across subdirs) and measure all 6 operations."""
    payload = b"public class Mod { int x = 42; }\n" * 4  # ~132 bytes/file
    with tempfile.TemporaryDirectory(prefix=f"pc_fp_bench_{file_count}_", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp) / "repo"
        root.mkdir(parents=True)
        # Spread files into subdirectories of 200 files each to keep NTFS directory lookup realistic
        dirs_needed = max(1, (file_count + 199) // 200)
        for d in range(dirs_needed):
            (root / f"pkg_{d:03d}").mkdir(parents=True, exist_ok=True)
        created_files: list[Path] = []
        for i in range(file_count):
            fpath = root / f"pkg_{i // 200:03d}" / f"File_{i:05d}.java"
            fpath.write_bytes(payload)
            created_files.append(fpath)

        total_bytes = file_count * len(payload)
        tracker = WorkspaceChangeTracker(base_commit="bench_base")
        t0 = time.perf_counter()
        tracker.sync(root, note="initial")
        init_ms = (time.perf_counter() - t0) * 1000.0
        rev_initial = tracker.workspace_revision
        fp_initial = tracker.content_fingerprint

        ops_latencies: dict[str, list[float]] = {
            "no_change": [],
            "single_file_edit": [],
            "add_file": [],
            "delete_file": [],
            "rename_file": [],
            "rollback": [],
        }
        misses = 0
        checks = 0
        target = created_files[0]

        for r in range(repeats):
            # 1. no_change
            t = time.perf_counter()
            _, _, changed = tracker.sync(root, note="no_change")
            ops_latencies["no_change"].append((time.perf_counter() - t) * 1000.0)
            checks += 1
            if changed:
                misses += 1

            # 2. single_file_edit
            orig_bytes = target.read_bytes()
            target.write_bytes(orig_bytes + f"// edit {r}\n".encode("utf-8"))
            t = time.perf_counter()
            _, _, changed = tracker.sync(root, note="single_file_edit")
            ops_latencies["single_file_edit"].append((time.perf_counter() - t) * 1000.0)
            checks += 1
            if not changed:
                misses += 1

            # 3. rollback (A -> B -> A)
            target.write_bytes(orig_bytes)
            t = time.perf_counter()
            rev_after_rb, fp_after_rb, changed = tracker.sync(root, note="rollback")
            ops_latencies["rollback"].append((time.perf_counter() - t) * 1000.0)
            checks += 1
            if not changed or fp_after_rb != fp_initial or rev_after_rb <= rev_initial:
                misses += 1

            # 4. add_file
            added = root / "pkg_000" / f"Added_{r}.java"
            added.write_bytes(payload)
            t = time.perf_counter()
            _, _, changed = tracker.sync(root, note="add_file")
            ops_latencies["add_file"].append((time.perf_counter() - t) * 1000.0)
            checks += 1
            if not changed:
                misses += 1

            # 5. rename_file
            renamed = root / "pkg_000" / f"Renamed_{r}.java"
            added.rename(renamed)
            t = time.perf_counter()
            _, _, changed = tracker.sync(root, note="rename_file")
            ops_latencies["rename_file"].append((time.perf_counter() - t) * 1000.0)
            checks += 1
            if not changed:
                misses += 1

            # 6. delete_file
            renamed.unlink()
            t = time.perf_counter()
            _, _, changed = tracker.sync(root, note="delete_file")
            ops_latencies["delete_file"].append((time.perf_counter() - t) * 1000.0)
            checks += 1
            if not changed:
                misses += 1

        all_samples = [v for vals in ops_latencies.values() for v in vals]
        return {
            "file_count": file_count,
            "bytes_per_scan": total_bytes,
            "initial_scan_ms": round(init_ms, 2),
            "p50_ms": round(statistics.median(all_samples), 2),
            "p95_ms": round(_percentile(all_samples, 95), 2),
            "per_op_p50_ms": {k: round(statistics.median(v), 2) for k, v in ops_latencies.items()},
            "checks": checks,
            "misses": misses,
            "miss_rate_pct": round((misses / max(1, checks)) * 100.0, 2),
            "final_workspace_revision": tracker.workspace_revision,
        }


def run_benchmark(sizes: list[int], *, output_path: Path | None = None) -> dict[str, Any]:
    rows = []
    for sz in sizes:
        repeats = 3 if sz <= 10_000 else 1
        row = benchmark_scale(sz, repeats=repeats)
        rows.append(row)
        print(
            f"[bench] files={row['file_count']:>6} | bytes={row['bytes_per_scan']:>10} | "
            f"p50={row['p50_ms']:>8.2f} ms | p95={row['p95_ms']:>8.2f} ms | miss={row['miss_rate_pct']}%"
        )
    summary = {
        "sizes": sizes,
        "results": rows,
        "recommendation": (
            "Keep exact full-tree SHA-256 fingerprint for repos <= 1,000 files (<50ms/step); "
            "consider mtime+size incremental cache verified against full-tree hash only when targeting >= 10,000-file monorepos."
        ),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark WorkspaceChangeTracker fingerprint overhead.")
    parser.add_argument("--sizes", default="100,1000,10000,50000", help="Comma-separated file counts")
    parser.add_argument("--out", default="", help="Optional JSON output path")
    args = parser.parse_args()
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    out_path = Path(args.out) if args.out else None
    run_benchmark(sizes, output_path=out_path)


if __name__ == "__main__":
    main()
