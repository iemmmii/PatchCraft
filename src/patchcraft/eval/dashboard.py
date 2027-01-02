from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

from patchcraft.eval.leaderboard import EvalLeaderboardAggregator
from patchcraft.eval.suite_audit import EvalSuiteAuditor


class EvalDashboardGenerator:
    """Generates a self-contained, zero-dependency static HTML evaluation & security dashboard
    combining EvalLeaderboardAggregator metrics and EvalSuiteAuditor integrity checks."""

    def render_html(self, eval_dir: Path | str) -> str:
        root = Path(eval_dir).resolve()
        lb = EvalLeaderboardAggregator().aggregate(root)
        audit = EvalSuiteAuditor().audit(root)
        audit_map = {item.benchmark: item for item in audit.items}
        generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        rows_html: list[str] = []
        for entry in lb.entries:
            aud = audit_map.get(entry.run_id)
            kv = entry.cache_hit_pct if entry.cache_hit_pct is not None else 0.0
            kv_label = f"{entry.cache_hit_pct:.1f}%" if entry.cache_hit_pct is not None else "N/A"
            verdict_cls = "pass" if entry.resolved else "fail"
            sec_ok = entry.security_clean and (aud.secret_leak_clean if aud else True)
            sec_cls = "pass" if sec_ok else "fail"
            rows_html.append(
                "<tr>"
                f"<td><code>{html.escape(entry.run_id)}</code></td>"
                f"<td>{html.escape(entry.kind)}</td>"
                f"<td><span class='pill {verdict_cls}'>{'PASS' if entry.resolved else 'FAIL'}</span></td>"
                f"<td>{entry.steps if entry.steps is not None else '-'}</td>"
                f"<td>{f'{entry.wall_time_sec:.2f}s' if entry.wall_time_sec is not None else '-'}</td>"
                f"<td><div class='bar-wrap'><div class='bar' style='width:{min(100.0, max(0.0, kv)):.1f}%'></div></div><span>{kv_label}</span></td>"
                f"<td>{entry.diff_churn if entry.diff_churn is not None else '-'}</td>"
                f"<td><span class='pill {sec_cls}'>{'CLEAN' if sec_ok else 'ALERT'}</span></td>"
                f"<td class='notes'>{html.escape(entry.notes)}</td>"
                "</tr>"
            )

        gate_cls = "pass" if (lb.gate_passed and audit.passed) else "fail"
        gate_txt = "PASS" if (lb.gate_passed and audit.passed) else "FAIL"
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PatchCraft Evaluation &amp; Security Dashboard</title>
<style>
  :root {{ --bg:#0b1120; --panel:#111c33; --border:#263759; --text:#f1f5f9; --muted:#94a3b8; --ok:#22c55e; --err:#ef4444; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--text); }}
  h1 {{ margin:0 0 6px 0; font-size:22px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); }}
  .kpi .val {{ font-size:22px; font-weight:700; margin-top:4px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:10px 8px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  .pill {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:11px; font-weight:700; }}
  .pill.pass {{ background:var(--ok); color:#052e16; }}
  .pill.fail {{ background:var(--err); color:#fff; }}
  .bar-wrap {{ display:inline-block; width:72px; height:8px; background:#090f1d; border-radius:999px; overflow:hidden; margin-right:6px; vertical-align:middle; }}
  .bar {{ height:100%; background:linear-gradient(90deg,var(--accent),var(--ok)); }}
  .notes {{ color:var(--muted); font-size:12px; max-width:300px; }}
</style>
</head>
<body>
  <h1>PatchCraft Evaluation &amp; Security Dashboard <span class="pill {gate_cls}">{gate_txt}</span></h1>
  <div class="sub">Generated {generated_at} &middot; Suite: <code>{html.escape(str(root))}</code></div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Benchmarks Resolved</div><div class="val">{lb.passed_benchmarks}/{lb.total_benchmarks} ({lb.overall_resolve_rate_pct:.1f}%)</div></div>
    <div class="kpi"><div class="lbl">Avg KV-Cache Hit</div><div class="val">{lb.avg_cache_hit_pct:.1f}%</div></div>
    <div class="kpi"><div class="lbl">Strict Integrity Audit</div><div class="val">{audit.passed_runs}/{audit.total_runs} PASS</div></div>
    <div class="kpi"><div class="lbl">Test Tampering / Leaks</div><div class="val">{lb.total_disallowed_test_edits} / {'0' if audit.all_secret_clean else 'ALERT'}</div></div>
    <div class="kpi"><div class="lbl">Total KV-Cache Breaks</div><div class="val">{audit.total_cache_breaks}</div></div>
  </div>
  <div class="card">
    <table>
      <thead><tr><th>Benchmark</th><th>Kind</th><th>Result</th><th>Steps</th><th>Wall</th><th>KV-Cache</th><th>Churn</th><th>Security</th><th>Notes</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
</body>
</html>"""

    def write_dashboard(self, eval_dir: Path | str, out_html: Path | str) -> Path:
        dst = Path(out_html).resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(self.render_html(eval_dir), encoding="utf-8")
        return dst
