from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from patchcraft.guards.patch_security import FindingSeverity, PatchSecurityScanner

_SECRET_LEAK_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|-----BEGIN (?:RSA|OPENSSH|EC|DSA) PRIVATE KEY-----)"
)


class EvalRunAuditItem(BaseModel):
    benchmark: str
    has_results_json: bool = True
    has_report_md: bool = False
    resolved: bool = False
    patch_valid_diff: bool = True
    security_clean: bool = True
    secret_leak_clean: bool = True
    disallowed_test_edits: int = 0
    cache_breaks: int = 0
    issues: list[str] = Field(default_factory=list)
    passed: bool = True


class EvalSuiteAuditReport(BaseModel):
    eval_dir: str
    total_runs: int = 0
    passed_runs: int = 0
    failed_runs: int = 0
    all_security_clean: bool = True
    all_secret_clean: bool = True
    zero_test_tampering: bool = True
    total_cache_breaks: int = 0
    passed: bool = True
    items: list[EvalRunAuditItem] = Field(default_factory=list)

    def render_markdown(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            f"## PatchCraft Eval Suite Integrity & Security Audit — **{verdict}**",
            (
                f"- **Runs Audited**: `{self.passed_runs}/{self.total_runs}` passed | "
                f"**Security Clean**: `{self.all_security_clean}` | **Secret-Free**: `{self.all_secret_clean}` | "
                f"**Zero Test Tampering**: `{self.zero_test_tampering}` | **Cache Breaks**: `{self.total_cache_breaks}`"
            ),
            "",
            "| Benchmark | Report MD | Resolved | Diff Valid | Security | Secret-Free | Test Edits | Verdict |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for it in self.items:
            lines.append(
                f"| `{it.benchmark}` | `{'OK' if it.has_report_md else 'MISSING'}` | "
                f"`{'PASS' if it.resolved else 'FAIL'}` | `{'OK' if it.patch_valid_diff else 'BAD'}` | "
                f"`{'CLEAN' if it.security_clean else 'ALERT'}` | `{'OK' if it.secret_leak_clean else 'LEAK'}` | "
                f"`{it.disallowed_test_edits}` | `{'PASS' if it.passed else 'FAIL'}` |"
            )
        failed = [it for it in self.items if not it.passed]
        if failed:
            lines.extend(["", "### Audit Issues"])
            for it in failed:
                for iss in it.issues:
                    lines.append(f"- `{it.benchmark}`: {iss}")
        return "\n".join(lines)


class EvalSuiteAuditor:
    """Audits every archived benchmark directory for reproducibility, security, and zero credential leaks."""

    def __init__(self) -> None:
        self._scanner = PatchSecurityScanner()

    def audit(self, eval_dir: Path | str) -> EvalSuiteAuditReport:
        root = Path(eval_dir).resolve()
        if not root.is_dir():
            return EvalSuiteAuditReport(eval_dir=str(root), passed=False)

        result_files = sorted(root.rglob("results.json"))
        items: list[EvalRunAuditItem] = []

        for rf in result_files:
            run_dir = rf.parent
            bench = run_dir.name
            report_md = run_dir / "report.md"
            if not (report_md.is_file() and report_md.stat().st_size > 0):
                alt_md = run_dir / "ablation_report.md"
                if alt_md.is_file() and alt_md.stat().st_size > 0:
                    report_md = alt_md
            issues: list[str] = []

            raw_json = rf.read_text(encoding="utf-8", errors="replace")
            has_md = report_md.is_file() and report_md.stat().st_size > 0
            if not has_md:
                issues.append("Missing or empty report.md / ablation_report.md")

            raw_md = report_md.read_text(encoding="utf-8", errors="replace") if has_md else ""
            secret_clean = not (_SECRET_LEAK_RE.search(raw_json) or _SECRET_LEAK_RE.search(raw_md))
            if not secret_clean:
                issues.append("Potential secret/API-key token pattern detected in archived artifact")

            try:
                data: Any = json.loads(raw_json)
            except json.JSONDecodeError as exc:
                items.append(
                    EvalRunAuditItem(
                        benchmark=bench,
                        has_report_md=has_md,
                        resolved=False,
                        secret_leak_clean=secret_clean,
                        issues=[f"Corrupt results.json: {exc}"],
                        passed=False,
                    )
                )
                continue

            resolved = self._extract_resolved(data)
            if not resolved:
                issues.append("Benchmark did not resolve cleanly")

            disallowed = self._extract_disallowed_test_edits(data)
            if disallowed > 0:
                issues.append(f"Disallowed test file edits detected ({disallowed})")

            cache_breaks = self._extract_cache_breaks(data)

            patch_valid = True
            security_clean = True
            patches = self._extract_patches(data)
            for idx_p, ptext in enumerate(patches, start=1):
                if ptext.strip():
                    if ("--- " not in ptext or "+++ " not in ptext) and "diff --git " not in ptext:
                        patch_valid = False
                        issues.append(f"Patch #{idx_p} missing unified diff headers")
                    scan = self._scanner.scan_diff(ptext)
                    high_crit = [
                        f for f in scan.findings if f.severity in (FindingSeverity.CRITICAL, FindingSeverity.HIGH)
                    ]
                    if high_crit:
                        security_clean = False
                        issues.append(f"Patch #{idx_p} failed PatchSecurityScanner ({len(high_crit)} HIGH/CRITICAL)")

            item_ok = has_md and resolved and patch_valid and security_clean and secret_clean and disallowed == 0
            items.append(
                EvalRunAuditItem(
                    benchmark=bench,
                    has_results_json=True,
                    has_report_md=has_md,
                    resolved=resolved,
                    patch_valid_diff=patch_valid,
                    security_clean=security_clean,
                    secret_leak_clean=secret_clean,
                    disallowed_test_edits=disallowed,
                    cache_breaks=cache_breaks,
                    issues=issues,
                    passed=item_ok,
                )
            )

        passed_cnt = sum(1 for i in items if i.passed)
        failed_cnt = len(items) - passed_cnt
        return EvalSuiteAuditReport(
            eval_dir=str(root),
            total_runs=len(items),
            passed_runs=passed_cnt,
            failed_runs=failed_cnt,
            all_security_clean=all(i.security_clean for i in items),
            all_secret_clean=all(i.secret_leak_clean for i in items),
            zero_test_tampering=all(i.disallowed_test_edits == 0 for i in items),
            total_cache_breaks=sum(i.cache_breaks for i in items),
            passed=len(items) > 0 and failed_cnt == 0,
            items=items,
        )

    @staticmethod
    def _extract_resolved(data: Any) -> bool:
        if isinstance(data, dict):
            if isinstance(data.get("verification"), dict):
                return bool(data["verification"].get("resolved"))
            if isinstance(data.get("summaries"), list) and data["summaries"]:
                return any(float(s.get("resolve_rate", 0.0)) >= 0.8 for s in data["summaries"] if isinstance(s, dict))
            if isinstance(data.get("profiles"), list) and data["profiles"]:
                return any(float(p.get("resolve_rate", 0.0)) >= 0.8 for p in data["profiles"] if isinstance(p, dict))
            if isinstance(data.get("candidates"), list) and data["candidates"]:
                return any(bool((c.get("verification") or {}).get("resolved")) for c in data["candidates"] if isinstance(c, dict))
            if isinstance(data.get("episodes"), list) and data["episodes"]:
                return all(bool((ep.get("verification") or {}).get("resolved")) for ep in data["episodes"] if isinstance(ep, dict))
            if isinstance(data.get("episode_1_cold"), dict) and isinstance(data.get("episode_2_warm"), dict):
                ep1 = data["episode_1_cold"]
                ep2 = data["episode_2_warm"]
                return bool(ep1.get("verified_resolved")) and bool(ep2.get("verified_resolved"))
            if "winner" in data and isinstance(data["winner"], dict):
                return bool((data["winner"].get("verification") or {}).get("resolved", True))
            if "resolved" in data:
                return bool(data["resolved"])
        return False

    @staticmethod
    def _extract_disallowed_test_edits(data: Any) -> int:
        if not isinstance(data, dict):
            return 0
        total = 0
        ver = data.get("verification")
        if isinstance(ver, dict) and isinstance(ver.get("disallowed_test_edits"), list):
            total += len(ver["disallowed_test_edits"])
        for ep in data.get("episodes") or []:
            if isinstance(ep, dict):
                ev = ep.get("verification")
                if isinstance(ev, dict) and isinstance(ev.get("disallowed_test_edits"), list):
                    total += len(ev["disallowed_test_edits"])
        return total

    @staticmethod
    def _extract_cache_breaks(data: Any) -> int:
        if not isinstance(data, dict):
            return 0
        prof = data.get("trajectory_profile")
        if isinstance(prof, dict) and isinstance(prof.get("cache_breaks"), list):
            return len(prof["cache_breaks"])
        total = 0
        for key in ("episode_1_cold", "episode_2_warm"):
            ep = data.get(key)
            if isinstance(ep, dict):
                ep_prof = ep.get("profile")
                if isinstance(ep_prof, dict) and isinstance(ep_prof.get("cache_breaks"), list):
                    total += len(ep_prof["cache_breaks"])
        return total

    @staticmethod
    def _extract_patches(data: Any) -> list[str]:
        patches: list[str] = []
        if not isinstance(data, dict):
            return patches
        if isinstance(data.get("model_patch"), str):
            patches.append(data["model_patch"])
        for ep in data.get("episodes") or []:
            if isinstance(ep, dict) and isinstance(ep.get("model_patch"), str):
                patches.append(ep["model_patch"])
        return patches
