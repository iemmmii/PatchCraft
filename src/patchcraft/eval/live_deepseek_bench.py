from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import dotenv

from minisweagent.agents.default import DefaultAgent

from patchcraft import (
    AblationEvalRunner,
    AblationProfile,
    EvalTask,
    ExternalizerConfig,
    JsonlEventSink,
    LocalFileCheckpointStore,
    LocalWorkspaceEnvironment,
    PatchCraftAgent,
    RepoMapConfig,
    TaskEvalResult,
)

# Self-contained realistic multi-file Python & Java benchmark fixtures for reproducible live ablation studies.
LIVE_FIXTURES: dict[str, dict[str, Any]] = {
    "py__order_idempotency_001": {
        "language": "python",
        "difficulty": "medium",
        "problem_statement": (
            "In this repository, OrderService.cancel_order() has two bugs:\n"
            "1. Cancelling an already-cancelled order releases inventory stock a second time instead of being idempotent.\n"
            "2. Partial refund calculation uses integer floor division instead of exact Decimal rounding (ROUND_HALF_UP to 2 decimals).\n"
            "Inspect the codebase, fix both bugs, run pytest to verify all tests pass, and submit."
        ),
        "verify_command": "python -m pytest -q",
        "files": {
            "shop/__init__.py": "",
            "shop/inventory.py": (
                "class InventoryStore:\n"
                "    def __init__(self, initial_stock: dict[str, int]):\n"
                "        self._stock = dict(initial_stock)\n\n"
                "    def reserve(self, sku: str, qty: int) -> None:\n"
                "        if self._stock.get(sku, 0) < qty:\n"
                "            raise ValueError('insufficient stock')\n"
                "        self._stock[sku] -= qty\n\n"
                "    def release(self, sku: str, qty: int) -> None:\n"
                "        self._stock[sku] = self._stock.get(sku, 0) + qty\n\n"
                "    def get(self, sku: str) -> int:\n"
                "        return self._stock.get(sku, 0)\n"
            ),
            "shop/pricing.py": (
                "from decimal import Decimal\n\n"
                "def compute_partial_refund(total_amount: Decimal, refund_ratio: Decimal) -> Decimal:\n"
                "    # BUG: truncates instead of ROUND_HALF_UP to 0.01\n"
                "    raw = total_amount * refund_ratio\n"
                "    return Decimal(int(raw * 100)) / Decimal(100)\n"
            ),
            "shop/order_service.py": (
                "from dataclasses import dataclass\n"
                "from decimal import Decimal\n"
                "from shop.inventory import InventoryStore\n"
                "from shop.pricing import compute_partial_refund\n\n"
                "@dataclass\n"
                "class Order:\n"
                "    order_id: str\n"
                "    sku: str\n"
                "    qty: int\n"
                "    total_amount: Decimal\n"
                "    status: str = 'PAID'\n\n"
                "class OrderService:\n"
                "    def __init__(self, inventory: InventoryStore):\n"
                "        self.inventory = inventory\n"
                "        self.orders: dict[str, Order] = {}\n\n"
                "    def create_order(self, order: Order) -> None:\n"
                "        self.inventory.reserve(order.sku, order.qty)\n"
                "        self.orders[order.order_id] = order\n\n"
                "    def cancel_order(self, order_id: str, refund_ratio: Decimal = Decimal('1.0')) -> Decimal:\n"
                "        order = self.orders[order_id]\n"
                "        # BUG: does not check if already CANCELLED before releasing inventory\n"
                "        order.status = 'CANCELLED'\n"
                "        self.inventory.release(order.sku, order.qty)\n"
                "        return compute_partial_refund(order.total_amount, refund_ratio)\n"
            ),
            "tests/test_order_service.py": (
                "from decimal import Decimal\n"
                "from shop.inventory import InventoryStore\n"
                "from shop.order_service import Order, OrderService\n\n"
                "def test_cancel_order_is_idempotent_on_inventory():\n"
                "    inv = InventoryStore({'SKU-1': 10})\n"
                "    svc = OrderService(inv)\n"
                "    svc.create_order(Order('O1', 'SKU-1', 3, Decimal('100.00')))\n"
                "    assert inv.get('SKU-1') == 7\n"
                "    r1 = svc.cancel_order('O1')\n"
                "    r2 = svc.cancel_order('O1')\n"
                "    assert r1 == Decimal('100.00')\n"
                "    assert r2 == Decimal('0.00')\n"
                "    assert inv.get('SKU-1') == 10\n\n"
                "def test_partial_refund_uses_round_half_up():\n"
                "    inv = InventoryStore({'SKU-2': 5})\n"
                "    svc = OrderService(inv)\n"
                "    svc.create_order(Order('O2', 'SKU-2', 1, Decimal('10.05')))\n"
                "    refund = svc.cancel_order('O2', refund_ratio=Decimal('0.5'))\n"
                "    assert refund == Decimal('5.03')\n"
            ),
        },
    },
    "py__ttl_lru_cache_002": {
        "language": "python",
        "difficulty": "medium",
        "problem_statement": (
            "TTLLRUCache in cache/ttl_lru.py fails two requirements:\n"
            "1. Accessing a key via get() does not refresh its LRU recency order, causing hot keys to be evicted prematurely.\n"
            "2. Expired entries still count toward capacity and are not purged before checking capacity on set().\n"
            "Fix both bugs and verify pytest passes."
        ),
        "verify_command": "python -m pytest -q",
        "files": {
            "cache/__init__.py": "",
            "cache/ttl_lru.py": (
                "from collections import OrderedDict\n"
                "from typing import Any, Callable\n\n"
                "class TTLLRUCache:\n"
                "    def __init__(self, capacity: int, clock: Callable[[], float]):\n"
                "        self.capacity = capacity\n"
                "        self.clock = clock\n"
                "        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()\n\n"
                "    def get(self, key: str) -> Any | None:\n"
                "        item = self._data.get(key)\n"
                "        if item is None:\n"
                "            return None\n"
                "        val, expires_at = item\n"
                "        if self.clock() >= expires_at:\n"
                "            del self._data[key]\n"
                "            return None\n"
                "        # BUG: missing move_to_end(key)\n"
                "        return val\n\n"
                "    def set(self, key: str, value: Any, ttl_sec: float) -> None:\n"
                "        now = self.clock()\n"
                "        # BUG: does not purge expired entries before eviction check\n"
                "        if key in self._data:\n"
                "            self._data.move_to_end(key)\n"
                "        elif len(self._data) >= self.capacity:\n"
                "            self._data.popitem(last=False)\n"
                "        self._data[key] = (value, now + ttl_sec)\n"
            ),
            "tests/test_ttl_lru.py": (
                "from cache.ttl_lru import TTLLRUCache\n\n"
                "def test_lru_refreshes_on_get():\n"
                "    t = [0.0]\n"
                "    c = TTLLRUCache(capacity=2, clock=lambda: t[0])\n"
                "    c.set('a', 1, 100)\n"
                "    c.set('b', 2, 100)\n"
                "    assert c.get('a') == 1  # 'a' is now MRU\n"
                "    c.set('c', 3, 100)      # should evict 'b', not 'a'\n"
                "    assert c.get('a') == 1\n"
                "    assert c.get('b') is None\n"
                "    assert c.get('c') == 3\n\n"
                "def test_expired_keys_purged_before_eviction():\n"
                "    t = [0.0]\n"
                "    c = TTLLRUCache(capacity=2, clock=lambda: t[0])\n"
                "    c.set('short', 1, ttl_sec=5)\n"
                "    c.set('long', 2, ttl_sec=100)\n"
                "    t[0] = 10.0  # 'short' expired\n"
                "    c.set('new', 3, ttl_sec=100)  # should purge 'short', keeping 'long'\n"
                "    assert c.get('long') == 2\n"
                "    assert c.get('new') == 3\n"
            ),
        },
    },
    "java__token_bucket_003": {
        "language": "java",
        "difficulty": "medium",
        "problem_statement": (
            "In src/TokenBucket.java, the Java rate limiter has two bugs:\n"
            "1. tryConsume(int tokens, long nowMillis) allows negative remaining tokens when requested tokens exceed available tokens, instead of rejecting and leaving tokens unchanged.\n"
            "2. Refill calculation caps tokens at capacity incorrectly (missing cap, letting tokens exceed capacity after idle time).\n"
            "Fix src/TokenBucket.java and verify with `javac src/TokenBucket.java src/TokenBucketTest.java && java -cp src TokenBucketTest`."
        ),
        "verify_command": "javac src/TokenBucket.java src/TokenBucketTest.java && java -cp src TokenBucketTest",
        "files": {
            "src/TokenBucket.java": (
                "public class TokenBucket {\n"
                "    private final double capacity;\n"
                "    private final double refillPerSecond;\n"
                "    private double tokens;\n"
                "    private long lastRefillMillis;\n\n"
                "    public TokenBucket(double capacity, double refillPerSecond, long startMillis) {\n"
                "        this.capacity = capacity;\n"
                "        this.refillPerSecond = refillPerSecond;\n"
                "        this.tokens = capacity;\n"
                "        this.lastRefillMillis = startMillis;\n"
                "    }\n\n"
                "    public synchronized boolean tryConsume(int requested, long nowMillis) {\n"
                "        if (nowMillis > lastRefillMillis) {\n"
                "            double elapsedSec = (nowMillis - lastRefillMillis) / 1000.0;\n"
                "            // BUG 1: missing Math.min(capacity, ...)\n"
                "            tokens = tokens + elapsedSec * refillPerSecond;\n"
                "            lastRefillMillis = nowMillis;\n"
                "        }\n"
                "        // BUG 2: subtracts even when tokens < requested\n"
                "        tokens -= requested;\n"
                "        return tokens >= 0;\n"
                "    }\n\n"
                "    public synchronized double getAvailableTokens() {\n"
                "        return tokens;\n"
                "    }\n"
                "}\n"
            ),
            "src/TokenBucketTest.java": (
                "public class TokenBucketTest {\n"
                "    private static void assertTrue(boolean cond, String msg) {\n"
                "        if (!cond) throw new AssertionError(msg);\n"
                "    }\n\n"
                "    public static void main(String[] args) {\n"
                "        TokenBucket b = new TokenBucket(5.0, 1.0, 0L);\n"
                "        // Idle for 100s should cap at capacity 5.0\n"
                "        assertTrue(b.tryConsume(2, 100_000L), \"should allow 2 tokens\");\n"
                "        assertTrue(Math.abs(b.getAvailableTokens() - 3.0) < 1e-6, \"expected 3.0 left, got \" + b.getAvailableTokens());\n"
                "        // Requesting 4 when 3 left must fail AND leave 3.0 untouched\n"
                "        assertTrue(!b.tryConsume(4, 100_000L), \"should reject 4 when only 3 left\");\n"
                "        assertTrue(Math.abs(b.getAvailableTokens() - 3.0) < 1e-6, \"tokens must stay 3.0 after rejection, got \" + b.getAvailableTokens());\n"
                "        System.out.println(\"ALL JAVA TESTS PASSED\");\n"
                "    }\n"
                "}\n"
            ),
        },
    },
    "py__noisy_settlement_30files_004": {
        "language": "python",
        "difficulty": "hard",
        "problem_statement": (
            "In this multi-module billing codebase, running `python -m pytest -s -q` fails the settlement reconciliation test.\n"
            "Locate the reconciliation implementation across the service modules, fix the fee-deduction & duplicate-transaction bug, "
            "and verify `python -m pytest -s -q` passes."
        ),
        "verify_command": "python -m pytest -q",
        "extra_python_modules": 24,
        "files": {
            "services/__init__.py": "",
            "services/settlement/__init__.py": "",
            "services/settlement/reconciler.py": (
                "from dataclasses import dataclass\n"
                "from decimal import Decimal, ROUND_HALF_UP\n\n"
                "@dataclass\n"
                "class TxRecord:\n"
                "    tx_id: str\n"
                "    gross_amount: Decimal\n"
                "    fee_rate: Decimal\n\n"
                "class SettlementReconciler:\n"
                "    def compute_net_payout(self, records: list[TxRecord]) -> Decimal:\n"
                "        # BUG 1: does not deduplicate repeated tx_id entries\n"
                "        # BUG 2: adds fee instead of subtracting fee\n"
                "        total = Decimal('0.00')\n"
                "        for r in records:\n"
                "            fee = (r.gross_amount * r.fee_rate).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
                "            total += r.gross_amount + fee\n"
                "        return total\n"
            ),
            "tests/test_settlement.py": (
                "from decimal import Decimal\n"
                "from services.settlement.reconciler import SettlementReconciler, TxRecord\n\n"
                "def test_reconciler_dedup_and_fee():\n"
                "    for i in range(260):\n"
                "        print(f'2026-12-20T10:00:{i%60:02d}Z INFO [settlement-audit] batch_chunk={i:04d} status=VERIFIED checksum=0x{i*9973:08x} payload=audit_trace_ok')\n"
                "    rec = SettlementReconciler()\n"
                "    rows = [\n"
                "        TxRecord('TX-1', Decimal('100.00'), Decimal('0.025')),\n"
                "        TxRecord('TX-1', Decimal('100.00'), Decimal('0.025')),  # duplicate webhook retry\n"
                "        TxRecord('TX-2', Decimal('200.00'), Decimal('0.01')),\n"
                "    ]\n"
                "    net = rec.compute_net_payout(rows)\n"
                "    assert net == Decimal('295.50'), f'AssertionError: expected 295.50 got {net}'\n"
            ),
        },
    },
    "java__multi_module_ledger_25files_005": {
        "language": "java",
        "difficulty": "hard",
        "problem_statement": (
            "In this multi-package Java ledger project, the transfer verification suite fails with noisy batch logs.\n"
            "Locate LedgerTransferService, fix the overdraft check and atomic rollback when destination account is frozen, "
            "and verify `javac -d out $(find src -name '*.java') && java -cp out com.ledger.LedgerTransferTest` passes."
        ),
        "verify_command": "javac -d out src/com/ledger/Account.java src/com/ledger/LedgerTransferService.java src/com/ledger/LedgerTransferTest.java && java -cp out com.ledger.LedgerTransferTest",
        "extra_java_modules": 20,
        "files": {
            "src/com/ledger/Account.java": (
                "package com.ledger;\n\n"
                "public class Account {\n"
                "    private final String id;\n"
                "    private long balanceCents;\n"
                "    private final boolean frozen;\n\n"
                "    public Account(String id, long balanceCents, boolean frozen) {\n"
                "        this.id = id;\n"
                "        this.balanceCents = balanceCents;\n"
                "        this.frozen = frozen;\n"
                "    }\n\n"
                "    public String getId() { return id; }\n"
                "    public long getBalanceCents() { return balanceCents; }\n"
                "    public boolean isFrozen() { return frozen; }\n"
                "    public void debit(long cents) { this.balanceCents -= cents; }\n"
                "    public void credit(long cents) { this.balanceCents += cents; }\n"
                "}\n"
            ),
            "src/com/ledger/LedgerTransferService.java": (
                "package com.ledger;\n\n"
                "public class LedgerTransferService {\n"
                "    public boolean transfer(Account from, Account to, long amountCents) {\n"
                "        if (amountCents <= 0) return false;\n"
                "        // BUG 1: debits source BEFORE checking if destination is frozen or balance sufficient\n"
                "        from.debit(amountCents);\n"
                "        if (to.isFrozen()) {\n"
                "            return false;\n"
                "        }\n"
                "        if (from.getBalanceCents() < 0) {\n"
                "            return false;\n"
                "        }\n"
                "        to.credit(amountCents);\n"
                "        return true;\n"
                "    }\n"
                "}\n"
            ),
            "src/com/ledger/LedgerTransferTest.java": (
                "package com.ledger;\n\n"
                "public class LedgerTransferTest {\n"
                "    private static void assertEq(long expected, long actual, String msg) {\n"
                "        if (expected != actual) throw new AssertionError(msg + \" expected=\" + expected + \" actual=\" + actual);\n"
                "    }\n"
                "    public static void main(String[] args) {\n"
                "        for (int i = 0; i < 240; i++) {\n"
                "            System.out.println(\"2026-12-20 10:00:00 INFO [ledger-engine] replay_journal_seq=\" + i + \" partition=3 status=OK digest=0x\" + Integer.toHexString(i * 7919));\n"
                "        }\n"
                "        LedgerTransferService svc = new LedgerTransferService();\n"
                "        Account alice = new Account(\"A1\", 1000, false);\n"
                "        Account frozenBob = new Account(\"B1\", 500, true);\n"
                "        boolean okFrozen = svc.transfer(alice, frozenBob, 400);\n"
                "        if (okFrozen) throw new AssertionError(\"Transfer to frozen account must fail\");\n"
                "        assertEq(1000, alice.getBalanceCents(), \"Alice balance must NOT change when destination is frozen\");\n"
                "        Account carol = new Account(\"C1\", 200, false);\n"
                "        boolean okOverdraft = svc.transfer(alice, carol, 5000);\n"
                "        if (okOverdraft) throw new AssertionError(\"Overdraft must fail\");\n"
                "        assertEq(1000, alice.getBalanceCents(), \"Alice balance must NOT change on overdraft\");\n"
                "        boolean okValid = svc.transfer(alice, carol, 300);\n"
                "        if (!okValid) throw new AssertionError(\"Valid transfer must succeed\");\n"
                "        assertEq(700, alice.getBalanceCents(), \"Alice after valid transfer\");\n"
                "        assertEq(500, carol.getBalanceCents(), \"Carol after valid transfer\");\n"
                "        System.out.println(\"ALL LEDGER JAVA TESTS PASSED\");\n"
                "    }\n"
                "}\n"
            ),
        },
    },
    "py__blind_symptom_noisy_pipeline_006": {
        "language": "python",
        "difficulty": "hard",
        "problem_statement": (
            "Production CI is failing on `python -m pytest -s -v` with a checksum mismatch error in the data pipeline, "
            "but the bug report does NOT specify which module is broken. "
            "Run the test suite to diagnose the failure, locate the broken implementation across the 30+ modules, fix it, "
            "and verify `python -m pytest -s -v` passes."
        ),
        "verify_command": "python -m pytest -q",
        "extra_python_modules": 28,
        "files": {
            "services/__init__.py": "",
            "services/pipeline/__init__.py": "",
            "services/pipeline/normalizer.py": (
                "def normalize_record(row: dict[str, str]) -> str:\n"
                "    # BUG: forgets to strip whitespace and sorts keys in reverse instead of ascending\n"
                "    parts = [f'{k}={v}' for k, v in sorted(row.items(), reverse=True)]\n"
                "    return '&'.join(parts)\n"
            ),
            "services/pipeline/signer.py": (
                "import hashlib\n"
                "from services.pipeline.normalizer import normalize_record\n\n"
                "def sign_payload(row: dict[str, str], secret: str) -> str:\n"
                "    canonical = normalize_record(row)\n"
                "    return hashlib.sha256(f'{canonical}|{secret}'.encode('utf-8')).hexdigest()\n"
            ),
            "tests/test_pipeline_signature.py": (
                "import hashlib\n"
                "from services.pipeline.signer import sign_payload\n\n"
                "def test_canonical_signature_strips_and_sorts_ascending():\n"
                "    for i in range(180):\n"
                "        print(f'2026-12-20T11:00:{i%60:02d}Z INFO [pipeline-ingest] worker={i%8} shard={i:04d} event=PRECHECK_OK latency_ms={12+(i%7)} bytes=4096')\n"
                "    payload = {'b': ' 2 ', 'a': '1 '}\n"
                "    got = sign_payload(payload, 'sec')\n"
                "    expected = hashlib.sha256(b'a=1&b=2|sec').hexdigest()\n"
                "    for i in range(180):\n"
                "        print(f'2026-12-20T11:01:{i%60:02d}Z INFO [pipeline-flush] batch={i:04d} metric_flush=OK queue_depth=0')\n"
                "    assert got == expected, f'AssertionError: canonical digest mismatch: expected sha256(a=1&b=2|sec)={expected[:12]} got={got[:12]}'\n"
            ),
        },
    },
}

SYSTEM_PROMPT = """\
You are a software engineering agent running in a local repository directory on Windows/Linux.
Use concise shell commands (prefer python one-liners or standard tools that work cross-platform) to inspect files, apply minimal accurate fixes, and run the verification test command.
When ALL tests pass, immediately finish by running:
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\
"""

INSTANCE_PROMPT = """\
Resolve the following issue in the current working directory:

<task>
{{ task }}
</task>\
"""


def _materialize_fixture(instance_id: str, target_dir: Path) -> None:
    spec = LIVE_FIXTURES[instance_id]
    for rel_path, content in spec["files"].items():
        full = target_dir / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8")
    for idx in range(int(spec.get("extra_python_modules", 0))):
        mod_file = target_dir / "services" / f"domain_{idx:02d}" / f"handler_{idx:02d}.py"
        mod_file.parent.mkdir(parents=True, exist_ok=True)
        mod_file.write_text(
            f"class DomainHandler{idx:02d}:\n"
            f"    def process(self, payload: dict) -> dict:\n"
            f"        return {{'handler': {idx}, 'ok': True, **payload}}\n",
            encoding="utf-8",
        )
    for idx in range(int(spec.get("extra_java_modules", 0))):
        jfile = target_dir / "src" / "com" / "ledger" / f"aux{idx:02d}" / f"AuxService{idx:02d}.java"
        jfile.parent.mkdir(parents=True, exist_ok=True)
        jfile.write_text(
            f"package com.ledger.aux{idx:02d};\n\n"
            f"public class AuxService{idx:02d} {{\n"
            f"    public String status() {{ return \"OK_{idx:02d}\"; }}\n"
            f"}}\n",
            encoding="utf-8",
        )


def _extract_usage_from_messages(messages: list[dict[str, Any]]) -> tuple[int, int, int]:
    prompt_t, comp_t, cached_t = 0, 0, 0
    for msg in messages:
        resp = msg.get("extra", {}).get("response")
        if not isinstance(resp, dict):
            continue
        usage = resp.get("usage")
        if not isinstance(usage, dict):
            continue
        prompt_t += int(usage.get("prompt_tokens") or 0)
        comp_t += int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        if isinstance(details, dict):
            cached_t += int(details.get("cached_tokens") or 0)
    return prompt_t, comp_t, cached_t


def build_live_tasks() -> list[EvalTask]:
    tasks: list[EvalTask] = []
    for instance_id, spec in LIVE_FIXTURES.items():
        tasks.append(
            EvalTask(
                instance_id=instance_id,
                language=spec["language"],
                problem_statement=spec["problem_statement"],
                verify_command=spec["verify_command"],
                difficulty=spec["difficulty"],
            )
        )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live DeepSeek ablation benchmark for PatchCraft.")
    parser.add_argument("--output-dir", default="docs/eval_runs/deepseek_live", help="Output directory for report")
    parser.add_argument("--max-steps", type=int, default=15, help="Max steps per task")
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["v0_baseline", "v1_context", "v2_codebase_guard", "v3_full"],
        help="Profiles to compare",
    )
    args = parser.parse_args()

    env_file = Path(__file__).resolve().parents[3] / ".env"
    if env_file.is_file():
        dotenv.load_dotenv(env_file, override=False)

    if not os.getenv("DEEPSEEK_API_KEY"):
        raise SystemExit(f"DEEPSEEK_API_KEY missing in {env_file}")

    import litellm
    from minisweagent.models.litellm_model import LitellmModel

    litellm.suppress_debug_info = True

    model_name = os.getenv("PATCHCRAFT_PRIMARY_MODEL") or os.getenv("FORGE_PRIMARY_MODEL") or "deepseek/deepseek-chat"
    api_base = os.getenv("DEEPSEEK_API_BASE") or "https://api.deepseek.com"
    venv_scripts = str(Path(__file__).resolve().parents[3] / ".venv" / "Scripts")

    all_profiles = {
        "v0_baseline": AblationProfile(
            name="v0_baseline",
            description="Upstream mini-swe-agent DefaultAgent (full history, no PatchCraft upgrades)",
            use_upstream_baseline=True,
        ),
        "v1_context": AblationProfile(
            name="v1_context",
            description="+ Output Externalization & KV-Cache Hierarchical Compaction",
            enable_output_externalization=True,
            enable_hierarchical_context=True,
        ),
        "v2_codebase_guard": AblationProfile(
            name="v2_codebase_guard",
            description="+ Adaptive PageRank RepoMap & Doom Loop Detector",
            enable_output_externalization=True,
            enable_hierarchical_context=True,
            enable_repo_map=True,
            enable_doom_loop_detection=True,
        ),
        "v3_full": AblationProfile(
            name="v3_full",
            description="+ Read-Only Exploration Subagent & MCP Progressive Tool Search",
            enable_output_externalization=True,
            enable_hierarchical_context=True,
            enable_repo_map=True,
            enable_doom_loop_detection=True,
            enable_subagent=True,
            enable_mcp_tool_search=True,
        ),
    }
    selected_profiles = [all_profiles[name] for name in args.profiles]
    tasks = build_live_tasks()

    def execute_live(profile: AblationProfile, task: EvalTask) -> TaskEvalResult:
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"pc_{profile.name}_{task.instance_id}_") as tmp_dir:
            work_dir = Path(tmp_dir)
            _materialize_fixture(task.instance_id, work_dir)
            run_env_vars = {"PATH": f"{venv_scripts}{os.pathsep}{os.environ.get('PATH', '')}"}
            env = LocalWorkspaceEnvironment(cwd=str(work_dir), timeout=30, env=run_env_vars)

            model = LitellmModel(
                model_name=model_name,
                context_window=64_000,
                cost_tracking="ignore_errors",
                model_kwargs={"api_base": api_base, "temperature": 0.0},
            )

            exit_status = "Unknown"
            steps = 0
            cost = 0.0
            prompt_t = comp_t = cached_t = 0
            ext_count = compact_count = doom_count = 0

            if profile.use_upstream_baseline:
                agent = DefaultAgent(
                    model=model,
                    env=env,
                    system_template=SYSTEM_PROMPT,
                    instance_template=INSTANCE_PROMPT,
                    step_limit=args.max_steps,
                    cost_limit=1.0,
                    context={"context_class": "full"},
                )
                out = agent.run(task.problem_statement)
                exit_status = str(out.get("exit_status", "Unknown"))
                steps = agent.n_calls
                cost = float(agent.cost)
                prompt_t, comp_t, cached_t = _extract_usage_from_messages(agent.messages)
            else:
                run_meta_dir = Path(args.output_dir) / "traces" / f"{profile.name}__{task.instance_id}"
                store = LocalFileCheckpointStore(run_meta_dir / "checkpoints")
                with JsonlEventSink(run_meta_dir / "events.jsonl") as sink:
                    agent = PatchCraftAgent(
                        model=model,
                        env=env,
                        event_sink=sink,
                        checkpoint_store=store,
                        task_id=f"{profile.name}_{task.instance_id}",
                        system_template=SYSTEM_PROMPT,
                        instance_template=INSTANCE_PROMPT,
                        step_limit=args.max_steps,
                        cost_limit=1.0,
                        enable_repo_map=profile.enable_repo_map,
                        repo_root_for_map=str(work_dir),
                        repo_map=RepoMapConfig(max_tokens=1500, min_files_for_map=6),
                        enable_output_externalization=profile.enable_output_externalization,
                        externalizer=ExternalizerConfig(max_chars=3500, max_lines=100),
                        enable_doom_loop_detection=profile.enable_doom_loop_detection,
                        enable_subagent=profile.enable_subagent,
                        context=(
                            {
                                "context_class": "patchcraft.context.hierarchical.HierarchicalContextManager",
                                "threshold": 0.65,
                                "keep_recent_turns": 3,
                            }
                            if profile.enable_hierarchical_context
                            else {"context_class": "full"}
                        ),
                    )
                    out = agent.run(task.problem_statement)
                    exit_status = str(out.get("exit_status", "Unknown"))
                    steps = agent.n_calls
                    cost = float(agent.cost)
                    prompt_t = agent.metrics.prompt_tokens
                    comp_t = agent.metrics.completion_tokens
                    cached_t = agent.metrics.cached_tokens
                    if prompt_t == 0:
                        prompt_t, comp_t, cached_t = _extract_usage_from_messages(agent.messages)
                    ext_count = len(agent.externalized_outputs)
                    compact_count = agent.metrics.compaction_count
                    doom_count = agent.metrics.doom_loop_triggers

            # Deterministic post-run verification
            verify = subprocess.run(
                task.verify_command,
                shell=True,
                cwd=str(work_dir),
                env={**os.environ, **run_env_vars},
                capture_output=True,
                text=True,
                timeout=30,
            )
            resolved = verify.returncode == 0
            return TaskEvalResult(
                profile_name=profile.name,
                instance_id=task.instance_id,
                language=task.language,
                resolved=resolved,
                exit_status=exit_status,
                steps=steps,
                prompt_tokens=prompt_t,
                completion_tokens=comp_t,
                cached_tokens=cached_t,
                cost_usd=cost,
                duration_sec=round(time.perf_counter() - started, 2),
                externalized_count=ext_count,
                compaction_count=compact_count,
                doom_loop_triggers=doom_count,
                error_message="" if resolved else (verify.stdout + "\n" + verify.stderr)[-400:],
            )

    runner = AblationEvalRunner(task_executor=execute_live, max_workers=1)
    summaries, _ = runner.run_study(tasks=tasks, profiles=selected_profiles, output_dir=args.output_dir)
    for s in summaries:
        print(
            f"[{s.profile_name}] resolved={s.resolved_tasks}/{s.total_tasks} ({s.resolve_rate*100:.1f}%) "
            f"avg_steps={s.avg_steps} avg_tokens={s.avg_total_tokens:.0f} cache_hit={s.avg_cache_hit_rate*100:.1f}%"
        )
    print(f"Full report saved to: {Path(args.output_dir) / 'ablation_report.md'}")


if __name__ == "__main__":
    main()
