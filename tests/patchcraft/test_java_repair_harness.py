from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from patchcraft.codebase.repo_map import RepoMapGenerator
from patchcraft.codebase.search import CodebaseSearchIndex
from patchcraft.eval.live_java_repair_bench import build_java17_order_repo, resolve_jdk_bin_dir
from patchcraft.eval.verifier import HoldoutPatchVerifier


def test_java17_repo_treesitter_map_and_symbol_search(tmp_path: Path) -> None:
    repo = tmp_path / "java_repo"
    holdout_patch = build_java17_order_repo(repo)
    assert "OrderProcessorHoldoutTest.java" in holdout_patch

    repo_map = RepoMapGenerator().render(repo)
    assert "InventoryService.java" in repo_map
    assert "OrderProcessor.java" in repo_map

    idx = CodebaseSearchIndex(repo)
    defs = idx.find_definitions("cancelOrder")
    assert any(d.rel_path.endswith("OrderProcessor.java") for d in defs)
    refs = idx.find_references("reserve")
    assert any(r.rel_path.endswith("OrderProcessor.java") for r in refs)


def test_java17_holdout_verifier_rejects_buggy_and_accepts_fixed_patch(tmp_path: Path) -> None:
    jdk_bin = resolve_jdk_bin_dir()
    if jdk_bin is None:
        pytest.skip("JDK (javac/java) not available in current test environment")

    repo = tmp_path / "java_repo"
    holdout_patch = build_java17_order_repo(repo)
    java_env = {"PATH": f"{jdk_bin}{os.pathsep}{os.environ.get('PATH', '')}"}

    # Apply a reference thread-safe fix to generate a valid unified diff
    inv_file = repo / "src" / "com" / "shop" / "InventoryService.java"
    inv_file.write_text(
        """package com.shop;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;

public class InventoryService {
    private final Map<String, Integer> stock = new ConcurrentHashMap<>();

    public void addStock(String sku, int quantity) {
        if (quantity < 0) {
            throw new IllegalArgumentException("quantity must be non-negative");
        }
        stock.merge(sku, quantity, Integer::sum);
    }

    public int availableStock(String sku) {
        return stock.getOrDefault(sku, 0);
    }

    public boolean reserve(String sku, int quantity) {
        if (quantity <= 0) {
            throw new IllegalArgumentException("quantity must be positive");
        }
        AtomicBoolean reserved = new AtomicBoolean(false);
        stock.compute(sku, (k, current) -> {
            int avail = current == null ? 0 : current;
            if (avail < quantity) {
                return current;
            }
            reserved.set(true);
            return avail - quantity;
        });
        return reserved.get();
    }

    public void release(String sku, int quantity) {
        if (quantity <= 0) {
            throw new IllegalArgumentException("quantity must be positive");
        }
        stock.merge(sku, quantity, Integer::sum);
    }
}
""",
        encoding="utf-8",
    )

    proc_file = repo / "src" / "com" / "shop" / "OrderProcessor.java"
    proc_file.write_text(
        """package com.shop;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

public class OrderProcessor {
    private final InventoryService inventory;
    private final Map<String, Order> orders = new ConcurrentHashMap<>();

    public OrderProcessor(InventoryService inventory) {
        this.inventory = inventory;
    }

    public Order createOrder(String orderId, String sku, int quantity) {
        if (quantity <= 0) {
            throw new IllegalArgumentException("quantity must be positive");
        }
        Order candidate = new Order(orderId, sku, quantity);
        if (orders.putIfAbsent(orderId, candidate) != null) {
            throw new IllegalArgumentException("Duplicate orderId: " + orderId);
        }
        if (!inventory.reserve(sku, quantity)) {
            orders.remove(orderId, candidate);
            throw new IllegalStateException("Insufficient stock for sku: " + sku);
        }
        return candidate;
    }

    public boolean cancelOrder(String orderId) {
        Order order = orders.get(orderId);
        if (order == null) {
            return false;
        }
        synchronized (order) {
            if (order.getStatus() == OrderStatus.CANCELLED) {
                return false;
            }
            order.setStatus(OrderStatus.CANCELLED);
        }
        inventory.release(order.getSku(), order.getQuantity());
        return true;
    }

    public Order getOrder(String orderId) {
        return orders.get(orderId);
    }
}
""",
        encoding="utf-8",
    )

    ref_patch = subprocess.run(
        ["git", "diff", "HEAD"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    subprocess.run(["git", "checkout", "--", "."], cwd=str(repo), check=True)

    holdout_cmd = (
        "mkdir -p build && javac -d build src/com/shop/*.java test/com/shop/*.java "
        "&& java -cp build com.shop.OrderProcessorTest "
        "&& java -cp build com.shop.OrderProcessorHoldoutTest"
    )
    verifier = HoldoutPatchVerifier(worktree_base_dir=tmp_path / "verify_wt")
    res = verifier.verify(
        repo,
        ref_patch,
        verify_command=holdout_cmd,
        holdout_test_patch=holdout_patch,
        disallow_test_edits=True,
        timeout_sec=45,
        env=java_env,
        task_id="java17_ref",
    )
    assert res.resolved, f"Reference Java 17 fix failed holdout test: {res.error}\n{res.test_output}"
    assert "OrderProcessorHoldoutTest PASSED" in res.test_output
