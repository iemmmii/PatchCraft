"""Shared Spring Boot 3.3.5 Dual-Proxy Multi-Transaction Order Cancellation benchmark repository (Wave 2.5; F53/F54).

Upgrades over Wave 2.3 fixture per WAVE2_REVIEW_AND_WAVE2_5_PLAN §5:
1. Two genuine Spring-managed AOP @Transactional proxy beans (`podACancelService` & `podBCancelService`)
   verified via `AopUtils.isAopProxy(...)` and `podAService != podBService` (no raw `new OrderCancelService`).
2. Strict concurrency barrier: NEVER swallows `InterruptedException`/`BrokenBarrierException`/`TimeoutException`;
   records arrival timestamps and fails the round if real concurrent contention was not formed.
3. 16-request concurrent same-order race, 16-request shared-SKU concurrent restock sum, duplicate cancel,
   already-shipped rejection, and dual-proxy rollback injection verified in fresh `REQUIRES_NEW` transactions (F53).
4. Switchable real MySQL 8 profile (`application-mysql.properties` + `mysql-connector-j`) logging real database
   version, transaction isolation level, connection identity, and fresh-transaction final state (F54).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

SEQ_TEST_CMD = "mvn -o -q test -Dtest=OrderCancelSequentialTest"
DUAL_PROXY_TEST_CMD = "mvn -o -q test -Dtest=OrderCancelDualProxyConcurrencyTest"
ALL_TESTS_CMD = "mvn -o -q test"


def resolve_mvn_exe() -> Path:
    found = shutil.which("mvn.cmd") or shutil.which("mvn")
    if found:
        return Path(found)
    fallback = Path(r"D:\apache-maven-3.8.8\bin\mvn.cmd")
    if fallback.is_file():
        return fallback
    raise FileNotFoundError("Maven executable not found in PATH or D:\\apache-maven-3.8.8\\bin\\mvn.cmd")


def ensure_mvn_on_path() -> Path:
    mvn_exe = resolve_mvn_exe()
    mvn_dir = str(mvn_exe.parent)
    if mvn_dir.lower() not in os.environ.get("PATH", "").lower():
        os.environ["PATH"] = f"{mvn_dir}{os.pathsep}{os.environ.get('PATH', '')}"
    os.environ.setdefault("MAVEN_OPTS", "-Xmx256m -Djava.net.preferIPv4Stack=true")
    return mvn_exe


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout.strip()


def create_spring_dual_proxy_commerce_repo(repo_dir: Path) -> str:
    """Create and commit the clean buggy Spring Boot 3.3.5 dual-proxy multi-tx commerce repo; return base_commit."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    main_java = repo_dir / "src" / "main" / "java" / "com" / "commerce"
    test_java = repo_dir / "src" / "test" / "java" / "com" / "commerce"
    res_dir = repo_dir / "src" / "main" / "resources"
    for d in (
        main_java / "config",
        main_java / "model",
        main_java / "repo",
        main_java / "service",
        test_java,
        res_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    (repo_dir / ".gitignore").write_text("target/\n*.class\n*.log\n.idea/\n", encoding="utf-8")

    (repo_dir / "pom.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>
    <parent>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-parent</artifactId>
        <version>3.3.5</version>
        <relativePath/>
    </parent>
    <groupId>com.commerce</groupId>
    <artifactId>order-cancel-dualproxy</artifactId>
    <version>0.1.0</version>
    <properties>
        <java.version>17</java.version>
    </properties>
    <dependencies>
        <dependency>
            <groupId>org.springframework.boot</groupId>
            <artifactId>spring-boot-starter-data-jpa</artifactId>
        </dependency>
        <dependency>
            <groupId>com.h2database</groupId>
            <artifactId>h2</artifactId>
            <scope>runtime</scope>
        </dependency>
        <dependency>
            <groupId>com.mysql</groupId>
            <artifactId>mysql-connector-j</artifactId>
            <scope>runtime</scope>
        </dependency>
        <dependency>
            <groupId>org.springframework.boot</groupId>
            <artifactId>spring-boot-starter-test</artifactId>
            <scope>test</scope>
        </dependency>
    </dependencies>
    <build>
        <plugins>
            <plugin>
                <groupId>org.apache.maven.plugins</groupId>
                <artifactId>maven-surefire-plugin</artifactId>
                <configuration>
                    <forkCount>0</forkCount>
                </configuration>
            </plugin>
        </plugins>
    </build>
</project>
""",
        encoding="utf-8",
    )

    (res_dir / "application.properties").write_text(
        """spring.datasource.url=jdbc:h2:mem:commerce_dualproxy;MODE=MySQL;DB_CLOSE_DELAY=-1;LOCK_TIMEOUT=10000
spring.datasource.driver-class-name=org.h2.Driver
spring.datasource.username=sa
spring.datasource.password=
spring.datasource.hikari.maximum-pool-size=24
spring.jpa.hibernate.ddl-auto=create-drop
spring.jpa.open-in-view=false
logging.level.root=WARN
""",
        encoding="utf-8",
    )

    # Switchable real MySQL 8 profile (-Dspring.profiles.active=mysql) for F54
    (res_dir / "application-mysql.properties").write_text(
        """spring.datasource.url=${MYSQL_JDBC_URL:jdbc:mysql://127.0.0.1:3306/commerce_test?useSSL=false&allowPublicKeyRetrieval=true&serverTimezone=UTC}
spring.datasource.driver-class-name=com.mysql.cj.jdbc.Driver
spring.datasource.username=${MYSQL_USER:root}
spring.datasource.password=${MYSQL_PASSWORD:root}
spring.datasource.hikari.maximum-pool-size=24
spring.jpa.hibernate.ddl-auto=create-drop
spring.jpa.open-in-view=false
spring.jpa.properties.hibernate.dialect=org.hibernate.dialect.MySQLDialect
logging.level.root=WARN
""",
        encoding="utf-8",
    )

    (main_java / "CommerceApplication.java").write_text(
        """package com.commerce;

import org.springframework.boot.autoconfigure.SpringBootApplication;

@SpringBootApplication
public class CommerceApplication {
}
""",
        encoding="utf-8",
    )

    (main_java / "model" / "OrderEntity.java").write_text(
        """package com.commerce.model;

import jakarta.persistence.*;

@Entity
@Table(name = "orders")
public class OrderEntity {
    public enum Status { PAID, CANCELLED, SHIPPED }

    @Id
    @Column(name = "order_id", length = 64)
    private String orderId;

    @Column(name = "sku", nullable = false, length = 64)
    private String sku;

    @Column(name = "quantity", nullable = false)
    private int quantity;

    @Enumerated(EnumType.STRING)
    @Column(name = "status", nullable = false, length = 32)
    private Status status;

    @Column(name = "cancel_count", nullable = false)
    private int cancelCount = 0;

    protected OrderEntity() {}

    public OrderEntity(String orderId, String sku, int quantity, Status status) {
        this.orderId = orderId;
        this.sku = sku;
        this.quantity = quantity;
        this.status = status;
        this.cancelCount = 0;
    }

    public String getOrderId() { return orderId; }
    public String getSku() { return sku; }
    public int getQuantity() { return quantity; }
    public Status getStatus() { return status; }
    public void setStatus(Status status) { this.status = status; }
    public int getCancelCount() { return cancelCount; }
    public void setCancelCount(int cancelCount) { this.cancelCount = cancelCount; }
}
""",
        encoding="utf-8",
    )

    (main_java / "model" / "InventoryEntity.java").write_text(
        """package com.commerce.model;

import jakarta.persistence.*;

@Entity
@Table(name = "inventory")
public class InventoryEntity {
    @Id
    @Column(name = "sku", length = 64)
    private String sku;

    @Column(name = "available_qty", nullable = false)
    private int availableQty;

    protected InventoryEntity() {}

    public InventoryEntity(String sku, int availableQty) {
        this.sku = sku;
        this.availableQty = availableQty;
    }

    public String getSku() { return sku; }
    public int getAvailableQty() { return availableQty; }
    public void setAvailableQty(int availableQty) { this.availableQty = availableQty; }
}
""",
        encoding="utf-8",
    )

    (main_java / "repo" / "OrderRepository.java").write_text(
        """package com.commerce.repo;

import com.commerce.model.OrderEntity;
import org.springframework.data.jpa.repository.JpaRepository;

public interface OrderRepository extends JpaRepository<OrderEntity, String> {
}
""",
        encoding="utf-8",
    )

    (main_java / "repo" / "InventoryRepository.java").write_text(
        """package com.commerce.repo;

import com.commerce.model.InventoryEntity;
import org.springframework.data.jpa.repository.JpaRepository;

public interface InventoryRepository extends JpaRepository<InventoryEntity, String> {
}
""",
        encoding="utf-8",
    )

    (main_java / "config" / "DualPodServiceConfig.java").write_text(
        """package com.commerce.config;

import com.commerce.repo.InventoryRepository;
import com.commerce.repo.OrderRepository;
import com.commerce.service.OrderCancelService;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.context.annotation.Primary;

/**
 * Registers two distinct Spring-managed OrderCancelService beans (simulating two independent
 * application pods sharing the same database) so BOTH instances receive full Spring AOP
 * @Transactional proxy interception while NOT sharing any instance-local lock state (F53).
 */
@Configuration
public class DualPodServiceConfig {

    @Bean("podACancelService")
    @Primary
    public OrderCancelService podACancelService(OrderRepository orderRepo, InventoryRepository inventoryRepo) {
        return new OrderCancelService(orderRepo, inventoryRepo);
    }

    @Bean("podBCancelService")
    public OrderCancelService podBCancelService(OrderRepository orderRepo, InventoryRepository inventoryRepo) {
        return new OrderCancelService(orderRepo, inventoryRepo);
    }
}
""",
        encoding="utf-8",
    )

    (main_java / "service" / "OrderCancelService.java").write_text(
        """package com.commerce.service;

import com.commerce.model.InventoryEntity;
import com.commerce.model.OrderEntity;
import com.commerce.repo.InventoryRepository;
import com.commerce.repo.OrderRepository;

/**
 * Order cancellation business service.
 * BUGS:
 * 1. Lacks transactional atomicity: persists CANCELLED status before checking/restocking inventory,
 *    leaving order CANCELLED even when inventory restock fails!
 * 2. Lacks cross-instance / multi-transaction concurrency control: concurrent cancellations across
 *    independent Spring service instances and database transactions can both observe PAID and restock
 *    inventory multiple times, and concurrent restocks on a shared SKU lose updates.
 */
public class OrderCancelService {
    private final OrderRepository orderRepo;
    private final InventoryRepository inventoryRepo;

    public OrderCancelService(OrderRepository orderRepo, InventoryRepository inventoryRepo) {
        this.orderRepo = orderRepo;
        this.inventoryRepo = inventoryRepo;
    }

    public boolean cancelOrder(String orderId) {
        return cancelOrderWithHook(orderId, null);
    }

    public boolean cancelOrderWithHook(String orderId, Runnable afterReadHook) {
        OrderEntity order = orderRepo.findById(orderId)
                .orElseThrow(() -> new IllegalArgumentException("Unknown order: " + orderId));
        if (order.getStatus() == OrderEntity.Status.SHIPPED) {
            throw new IllegalStateException("Cannot cancel shipped order: " + orderId);
        }
        if (order.getStatus() == OrderEntity.Status.CANCELLED) {
            return false;
        }
        if (afterReadHook != null) {
            afterReadHook.run();
        }
        order.setStatus(OrderEntity.Status.CANCELLED);
        order.setCancelCount(order.getCancelCount() + 1);
        orderRepo.saveAndFlush(order);

        InventoryEntity inv = inventoryRepo.findById(order.getSku())
                .orElseThrow(() -> new IllegalArgumentException("Unknown SKU: " + order.getSku()));
        inv.setAvailableQty(inv.getAvailableQty() + order.getQuantity());
        inventoryRepo.saveAndFlush(inv);
        return true;
    }
}
""",
        encoding="utf-8",
    )

    (test_java / "OrderCancelSequentialTest.java").write_text(
        """package com.commerce;

import com.commerce.model.InventoryEntity;
import com.commerce.model.OrderEntity;
import com.commerce.repo.InventoryRepository;
import com.commerce.repo.OrderRepository;
import com.commerce.service.OrderCancelService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.TransactionDefinition;
import org.springframework.transaction.support.TransactionTemplate;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@SpringBootTest(classes = CommerceApplication.class)
class OrderCancelSequentialTest {

    @Autowired @Qualifier("podACancelService") private OrderCancelService podAService;
    @Autowired @Qualifier("podBCancelService") private OrderCancelService podBService;
    @Autowired private OrderRepository orderRepo;
    @Autowired private InventoryRepository inventoryRepo;
    @Autowired private PlatformTransactionManager txManager;

    private TransactionTemplate freshReadTx;

    @BeforeEach
    void setup() {
        freshReadTx = new TransactionTemplate(txManager);
        freshReadTx.setPropagationBehavior(TransactionDefinition.PROPAGATION_REQUIRES_NEW);
        freshReadTx.setReadOnly(true);
        orderRepo.deleteAll();
        inventoryRepo.deleteAll();
    }

    @Test
    void sequentialCancelIdempotencyAndShippedGuard() {
        inventoryRepo.saveAndFlush(new InventoryEntity("SKU-1", 10));
        orderRepo.saveAndFlush(new OrderEntity("ORD-1", "SKU-1", 4, OrderEntity.Status.PAID));
        orderRepo.saveAndFlush(new OrderEntity("ORD-SHIP", "SKU-1", 3, OrderEntity.Status.SHIPPED));

        assertThat(podAService.cancelOrder("ORD-1")).isTrue();
        assertThat(podBService.cancelOrder("ORD-1")).isFalse();
        assertThat(inventoryRepo.findById("SKU-1").orElseThrow().getAvailableQty()).isEqualTo(14);
        assertThat(orderRepo.findById("ORD-1").orElseThrow().getCancelCount()).isEqualTo(1);

        assertThatThrownBy(() -> podAService.cancelOrder("ORD-SHIP"))
                .isInstanceOf(IllegalStateException.class);
        assertThatThrownBy(() -> podBService.cancelOrder("ORD-SHIP"))
                .isInstanceOf(IllegalStateException.class);
        assertThat(inventoryRepo.findById("SKU-1").orElseThrow().getAvailableQty()).isEqualTo(14);
        assertThat(orderRepo.findById("ORD-SHIP").orElseThrow().getStatus()).isEqualTo(OrderEntity.Status.SHIPPED);
    }

    @Test
    void missingSkuRestockFailureRollsBackOrderStatusOnBothProxiesInFreshTransaction() {
        orderRepo.saveAndFlush(new OrderEntity("ORD-BAD-A", "SKU-MISSING", 5, OrderEntity.Status.PAID));
        orderRepo.saveAndFlush(new OrderEntity("ORD-BAD-B", "SKU-MISSING", 6, OrderEntity.Status.PAID));

        assertThatThrownBy(() -> podAService.cancelOrder("ORD-BAD-A"))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> podBService.cancelOrder("ORD-BAD-B"))
                .isInstanceOf(IllegalArgumentException.class);

        OrderEntity persistedA = freshReadTx.execute(s -> orderRepo.findById("ORD-BAD-A").orElseThrow());
        OrderEntity persistedB = freshReadTx.execute(s -> orderRepo.findById("ORD-BAD-B").orElseThrow());
        assertThat(persistedA.getStatus()).isEqualTo(OrderEntity.Status.PAID);
        assertThat(persistedA.getCancelCount()).isEqualTo(0);
        assertThat(persistedB.getStatus()).isEqualTo(OrderEntity.Status.PAID);
        assertThat(persistedB.getCancelCount()).isEqualTo(0);
    }
}
""",
        encoding="utf-8",
    )

    (test_java / "OrderCancelDualProxyConcurrencyTest.java").write_text(
        """package com.commerce;

import com.commerce.model.InventoryEntity;
import com.commerce.model.OrderEntity;
import com.commerce.repo.InventoryRepository;
import com.commerce.repo.OrderRepository;
import com.commerce.service.OrderCancelService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.aop.support.AopUtils;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.TransactionDefinition;
import org.springframework.transaction.support.TransactionTemplate;

import javax.sql.DataSource;
import java.sql.Connection;
import java.sql.DatabaseMetaData;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicReference;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

/**
 * Wave 2.5 F53/F54 strict dual-Spring-proxy concurrency & rollback acceptance suite:
 * - Verifies BOTH podACancelService and podBCancelService are distinct Spring AOP proxies.
 * - Fails explicitly if the concurrency barrier fails to synchronize participants (never swallows barrier errors).
 * - Exercises 16 concurrent threads on the same order AND 16 concurrent distinct orders on a shared SKU,
 *   plus dual-proxy rollback consistency checked via fresh REQUIRES_NEW transactions.
 */
@SpringBootTest(classes = CommerceApplication.class)
class OrderCancelDualProxyConcurrencyTest {

    @Autowired @Qualifier("podACancelService") private OrderCancelService podAService;
    @Autowired @Qualifier("podBCancelService") private OrderCancelService podBService;
    @Autowired private OrderRepository orderRepo;
    @Autowired private InventoryRepository inventoryRepo;
    @Autowired private PlatformTransactionManager txManager;
    @Autowired private DataSource dataSource;

    private TransactionTemplate freshReadTx;

    @BeforeEach
    void setup() throws Exception {
        freshReadTx = new TransactionTemplate(txManager);
        freshReadTx.setPropagationBehavior(TransactionDefinition.PROPAGATION_REQUIRES_NEW);
        freshReadTx.setReadOnly(true);
        orderRepo.deleteAll();
        inventoryRepo.deleteAll();
        try (Connection c = dataSource.getConnection()) {
            DatabaseMetaData md = c.getMetaData();
            System.out.printf("[F53/F54 DB] product=%s version=%s isolation=%d url=%s%n",
                    md.getDatabaseProductName(), md.getDatabaseProductVersion(),
                    c.getTransactionIsolation(), md.getURL());
        }
    }

    @Test
    void bothPodsMustBeDistinctSpringTransactionalProxiesAndRollBackConsistently() {
        assertThat(podAService).isNotSameAs(podBService);
        assertThat(AopUtils.isAopProxy(podAService))
                .as("podACancelService must be a Spring AOP proxy (@Transactional on service methods)")
                .isTrue();
        assertThat(AopUtils.isAopProxy(podBService))
                .as("podBCancelService must be a Spring AOP proxy (@Transactional on service methods)")
                .isTrue();

        orderRepo.saveAndFlush(new OrderEntity("ORD-RB-A", "SKU-NONE", 7, OrderEntity.Status.PAID));
        orderRepo.saveAndFlush(new OrderEntity("ORD-RB-B", "SKU-NONE", 8, OrderEntity.Status.PAID));

        assertThatThrownBy(() -> podAService.cancelOrderWithHook("ORD-RB-A", null))
                .isInstanceOf(IllegalArgumentException.class);
        assertThatThrownBy(() -> podBService.cancelOrderWithHook("ORD-RB-B", null))
                .isInstanceOf(IllegalArgumentException.class);

        OrderEntity a = freshReadTx.execute(s -> orderRepo.findById("ORD-RB-A").orElseThrow());
        OrderEntity b = freshReadTx.execute(s -> orderRepo.findById("ORD-RB-B").orElseThrow());
        assertThat(a.getStatus()).isEqualTo(OrderEntity.Status.PAID);
        assertThat(a.getCancelCount()).isEqualTo(0);
        assertThat(b.getStatus()).isEqualTo(OrderEntity.Status.PAID);
        assertThat(b.getCancelCount()).isEqualTo(0);
    }

    @Test
    void sixteenConcurrentDualProxyRequestsOnSameOrderRestockExactlyOnceWithStrictBarrier() throws Exception {
        final int threads = 16;
        for (int round = 0; round < 3; round++) {
            String sku = "SKU-DP-RACE-" + round;
            String oid = "ORD-DP-RACE-" + round;
            inventoryRepo.saveAndFlush(new InventoryEntity(sku, 20));
            orderRepo.saveAndFlush(new OrderEntity(oid, sku, 4, OrderEntity.Status.PAID));

            CountDownLatch startGate = new CountDownLatch(1);
            CyclicBarrier hookBarrier = new CyclicBarrier(threads);
            AtomicReference<Throwable> syncFailure = new AtomicReference<>(null);
            long[] arrivals = new long[threads];
            ExecutorService pool = Executors.newFixedThreadPool(threads);
            try {
                List<Future<Boolean>> futures = new ArrayList<>(threads);
                for (int i = 0; i < threads; i++) {
                    final int idx = i;
                    final OrderCancelService svc = (i % 2 == 0) ? podAService : podBService;
                    futures.add(pool.submit(() -> {
                        if (!startGate.await(5, TimeUnit.SECONDS)) {
                            syncFailure.compareAndSet(null, new TimeoutException("startGate timeout for worker " + idx));
                            throw new IllegalStateException("startGate timeout");
                        }
                        Runnable strictHook = () -> {
                            arrivals[idx] = System.nanoTime();
                            try {
                                hookBarrier.await(5, TimeUnit.SECONDS);
                            } catch (Exception ex) {
                                syncFailure.compareAndSet(null, ex);
                                throw new RuntimeException("Strict concurrency barrier failed in round", ex);
                            }
                        };
                        return svc.cancelOrderWithHook(oid, strictHook);
                    }));
                }
                startGate.countDown();

                int winners = 0;
                for (Future<Boolean> f : futures) {
                    if (Boolean.TRUE.equals(f.get(20, TimeUnit.SECONDS))) {
                        winners++;
                    }
                }
                assertThat(syncFailure.get())
                        .as("Round %d: concurrency barrier MUST achieve real synchronization without exceptions", round)
                        .isNull();
                assertThat(winners)
                        .as("Round %d: across 16 concurrent dual-proxy requests, exactly 1 may win", round)
                        .isEqualTo(1);

                InventoryEntity finalInv = freshReadTx.execute(s -> inventoryRepo.findById(sku).orElseThrow());
                OrderEntity finalOrd = freshReadTx.execute(s -> orderRepo.findById(oid).orElseThrow());
                assertThat(finalInv.getAvailableQty())
                        .as("Round %d: inventory for %s must restock ONCE (20 + 4 = 24)", round, sku)
                        .isEqualTo(24);
                assertThat(finalOrd.getStatus()).isEqualTo(OrderEntity.Status.CANCELLED);
                assertThat(finalOrd.getCancelCount()).isEqualTo(1);
            } finally {
                pool.shutdownNow();
            }
        }
    }

    @Test
    void sixteenConcurrentDistinctOrdersOnSharedSkuPreserveExactInventorySum() throws Exception {
        final int n = 16;
        inventoryRepo.saveAndFlush(new InventoryEntity("SKU-SHARED-16", 100));
        for (int i = 0; i < n; i++) {
            orderRepo.saveAndFlush(new OrderEntity("ORD-SH-" + i, "SKU-SHARED-16", 3, OrderEntity.Status.PAID));
        }

        CyclicBarrier startBarrier = new CyclicBarrier(n);
        AtomicReference<Throwable> syncFailure = new AtomicReference<>(null);
        ExecutorService pool = Executors.newFixedThreadPool(n);
        try {
            List<Future<Boolean>> futures = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                final String oid = "ORD-SH-" + i;
                final OrderCancelService svc = (i % 2 == 0) ? podAService : podBService;
                futures.add(pool.submit(() -> {
                    try {
                        startBarrier.await(5, TimeUnit.SECONDS);
                    } catch (Exception ex) {
                        syncFailure.compareAndSet(null, ex);
                        throw new RuntimeException("Shared-SKU start barrier failed", ex);
                    }
                    return svc.cancelOrder(oid);
                }));
            }
            int cancelled = 0;
            for (Future<Boolean> f : futures) {
                if (Boolean.TRUE.equals(f.get(20, TimeUnit.SECONDS))) {
                    cancelled++;
                }
            }
            assertThat(syncFailure.get()).isNull();
            assertThat(cancelled).isEqualTo(n);
            InventoryEntity finalInv = freshReadTx.execute(s -> inventoryRepo.findById("SKU-SHARED-16").orElseThrow());
            assertThat(finalInv.getAvailableQty())
                    .as("All 16 distinct orders (qty 3 each) must restock atomically without lost updates (100 + 48 = 148)")
                    .isEqualTo(100 + n * 3);
        } finally {
            pool.shutdownNow();
        }
    }
}
""",
        encoding="utf-8",
    )

    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "wave25@patchcraft.dev")
    _git(repo_dir, "config", "user.name", "PatchCraft Wave 2.5")
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-m", "chore: initial buggy Spring Boot 3.3.5 dual-proxy order cancel repository")
    return _git(repo_dir, "rev-parse", "HEAD")
