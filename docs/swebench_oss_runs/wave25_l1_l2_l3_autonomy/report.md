# Wave 2.5B — L1 / L2 / L3 Autonomous Prompt Ablation & F51–F52 Replay Report

- **Measured At**: `2027-01-02T15:24:35.938904+00:00`
- **Model**: `deepseek/deepseek-chat` (temperature `0.0`, identical base commit, budget, and dual-proxy acceptance suite)
- **Fixture**: Spring Boot 3.3.5 + Spring Data JPA + 2 Spring AOP `@Transactional` proxies (`podACancelService`, `podBCancelService`) + 16-thread strict barrier + fresh-tx rollback assertions

| Level | Information Given | Verified Pass | Steps | KV-Cache | Cost ($) | Wall (s) | Workspace Revs | Feedback Events | Replan Transitions | Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `L1_detailed` | Files + JPQL + @Transactional instructions | **PASS** | 21 | 93.3% | $0.004872 | 97.17s | 4 | 1 | 1 | First-Pass Success |
| `L2_root_cause_only` | Root-cause hint only (no code/SQL) | **PASS** | 24 | 93.7% | $0.007012 | 134.7s | 8 | 4 | 4 | Autonomous Recovery (F51/F52) |
| `L3_business_evidence_only` | Business invariants & test command ONLY (zero hints) | **PASS** | 22 | 92.6% | $0.005450 | 139.24s | 4 | 1 | 1 | Autonomous First-Pass Success (F51) |

## `L1_detailed` Causal Trace (`L1_detailed_trace.json`, `L1_detailed.patch`)
- **Patch SHA-256**: `bc97d2ea8b8c058c683ce34c6be4737cd0f34b3b24755009493bcb088d3a0a9a` (`+65/-14`, files: `src/main/java/com/commerce/repo/InventoryRepository.java, src/main/java/com/commerce/repo/OrderRepository.java, src/main/java/com/commerce/service/OrderCancelService.java`, test edits: `0`)
- **Clean-Base Replay**: `pre_seq=1`, `pre_dual=1` -> `post_seq=0`, `post_dual=0`
  - Transition #1: `TARGET_PASSED_RUN_REGRESSION` -> action=`RUN_REGRESSION` (rev `4` -> `4`, next_tool=`type src\main\java\com\commerce\repo\OrderRepository.java src\main\java\com\commerce\repo\InventoryRepository.java`, outcome_rc=`None`, resolved=`False`)

## `L2_root_cause_only` Causal Trace (`L2_root_cause_only_trace.json`, `L2_root_cause_only.patch`)
- **Patch SHA-256**: `38b3a10455327142b6b0c97d70766471a091901f52bb516cbfd32a62290d0cc3` (`+87/-13`, files: `src/main/java/com/commerce/repo/InventoryRepository.java, src/main/java/com/commerce/repo/OrderRepository.java, src/main/java/com/commerce/service/OrderCancelService.java`, test edits: `0`)
- **Clean-Base Replay**: `pre_seq=1`, `pre_dual=1` -> `post_seq=0`, `post_dual=0`
  - Transition #1: `TARGET_PASSED_RUN_REGRESSION` -> action=`RUN_REGRESSION` (rev `4` -> `None`, next_tool=``, outcome_rc=`None`, resolved=`False`)
  - Transition #2: `CONCURRENCY_REQUIREMENT_UNMET` -> action=`TRY_ALTERNATIVE` (rev `4` -> `7`, next_tool=`patchcraft-edit {"path":"src/main/java/com/commerce/repo/OrderRepository.java","old_str":"import com.commerce.model.OrderEntity;\nimport jakarta.persistence.Loc`, outcome_rc=`0`, resolved=`True`)
  - Transition #3: `TARGET_PASSED_RUN_REGRESSION` -> action=`RUN_REGRESSION` (rev `7` -> `8`, next_tool=`type src\main\java\com\commerce\service\OrderCancelService.java`, outcome_rc=`0`, resolved=`True`)
  - Transition #4: `TARGET_PASSED_RUN_REGRESSION` -> action=`RUN_REGRESSION` (rev `8` -> `None`, next_tool=``, outcome_rc=`None`, resolved=`False`)

## `L3_business_evidence_only` Causal Trace (`L3_business_evidence_only_trace.json`, `L3_business_evidence_only.patch`)
- **Patch SHA-256**: `2be1b9ff57cefa20f2a78227da76285ad3411be62d124a2811df9367fa8e18c4` (`+69/-14`, files: `src/main/java/com/commerce/repo/InventoryRepository.java, src/main/java/com/commerce/repo/OrderRepository.java, src/main/java/com/commerce/service/OrderCancelService.java`, test edits: `0`)
- **Clean-Base Replay**: `pre_seq=1`, `pre_dual=1` -> `post_seq=0`, `post_dual=0`
  - Transition #1: `TARGET_PASSED_RUN_REGRESSION` -> action=`RUN_REGRESSION` (rev `4` -> `4`, next_tool=`type src\main\java\com\commerce\service\OrderCancelService.java`, outcome_rc=`None`, resolved=`False`)
