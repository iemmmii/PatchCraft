# LLM Proxy 透明代理契约 (`PatchCraft` -> `CraftRuntime`)

项目一（Python）与项目二（Java）在模型调用层通过 **OpenAI-Compatible HTTP Proxy** 解耦：

- **本地独立 / Eval 模式**：`PatchCraft` 的 `base_url` 直接指向厂商端点（DeepSeek / OpenAI / Anthropic 兼容网关等）。
- **云端托管模式**：`PatchCraft` 仅将 `base_url` 切换为 `http://<craft-runtime>/v1`，无需在 Python 侧实现多厂商降级、租户限流或预算统计。

## 1. 端点规范

- `POST /v1/chat/completions`（支持 `stream: true/false`）

## 2. 透传请求头（Python 侧按需注入）

| Header | 必填 | 示例值 | Java 网关用途 |
| :--- | :---: | :--- | :--- |
| `Authorization` | 是 | `Bearer <scoped-token>` | 校验租户与任务归属权限 |
| `X-Task-Id` | 是 | `task_20261220_0001` | 累加单任务 Token 与成本，超预算时直接返回 `402` 熔断 |
| `X-Tenant-Id` | 是 | `user_1001` | Redis 令牌桶限流与租户账单统计 |
| `X-Agent-Role` | 否 | `planner` / `executor` / `subagent` / `compressor` | 分级路由策略（如 `compressor` / `subagent` 路由至低成本快模型） |
| `X-Step-Count` | 否 | `12` | OpenTelemetry Trace Span 属性关联 |
| `traceparent` | 否 | W3C Trace Context | 串联 Python Worker 与 Java 网关分布式链路 |

## 3. 错误码约定

| HTTP Status | 语义 | `PatchCraft` 侧行为 |
| :---: | :--- | :--- |
| `402 Payment Required` | 单任务或租户 Token/费用预算耗尽 | 立即保存 Checkpoint 并终止任务（`TASK_FAILED`, reason=`BUDGET_EXCEEDED`） |
| `429 Too Many Requests` | 租户限流（Java 网关已做过内部退避/降级后仍受限） | 按 `Retry-After` 退避重试 |
| `503 Service Unavailable` | 主备模型均熔断不可用 | 保存 Checkpoint 供后续断点续传 |
