# Python × Java 跨语言通信契约 (`contracts/`)

`PatchCraft`（Python 执行面）与 `CraftRuntime`（Java 控制面）通过以下 **5 份稳定契约** 完全解耦，确保项目一既可独立本地运行/评测，也可无缝接入项目二的分布式运行时底座。

| 文件 | 方向 / 用途 | 传输介质 |
| :--- | :--- | :--- |
| [task_command.schema.json](./task_command.schema.json) | Java -> Python：任务派发（`START` / `RESUME` / `CANCEL`） | Redis Stream (`agent:commands`) / RocketMQ |
| [agent_event.schema.json](./agent_event.schema.json) | Python -> Java：单调递增不可变事件流（用于 Event Sourcing 与 SSE 续传） | 本地 `events.jsonl` / Redis Stream (`agent:events:{task_id}`) |
| [checkpoint_state.schema.json](./checkpoint_state.schema.json) | 双向：纯 JSON 可序列化 Agent 快照（断点续传 / HITL 挂起恢复 / Time-Travel 分叉） | 本地 JSON 文件 / MySQL + OSS |
| [verification_report.schema.json](./verification_report.schema.json) | Python -> Java：版本化结构验证报告（基线复现、目标/回归退出码、隔离模式与补丁摘要绑定） | HTTP Artifacts API / `verification.json` |
| [llm_proxy_contract.md](./llm_proxy_contract.md) | Python -> Java：OpenAI-Compatible LLM 代理网关路由、限流与预算透传规范 | HTTP/HTTPS |
