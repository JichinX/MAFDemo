# MAF Collaboration Studio

一个基于 Microsoft Agent Framework 1.26 的对话驱动多智能体 Demo，重点展示：

- 由主管 Agent 根据群聊内容动态选择下一位发言者
- 需求分析师、架构师、工程师、审查员共享上下文协作
- 工程师通过 Monty CodeAct 执行受限 Python
- 代码执行前由用户审批，工作流暂停后可恢复
- FastAPI SSE 实时推送 Agent 消息、轮次和审批状态
- 通过 DeepSeek 的 OpenAI 兼容端点驱动模型

## 运行

```bash
cp .env.example .env
# 默认从项目根目录的 deepseek_api_key 文件读取密钥
uv sync
uv run uvicorn main:app --reload
```

打开 <http://127.0.0.1:8000>。

当前默认配置：

- Endpoint：`https://api.deepseek.com`
- Model：`deepseek-flash`
- Key 文件：`deepseek_api_key`
- 思考模式：默认关闭（`reasoning_effort=none`），避免思考模式与工具续轮的 `reasoning_content` 兼容问题

应用使用 `OpenAIChatCompletionClient` 连接 DeepSeek 的 OpenAI Chat Completions 兼容端点。密钥文件优先于环境变量；只有文件缺失或为空时才使用 `DEEPSEEK_API_KEY` 回退。密钥不写入 `.env` 或日志。

## 架构

```text
Browser
  |  POST /api/chat/stream (SSE)
  v
FastAPI / ChatService
  |
  v
MAF GroupChatBuilder
  |-- Coordinator Agent: 动态调度与最终答复
  |-- Product Agent
  |-- Architect Agent
  |-- Engineer Agent -> MontyCodeActProvider -> execute_code
  `-- Reviewer Agent
```

每个浏览器会话拥有独立的 MAF Workflow 实例。由于 Agent 会维护会话历史和待审批请求，不能把一个 Workflow 实例直接共享给多个用户。

## 沙箱边界

当前默认后端是 Monty：

- 不需要 Docker
- 支持 macOS、Linux 和 Windows
- 运行的是受限 Python 子集
- 默认拒绝网络、宿主机文件和子进程访问
- 不提供 `pip`、任意第三方包或系统 shell
- 不是硬件隔离虚拟机，不应作为不可信公网代码的最终安全边界

`SANDBOX_REQUIRE_APPROVAL=true` 时，每次 `execute_code` 都会产生工作流审批事件。批准后通过 `/api/chat/resume` 恢复同一个 Workflow。

生产环境可根据部署平台替换为 Hyperlight 或 Azure 容器应用动态会话。执行工具和群聊编排保持解耦，替换沙箱不需要修改角色定义。

## 验证

```bash
uv run pytest
```

测试覆盖工作流构建、四个群聊参与者、Monty 代码执行、宿主机文件访问拒绝以及 HTTP 接口。

项目同时包含一套基于 MAF 内置评估组件的智能体测评：

```bash
uv run python -m evals
uv run python -m evals.live --repetitions 3
```

评估覆盖最终答复、工具调用参数、五角色轨迹、审批决策和每个 Agent 的输出，并通过 `evaluate_workflow` 给出逐 Agent 分解结果。默认阈值为 100%，报告输出到 `evals/reports/latest.json`。详细说明见 `evals/README.md`。

实时评测使用 `deepseek_api_key` 中的真实 Key，覆盖一致性、结构化输出、工具调用、动态多角色路由和安全边界，并输出到 `evals/reports/live-latest.json`。

## 配置

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DEEPSEEK_API_KEY` | 无 | 文件缺失时的 Key 回退 |
| `DEEPSEEK_API_KEY_FILE` | `deepseek_api_key` | 从文件读取 Key |
| `DEEPSEEK_MODEL` | `deepseek-flash` | DeepSeek 模型名 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容端点 |
| `DEEPSEEK_REASONING_EFFORT` | `none` | 可选 `none/low/high/max` |
| `SANDBOX_REQUIRE_APPROVAL` | `true` | 是否在每次代码执行前审批 |
| `GROUP_CHAT_MAX_ROUNDS` | `10` | 群聊最大调度轮次 |

