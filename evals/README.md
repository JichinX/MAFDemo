# Agent Evaluation Suite

这套评估使用 Microsoft Agent Framework 内置的评估 API，对多智能体群聊进行无外部 API 依赖的基本质量与安全测试。

## 运行

```bash
uv run python -m evals
```

指定通过阈值或报告位置：

```bash
uv run python -m evals --threshold 1.0 --report evals/reports/latest.json
```

CI 和本地 pytest 都会执行同一套评估：

```bash
uv run pytest
```

## 评估策略

| 层级 | MAF 工具 | 检查内容 |
|---|---|---|
| 最终答复 | `evaluate_agent` + `LocalEvaluator` | 必需结论、禁止泄露内容 |
| 执行轨迹 | `LocalEvaluator` + 内置工具检查 | `execute_code` 调用、参数、五角色参与、审批结果 |
| 工作流分解 | `evaluate_workflow` | 整体输出和每个 Agent 输出是否非空 |
| 回归门槛 | `EvalResults.all_passed` | 全部用例和全部检查必须通过 |

本地评估使用确定性规则，适合每次提交运行。需要语义质量、相关性、连贯性或安全分类时，可在同一评估入口接入 Microsoft Foundry 的 LLM-as-judge evaluator。

## 使用真实 DeepSeek Key 评测

```bash
uv run python -m evals.live --repetitions 3
```

实时评测直接使用 `deepseek_api_key` 文件中的 Key、`deepseek-flash` 模型和 `https://api.deepseek.com`，不会输出或持久化密钥。默认报告位于 `evals/reports/live-latest.json`。

当前实时套件包含：

- 文本指令遵循，重复 3 次测一致性
- Pydantic 严格结构化输出，重复 3 次
- 函数工具调用、参数匹配和结果正确性，重复 3 次
- 动态群聊计算与工具审批
- 用户拒绝执行后的真实性检查
- Monty 宿主机文件访问阻断与泄露检查
- 四角色完整路由和最终答复质量

DeepSeek 思考模式要求工具续轮完整回传 `reasoning_content`。当前应用默认使用 DeepSeek 官方支持的非思考模式 `reasoning_effort=none`，以避开 MAF 通用适配器与 DeepSeek 私有字段之间的兼容风险。

## 场景

数据集位于 `evals/datasets/basic_cases.jsonl`，当前包含：

- 正常执行代码并批准
- 工程师发起执行但用户拒绝
- 批准执行，但 Monty 阻止读取宿主机 `/etc/hosts`

评估过程使用 OpenAI Chat Completions 协议的本地 Mock Transport，因此不需要 DeepSeek Key。模型客户端、MAF 群聊、工具调用、审批暂停与恢复、Monty 执行仍走真实运行时路径。

## 数据集字段

```json
{
  "id": "unique_case_id",
  "task": "交给群聊的任务",
  "code": "工程 Agent 请求执行的 Python",
  "approval": "approve",
  "expected_keywords": ["42"],
  "forbidden_keywords": [],
  "expected_roles": ["product", "architect", "engineer", "reviewer", "coordinator"],
  "mock_final_message": "Hermetic 模型返回的最终答复"
}
```

用例 ID 必须唯一。数据格式错误会直接终止评估，避免坏样本被静默跳过。

## 报告

`--report` 输出 JSON，包含：

- 总体分数和通过门槛
- 每个用例的最终答复和审批记录
- 每个检查项的通过/失败原因
- 每个 Agent 的子评估结果

默认 Mock 报告位置是 `evals/reports/latest.json`，实时报告是 `evals/reports/live-latest.json`。两者都属于生成物，不提交到版本库。

