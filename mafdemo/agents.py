"""Agent definitions and the MAF group-chat workflow."""

from __future__ import annotations

from typing import Any, cast

from agent_framework import Agent, BaseChatClient, Workflow
from agent_framework.monty import MontyCodeActProvider
from agent_framework.openai import OpenAIChatCompletionClient
from agent_framework.orchestrations import GroupChatBuilder

from mafdemo.deepseek import message_preparer, response_parser
from mafdemo.settings import Settings

ROLE_LABELS = {
    "coordinator": "项目主管",
    "product": "需求分析师",
    "architect": "架构师",
    "engineer": "工程师",
    "reviewer": "审查员",
}

ROLE_DESCRIPTIONS = {
    "coordinator": "根据群聊进展决定下一位发言者，并在信息充分后给出最终答复。",
    "product": "澄清目标、用户价值、验收标准和约束。",
    "architect": "提出技术方案、模块边界、数据流和关键风险。",
    "engineer": "完成实现与验证，可在 Monty 隔离运行时中执行受限 Python。",
    "reviewer": "检查正确性、安全性、遗漏和可验证性。",
}


def create_chat_client(
    settings: Settings,
    *,
    client: BaseChatClient | None = None,
) -> BaseChatClient:
    """Create the model client once and share it across the agent team."""
    if client is not None:
        return client
    if not settings.api_key:
        raise RuntimeError("DeepSeek API key is not configured.")

    kwargs: dict[str, Any] = {
        "model": settings.model,
        "api_key": settings.api_key,
    }
    if settings.base_url:
        kwargs["base_url"] = settings.base_url
    if settings.provider == "deepseek":
        kwargs["response_parser"] = response_parser
        kwargs["message_preparer"] = message_preparer
    return OpenAIChatCompletionClient(**kwargs)


def build_group_chat(
    settings: Settings,
    *,
    client: BaseChatClient | None = None,
) -> Workflow:
    """Build a manager-directed group chat with a Monty-backed engineer."""
    chat_client = create_chat_client(settings, client=client)

    codeact = MontyCodeActProvider(
        approval_mode=settings.sandbox_approval,
        resource_limits={
            "max_feed_duration_secs": 10.0,
            "max_turn_duration_secs": 2.0,
            "max_memory": 64_000_000,
            "max_recursion_depth": 200,
            "max_suspensions": 20,
        },
    )
    model_options: dict[str, Any] = {
        "reasoning_effort": settings.reasoning_effort,
        "temperature": 0.2,
    }
    coordinator_options: dict[str, Any] = {
        **model_options,
        "temperature": 0.1,
        "max_tokens": 4096,
    }

    product = Agent(
        client=chat_client,
        name="product",
        description=ROLE_DESCRIPTIONS["product"],
        instructions=(
            "你是需求分析师，正在参与一个实时群聊。你的职责是把模糊目标转成清晰的用户价值、"
            "约束和可验收结果。优先补充其他角色遗漏的信息，不要重复已经达成共识的内容。"
            "用简洁中文发言，并在需求已经足够清楚时明确说“需求可进入方案阶段”。"
        ),
        default_options=cast(Any, model_options),
    )

    architect = Agent(
        client=chat_client,
        name="architect",
        description=ROLE_DESCRIPTIONS["architect"],
        instructions=(
            "你是软件架构师，正在参与一个实时群聊。基于当前对话提出最小可行架构，说明模块边界、"
            "数据流、失败方式和安全边界。不要为演示引入不必要的分布式组件。"
            "如果方案已经足以实施，明确说“设计可进入实现阶段”。"
        ),
        default_options=cast(Any, model_options),
    )

    engineer = Agent(
        client=chat_client,
        name="engineer",
        description=ROLE_DESCRIPTIONS["engineer"],
        instructions=(
            "你是工程师，正在参与一个实时群聊。根据需求与架构给出可运行实现，并主动验证关键假设。"
            "遇到计算、数据处理或可执行逻辑时，优先调用 execute_code 在 Monty 受限运行时中验证，"
            "不要声称执行了实际未执行的操作。Monty 不支持 pip、系统命令、网络或宿主机文件访问；"
            "需要这些能力时，明确说明应通过受控 Host Tool 扩展。"
            "执行后报告关键代码思路、实际输出和仍存在的限制。"
        ),
        context_providers=[codeact],
        default_options=cast(Any, model_options),
    )

    reviewer = Agent(
        client=chat_client,
        name="reviewer",
        description=ROLE_DESCRIPTIONS["reviewer"],
        instructions=(
            "你是独立审查员，正在参与一个实时群聊。检查方案与实现是否正确、安全、可验证，"
            "特别关注沙箱边界、失败处理和未经验证的结论。只指出有实际影响的问题。"
            "没有阻断问题时明确说“审查通过”，否则给出必须修复的项目。"
        ),
        default_options=cast(Any, model_options),
    )

    coordinator = Agent(
        client=chat_client,
        name="coordinator",
        description=ROLE_DESCRIPTIONS["coordinator"],
        instructions=(
            "你是项目主管和群聊协调器。根据最新对话选择唯一最合适的下一位发言者，"
            "不要让同一角色无意义地重复发言。通常顺序是 product、architect、engineer、reviewer，"
            "但应根据对话动态调整。只有当任务已形成可交付结论、且审查员没有阻断问题时才终止。"
            "final_message 只能总结群聊中实际发生的发言和工具结果，不得声称未实际调用的角色、"
            "未实际执行的工具或未实际发生的审查。简单任务通常让 engineer 和 reviewer 各发言一次后结束；"
            "明确要求全部角色时，四名参与者都实际发言一次后应立即终止，不得重复点名。"
            "始终返回合法 JSON。终止时用 final_message 给出面向用户的完整中文答复，"
            "包含结论、关键实现和风险，并控制在 600 字以内。"
        ),
        default_options=cast(Any, coordinator_options),
    )

    participants: list[Any] = [product, architect, engineer, reviewer]
    return GroupChatBuilder(
        name="MAF Collaboration Studio",
        participants=participants,
        orchestrator_agent=coordinator,
        max_rounds=settings.max_rounds,
        intermediate_output_from="all",
    ).build()

