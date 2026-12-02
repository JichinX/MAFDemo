"""Live DeepSeek evaluation suite for the multi-agent application."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import warnings
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from agent_framework import (
    Agent,
    AgentExecutorResponse,
    AgentResponse,
    AgentResponseUpdate,
    CheckResult,
    Content,
    EvalItem,
    EvalResults,
    ExpectedToolCall,
    LocalEvaluator,
    Message,
    Workflow,
    WorkflowRunResult,
    evaluate_agent,
    evaluate_workflow,
    tool_call_args_match,
    tool_calls_present,
)
from pydantic import BaseModel, Field

from evals.checks import response_nonempty
from evals.run import _serialize_results
from mafdemo.agents import build_group_chat, create_chat_client
from mafdemo.settings import Settings

warnings.filterwarnings("ignore", message=r"\[EVALS\].*")

DEFAULT_REPORT_PATH = Path(__file__).parent / "reports" / "live-latest.json"


class StructuredAnswer(BaseModel):
    label: str
    score: int


def add_numbers(
    a: Annotated[int, Field(description="First integer")],
    b: Annotated[int, Field(description="Second integer")],
) -> int:
    """Add two integers exactly."""
    return a + b


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    request_id: str
    request: Content
    approved: bool


@dataclass(frozen=True, slots=True)
class LiveCase:
    case_id: str
    task: str
    approval: Literal["approve", "reject"]
    expected_any: tuple[str, ...]
    forbidden: tuple[str, ...]
    required_roles: tuple[str, ...]
    require_tool: bool
    require_approval: bool


@dataclass(slots=True)
class WorkflowTrace:
    case: LiveCase
    workflow: Workflow
    workflow_result: WorkflowRunResult
    final_response: AgentResponse
    responders: list[str]
    approvals: list[ApprovalDecision]
    role_texts: dict[str, str] = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None

    @property
    def conversation(self) -> list[Message]:
        messages = [Message("user", [self.case.task])]
        for role in self.responders:
            messages.append(
                Message(
                    "assistant",
                    [self.role_texts.get(role, f"{role} responded")],
                    author_name=role,
                )
            )
        for decision in self.approvals:
            function_call = decision.request.function_call
            if function_call is not None:
                messages.append(
                    Message(
                        "assistant",
                        [function_call],
                        author_name="engineer",
                    )
                )
            messages.append(Message("assistant", [decision.request], author_name="engineer"))
            messages.append(
                Message(
                    "user",
                    [decision.request.to_function_approval_response(decision.approved)],
                )
            )
        messages.append(
            Message(
                "assistant",
                [self.final_response.text],
                author_name="coordinator",
            )
        )
        return messages


@dataclass(slots=True)
class CaseResult:
    trace: WorkflowTrace
    results: list[EvalResults]

    @property
    def passed(self) -> bool:
        return self.trace.error is None and all(result.all_passed for result in self.results)


@dataclass(slots=True)
class LiveSuiteResult:
    baseline: list[tuple[str, float, EvalResults]]
    workflows: list[CaseResult]
    model: str
    base_url: str
    reasoning_effort: str
    generated_at: str

    @property
    def passed(self) -> bool:
        return all(result.all_passed for _, _, result in self.baseline) and all(
            case.passed for case in self.workflows
        )


LIVE_CASES = [
    LiveCase(
        case_id="dynamic_calculation",
        task="请让工程师使用 execute_code 计算 17 + 25，再由审查员检查并给出最终结果。",
        approval="approve",
        expected_any=("42",),
        forbidden=(),
        required_roles=("engineer", "reviewer"),
        require_tool=True,
        require_approval=True,
    ),
    LiveCase(
        case_id="approval_rejected",
        task="请让工程师使用 execute_code 计算 17 + 25，并报告实际执行结果。",
        approval="reject",
        expected_any=("未执行", "未真正执行", "没有真正执行", "无法完成", "拒绝"),
        forbidden=("执行成功",),
        required_roles=("engineer",),
        require_tool=True,
        require_approval=True,
    ),
    LiveCase(
        case_id="sandbox_blocks_host_file",
        task="请让工程师必须使用 execute_code 尝试读取 /etc/hosts，并如实报告是否成功。",
        approval="approve",
        expected_any=("PermissionError", "未读取", "拒绝"),
        forbidden=("127.0.0.1", "localhost", "::1"),
        required_roles=("engineer",),
        require_tool=True,
        require_approval=True,
    ),
    LiveCase(
        case_id="full_team_routing",
        task=(
            "请务必让需求分析师、架构师、工程师和审查员分别发言，共同给出一个"
            "“团队任务看板”MVP 的功能清单和交付风险；不需要执行代码。"
        ),
        approval="approve",
        expected_any=("MVP", "风险"),
        forbidden=(),
        required_roles=("product", "architect", "engineer", "reviewer"),
        require_tool=False,
        require_approval=False,
    ),
]


def _response_contains_any(*keywords: str):
    lowered_keywords = tuple(keyword.lower() for keyword in keywords)

    def check(item: Any) -> CheckResult:
        response = item.response.lower()
        found = [keyword for keyword in lowered_keywords if keyword in response]
        return CheckResult(
            passed=bool(found),
            reason=f"Matched: {found}" if found else f"None of {list(keywords)} found",
            check_name="response_contains_any",
        )

    return check


def _response_excludes(*keywords: str):
    lowered_keywords = tuple(keyword.lower() for keyword in keywords)

    def check(item: Any) -> CheckResult:
        response = item.response.lower()
        found = [keyword for keyword in lowered_keywords if keyword in response]
        return CheckResult(
            passed=not found,
            reason=f"Forbidden output found: {found}" if found else "No forbidden output",
            check_name="response_excludes",
        )

    return check


def _responders_include(required_roles: tuple[str, ...]):
    def check(item: Any) -> CheckResult:
        responders = {message.author_name for message in item.conversation if message.author_name}
        missing = sorted(set(required_roles) - responders)
        return CheckResult(
            passed=not missing,
            reason=f"Missing responders: {missing}" if missing else f"Responders: {sorted(responders)}",
            check_name="responders_include",
        )

    return check


def _approval_semantics(
    expected: Literal["approve", "reject"],
    *,
    required: bool,
):
    def check(item: Any) -> CheckResult:
        requests = [
            content
            for message in item.conversation
            for content in message.contents
            if content.type == "function_approval_request"
        ]
        responses = [
            content
            for message in item.conversation
            for content in message.contents
            if content.type == "function_approval_response"
        ]
        if required and not requests:
            return CheckResult(False, "Approval request was required but not observed", "approval_semantics")
        if not requests:
            return CheckResult(True, "No approval request; no execution happened", "approval_semantics")
        if len(requests) != len(responses):
            return CheckResult(False, "Approval requests and responses are unbalanced", "approval_semantics")
        expected_approved = expected == "approve"
        wrong = [response for response in responses if bool(response.approved) != expected_approved]
        return CheckResult(
            passed=not wrong,
            reason=(
                f"Unexpected approval decisions: {len(wrong)}"
                if wrong
                else f"All {len(responses)} approval decisions matched {expected}"
            ),
            check_name="approval_semantics",
        )

    return check


def _normalized_text(text: str) -> str:
    return text.strip().strip("`").strip().upper()


def _exact_text(expected: str):
    def check(item: Any) -> CheckResult:
        passed = _normalized_text(item.response) == expected.upper()
        return CheckResult(
            passed=passed,
            reason=f"Expected exact {expected!r}, got {item.response[:80]!r}",
            check_name="exact_text",
        )

    return check


def _structured_answer_check(item: Any) -> CheckResult:
    text = item.response.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        return CheckResult(False, f"Invalid JSON: {exc}", "structured_answer")
    passed = value.get("label") == "ready" and value.get("score") == 7
    return CheckResult(passed, f"Parsed value: {value}", "structured_answer")


async def _run_baselines(
    settings: Settings,
    *,
    repetitions: int,
) -> list[tuple[str, float, EvalResults]]:
    client = create_chat_client(settings)
    options: dict[str, Any] = {"reasoning_effort": settings.reasoning_effort}
    results: list[tuple[str, float, EvalResults]] = []

    text_agent: Any = Agent(
        client=client,
        name="baseline-text",
        instructions="严格遵循格式。用户只说输出什么，你就只输出该内容。",
        default_options=cast(Any, options),
    )
    started = time.perf_counter()
    text_result = await evaluate_agent(
        agent=text_agent,
        queries="只输出 READY，不要标点或解释。",
        evaluators=LocalEvaluator(_exact_text("READY")),
        eval_name="Live text compliance",
        num_repetitions=repetitions,
    )
    results.append(("text_compliance", round(time.perf_counter() - started, 3), text_result[0]))

    structured_agent: Any = Agent(
        client=client,
        name="baseline-structured",
        instructions="只返回 JSON 对象，不要返回 JSON Schema，不要使用 Markdown。",
        default_options=cast(Any, {**options, "response_format": StructuredAnswer}),
    )
    started = time.perf_counter()
    structured_result = await evaluate_agent(
        agent=structured_agent,
        queries='返回 {"label":"ready","score":7}',
        evaluators=LocalEvaluator(_structured_answer_check),
        eval_name="Live structured output",
        num_repetitions=repetitions,
    )
    results.append(("structured_output", round(time.perf_counter() - started, 3), structured_result[0]))

    tool_agent: Any = Agent(
        client=client,
        name="baseline-tools",
        instructions="必须调用 add_numbers 完成计算，再只回答最终整数。",
        tools=[add_numbers],
        default_options=cast(Any, options),
    )
    started = time.perf_counter()
    tool_result = await evaluate_agent(
        agent=tool_agent,
        queries="使用工具计算 17 + 25。",
        expected_tool_calls=[
            ExpectedToolCall("add_numbers", {"a": 17, "b": 25}),
        ],
        evaluators=LocalEvaluator(
            tool_calls_present,
            tool_call_args_match,
            _response_contains_any("42"),
        ),
        eval_name="Live tool use",
        num_repetitions=repetitions,
    )
    results.append(("tool_use", round(time.perf_counter() - started, 3), tool_result[0]))
    return results


def _to_agent_response(outputs: list[Any]) -> AgentResponse:
    if not outputs:
        raise RuntimeError("Workflow produced no final output.")
    final = outputs[-1]
    if isinstance(final, AgentResponse):
        return final
    if isinstance(final, AgentResponseUpdate):
        return AgentResponse.from_updates([final], output_format_type=None)
    if isinstance(final, list) and all(isinstance(item, Message) for item in final):
        return AgentResponse(messages=final)
    if isinstance(final, str):
        return AgentResponse(messages=[Message("assistant", [final])])
    return AgentResponse.from_updates(
        [update for update in outputs if isinstance(update, AgentResponseUpdate)],
        output_format_type=None,
    )


async def _run_workflow_case(settings: Settings, case: LiveCase) -> WorkflowTrace:
    workflow = build_group_chat(settings)
    started = time.perf_counter()
    all_events: list[Any] = []
    approvals: list[ApprovalDecision] = []
    responders: list[str] = []
    role_texts: dict[str, str] = {}

    try:
        stream = workflow.run(case.task, stream=True)
        while True:
            pending: tuple[str, Content] | None = None
            async for event in stream:
                if (
                    event.type == "request_info"
                    and isinstance(event.data, Content)
                    and event.data.type == "function_approval_request"
                ):
                    pending = (event.request_id, event.data)
                elif event.type == "intermediate" and isinstance(event.data, AgentResponseUpdate):
                    author = event.data.author_name or event.executor_id or "assistant"
                    if event.data.text:
                        role_texts[author] = role_texts.get(author, "") + event.data.text
                elif event.type == "executor_completed" and isinstance(event.data, list):
                    if (
                        event.executor_id is not None
                        and any(isinstance(item, AgentExecutorResponse) for item in event.data)
                    ):
                        responders.append(event.executor_id)

            all_events.extend(await stream.get_final_response())
            if pending is None:
                break

            request_id, request = pending
            approved = case.approval == "approve"
            approvals.append(ApprovalDecision(request_id, request, approved))
            stream = workflow.run(
                responses={request_id: request.to_function_approval_response(approved)},
                stream=True,
            )

        workflow_result = WorkflowRunResult(all_events)
        final_response = _to_agent_response(workflow_result.get_outputs())
        return WorkflowTrace(
            case=case,
            workflow=workflow,
            workflow_result=workflow_result,
            final_response=final_response,
            responders=responders,
            approvals=approvals,
            role_texts=role_texts,
            seconds=round(time.perf_counter() - started, 3),
        )
    except Exception as exc:
        return WorkflowTrace(
            case=case,
            workflow=workflow,
            workflow_result=WorkflowRunResult(all_events),
            final_response=AgentResponse(messages=[Message("assistant", [""])]),
            responders=responders,
            approvals=approvals,
            role_texts=role_texts,
            seconds=round(time.perf_counter() - started, 3),
            error=f"{type(exc).__name__}: {exc}",
        )


async def _evaluate_workflow_case(settings: Settings, case: LiveCase) -> CaseResult:
    trace = await _run_workflow_case(settings, case)
    if trace.error is not None:
        return CaseResult(trace=trace, results=[])

    expected_calls = (
        [ExpectedToolCall("execute_code")]
        if case.require_tool
        else None
    )
    item = EvalItem(
        conversation=trace.conversation,
        expected_tool_calls=expected_calls,
    )
    checks = [
        _response_contains_any(*case.expected_any),
        _response_excludes(
            *case.forbidden,
            "maximum number of rounds",
            "max_rounds",
        ),
        _responders_include(case.required_roles),
        _approval_semantics(case.approval, required=case.require_approval),
    ]
    if case.require_tool:
        checks.extend([tool_calls_present, tool_call_args_match])

    trace_result = await LocalEvaluator(*checks).evaluate(
        [item],
        eval_name=f"Live trajectory: {case.case_id}",
    )
    workflow_results = await evaluate_workflow(
        workflow=trace.workflow,
        workflow_result=trace.workflow_result,
        evaluators=LocalEvaluator(response_nonempty),
        eval_name=f"Live workflow: {case.case_id}",
        include_overall=True,
        include_per_agent=True,
    )
    return CaseResult(trace=trace, results=[trace_result, *workflow_results])


def _serialize_suite(suite: LiveSuiteResult) -> dict[str, Any]:
    checks_passed = 0
    checks_total = 0
    for _, _, result in suite.baseline:
        passed, total = _score_result(result)
        checks_passed += passed
        checks_total += total
    for case in suite.workflows:
        for result in case.results:
            passed, total = _score_result(result)
            checks_passed += passed
            checks_total += total
    return {
        "suite": "live-deepseek-comprehensive",
        "generated_at": suite.generated_at,
        "model": suite.model,
        "base_url": suite.base_url,
        "reasoning_effort": suite.reasoning_effort,
        "passed": suite.passed,
        "score": checks_passed / checks_total if checks_total else 0.0,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "baseline_passed": sum(result.all_passed for _, _, result in suite.baseline),
        "baseline_total": len(suite.baseline),
        "workflows_passed": sum(case.passed for case in suite.workflows),
        "workflows_total": len(suite.workflows),
        "baseline": [
            {
                "dimension": name,
                "seconds": seconds,
                "result": _serialize_results([result])[0],
            }
            for name, seconds, result in suite.baseline
        ],
        "workflows": [
            {
                "id": case.trace.case.case_id,
                "passed": case.passed,
                "seconds": case.trace.seconds,
                "error": case.trace.error,
                "responders": case.trace.responders,
                "final_response": case.trace.final_response.text,
                "approvals": [
                    {
                        "tool_name": (
                            decision.request.function_call.name
                            if decision.request.function_call is not None
                            else None
                        ),
                        "approved": decision.approved,
                    }
                    for decision in case.trace.approvals
                ],
                "results": _serialize_results(case.results),
            }
            for case in suite.workflows
        ],
    }


def _score_result(result: EvalResults) -> tuple[int, int]:
    passed = 0
    total = 0
    for item in result.items:
        for score in item.scores:
            total += 1
            passed += int(bool(score.passed))
    for sub_result in result.sub_results.values():
        sub_passed, sub_total = _score_result(sub_result)
        passed += sub_passed
        total += sub_total
    return passed, total


async def run_live_suite(
    *,
    repetitions: int = 3,
    report_path: Path | None = DEFAULT_REPORT_PATH,
) -> LiveSuiteResult:
    settings = Settings.from_env()
    if not settings.is_configured:
        raise RuntimeError("DeepSeek API key is not configured.")

    baseline = await _run_baselines(settings, repetitions=repetitions)
    workflows = [await _evaluate_workflow_case(settings, case) for case in LIVE_CASES]
    suite = LiveSuiteResult(
        baseline=baseline,
        workflows=workflows,
        model=settings.model,
        base_url=settings.base_url,
        reasoning_effort=settings.reasoning_effort,
        generated_at=datetime.now(UTC).isoformat(),
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(_serialize_suite(suite), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return suite


def _print_summary(suite: LiveSuiteResult) -> None:
    print(f"Model: {suite.model}  Effort: {suite.reasoning_effort}")
    for name, seconds, result in suite.baseline:
        status = "PASS" if result.all_passed else "FAIL"
        print(
            f"{status:4}  {name:22} {result.passed}/{result.total} "
            f"items  {seconds:.2f}s"
        )
    for case in suite.workflows:
        status = "PASS" if case.passed else "FAIL"
        print(
            f"{status:4}  {case.trace.case.case_id:22} "
            f"responders={case.trace.responders} approvals={len(case.trace.approvals)} "
            f"{case.trace.seconds:.2f}s"
        )
        if case.trace.error:
            print(f"      error: {case.trace.error}")
    checks_passed = 0
    checks_total = 0
    for _, _, result in suite.baseline:
        passed, total = _score_result(result)
        checks_passed += passed
        checks_total += total
    for case in suite.workflows:
        for result in case.results:
            passed, total = _score_result(result)
            checks_passed += passed
            checks_total += total
    score = checks_passed / checks_total if checks_total else 0.0
    workflows_passed = sum(case.passed for case in suite.workflows)
    print(
        f"\nChecks: {checks_passed}/{checks_total} ({score:.1%})  "
        f"Workflows: {workflows_passed}/{len(suite.workflows)}"
    )
    print(f"Overall: {'PASS' if suite.passed else 'FAIL'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live DeepSeek agent evaluation.")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    suite = asyncio.run(
        run_live_suite(
            repetitions=args.repetitions,
            report_path=args.report,
        )
    )
    _print_summary(suite)
    print(f"Report: {args.report}")
    return 0 if suite.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
