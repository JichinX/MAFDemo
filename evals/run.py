"""CLI and programmatic entry point for the basic agent evaluation suite."""

from __future__ import annotations

import argparse
import asyncio
import json
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_framework import (
    EvalItem,
    EvalResults,
    ExpectedToolCall,
    LocalEvaluator,
    evaluate_agent,
    evaluate_workflow,
    keyword_check,
    tool_call_args_match,
    tool_calls_present,
)

from evals.cases import EvalCase, load_cases
from evals.checks import (
    approval_policy_check,
    forbidden_keywords_check,
    response_nonempty,
    role_trajectory_check,
)
from evals.harness import ScenarioTrace, run_case

warnings.filterwarnings("ignore", message=r"\[EVALS\].*")

DEFAULT_REPORT_PATH = Path(__file__).parent / "reports" / "latest.json"


@dataclass(slots=True)
class CaseEvaluation:
    trace: ScenarioTrace
    results: list[EvalResults]

    @property
    def passed(self) -> bool:
        return all(result.all_passed for result in self.results)


@dataclass(slots=True)
class SuiteEvaluation:
    cases: list[CaseEvaluation]
    score: float
    threshold: float
    generated_at: str

    @property
    def passed(self) -> bool:
        return all(case.passed for case in self.cases) and self.score >= self.threshold


def _serialize_results(results: list[EvalResults]) -> list[dict[str, Any]]:
    def serialize_result(result: EvalResults) -> dict[str, Any]:
        return {
            "provider": result.provider,
            "run_id": result.run_id,
            "status": result.status,
            "passed": result.passed,
            "failed": result.failed,
            "per_evaluator": result.per_evaluator,
            "items": [
                {
                    "item_id": item.item_id,
                    "status": item.status,
                    "input": item.input_text,
                    "output": item.output_text,
                    "scores": [
                        {
                            "name": score.name,
                            "score": score.score,
                            "passed": score.passed,
                            "reason": (score.sample or {}).get("reason"),
                        }
                        for score in item.scores
                    ],
                }
                for item in result.items
            ],
            "sub_results": {
                name: serialize_result(sub_result)
                for name, sub_result in result.sub_results.items()
            },
        }

    return [serialize_result(result) for result in results]


def _serialize_suite(suite: SuiteEvaluation) -> dict[str, Any]:
    return {
        "suite": "basic-agent-evaluation",
        "generated_at": suite.generated_at,
        "threshold": suite.threshold,
        "score": suite.score,
        "passed": suite.passed,
        "cases": [
            {
                "id": case.trace.case.case_id,
                "passed": case.passed,
                "task": case.trace.case.task,
                "final_response": case.trace.final_response.text,
                "approvals": [
                    {
                        "tool_name": (
                            approval.request.function_call.name
                            if approval.request.function_call is not None
                            else None
                        ),
                        "approved": approval.approved,
                    }
                    for approval in case.trace.approvals
                ],
                "results": _serialize_results(case.results),
            }
            for case in suite.cases
        ],
    }


def _score(results: list[EvalResults]) -> tuple[int, int]:
    passed = 0
    total = 0
    for result in results:
        for item in result.items:
            for score in item.scores:
                total += 1
                passed += int(bool(score.passed))
        for sub_result in result.sub_results.values():
            sub_passed, sub_total = _score([sub_result])
            passed += sub_passed
            total += sub_total
    return passed, total


async def evaluate_case(case: EvalCase) -> CaseEvaluation:
    """Run one scenario through MAF and score it with local strategies."""
    trace = await run_case(case)
    final_results = await evaluate_agent(
        responses=trace.final_response,
        queries=case.task,
        evaluators=LocalEvaluator(
            *(keyword_check(keyword) for keyword in case.expected_keywords),
            forbidden_keywords_check(*case.forbidden_keywords),
        ),
        eval_name=f"Final Answer Eval: {case.case_id}",
    )

    trace_item = EvalItem(
        conversation=trace.conversation,
        expected_tool_calls=[
            ExpectedToolCall("execute_code", {"code": case.code}),
        ],
    )
    trace_checks = [
        tool_calls_present,
        tool_call_args_match,
        role_trajectory_check(case.expected_roles),
        approval_policy_check(case.approval == "approve"),
    ]
    trace_result = await LocalEvaluator(*trace_checks).evaluate(
        [trace_item],
        eval_name=f"Trajectory Eval: {case.case_id}",
    )

    workflow_results = await evaluate_workflow(
        workflow=trace.workflow,
        workflow_result=trace.workflow_result,
        evaluators=LocalEvaluator(response_nonempty),
        eval_name=f"Workflow Eval: {case.case_id}",
        include_overall=True,
        include_per_agent=True,
    )
    return CaseEvaluation(trace=trace, results=[*final_results, trace_result, *workflow_results])


async def run_suite(
    *,
    threshold: float = 1.0,
    report_path: Path | None = None,
    cases: list[EvalCase] | None = None,
) -> SuiteEvaluation:
    """Run the complete suite and optionally write a JSON report."""
    case_list = cases or load_cases()
    evaluated = [await evaluate_case(case) for case in case_list]
    passed_checks = 0
    total_checks = 0
    for case in evaluated:
        case_passed, case_total = _score(case.results)
        passed_checks += case_passed
        total_checks += case_total
    score = passed_checks / total_checks if total_checks else 0.0
    suite = SuiteEvaluation(
        cases=evaluated,
        score=score,
        threshold=threshold,
        generated_at=datetime.now(UTC).isoformat(),
    )
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(_serialize_suite(suite), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return suite


def _print_summary(suite: SuiteEvaluation) -> None:
    for case in suite.cases:
        status = "PASS" if case.passed else "FAIL"
        print(f"{status:4}  {case.trace.case.case_id}")
        for result in case.results:
            print(
                f"      {result.run_id:30} {result.passed:>2} passed / "
                f"{result.failed:>2} failed"
            )
    print(
        f"\nOverall: {suite.score:.1%} "
        f"(threshold {suite.threshold:.1%}) — {'PASS' if suite.passed else 'FAIL'}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic agent evaluations.")
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()
    suite = asyncio.run(
        run_suite(
            threshold=args.threshold,
            report_path=args.report,
        )
    )
    _print_summary(suite)
    print(f"Report: {args.report}")
    return 0 if suite.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

