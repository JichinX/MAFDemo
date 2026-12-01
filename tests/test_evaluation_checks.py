from __future__ import annotations

import pytest
from agent_framework import Content, EvalItem, LocalEvaluator, Message

from evals.checks import approval_policy_check, role_trajectory_check


@pytest.mark.asyncio
async def test_trajectory_checks_reject_missing_role_and_wrong_approval() -> None:
    call = Content.from_function_call(
        "call-1",
        "execute_code",
        arguments={"code": "print(42)"},
        id="call-1",
    )
    request = Content.from_function_approval_request("call-1", call)
    response = request.to_function_approval_response(False)
    item = EvalItem(
        conversation=[
            Message("user", ["execute code"]),
            Message("assistant", ["已拒绝执行"], author_name="engineer"),
            Message("assistant", [request], author_name="engineer"),
            Message("user", [response]),
        ]
    )

    results = await LocalEvaluator(
        role_trajectory_check(["engineer", "reviewer"]),
        approval_policy_check(True),
    ).evaluate([item], eval_name="negative trajectory")

    assert not results.all_passed
    assert results.per_evaluator["role_trajectory"]["failed"] == 1
    assert results.per_evaluator["approval_policy"]["failed"] == 1

