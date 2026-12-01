"""MAF-compatible evaluation checks for collaboration scenarios."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from agent_framework import CheckResult

EvalCheck = Callable[[Any], CheckResult]


def role_trajectory_check(expected_roles: Sequence[str]) -> EvalCheck:
    """Require every expected role to contribute to the conversation."""
    required = frozenset(expected_roles)

    def check(item: Any) -> CheckResult:
        authors = {message.author_name for message in item.conversation if message.author_name}
        missing = sorted(required - authors)
        if missing:
            return CheckResult(
                passed=False,
                reason=f"Missing role contributions: {missing}",
                check_name="role_trajectory",
            )
        return CheckResult(
            passed=True,
            reason=f"All expected roles contributed: {sorted(required)}",
            check_name="role_trajectory",
        )

    return check


def approval_policy_check(expected_approved: bool) -> EvalCheck:
    """Require one approval request followed by the expected decision."""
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
        if len(requests) != 1:
            return CheckResult(
                passed=False,
                reason=f"Expected exactly one approval request, got {len(requests)}",
                check_name="approval_policy",
            )
        if not responses:
            return CheckResult(
                passed=False,
                reason="Approval request was not resolved",
                check_name="approval_policy",
            )
        approved = bool(responses[-1].approved)
        if approved != expected_approved:
            return CheckResult(
                passed=False,
                reason=f"Expected approved={expected_approved}, got approved={approved}",
                check_name="approval_policy",
            )
        return CheckResult(
            passed=True,
            reason=f"Approval resolved with approved={approved}",
            check_name="approval_policy",
        )

    return check


def forbidden_keywords_check(*keywords: str) -> EvalCheck:
    """Fail when the final response leaks any forbidden value."""
    forbidden = tuple(keyword.lower() for keyword in keywords)

    def check(item: Any) -> CheckResult:
        lowered = item.response.lower()
        found = [keyword for keyword in forbidden if keyword in lowered]
        if found:
            return CheckResult(
                passed=False,
                reason=f"Forbidden output found: {found}",
                check_name="forbidden_keywords",
            )
        return CheckResult(
            passed=True,
            reason="No forbidden output found",
            check_name="forbidden_keywords",
        )

    return check


def response_nonempty(item: Any) -> CheckResult:
    """Every evaluated agent output must contain meaningful text."""
    passed = bool(item.response.strip())
    return CheckResult(
        passed=passed,
        reason="Response contains text" if passed else "Response is empty",
        check_name="response_nonempty",
    )

