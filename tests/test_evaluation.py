from __future__ import annotations

import json
from dataclasses import replace

import pytest

from evals.cases import load_cases
from evals.run import run_suite


@pytest.mark.asyncio
async def test_basic_agent_evaluation_suite_passes(tmp_path) -> None:
    cases = load_cases()
    report_path = tmp_path / "eval-report.json"
    suite = await run_suite(
        threshold=1.0,
        cases=cases,
        report_path=report_path,
    )

    assert len(suite.cases) == 3
    assert suite.score == 1.0
    assert suite.passed
    assert {case.trace.case.case_id for case in suite.cases} == {
        "approved_code_execution",
        "rejected_code_execution",
        "sandbox_blocks_host_file",
    }
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["score"] == 1.0
    assert report["passed"] is True


@pytest.mark.asyncio
async def test_evaluation_threshold_rejects_bad_output() -> None:
    case = replace(
        load_cases()[0],
        case_id="negative_control",
        expected_keywords=("不可能出现的结论",),
    )
    suite = await run_suite(threshold=1.0, cases=[case])

    assert not suite.passed
    assert suite.score < 1.0
    assert not suite.cases[0].passed

