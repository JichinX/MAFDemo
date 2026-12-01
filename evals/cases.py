"""Evaluation dataset types and loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DATASET_PATH = Path(__file__).parent / "datasets" / "basic_cases.jsonl"


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    task: str
    code: str
    approval: Literal["approve", "reject"]
    expected_keywords: tuple[str, ...]
    forbidden_keywords: tuple[str, ...]
    expected_roles: tuple[str, ...]
    mock_final_message: str


def load_cases(path: Path = DATASET_PATH) -> list[EvalCase]:
    """Load JSONL evaluation cases and fail on malformed records."""
    cases: list[EvalCase] = []
    with path.open(encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                cases.append(
                    EvalCase(
                        case_id=record["id"],
                        task=record["task"],
                        code=record["code"],
                        approval=record["approval"],
                        expected_keywords=tuple(record["expected_keywords"]),
                        forbidden_keywords=tuple(record.get("forbidden_keywords", [])),
                        expected_roles=tuple(
                            record.get(
                                "expected_roles",
                                ["product", "architect", "engineer", "reviewer", "coordinator"],
                            )
                        ),
                        mock_final_message=record["mock_final_message"],
                    )
                )
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid evaluation case at {path}:{line_number}: {exc}") from exc

    if not cases:
        raise ValueError(f"No evaluation cases found in {path}.")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Evaluation case IDs must be unique.")
    return cases

