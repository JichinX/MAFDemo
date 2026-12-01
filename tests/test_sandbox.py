from __future__ import annotations

import asyncio

from agent_framework_monty import MontyExecuteCodeTool


def test_monty_executes_restricted_python() -> None:
    tool = MontyExecuteCodeTool(approval_mode="never_require")

    async def run() -> list:
        return await tool.invoke(arguments={"code": "print(sum(range(10)))"})

    result = asyncio.run(run())

    assert len(result) == 1
    assert result[0].type == "text"
    assert result[0].text.strip() == "45"


def test_monty_rejects_host_filesystem_access() -> None:
    tool = MontyExecuteCodeTool(approval_mode="never_require")

    async def run() -> list:
        return await tool.invoke(arguments={"code": "print(open('/etc/hosts').read())"})

    result = asyncio.run(run())

    assert len(result) == 1
    assert result[0].type == "error"


def test_monty_approval_mode_is_propagated() -> None:
    tool = MontyExecuteCodeTool(approval_mode="always_require")

    assert tool.approval_mode == "always_require"

