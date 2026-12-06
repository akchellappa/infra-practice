"""End to end: start server.py as a subprocess and talk MCP to it over stdio,
exactly as Claude Desktop or MCP Inspector would."""

import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parents[1] / "server.py"
EXPECTED_TOOLS = {
    "cluster_capacity", "list_clusters", "capacity_forecast", "peak_risk",
    "tenants_over_quota", "list_incidents", "changes_before_incident",
}


async def _session_run(db_path):
    params = StdioServerParameters(
        command=sys.executable, args=[str(SERVER)],
        env={**os.environ, "STORAGE_LAB_DB": str(db_path)},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = (await session.list_tools()).tools
            forecast = await session.call_tool("capacity_forecast", {"cluster": "east-obj-01"})
            bad = await session.call_tool("cluster_capacity", {"cluster": "nope-99"})
            return tools, forecast, bad


def test_stdio_end_to_end(db_path):
    tools, forecast, bad = asyncio.run(_session_run(db_path))

    assert {t.name for t in tools} == EXPECTED_TOOLS
    for t in tools:
        assert t.annotations.read_only_hint is True, t.name
        assert t.description and len(t.description) > 80, t.name  # docstring became the description

    assert forecast.is_error is False
    (f,) = forecast.structured_content["forecasts"]
    assert f["cluster"] == "east-obj-01" and 55 <= f["days_until_write_reject"] <= 65

    assert bad.is_error is True
    assert "Known clusters" in bad.content[0].text
