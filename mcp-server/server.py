"""storage-lab: a learning MCP server for a fictional storage team.

Runs over stdio: the MCP client (Claude Desktop, MCP Inspector, ...) starts this
script as a subprocess and exchanges JSON-RPC messages on stdin/stdout.

IMPORTANT for stdio servers: never print() to stdout. stdout is the protocol
channel, so stray output corrupts it. Log to stderr instead.

Note: in MCP Python SDK 2.x the class formerly called `FastMCP` is `MCPServer`.
It is the same high-level, decorator-based API.
"""

from typing import TypedDict

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

mcp = MCPServer(
    name="storage-lab",
    instructions=(
        "Tools for a fictional storage team's lab environment. "
        "All data is made up and every tool is read-only."
    ),
)

# Made-up inventory. Values are in terabytes (TB).
_CLUSTERS: dict[str, dict[str, float]] = {
    "east-obj-01": {"used_tb": 412.5, "usable_tb": 600.0},
    "west-blk-02": {"used_tb": 187.2, "usable_tb": 250.0},
}


class ClusterCapacity(TypedDict):
    """Capacity snapshot for one storage cluster."""

    cluster: str
    used_tb: float
    usable_tb: float
    percent_full: float


@mcp.tool(
    title="Cluster capacity",
    annotations=ToolAnnotations(
        readOnlyHint=True,  # does not change anything
        idempotentHint=True,  # same input -> same result
        openWorldHint=False,  # only touches this server's own data
    ),
)
def cluster_capacity(cluster: str) -> ClusterCapacity:
    """Get current capacity for one storage cluster in the storage lab.

    Returns used TB, usable TB, and percent full (used / usable * 100,
    rounded to one decimal place). This tool is read-only.

    Known clusters:
      - east-obj-01: object storage cluster in the east region
      - west-blk-02: block storage cluster in the west region

    Args:
        cluster: Exact cluster name, for example "east-obj-01".
            Case-insensitive; surrounding whitespace is ignored.
    """
    key = cluster.strip().lower()
    data = _CLUSTERS.get(key)
    if data is None:
        known = ", ".join(sorted(_CLUSTERS))
        # ToolError is returned to the client as a tool result with isError=true,
        # so the AI sees this message and can correct itself.
        raise ToolError(f"Unknown cluster {cluster!r}. Known clusters: {known}.")

    used, usable = data["used_tb"], data["usable_tb"]
    return ClusterCapacity(
        cluster=key,
        used_tb=used,
        usable_tb=usable,
        percent_full=round(used / usable * 100, 1),
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
