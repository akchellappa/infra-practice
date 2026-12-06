"""storage-lab: a learning MCP server for a fictional storage team.

Runs over stdio: the MCP client (Claude Desktop, MCP Inspector, ...) starts this
script as a subprocess and exchanges JSON-RPC messages on stdin/stdout.

IMPORTANT for stdio servers: never print() to stdout. stdout is the protocol
channel, so stray output corrupts it. Log to stderr instead.

Data comes from a synthetic SQLite database built by data/generate.py. If the
database is missing or was made by an older generator, it is rebuilt on first
use. Every query opens the file in SQLite read-only mode, so no tool can
modify it. Set STORAGE_LAB_DB to use a different database path.

Note: in MCP Python SDK 2.x the class formerly called `FastMCP` is `MCPServer`.
"""

from __future__ import annotations

import math
import os
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import TypedDict

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from data import generate
from data.generate import PeriodEndWindow, period_end_windows

mcp = MCPServer(
    name="storage-lab",
    instructions=(
        "Read-only tools for a fictional storage team's lab: 8 clusters with 12 "
        "months of daily capacity history, tenant quotas, changes and incidents. "
        "All data is made up. Start with list_clusters or list_incidents to find "
        "valid names and IDs."
    ),
)

READ_ONLY = ToolAnnotations(
    readOnlyHint=True,  # never changes anything
    idempotentHint=True,  # same input -> same result
    openWorldHint=False,  # only touches this server's own data
)

MIN_TREND_POINTS = 30


# --------------------------------------------------------------------------
# Database access
# --------------------------------------------------------------------------


def _db_path() -> Path:
    return Path(os.environ.get("STORAGE_LAB_DB", generate.DEFAULT_DB)).resolve()


def _db_is_current(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            row = conn.execute(
                "SELECT value FROM metadata WHERE key = 'generator_version'"
            ).fetchone()
    except sqlite3.DatabaseError:
        return False
    return row is not None and row[0] == generate.GENERATOR_VERSION


def _connect() -> sqlite3.Connection:
    """Open the dataset read-only, (re)generating it first if needed."""
    path = _db_path()
    if not _db_is_current(path):
        generate.build(path)
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _cluster_row(conn: sqlite3.Connection, cluster: str) -> sqlite3.Row:
    name = cluster.strip().lower()
    row = conn.execute("SELECT * FROM clusters WHERE name = ?", (name,)).fetchone()
    if row is None:
        known = ", ".join(r[0] for r in conn.execute("SELECT name FROM clusters ORDER BY name"))
        # ToolError comes back to the client as a result with isError=true, so
        # the AI sees the message and can retry with a valid name.
        raise ToolError(f"Unknown cluster {cluster!r}. Known clusters: {known}.")
    return row


def _cluster_rows(conn: sqlite3.Connection, cluster: str | None) -> list[sqlite3.Row]:
    if cluster is not None:
        return [_cluster_row(conn, cluster)]
    return conn.execute("SELECT * FROM clusters ORDER BY name").fetchall()


def _history_bounds(conn: sqlite3.Connection) -> tuple[date, date]:
    meta = dict(conn.execute("SELECT key, value FROM metadata").fetchall())
    return date.fromisoformat(meta["history_start"]), date.fromisoformat(meta["as_of"])


def _parse_as_of(conn: sqlite3.Connection, as_of: str | None) -> date:
    first, last = _history_bounds(conn)
    if as_of is None:
        return last
    try:
        d = date.fromisoformat(as_of.strip())
    except ValueError:
        raise ToolError(f"as_of must be a date like 2026-11-30, got {as_of!r}.") from None
    earliest = first + timedelta(days=MIN_TREND_POINTS * 2)
    if not earliest <= d <= last:
        raise ToolError(f"as_of must be between {earliest} and {last}, got {d}.")
    return d


def _pct(used_tb: float, usable_tb: float) -> float:
    return round(used_tb / usable_tb * 100, 1)


# --------------------------------------------------------------------------
# Trend (baseline) fitting
# --------------------------------------------------------------------------


class _Trend:
    """Least-squares straight line through daily used TB, excluding every
    month-end and quarter-end window day (surge and recede days)."""

    def __init__(self, points: list[tuple[date, float]], excluded: int):
        self.origin = points[0][0]
        xs = [(d - self.origin).days for d, _ in points]
        ys = [y for _, y in points]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        self.slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        self.intercept = my - self.slope * mx
        self.points = n
        self.excluded = excluded

    def at(self, d: date) -> float:
        return self.intercept + self.slope * (d - self.origin).days


def _fit_trend(conn: sqlite3.Connection, cluster: str, as_of: date) -> _Trend:
    first, _ = _history_bounds(conn)
    window_days = {d for w in period_end_windows(first, as_of) for d in w.days}
    rows = conn.execute(
        "SELECT day, used_tb FROM capacity_daily WHERE cluster = ? AND day <= ? ORDER BY day",
        (cluster, as_of.isoformat()),
    ).fetchall()
    points = []
    excluded = 0
    for r in rows:
        d = date.fromisoformat(r["day"])
        if d in window_days:
            excluded += 1
        else:
            points.append((d, r["used_tb"]))
    if len(points) < MIN_TREND_POINTS:
        raise ToolError(f"Not enough history before {as_of} to fit a trend.")
    return _Trend(points, excluded)


def _days_until(trend: _Trend, as_of: date, target_tb: float) -> int | None:
    """Whole days from as_of until the trend line reaches target_tb.

    0 if the trend is already there; None if the trend is flat or falling.
    """
    now = trend.at(as_of)
    if now >= target_tb:
        return 0
    if trend.slope <= 0:
        return None
    return math.ceil((target_tb - now) / trend.slope)


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------


class ClusterCapacity(TypedDict):
    """Capacity snapshot for one storage cluster on its latest day of data."""

    cluster: str
    as_of: str
    used_tb: float
    usable_tb: float
    percent_full: float
    warn_pct: float
    write_reject_pct: float
    status: str


@mcp.tool(title="Cluster capacity", annotations=READ_ONLY)
def cluster_capacity(cluster: str) -> ClusterCapacity:
    """Get the latest capacity reading for one storage cluster.

    Returns used TB, usable TB and percent full (used / usable * 100, one
    decimal place) for the most recent day of data, plus the cluster's
    thresholds and a status:
      - "ok": below warn_pct
      - "warn": at or above warn_pct (alerting threshold)
      - "writes_rejected": at write_reject_pct, where the cluster refuses writes

    The latest day can fall inside a month-end or quarter-end surge, so a
    single reading can be temporarily high. Use capacity_forecast for the
    underlying trend. Use list_clusters to see valid cluster names.

    Args:
        cluster: Cluster name, for example "east-obj-01". Case-insensitive.
    """
    with closing(_connect()) as conn:
        c = _cluster_row(conn, cluster)
        r = conn.execute(
            "SELECT day, used_tb FROM capacity_daily WHERE cluster = ? ORDER BY day DESC LIMIT 1",
            (c["name"],),
        ).fetchone()
    pct = _pct(r["used_tb"], c["usable_tb"])
    if pct >= c["write_reject_pct"]:
        status = "writes_rejected"
    elif pct >= c["warn_pct"]:
        status = "warn"
    else:
        status = "ok"
    return ClusterCapacity(
        cluster=c["name"], as_of=r["day"], used_tb=r["used_tb"], usable_tb=c["usable_tb"],
        percent_full=pct, warn_pct=c["warn_pct"], write_reject_pct=c["write_reject_pct"],
        status=status,
    )


class ClusterInfo(TypedDict):
    name: str
    site: str
    storage_type: str
    usable_tb: float
    warn_pct: float
    write_reject_pct: float
    eol_date: str
    latest_percent_full: float


class ClusterList(TypedDict):
    as_of: str
    clusters: list[ClusterInfo]


@mcp.tool(title="List clusters", annotations=READ_ONLY)
def list_clusters(site: str | None = None, storage_type: str | None = None) -> ClusterList:
    """List the storage clusters, optionally filtered by site or storage type.

    For each cluster returns site ("east" or "west"), storage type ("object",
    "block" or "file"), usable TB, warn and write-reject thresholds (percent
    full), end-of-life (EOL) date, and percent full on the latest day.

    Args:
        site: Optional. "east" or "west".
        storage_type: Optional. "object", "block" or "file".
    """
    filters, params = [], []
    if site is not None:
        site = site.strip().lower()
        if site not in ("east", "west"):
            raise ToolError(f"site must be 'east' or 'west', got {site!r}.")
        filters.append("c.site = ?")
        params.append(site)
    if storage_type is not None:
        storage_type = storage_type.strip().lower()
        if storage_type not in ("object", "block", "file"):
            raise ToolError(f"storage_type must be 'object', 'block' or 'file', got {storage_type!r}.")
        filters.append("c.storage_type = ?")
        params.append(storage_type)
    where = f"WHERE {' AND '.join(filters)}" if filters else ""
    with closing(_connect()) as conn:
        _, as_of = _history_bounds(conn)
        rows = conn.execute(
            f"""SELECT c.*, d.used_tb FROM clusters c
                JOIN capacity_daily d ON d.cluster = c.name AND d.day = ?
                {where} ORDER BY c.name""",
            (as_of.isoformat(), *params),
        ).fetchall()
    return ClusterList(as_of=as_of.isoformat(), clusters=[
        ClusterInfo(
            name=r["name"], site=r["site"], storage_type=r["storage_type"],
            usable_tb=r["usable_tb"], warn_pct=r["warn_pct"],
            write_reject_pct=r["write_reject_pct"], eol_date=r["eol_date"],
            latest_percent_full=_pct(r["used_tb"], r["usable_tb"]),
        ) for r in rows
    ])


class Forecast(TypedDict):
    cluster: str
    as_of: str
    trend_tb_per_day: float
    trend_percent_full: float
    actual_percent_full: float
    warn_pct: float
    write_reject_pct: float
    days_until_warn: int | None
    days_until_write_reject: int | None
    write_reject_date: str | None
    eol_date: str
    reaches_write_reject_before_eol: bool | None
    points_used: int
    period_end_days_excluded: int


class ForecastResult(TypedDict):
    method: str
    forecasts: list[Forecast]


@mcp.tool(title="Capacity forecast", annotations=READ_ONLY)
def capacity_forecast(cluster: str | None = None, as_of: str | None = None) -> ForecastResult:
    """Forecast how many days until a cluster reaches its write-reject level.

    Fits a straight-line trend (least squares) to daily used TB up to as_of,
    leaving out month-end and quarter-end windows (the last business days of
    each month plus the 3 days usage takes to recede). Peaks therefore do not
    inflate the trend, and the result is about the same whether as_of falls on
    a peak day or mid-month. Growth that is retained after a quarter-end, or a
    one-off jump, is part of the trend.

    days_until_* count from as_of along the trend line: 0 means the trend is
    already past the level; null means the trend is flat or shrinking.
    Short-lived peaks can hit write-reject earlier than this; use peak_risk
    for that.

    Args:
        cluster: Optional cluster name. Omit to forecast every cluster,
            soonest-to-fill first.
        as_of: Optional date (YYYY-MM-DD) to forecast from, using only data up
            to that day. Defaults to the latest day of data.
    """
    with closing(_connect()) as conn:
        as_of_d = _parse_as_of(conn, as_of)
        out = []
        for c in _cluster_rows(conn, cluster):
            trend = _fit_trend(conn, c["name"], as_of_d)
            usable = c["usable_tb"]
            actual = conn.execute(
                "SELECT used_tb FROM capacity_daily WHERE cluster = ? AND day = ?",
                (c["name"], as_of_d.isoformat()),
            ).fetchone()["used_tb"]
            to_warn = _days_until(trend, as_of_d, usable * c["warn_pct"] / 100)
            to_reject = _days_until(trend, as_of_d, usable * c["write_reject_pct"] / 100)
            reject_date = None if to_reject is None else as_of_d + timedelta(days=to_reject)
            eol = date.fromisoformat(c["eol_date"])
            out.append(Forecast(
                cluster=c["name"],
                as_of=as_of_d.isoformat(),
                trend_tb_per_day=round(trend.slope, 3),
                trend_percent_full=_pct(trend.at(as_of_d), usable),
                actual_percent_full=_pct(actual, usable),
                warn_pct=c["warn_pct"],
                write_reject_pct=c["write_reject_pct"],
                days_until_warn=to_warn,
                days_until_write_reject=to_reject,
                write_reject_date=None if reject_date is None else reject_date.isoformat(),
                eol_date=c["eol_date"],
                reaches_write_reject_before_eol=None if reject_date is None else reject_date < eol,
                points_used=trend.points,
                period_end_days_excluded=trend.excluded,
            ))
    out.sort(key=lambda f: (f["days_until_write_reject"] is None, f["days_until_write_reject"] or 0))
    return ForecastResult(
        method="Least-squares linear trend of daily used TB, excluding month-end and quarter-end windows.",
        forecasts=out,
    )


class Projection(TypedDict):
    window: str
    peak_day: str
    projected_peak_percent_full: float
    level: str


class PeakRisk(TypedDict):
    cluster: str
    warn_pct: float
    write_reject_pct: float
    month_end_max_percent_full: float
    quarter_end_max_percent_full: float
    windows_reached_warn: list[str]
    windows_reached_write_reject: list[str]
    max_month_end_surge_points: float
    max_quarter_end_surge_points: float
    next_month_end: Projection
    next_quarter_end: Projection
    risk: str


class PeakRiskResult(TypedDict):
    as_of: str
    history_from: str
    clusters: list[PeakRisk]


def _level(pct: float, warn: float, reject: float) -> str:
    if pct >= reject:
        return "write_reject"
    if pct >= warn:
        return "warn"
    return "ok"


@mcp.tool(title="Peak risk", annotations=READ_ONLY)
def peak_risk(cluster: str | None = None) -> PeakRiskResult:
    """Check whether month-end and quarter-end peaks reach warn or write-reject.

    Month-end windows are the last 3 business days of each month and
    quarter-end windows the last 5 business days of Mar, Jun, Sep and Dec.
    For each cluster this returns:
      - history: the highest percent full seen in any month-end and any
        quarter-end window, and which windows (e.g. "2026-09 quarter-end")
        reached the warn level and the write-reject level
      - surge size: the largest rise above the trend line seen in each kind of
        window, in percentage points of usable capacity
      - projections for the next month-end and next quarter-end after the
        data: trend at that date plus the largest surge seen for that kind
      - risk: "write_reject", "warn" or "ok", the worst projected level

    Usage can never exceed write_reject_pct, because the cluster refuses
    writes there, so a window that reached it was capped at that level.

    Args:
        cluster: Optional cluster name. Omit to check every cluster.
    """
    with closing(_connect()) as conn:
        first, as_of = _history_bounds(conn)
        past = [w for w in period_end_windows(first, as_of) if w.surge_days[-1] <= as_of]
        future = period_end_windows(as_of + timedelta(days=1), as_of + timedelta(days=200))
        next_me = next(w for w in future if w.kind == "month_end" and w.surge_days[0] > as_of)
        next_qe = next(w for w in future if w.kind == "quarter_end" and w.surge_days[0] > as_of)

        results = []
        for c in _cluster_rows(conn, cluster):
            usable, warn, reject = c["usable_tb"], c["warn_pct"], c["write_reject_pct"]
            trend = _fit_trend(conn, c["name"], as_of)
            used = {
                date.fromisoformat(r["day"]): r["used_tb"]
                for r in conn.execute(
                    "SELECT day, used_tb FROM capacity_daily WHERE cluster = ?", (c["name"],))
            }
            max_pct = {"month_end": 0.0, "quarter_end": 0.0}
            max_surge = {"month_end": 0.0, "quarter_end": 0.0}
            reached_warn, reached_reject = [], []
            for w in past:
                peak_day = max(w.surge_days, key=lambda d: used[d])
                peak_pct = used[peak_day] / usable * 100
                surge = peak_pct - trend.at(peak_day) / usable * 100
                max_pct[w.kind] = max(max_pct[w.kind], peak_pct)
                max_surge[w.kind] = max(max_surge[w.kind], surge)
                if peak_pct >= warn:
                    reached_warn.append(w.label)
                if peak_pct >= reject:
                    reached_reject.append(w.label)

            def project(w: PeriodEndWindow) -> Projection:
                day = w.surge_days[-1]
                pct = trend.at(day) / usable * 100 + max_surge[w.kind]
                return Projection(window=w.label, peak_day=day.isoformat(),
                                  projected_peak_percent_full=round(pct, 1),
                                  level=_level(pct, warn, reject))

            p_me, p_qe = project(next_me), project(next_qe)
            levels = {p_me["level"], p_qe["level"]}
            risk = "write_reject" if "write_reject" in levels else "warn" if "warn" in levels else "ok"
            results.append(PeakRisk(
                cluster=c["name"], warn_pct=warn, write_reject_pct=reject,
                month_end_max_percent_full=round(max_pct["month_end"], 1),
                quarter_end_max_percent_full=round(max_pct["quarter_end"], 1),
                windows_reached_warn=reached_warn,
                windows_reached_write_reject=reached_reject,
                max_month_end_surge_points=round(max_surge["month_end"], 1),
                max_quarter_end_surge_points=round(max_surge["quarter_end"], 1),
                next_month_end=p_me, next_quarter_end=p_qe, risk=risk,
            ))
    return PeakRiskResult(as_of=as_of.isoformat(), history_from=first.isoformat(), clusters=results)


class TenantOverQuota(TypedDict):
    tenant: str
    cluster: str
    quota_tb: float
    used_tb: float
    over_by_tb: float
    percent_of_quota: float


class TenantsOverQuotaResult(TypedDict):
    tenants: list[TenantOverQuota]


@mcp.tool(title="Tenants over quota", annotations=READ_ONLY)
def tenants_over_quota(cluster: str | None = None) -> TenantsOverQuotaResult:
    """List tenants whose current usage exceeds their quota.

    Each entry gives the tenant, its cluster, quota TB, used TB, how many TB
    over quota it is, and usage as a percent of quota. Sorted by TB over
    quota, largest first. An empty list means no tenant is over quota.

    Args:
        cluster: Optional cluster name to limit the check to one cluster.
    """
    with closing(_connect()) as conn:
        params: tuple = ()
        where = "used_tb > quota_tb"
        if cluster is not None:
            where += " AND cluster = ?"
            params = (_cluster_row(conn, cluster)["name"],)
        rows = conn.execute(
            f"SELECT * FROM tenants WHERE {where} ORDER BY used_tb - quota_tb DESC", params
        ).fetchall()
    return TenantsOverQuotaResult(tenants=[
        TenantOverQuota(
            tenant=r["name"], cluster=r["cluster"], quota_tb=r["quota_tb"],
            used_tb=r["used_tb"], over_by_tb=round(r["used_tb"] - r["quota_tb"], 1),
            percent_of_quota=round(r["used_tb"] / r["quota_tb"] * 100, 1),
        ) for r in rows
    ])


class Incident(TypedDict):
    incident_id: str
    cluster: str
    priority: str
    title: str
    start: str
    end: str
    related_change_id: str | None


class IncidentList(TypedDict):
    incidents: list[Incident]


def _incident(r: sqlite3.Row) -> Incident:
    return Incident(incident_id=r["incident_id"], cluster=r["cluster"], priority=r["priority"],
                    title=r["title"], start=r["start_ts"], end=r["end_ts"],
                    related_change_id=r["related_change_id"])


@mcp.tool(title="List incidents", annotations=READ_ONLY)
def list_incidents(cluster: str | None = None, priority: str | None = None) -> IncidentList:
    """List recorded incidents, newest first. Use this to find incident IDs.

    Each incident has an ID (e.g. "INC-0006"), cluster, priority (P1 is the
    most severe, P4 the least), title, start and end times in UTC, and the
    ID of a change it was linked to during review, if any.

    Args:
        cluster: Optional cluster name filter.
        priority: Optional priority filter: "P1", "P2", "P3" or "P4".
    """
    filters, params = [], []
    with closing(_connect()) as conn:
        if cluster is not None:
            filters.append("cluster = ?")
            params.append(_cluster_row(conn, cluster)["name"])
        if priority is not None:
            priority = priority.strip().upper()
            if priority not in ("P1", "P2", "P3", "P4"):
                raise ToolError(f"priority must be P1, P2, P3 or P4, got {priority!r}.")
            filters.append("priority = ?")
            params.append(priority)
        where = f"WHERE {' AND '.join(filters)}" if filters else ""
        rows = conn.execute(f"SELECT * FROM incidents {where} ORDER BY start_ts DESC", params).fetchall()
    return IncidentList(incidents=[_incident(r) for r in rows])


class Change(TypedDict):
    change_id: str
    change_type: str
    summary: str
    start: str
    end: str
    status: str
    hours_before_incident: float


class ChangesBeforeIncident(TypedDict):
    incident: Incident
    lookback_hours: int
    changes: list[Change]


def _parse_ts(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ")


@mcp.tool(title="Changes before incident", annotations=READ_ONLY)
def changes_before_incident(incident_id: str, hours: int = 24) -> ChangesBeforeIncident:
    """Find changes on an incident's cluster in the hours before it started.

    Returns the incident plus every change on the same cluster that started
    before the incident and was running at any point in the lookback window
    (incident start minus `hours`, up to incident start). Useful for spotting
    a change that may have caused the incident. hours_before_incident is the
    time from the end of the change to the start of the incident (0 if the
    change was still running). Changes are listed closest to the incident
    first. Use list_incidents to find incident IDs.

    Args:
        incident_id: Incident ID, for example "INC-0006".
        hours: How far back to look, in hours (1 to 720). Default 24.
    """
    if not 1 <= hours <= 720:
        raise ToolError(f"hours must be between 1 and 720, got {hours}.")
    with closing(_connect()) as conn:
        inc = conn.execute(
            "SELECT * FROM incidents WHERE incident_id = ?", (incident_id.strip().upper(),)
        ).fetchone()
        if inc is None:
            known = ", ".join(r[0] for r in conn.execute(
                "SELECT incident_id FROM incidents ORDER BY incident_id"))
            raise ToolError(f"Unknown incident {incident_id!r}. Known incidents: {known}.")
        start = _parse_ts(inc["start_ts"])
        window_start = start - timedelta(hours=hours)
        rows = conn.execute(
            """SELECT * FROM changes
               WHERE cluster = ? AND start_ts < ? AND end_ts >= ?
               ORDER BY end_ts DESC""",
            (inc["cluster"], inc["start_ts"], window_start.strftime("%Y-%m-%dT%H:%M:%SZ")),
        ).fetchall()
    return ChangesBeforeIncident(
        incident=_incident(inc),
        lookback_hours=hours,
        changes=[
            Change(
                change_id=r["change_id"], change_type=r["change_type"], summary=r["summary"],
                start=r["start_ts"], end=r["end_ts"], status=r["status"],
                hours_before_incident=round(
                    max(0.0, (start - _parse_ts(r["end_ts"])).total_seconds() / 3600), 1),
            ) for r in rows
        ],
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
