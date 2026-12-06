"""Generate the storage-lab synthetic dataset as a SQLite database.

Deterministic: a fixed seed plus fixed parameters produce identical data on
every run, on every machine. Only the Python standard library is used.

Usage (from the mcp-server folder):
    python data/generate.py                 # writes data/storage_lab.db
    python data/generate.py --out other.db

The server and the tests call build() to regenerate the database when it is
missing or out of date, so the .db file is never committed.

All data is fictional.
"""

from __future__ import annotations

import argparse
import calendar
import os
import random
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

SEED = 20261130
# Bump this whenever the generated data changes; the server regenerates any
# database whose version differs.
GENERATOR_VERSION = "1"

START = date(2025, 12, 1)  # first day of history
END = date(2026, 11, 30)  # last day of history: the dataset's "as of" date

DEFAULT_DB = Path(__file__).with_name("storage_lab.db")

WARN_PCT = 80.0
REJECT_PCT = 90.0

NOISE = 0.02  # +/-2% uniform daily noise on used TB

# Period-end surges, in PERCENTAGE POINTS of usable capacity. They apply only
# to clusters with period_end_surge=True.
ME_SURGE_PTS = 10.0  # month-end: +10 points over the last 3 business days
ME_SURGE_DAYS = 3
QE_SURGE_PTS = 17.0  # quarter-end: +17 points over the last 5 business days
QE_SURGE_DAYS = 5
QE_RETAINED_PTS = 3.0  # of the quarter-end rise, 3 points stay permanently
RECEDE_DAYS = 3  # calendar days to fall back after the last surge day
QUARTER_END_MONTHS = (3, 6, 9, 12)


# --------------------------------------------------------------------------
# Business calendar (the server imports these, so both sides agree on which
# days are month-end / quarter-end windows)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PeriodEndWindow:
    """A month-end or quarter-end surge window plus the days it recedes over."""

    kind: str  # "month_end" or "quarter_end"
    year: int
    month: int
    surge_days: tuple[date, ...]  # last N business days of the month
    recede_days: tuple[date, ...]  # calendar days right after the surge

    @property
    def label(self) -> str:
        """For example "2026-09 quarter-end"."""
        return f"{self.year}-{self.month:02d} {self.kind.replace('_', '-')}"

    @property
    def days(self) -> tuple[date, ...]:
        return self.surge_days + self.recede_days


def last_business_days(year: int, month: int, n: int) -> tuple[date, ...]:
    """Last n Monday-to-Friday days of a month (public holidays are ignored)."""
    d = date(year, month, calendar.monthrange(year, month)[1])
    found: list[date] = []
    while len(found) < n:
        if d.weekday() < 5:
            found.append(d)
        d -= timedelta(days=1)
    return tuple(reversed(found))


def period_end_windows(first: date, last: date) -> list[PeriodEndWindow]:
    """Period-end windows for every month from first's month to last's month.

    Mar, Jun, Sep and Dec get a quarter-end window instead of a month-end one.
    """
    windows = []
    y, m = first.year, first.month
    while (y, m) <= (last.year, last.month):
        if m in QUARTER_END_MONTHS:
            kind, n = "quarter_end", QE_SURGE_DAYS
        else:
            kind, n = "month_end", ME_SURGE_DAYS
        surge = last_business_days(y, m, n)
        recede = tuple(surge[-1] + timedelta(days=i) for i in range(1, RECEDE_DAYS + 1))
        windows.append(PeriodEndWindow(kind, y, m, surge, recede))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return windows


# --------------------------------------------------------------------------
# Clusters and daily capacity
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ClusterSpec:
    name: str
    site: str
    storage_type: str
    usable_tb: float
    eol_date: date
    start_tb: float  # trend value on START
    growth_tb_per_day: float  # organic growth
    period_end_surge: bool = False
    jump: tuple[date, float] | None = None  # one-day step change, retained


CLUSTERS: list[ClusterSpec] = [
    # 82% of 600 TB = 492 TB on END, +0.8 TB/day -> 90% (540 TB) in ~60 days.
    ClusterSpec("east-obj-01", "east", "object", 600.0, date(2029, 3, 31),
                start_tb=492.0 - 0.8 * 364, growth_tb_per_day=0.8),
    ClusterSpec("east-blk-04", "east", "block", 500.0, date(2030, 6, 30),
                start_tb=230.0, growth_tb_per_day=0.05,
                jump=(date(2026, 8, 14), 40.0)),
    ClusterSpec("east-blk-05", "east", "block", 300.0, date(2028, 12, 31),
                start_tb=177.0, growth_tb_per_day=0.02, period_end_surge=True),
    ClusterSpec("east-file-06", "east", "file", 350.0, date(2029, 9, 30),
                start_tb=185.0, growth_tb_per_day=0.06),
    # Tight on purpose: the +3 points kept per quarter-end add ~12 points a
    # year, Sept 2026 must reach the 90% cap (baseline >= 73% before it),
    # earlier quarter-ends must not, and 90% must stay over a year away.
    # 64% start + near-zero organic growth satisfies all three.
    ClusterSpec("west-blk-02", "west", "block", 250.0, date(2027, 6, 30),
                start_tb=160.0, growth_tb_per_day=0.002, period_end_surge=True),
    # 78% of 400 TB = 312 TB on END, +0.32 TB/day -> 90% (360 TB) in ~150 days.
    ClusterSpec("west-file-03", "west", "file", 400.0, date(2030, 3, 31),
                start_tb=312.0 - 0.32 * 364, growth_tb_per_day=0.32),
    ClusterSpec("west-obj-07", "west", "object", 800.0, date(2031, 1, 31),
                start_tb=300.0, growth_tb_per_day=0.15),
    ClusterSpec("west-blk-08", "west", "block", 200.0, date(2028, 3, 31),
                start_tb=118.0, growth_tb_per_day=0.02),
]


def _surge_points() -> dict[date, tuple[float, bool]]:
    """Map day -> (surge in points above trend, retain QE points after today)."""
    out: dict[date, tuple[float, bool]] = {}
    for w in period_end_windows(START, END):
        if w.kind == "quarter_end":
            peak, keep = QE_SURGE_PTS, QE_RETAINED_PTS
        else:
            peak, keep = ME_SURGE_PTS, 0.0
        n = len(w.surge_days)
        for i, d in enumerate(w.surge_days, start=1):
            out[d] = (peak * i / n, False)  # linear ramp up to the peak
        for j, d in enumerate(w.recede_days, start=1):
            # Linear fall from the peak down to the retained points.
            out[d] = (keep + (peak - keep) * (1 - j / RECEDE_DAYS),
                      w.kind == "quarter_end" and j == RECEDE_DAYS)
    return out


def _daily_capacity(rng: random.Random) -> dict[str, list[tuple[date, float]]]:
    surge = _surge_points()
    n_days = (END - START).days + 1
    series: dict[str, list[tuple[date, float]]] = {}
    for spec in CLUSTERS:
        tb_per_pt = spec.usable_tb / 100
        cap_tb = REJECT_PCT * tb_per_pt  # usage can never exceed write-reject
        trend = spec.start_tb
        rows = []
        for i in range(n_days):
            day = START + timedelta(days=i)
            if i > 0:
                trend += spec.growth_tb_per_day
            if spec.jump and day == spec.jump[0]:
                trend += spec.jump[1]
            # Always draw, so every cluster consumes the RNG identically.
            noise = rng.uniform(-NOISE, NOISE)

            if spec.period_end_surge and day in surge:
                points, retain_after = surge[day]
                used = trend + points * tb_per_pt  # surge shape on the clean trend
                if retain_after:
                    trend += QE_RETAINED_PTS * tb_per_pt
            elif day == END:
                used = trend  # anchor day has no noise, so END values are exact
            else:
                used = trend * (1 + noise)
            rows.append((day, round(min(used, cap_tb), 2)))
        series[spec.name] = rows
    return series


# --------------------------------------------------------------------------
# Tenants
# --------------------------------------------------------------------------

OVER_QUOTA = ("payments-archive", "ml-training", "logs-central", "backup-staging")

TENANTS_BY_CLUSTER: dict[str, tuple[str, ...]] = {
    "east-obj-01": ("payments-archive", "media-uploads", "data-lake-raw",
                    "customer-exports", "web-assets"),
    "east-blk-04": ("backup-staging", "oracle-prod", "vm-images",
                    "erp-db", "k8s-pv-prod"),
    "east-blk-05": ("finance-reports", "sap-hana", "crm-db",
                    "postgres-fleet", "db-snapshots"),
    "east-file-06": ("home-dirs", "design-share", "hr-files",
                     "docs-wiki", "legal-hold"),
    "west-blk-02": ("billing-batch", "analytics-warehouse", "kafka-tiered",
                    "metrics-tsdb", "dr-replica"),
    "west-file-03": ("ml-training", "genomics-scratch", "render-farm",
                     "build-cache", "ml-features"),
    "west-obj-07": ("logs-central", "video-transcode", "iot-telemetry",
                    "mail-archive", "audit-logs"),
    "west-blk-08": ("k8s-pv-dev", "ci-artifacts", "container-registry",
                    "search-index", "partner-sftp"),
}


def _tenants(rng: random.Random, latest: dict[str, float]) -> list[tuple]:
    rows = []
    for cluster, names in TENANTS_BY_CLUSTER.items():
        weights = [rng.uniform(1.0, 3.0) for _ in names]
        total = sum(weights)
        allocated = latest[cluster] * 0.90  # ~10% is system / unallocated
        for name, w in zip(names, weights):
            used = round(allocated * w / total, 1)
            util = rng.uniform(1.08, 1.25) if name in OVER_QUOTA else rng.uniform(0.40, 0.95)
            rows.append((name, cluster, round(used / util, 1), used))
    return rows


# --------------------------------------------------------------------------
# Changes and incidents
# --------------------------------------------------------------------------

FIRMWARE_CHANGE_END = datetime(2026, 10, 14, 3, 0)
CHANGE_TYPES = ("os-patch", "config-change", "network-change", "cert-rotation",
                "snapshot-policy-change", "qos-policy-change", "firmware-upgrade",
                "tenant-migration")
CHANGE_SUMMARIES = {
    "os-patch": "Apply monthly OS security patches to storage nodes",
    "config-change": "Tune replication and rebalancing settings",
    "network-change": "Replace top-of-rack switch uplinks",
    "cert-rotation": "Rotate management and data-path TLS certificates",
    "snapshot-policy-change": "Adjust snapshot retention schedule",
    "qos-policy-change": "Update per-tenant QoS limits",
    "firmware-upgrade": "Upgrade drive and controller firmware",
    "tenant-migration": "Rebalance tenant volumes between pools",
}


def _ts(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _changes(rng: random.Random) -> list[tuple]:
    fixed = [
        ("east-obj-01", "firmware-upgrade",
         "Upgrade object gateway and drive firmware to 7.4.2",
         FIRMWARE_CHANGE_END - timedelta(hours=2), FIRMWARE_CHANGE_END, "completed"),
        ("east-blk-04", "tenant-migration",
         "Onboard backup-staging volumes from legacy array (+40 TB)",
         datetime(2026, 8, 14, 1, 0), datetime(2026, 8, 14, 5, 0), "completed"),
        ("west-blk-02", "config-change",
         "Add 85% early-warning capacity alert after quarter-end write rejection",
         datetime(2026, 10, 6, 2, 0), datetime(2026, 10, 6, 3, 0), "completed"),
    ]
    names = [c.name for c in CLUSTERS]
    span = (END - START).days
    rows = list(fixed)
    while len(rows) < 30:
        cluster = rng.choice(names)
        ctype = rng.choice(CHANGE_TYPES)
        start = (datetime.combine(START + timedelta(days=rng.randrange(span)), datetime.min.time())
                 + timedelta(hours=rng.randrange(0, 4)))
        end = start + timedelta(hours=rng.randrange(1, 5))
        status = "rolled-back" if rng.random() < 0.1 else "completed"
        # Keep the east-obj-01 firmware story unambiguous: no other change on
        # that cluster within 3 days of it.
        if cluster == "east-obj-01" and abs((start - FIRMWARE_CHANGE_END).days) <= 3:
            continue
        rows.append((cluster, ctype, CHANGE_SUMMARIES[ctype], start, end, status))
    rows.sort(key=lambda r: r[3])
    return [(f"CHG-{i:04d}", c, t, s, _ts(a), _ts(b), st)
            for i, (c, t, s, a, b, st) in enumerate(rows, start=1)]


def _incidents(changes: list[tuple], capped_days: list[date]) -> list[tuple]:
    firmware_id = next(c[0] for c in changes
                       if c[1] == "east-obj-01" and c[2] == "firmware-upgrade"
                       and c[5] == _ts(FIRMWARE_CHANGE_END))
    midnight = datetime.min.time()
    p1_start = datetime.combine(capped_days[0], midnight) + timedelta(hours=14, minutes=20)
    p1_end = datetime.combine(capped_days[-1] + timedelta(days=1), midnight) + timedelta(hours=2, minutes=10)
    rows = [
        ("east-file-06", "P4", "Nightly snapshot schedule missed on two shares",
         datetime(2026, 1, 20, 2, 15), datetime(2026, 1, 20, 9, 40), None),
        ("east-blk-05", "P3", "Read latency above SLO during quarter-end batch",
         datetime(2026, 3, 31, 16, 5), datetime(2026, 3, 31, 21, 30), None),
        ("west-obj-07", "P3", "Drive failure; degraded performance during rebuild",
         datetime(2026, 5, 11, 7, 45), datetime(2026, 5, 12, 1, 20), None),
        ("west-blk-08", "P2", "Controller failover paused I/O for 4 minutes",
         datetime(2026, 7, 8, 13, 2), datetime(2026, 7, 8, 15, 30), None),
        ("west-blk-02", "P1",
         "Writes rejected: cluster reached write-reject threshold (90%) at quarter-end",
         p1_start, p1_end, None),
        ("east-obj-01", "P2", "Elevated S3 PUT latency and 503 errors after firmware upgrade",
         FIRMWARE_CHANGE_END + timedelta(hours=2),
         FIRMWARE_CHANGE_END + timedelta(hours=6, minutes=30), firmware_id),
        ("west-file-03", "P3", "NFS client timeouts on ml-training exports",
         datetime(2026, 11, 9, 10, 30), datetime(2026, 11, 9, 13, 0), None),
    ]
    rows.sort(key=lambda r: r[3])
    return [(f"INC-{i:04d}", c, p, t, _ts(a), _ts(b), rel)
            for i, (c, p, t, a, b, rel) in enumerate(rows, start=1)]


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE clusters (
    name             TEXT PRIMARY KEY,
    site             TEXT NOT NULL CHECK (site IN ('east', 'west')),
    storage_type     TEXT NOT NULL CHECK (storage_type IN ('object', 'block', 'file')),
    usable_tb        REAL NOT NULL,
    warn_pct         REAL NOT NULL,
    write_reject_pct REAL NOT NULL,
    eol_date         TEXT NOT NULL
);
CREATE TABLE capacity_daily (
    cluster TEXT NOT NULL REFERENCES clusters(name),
    day     TEXT NOT NULL,
    used_tb REAL NOT NULL,
    PRIMARY KEY (cluster, day)
);
CREATE TABLE tenants (
    name     TEXT PRIMARY KEY,
    cluster  TEXT NOT NULL REFERENCES clusters(name),
    quota_tb REAL NOT NULL,
    used_tb  REAL NOT NULL
);
CREATE TABLE changes (
    change_id   TEXT PRIMARY KEY,
    cluster     TEXT NOT NULL REFERENCES clusters(name),
    change_type TEXT NOT NULL,
    summary     TEXT NOT NULL,
    start_ts    TEXT NOT NULL,
    end_ts      TEXT NOT NULL,
    status      TEXT NOT NULL CHECK (status IN ('completed', 'rolled-back'))
);
CREATE TABLE incidents (
    incident_id       TEXT PRIMARY KEY,
    cluster           TEXT NOT NULL REFERENCES clusters(name),
    priority          TEXT NOT NULL CHECK (priority IN ('P1', 'P2', 'P3', 'P4')),
    title             TEXT NOT NULL,
    start_ts          TEXT NOT NULL,
    end_ts            TEXT NOT NULL,
    related_change_id TEXT REFERENCES changes(change_id)
);
"""


def build(out: Path | str = DEFAULT_DB) -> Path:
    """Generate the dataset and write it atomically to `out`.

    Prints nothing: the MCP server calls this, and on a stdio server stdout
    is the protocol channel.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    series = _daily_capacity(rng)
    latest = {name: rows[-1][1] for name, rows in series.items()}
    tenants = _tenants(rng, latest)
    changes = _changes(rng)

    reject_tb = 250.0 * REJECT_PCT / 100
    capped = [d for d, used in series["west-blk-02"] if used >= reject_tb]
    if not capped:
        raise RuntimeError("west-blk-02 never reached write-reject; check the parameters")
    incidents = _incidents(changes, capped)

    tmp = out.with_name(f"{out.name}.tmp{os.getpid()}")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO metadata VALUES (?, ?)", [
            ("seed", str(SEED)),
            ("generator_version", GENERATOR_VERSION),
            ("history_start", START.isoformat()),
            ("as_of", END.isoformat()),
        ])
        conn.executemany("INSERT INTO clusters VALUES (?, ?, ?, ?, ?, ?, ?)", [
            (c.name, c.site, c.storage_type, c.usable_tb, WARN_PCT, REJECT_PCT,
             c.eol_date.isoformat()) for c in CLUSTERS
        ])
        conn.executemany("INSERT INTO capacity_daily VALUES (?, ?, ?)", [
            (name, d.isoformat(), used) for name, rows in series.items() for d, used in rows
        ])
        conn.executemany("INSERT INTO tenants VALUES (?, ?, ?, ?)", tenants)
        conn.executemany("INSERT INTO changes VALUES (?, ?, ?, ?, ?, ?, ?)", changes)
        conn.executemany("INSERT INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?)", incidents)
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp, out)  # atomic: a reader never sees a half-written file
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the storage-lab SQLite dataset.")
    parser.add_argument("--out", type=Path, default=DEFAULT_DB, help="output .db path")
    args = parser.parse_args()
    print(f"Wrote {build(args.out)}")


if __name__ == "__main__":
    main()
