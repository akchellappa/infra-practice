"""The generated data itself: shape, determinism and every planted rule."""

import random
import sqlite3
import statistics
from contextlib import closing
from datetime import date, datetime, timedelta

from conftest import pct_series
from data import generate

CLUSTERS = {
    "east-obj-01": ("east", "object"), "east-blk-04": ("east", "block"),
    "east-blk-05": ("east", "block"), "east-file-06": ("east", "file"),
    "west-blk-02": ("west", "block"), "west-file-03": ("west", "file"),
    "west-obj-07": ("west", "object"), "west-blk-08": ("west", "block"),
}


def _dump(path):
    with closing(sqlite3.connect(path)) as conn:
        return list(conn.iterdump())


def test_generation_is_deterministic(tmp_path):
    a = generate.build(tmp_path / "a.db")
    b = generate.build(tmp_path / "b.db")
    assert _dump(a) == _dump(b)


def test_clusters_and_thresholds(db):
    rows = db.execute("SELECT * FROM clusters").fetchall()
    assert {r["name"]: (r["site"], r["storage_type"]) for r in rows} == CLUSTERS
    for r in rows:
        assert r["warn_pct"] == 80 and r["write_reject_pct"] == 90
        assert r["usable_tb"] > 0
        date.fromisoformat(r["eol_date"])


def test_twelve_months_of_daily_history_ending_2026_11_30(db):
    for name in CLUSTERS:
        days = [r[0] for r in db.execute(
            "SELECT day FROM capacity_daily WHERE cluster = ? ORDER BY day", (name,))]
        assert days[0] == "2025-12-01" and days[-1] == "2026-11-30"
        assert len(days) == 365 == len(set(days))


def test_west_blk_02_eol_june_2027(db):
    eol = db.execute("SELECT eol_date FROM clusters WHERE name = 'west-blk-02'").fetchone()[0]
    assert eol.startswith("2027-06")


def test_usage_never_exceeds_write_reject(db):
    for name in CLUSTERS:
        assert max(p for _, p in pct_series(db, name)) <= 90.0 + 1e-9, name


def test_east_obj_01_82_percent_on_last_day(db):
    assert pct_series(db, "east-obj-01")[-1] == (date(2026, 11, 30), 82.0)


def test_daily_noise_within_2_percent_of_trend():
    """Clusters without period-end surges: every day is trend * (1 +/- 2%)."""
    series = generate._daily_capacity(random.Random(generate.SEED))
    for spec in generate.CLUSTERS:
        if spec.period_end_surge:
            continue
        trend = spec.start_tb
        for i, (day, used) in enumerate(series[spec.name]):
            if i:
                trend += spec.growth_tb_per_day
            if spec.jump and day == spec.jump[0]:
                trend += spec.jump[1]
            assert abs(used / trend - 1) <= 0.02 + 1e-4, (spec.name, day)


def test_east_blk_04_one_day_40_tb_jump_in_august_retained(db):
    rows = [(date.fromisoformat(r[0]), r[1]) for r in db.execute(
        "SELECT day, used_tb FROM capacity_daily WHERE cluster = 'east-blk-04' ORDER BY day")]
    diffs = [(rows[i][0], rows[i][1] - rows[i - 1][1]) for i in range(1, len(rows))]
    jump_day, jump = max(diffs, key=lambda x: x[1])
    assert jump_day.year == 2026 and jump_day.month == 8
    # +40 TB plus at most +/-2% noise on each side of a ~270 TB cluster.
    assert 40 - 11 <= jump <= 40 + 11
    # Retained: the 30 days after sit ~40 TB (+ 30 days of organic growth) above the 30 before.
    i = next(k for k, (d, _) in enumerate(rows) if d == jump_day)
    before = statistics.mean(u for _, u in rows[i - 30:i])
    after = statistics.mean(u for _, u in rows[i:i + 30])
    assert abs((after - before) - (40 + 30 * 0.05)) < 3


def test_west_blk_02_hits_cap_only_in_sept_2026_quarter_end(db):
    sept = next(w for w in generate.period_end_windows(generate.START, generate.END)
                if (w.year, w.month) == (2026, 9))
    capped = [d for d, p in pct_series(db, "west-blk-02") if p >= 90.0]
    assert capped, "west-blk-02 never reached the 90% cap"
    assert set(capped) <= set(sept.days)


def test_west_blk_02_baseline_climbs_from_64_to_77_percent(db, window_days):
    """Agreed design: ~64% start, ~77% now (only the +3 retained points per
    quarter-end and near-zero organic growth move it)."""
    base = [p for d, p in pct_series(db, "west-blk-02") if d not in window_days]
    assert 62 <= statistics.mean(base[:20]) <= 66
    assert 75 <= statistics.mean(base[-20:]) <= 79


def test_east_blk_05_baseline_65_peaks_cross_80_never_90(db, window_days):
    series = pct_series(db, "east-blk-05")
    base = [p for d, p in series if d not in window_days]
    assert 63 <= statistics.mean(base) <= 67
    peak = max(p for _, p in series)
    assert 80 < peak < 90


def test_forty_tenants_exactly_four_over_quota(db):
    rows = db.execute("SELECT * FROM tenants").fetchall()
    assert len(rows) == 40 == len({r["name"] for r in rows})
    over = {r["name"] for r in rows if r["used_tb"] > r["quota_tb"]}
    assert over == {"payments-archive", "ml-training", "logs-central", "backup-staging"}


def test_thirty_changes_and_seven_incidents(db):
    assert db.execute("SELECT COUNT(*) FROM changes").fetchone()[0] == 30
    assert db.execute("SELECT COUNT(*) FROM incidents").fetchone()[0] == 7


def test_p1_writes_rejected_on_west_blk_02_during_capped_window(db):
    p1 = db.execute("SELECT * FROM incidents WHERE priority = 'P1'").fetchall()
    assert len(p1) == 1
    inc = p1[0]
    assert inc["cluster"] == "west-blk-02"
    assert "writes rejected" in inc["title"].lower()
    capped = [d for d, p in pct_series(db, "west-blk-02") if p >= 90.0]
    assert date.fromisoformat(inc["start_ts"][:10]) == capped[0]


def test_p2_on_east_obj_01_starts_2h_after_firmware_upgrade(db):
    p2 = db.execute(
        "SELECT * FROM incidents WHERE priority = 'P2' AND cluster = 'east-obj-01'").fetchall()
    assert len(p2) == 1
    chg = db.execute("SELECT * FROM changes WHERE change_id = ?",
                     (p2[0]["related_change_id"],)).fetchone()
    assert chg["cluster"] == "east-obj-01" and chg["change_type"] == "firmware-upgrade"
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    gap = datetime.strptime(p2[0]["start_ts"], fmt) - datetime.strptime(chg["end_ts"], fmt)
    assert gap == timedelta(hours=2)
