"""The MCP tools, called as plain Python functions (no AI, no transport)."""

import sqlite3
from datetime import date

import pytest
from mcp.server.mcpserver.exceptions import ToolError

import server
from data import generate

OVER_QUOTA = {"payments-archive", "ml-training", "logs-central", "backup-staging"}


# --- cluster_capacity ------------------------------------------------------

def test_cluster_capacity_latest_day():
    r = server.cluster_capacity("east-obj-01")
    assert r["as_of"] == "2026-11-30"
    assert (r["used_tb"], r["usable_tb"], r["percent_full"]) == (492.0, 600.0, 82.0)
    assert r["status"] == "warn"


def test_cluster_capacity_normalizes_name():
    assert server.cluster_capacity("  EAST-OBJ-01 ")["cluster"] == "east-obj-01"


def test_cluster_capacity_unknown_cluster_lists_valid_names():
    with pytest.raises(ToolError, match="Known clusters: east-blk-04, .*west-obj-07"):
        server.cluster_capacity("nope-99")


# --- list_clusters ---------------------------------------------------------

def test_list_clusters_all_and_filtered():
    assert len(server.list_clusters()["clusters"]) == 8
    east = {c["name"] for c in server.list_clusters(site="east")["clusters"]}
    assert east == {"east-obj-01", "east-blk-04", "east-blk-05", "east-file-06"}
    block = {c["name"] for c in server.list_clusters(storage_type="block")["clusters"]}
    assert block == {"east-blk-04", "east-blk-05", "west-blk-02", "west-blk-08"}


def test_list_clusters_rejects_bad_filter():
    with pytest.raises(ToolError, match="site must be"):
        server.list_clusters(site="north")


# --- capacity_forecast -----------------------------------------------------

def _forecasts():
    return {f["cluster"]: f for f in server.capacity_forecast()["forecasts"]}


def test_east_obj_01_reaches_write_reject_in_about_60_days():
    f = _forecasts()["east-obj-01"]
    assert 55 <= f["days_until_write_reject"] <= 65


def test_west_file_03_reaches_write_reject_in_about_150_days():
    f = _forecasts()["west-file-03"]
    assert 140 <= f["days_until_write_reject"] <= 160


def test_all_other_clusters_take_more_than_a_year():
    for name, f in _forecasts().items():
        if name not in ("east-obj-01", "west-file-03"):
            days = f["days_until_write_reject"]
            assert days is None or days > 365, (name, days)


def test_forecast_sorted_soonest_first():
    names = [f["cluster"] for f in server.capacity_forecast()["forecasts"]]
    assert names[:2] == ["east-obj-01", "west-file-03"]


def test_west_blk_02_forecast_same_on_month_end_peak_day_and_mid_month():
    peak_day, mid_month = "2026-11-30", "2026-11-13"
    nov = next(w for w in generate.period_end_windows(generate.START, generate.END)
               if (w.year, w.month) == (2026, 11))
    assert date.fromisoformat(peak_day) == nov.surge_days[-1]  # really the peak day

    on_peak = server.capacity_forecast("west-blk-02", as_of=peak_day)["forecasts"][0]
    on_mid = server.capacity_forecast("west-blk-02", as_of=mid_month)["forecasts"][0]

    # The raw readings differ by ~10 points (the month-end surge)...
    assert on_peak["actual_percent_full"] - on_mid["actual_percent_full"] >= 8
    # ...but the trend ignores the surge, so the forecasts agree.
    assert abs(on_peak["trend_percent_full"] - on_mid["trend_percent_full"]) <= 1.0
    gap = abs((date.fromisoformat(on_peak["write_reject_date"])
               - date.fromisoformat(on_mid["write_reject_date"])).days)
    assert gap <= 14


def test_forecast_rejects_bad_as_of():
    with pytest.raises(ToolError, match="as_of must be"):
        server.capacity_forecast("west-blk-02", as_of="2027-01-01")
    with pytest.raises(ToolError, match="as_of must be a date"):
        server.capacity_forecast("west-blk-02", as_of="yesterday")


# --- peak_risk -------------------------------------------------------------

def _peaks():
    return {p["cluster"]: p for p in server.peak_risk()["clusters"]}


def test_peak_risk_west_blk_02_hit_90_only_at_sept_2026_quarter_end():
    peaks = _peaks()
    assert peaks["west-blk-02"]["windows_reached_write_reject"] == ["2026-09 quarter-end"]
    assert peaks["west-blk-02"]["quarter_end_max_percent_full"] == 90.0
    for name, p in peaks.items():
        if name != "west-blk-02":
            assert p["windows_reached_write_reject"] == [], name


def test_peak_risk_east_blk_05_crosses_warn_never_reject():
    p = _peaks()["east-blk-05"]
    assert p["windows_reached_warn"]
    assert 80 < p["quarter_end_max_percent_full"] < 90


def test_peak_risk_single_cluster():
    assert [p["cluster"] for p in server.peak_risk("west-blk-02")["clusters"]] == ["west-blk-02"]


# --- tenants_over_quota ----------------------------------------------------

def test_tenants_over_quota_are_the_planted_four():
    rows = server.tenants_over_quota()["tenants"]
    assert {t["tenant"] for t in rows} == OVER_QUOTA
    assert all(t["over_by_tb"] > 0 for t in rows)
    assert [t["over_by_tb"] for t in rows] == sorted((t["over_by_tb"] for t in rows), reverse=True)


def test_tenants_over_quota_by_cluster():
    rows = server.tenants_over_quota("east-obj-01")["tenants"]
    assert [t["tenant"] for t in rows] == ["payments-archive"]


# --- list_incidents / changes_before_incident ------------------------------

def test_list_incidents_newest_first_and_filters():
    incidents = server.list_incidents()["incidents"]
    assert len(incidents) == 7
    assert [i["start"] for i in incidents] == sorted((i["start"] for i in incidents), reverse=True)
    p1 = server.list_incidents(priority="p1")["incidents"]
    assert [(i["cluster"], i["priority"]) for i in p1] == [("west-blk-02", "P1")]


def _east_obj_01_p2():
    (inc,) = server.list_incidents(cluster="east-obj-01", priority="P2")["incidents"]
    return inc


def test_changes_before_incident_finds_firmware_upgrade_for_east_obj_01_p2():
    inc = _east_obj_01_p2()
    result = server.changes_before_incident(inc["incident_id"])
    assert result["incident"]["incident_id"] == inc["incident_id"]
    (chg,) = result["changes"]
    assert chg["change_type"] == "firmware-upgrade"
    assert chg["change_id"] == inc["related_change_id"]
    assert chg["hours_before_incident"] == 2.0


def test_changes_before_incident_respects_lookback():
    inc = _east_obj_01_p2()
    assert server.changes_before_incident(inc["incident_id"], hours=1)["changes"] == []


def test_changes_before_incident_errors():
    with pytest.raises(ToolError, match="Unknown incident"):
        server.changes_before_incident("INC-9999")
    with pytest.raises(ToolError, match="hours must be"):
        server.changes_before_incident("INC-0001", hours=0)


# --- read-only guarantee ---------------------------------------------------

def test_database_connection_is_read_only():
    conn = server._connect()
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM tenants")
    finally:
        conn.close()
