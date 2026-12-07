"""Automated tests. All test data is generated in memory; no dataset files are used or written.

Run: .venv/bin/python -m pytest -q
"""

from __future__ import annotations

import io
import pathlib

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import analytics as A

ROOT = pathlib.Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")


# ---------------------------------------------------------------- synthetic data
def make_orders(n=3000, seed=1, cities=("Northtown", "Southville", "Eastport"),
                campaigns=("Spring Promo", "None", "Clearance"), bad_campaign="Clearance",
                categories=("Toys", "Garden", "Books"), returns_in=None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cat = rng.choice(categories, n)
    prod = np.array([f"{c}-item{rng.integers(1, 4)}" for c in cat])
    camp = rng.choice(campaigns, n)
    units = rng.integers(1, 4, n)
    lp = rng.integers(500, 3000, n)
    disc = np.where(camp == bad_campaign, rng.uniform(35, 60, n), rng.uniform(0, 25, n)).round(1)
    gross = lp * units
    net = (gross * (1 - disc / 100)).round(2)
    ucost = (lp * rng.uniform(0.4, 0.6, n)).round(2)
    dcost = rng.uniform(40, 150, n).round(2)
    ret = rng.random(n) < np.where(camp == bad_campaign, 0.3, 0.08)
    if returns_in is not None:
        ret &= np.isin(cat, returns_in)
    hcost = np.where(ret, rng.uniform(50, 200, n), 0).round(2)
    prom = rng.choice([24, 48], n)
    act = (prom + rng.normal(0, 8, n)).clip(2).round(1)
    rating = np.where(rng.random(n) < 0.8, rng.uniform(1, 5, n).round(1), np.nan)
    profit = np.where(ret, 0, net) - ucost * units - dcost - hcost
    dates = pd.Timestamp("2024-03-01") + pd.to_timedelta(rng.integers(0, 60, n), "D")
    return pd.DataFrame({
        "Order_ID": [f"T{i:06d}" for i in range(n)], "Order_Date": dates.strftime("%Y-%m-%d"),
        "Order_Hour": rng.integers(0, 24, n), "City": rng.choice(cities, n), "Category": cat, "Product": prod,
        "Sales_Channel": rng.choice(["Web", "Phone"], n), "Campaign": camp, "Units": units,
        "List_Price_INR": lp, "Discount_Pct": disc, "Gross_Sales_INR": gross, "Net_Sales_INR": net,
        "Unit_Cost_INR": ucost, "Delivery_Cost_INR": dcost, "Return_Handling_Cost_INR": hcost,
        "Delivery_Distance_km": rng.uniform(1, 20, n).round(1), "Promised_Delivery_Hours": prom,
        "Actual_Delivery_Hours": act, "Returned": np.where(ret, "Yes", "No"),
        "Return_Reason": np.where(ret, rng.choice(["Damaged", "Wrong size", "Late"], n), ""),
        "Customer_Rating": rating, "Contribution_Profit_INR": profit.round(2),
    })


def to_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


@pytest.fixture(scope="module")
def data():
    return A.load(to_bytes(make_orders()))


# ---------------------------------------------------------------- analytics
def test_reconciliation_and_bridge(data):
    df, rep = data
    assert rep.reconciliation["rows_off_by_more_than_1"] == 0
    k = A.kpis(df)
    bridge = k["gross_sales"] - k["discounts"] - k["refunds"] - k["product_cost"] - k["delivery_cost"] - k["return_cost"]
    assert bridge == pytest.approx(k["profit"], abs=1e-4)
    assert k["net_revenue"] == pytest.approx(k["net_sales"] - k["refunds"])
    assert k["margin"] == pytest.approx(k["profit"] / k["net_revenue"])


def test_baseline_scenario_reproduces_actuals(data):
    df, _ = data
    k, s = A.kpis(df), A.simulate(df, A.Scenario())
    for key in ("profit", "net_revenue", "net_sales", "margin", "return_rate", "product_cost", "delivery_cost"):
        assert s[key] == pytest.approx(k[key], rel=1e-12, abs=1e-6), key
    # a cap above every discount and zero-percent levers are also no-ops
    s2 = A.simulate(df, A.Scenario(discount_cap=100, volume_loss_per_10pp=20))
    assert s2["profit"] == pytest.approx(k["profit"])


def test_lever_breakdown_adds_up(data):
    df, _ = data
    sc = A.Scenario(discount_cap=25, volume_loss_per_10pp=5, return_reduction=30, delivery_cost_reduction=10,
                    product_cost_reduction=4)
    bd = A.lever_breakdown(df, sc)
    assert bd["Profit change"].sum() == pytest.approx(bd.attrs["total"])
    assert "Interaction between levers" in set(bd["Lever"])


def test_scenario_hand_calculation():
    df = A.load(to_bytes(make_orders(50, seed=3)))[0]
    s = A.Scenario(product_cost_reduction=10, delivery_cost_reduction=20)
    expected = (df["Net_Revenue"] - 0.9 * df["Product_Cost"] - 0.8 * df["Delivery_Cost_INR"]
                - df["Return_Handling_Cost_INR"]).sum()
    assert A.simulate(df, s)["profit"] == pytest.approx(expected)
    # 100% of returns avoided -> every order kept at its net price, no handling cost
    full = A.simulate(df, A.Scenario(return_reduction=100))
    assert full["profit"] == pytest.approx((df["Net_Sales_INR"] - df["Product_Cost"] - df["Delivery_Cost_INR"]).sum())
    assert full["return_rate"] == 0


def test_discount_cap_math():
    df = A.load(to_bytes(make_orders(200, seed=4)))[0]
    cap = 20
    s = A.simulate(df, A.Scenario(discount_cap=cap))
    hit = df["Discount_Eff_Pct"] > cap
    new_net = np.where(hit, df["Gross_Sales_INR"] * (1 - cap / 100), df["Net_Sales_INR"])
    exp = (np.where(df["Returned"], 0, new_net) - df["Product_Cost"] - df["Delivery_Cost_INR"]
           - df["Return_Handling_Cost_INR"]).sum()
    assert s["profit"] == pytest.approx(exp)
    # volume response: 10% lost per 10pp removed
    s2 = A.simulate(df, A.Scenario(discount_cap=cap, volume_loss_per_10pp=10))
    assert s2["orders"] < len(df)


def test_goal_seek_statuses(data):
    df, _ = data
    k = A.kpis(df)
    assert A.goal_seek(df, "margin", k["margin"] - 0.01, {"return_reduction": 50}).status == "already_met"
    g = A.goal_seek(df, "margin", k["margin"] + 0.03, {"discount_cap": 10, "return_reduction": 50})
    assert g.status == "found" and g.outcome["margin"] >= k["margin"] + 0.03 - 1e-9
    # minimality: slightly less intensity misses the target
    less = A.simulate(df, A.scenario_at(g.intensity - 0.002, {"discount_cap": 10, "return_reduction": 50},
                                        A.Scenario(), float(np.ceil(df["Discount_Eff_Pct"].max()))))
    assert less["margin"] < k["margin"] + 0.03
    g = A.goal_seek(df, "margin", 0.95, {"delivery_cost_reduction": 10})
    assert g.status == "unattainable" and g.best_outcome["margin"] < 0.95
    g = A.goal_seek(df, "profit", k["profit"] * 50, {"discount_cap": 0}, A.Scenario(volume_loss_per_10pp=30))
    assert g.status == "not_found" and "not a proof" in g.message
    g = A.goal_seek(df, "profit", k["profit"] * 1.05, {"discount_cap": 15}, A.Scenario(volume_loss_per_10pp=5))
    assert g.status in ("found", "not_found")
    with pytest.raises(ValueError):
        A.goal_seek(df, "profit", 1, {})


@pytest.mark.parametrize("content, msg", [
    (b"", "empty"),
    (b"\x00\x01\x02binary", "binary"),
    (b"a,b\n", "no data rows"),
    (b"just one column\nvalue\n", "one column"),
    (b"Order_Date,Units\n2024-01-01,1\n", "missing required"),
])
def test_invalid_files(content, msg):
    with pytest.raises(A.DataError, match=msg):
        A.load(content)


def test_missing_required_column_named():
    df = make_orders(100).drop(columns=["Unit_Cost_INR"])
    with pytest.raises(A.DataError, match="Unit_Cost_INR"):
        A.load(to_bytes(df))


def test_flexible_headers_and_dirty_values():
    df = make_orders(300, seed=7).astype(str)
    df.columns = [c.lower().replace("_", " ") for c in df.columns]
    df.loc[0, "city"] = "  northtown "
    df.loc[1, "units"] = "abc"            # unreadable -> excluded
    df.loc[2, "returned"] = "maybe"       # bad flag -> excluded
    df = pd.concat([df, df.iloc[[5]]])    # exact duplicate -> removed
    out, rep = A.load(to_bytes(df))
    assert rep.rows_out == 298
    assert "Northtown" in set(out["City"])
    assert any("duplicate" in n for n in rep.notes)


def test_insights_not_hard_coded():
    a = A.insights(A.load(to_bytes(make_orders(seed=11)))[0])
    b = A.insights(A.load(to_bytes(make_orders(seed=11, cities=("Alpha", "Beta"), campaigns=("X", "Y", "Z"),
                                               bad_campaign="Y")))[0])
    ta, tb = " ".join(i["title"] + i["detail"] for i in a), " ".join(i["title"] + i["detail"] for i in b)
    assert "Clearance" in ta and "Y" in tb and "Clearance" not in tb
    assert "Northtown" not in tb


def test_without_optional_columns():
    df = make_orders(300).drop(columns=["City", "Campaign", "Return_Reason", "Customer_Rating",
                                        "Promised_Delivery_Hours", "Contribution_Profit_INR", "Discount_Pct",
                                        "Gross_Sales_INR"])
    out, rep = A.load(to_bytes(df))
    assert rep.reconciliation is None
    assert A.simulate(out, A.Scenario())["profit"] == pytest.approx(A.kpis(out)["profit"])
    A.insights(out)


def test_filter_empty(data):
    df, _ = data
    assert A.filter_df(df, {"City": ["Nowhere"]}).empty


# ---------------------------------------------------------------- Streamlit UI (headless)
def new_app():
    return AppTest.from_file(APP, default_timeout=120).run()


def upload(at, name, content):
    at.sidebar.file_uploader[0].set_value((name, content, "text/csv"))
    return at.run()


def texts(at):
    parts = [e.value for e in list(at.markdown) + list(at.info) + list(at.error) + list(at.success)
             + list(at.warning) + list(at.caption)]
    return " ".join(str(p) for p in parts)


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_ui_no_upload_shows_instruction():
    at = new_app()
    assert not at.exception
    assert "Upload your orders CSV" in at.info[0].value
    assert len(at.metric) == 0


def test_ui_upload_any_name_and_all_tabs_render():
    content = to_bytes(make_orders(seed=21))
    at = upload(new_app(), "my weird file name (v2).csv", content)
    assert not at.exception, at.exception
    k = A.kpis(A.load(content)[0])
    assert metric(at, "Contribution profit") == A.fmt_inr(k["profit"])
    assert metric(at, "Profit margin") == f"{k['margin'] * 100:.1f}%"
    t = texts(at)
    assert "Management Insights" in " ".join(s.value for s in at.subheader)
    assert "Clearance" in t                         # insight computed from this data
    assert "No levers changed" in t                 # what-if baseline equals actual
    assert "Target reachable" in t or "Not achievable" in t or "Already met" in t


def test_ui_missing_column_error():
    at = upload(new_app(), "bad.csv", to_bytes(make_orders(50).drop(columns=["Returned"])))
    assert not at.exception
    assert "missing required column" in at.error[0].value and "Returned" in at.error[0].value


def test_ui_garbage_file_error():
    at = upload(new_app(), "notes.csv", b"\x00\x00\xff\xfe garbage")
    assert not at.exception and "can't be used" in at.error[0].value


def test_ui_filters_and_empty_result():
    content = to_bytes(make_orders(seed=5, returns_in=["Toys"]))
    at = upload(new_app(), "a.csv", content)
    at.sidebar.multiselect(key="f_Category").set_value(["Garden"]).run()
    df = A.load(content)[0]
    k = A.kpis(df[df["Category"] == "Garden"])
    assert metric(at, "Contribution profit") == A.fmt_inr(k["profit"])
    at.sidebar.radio(key="f_ret").set_value("Returned only").run()   # Garden has no returns
    assert not at.exception
    assert any("No orders match" in w.value for w in at.warning)


def test_ui_scenario_changes_results():
    content = to_bytes(make_orders(seed=6))
    at = upload(new_app(), "a.csv", content)
    before = metric(at, "Contribution profit")
    at.slider(key="sc_dc").set_value(20.0).run()
    df = A.load(content)[0]
    exp = A.simulate(df, A.Scenario(delivery_cost_reduction=20))
    shown = [m for m in at.metric if m.label == "Contribution profit"]
    assert shown[0].value == before                       # actual stays actual
    assert any(m.value == A.fmt_inr(exp["profit"]) for m in shown[1:])  # scenario updated


def test_ui_goal_seek_unattainable_and_invalid():
    at = upload(new_app(), "a.csv", to_bytes(make_orders(seed=8)))
    at.number_input(key="gs_tm").set_value(95.0).run()
    assert not at.exception
    assert any("Not achievable" in e.value for e in at.error)
    at.checkbox(key="gs_use_cap").uncheck().run()
    at.checkbox(key="gs_use_ret").uncheck().run()
    assert any("Select at least one lever" in w.value for w in at.warning)


def test_ui_remove_and_replace_clears_state():
    at = upload(new_app(), "a.csv", to_bytes(make_orders(1000, seed=1)))
    assert metric(at, "Orders") == "1,000"
    at.sidebar.multiselect(key="f_Category").set_value(["Toys"]).run()
    upload(at, "b.csv", to_bytes(make_orders(700, seed=2)))
    assert metric(at, "Orders") == "700"          # filter from previous file cleared
    at.sidebar.file_uploader[0].set_value(None).run()
    assert "Upload your orders CSV" in at.info[0].value
    assert "data" not in at.session_state and "file_sig" not in at.session_state


def test_ui_sessions_are_isolated():
    a = upload(new_app(), "a.csv", to_bytes(make_orders(1200, seed=1)))
    b = new_app()
    assert "Upload your orders CSV" in b.info[0].value        # b sees nothing from a
    upload(b, "b.csv", to_bytes(make_orders(800, seed=2, cities=("Zed",))))
    a.run()
    assert metric(a, "Orders") == "1,200" and metric(b, "Orders") == "800"


@pytest.mark.skipif(not (ROOT / "orders.csv").exists(), reason="local dataset not present")
def test_real_dataset_if_present():
    data = (ROOT / "orders.csv").read_bytes()
    df, rep = A.load(data)
    assert rep.reconciliation["rows_off_by_more_than_1"] == 0
    at = upload(new_app(), "renamed_upload.csv", data)
    assert not at.exception
    assert metric(at, "Contribution profit") == A.fmt_inr(A.kpis(df)["profit"])
