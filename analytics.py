"""Core analytics for the profitability decision-support app.

Everything here is pure (no Streamlit, no disk I/O, no network) so it can be
tested in isolation and so uploaded data never leaves server memory.

Financial logic (reconciled against the source data):

    Gross sales            = List price x Units
    Discounts              = Gross sales - Net sales
    Net sales (ordered)    = sales value after discount, for all orders
    Refunds                = Net sales of returned orders (fully refunded)
    Net revenue            = Net sales - Refunds  (revenue actually retained)
    Product cost           = Unit cost x Units, for ALL orders (returned goods
                             are assumed written off, i.e. not resold)
    Delivery cost          = outbound delivery cost, for all orders
    Return handling cost   = reverse-logistics cost, returned orders only
    Contribution profit    = Net revenue - Product cost - Delivery cost
                             - Return handling cost
    Profit margin          = Contribution profit / Net revenue
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

REQUIRED = [
    "Order_Date",
    "Units",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Returned",
]
# Gross sales can be supplied directly or derived from list price x units.
GROSS_ALTERNATIVES = ["Gross_Sales_INR", "List_Price_INR"]

DIMENSIONS = ["Category", "Product", "Campaign", "Sales_Channel", "City"]
OPTIONAL = [
    "Order_ID",
    "Order_Hour",
    *DIMENSIONS,
    "List_Price_INR",
    "Gross_Sales_INR",
    "Discount_Pct",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

NUMERIC = [
    "Order_Hour",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

LABELS = {
    "Category": "Category",
    "Product": "Product",
    "Campaign": "Campaign",
    "Sales_Channel": "Sales channel",
    "City": "City",
    "Discount_Band": "Discount band",
    "Delay_Band": "Delivery timeliness",
    "Return_Reason": "Return reason",
}

# Common alternative spellings of Indian city names. This is a generic
# cleaning dictionary (applied only if such values appear), not a finding.
CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "calcutta": "Kolkata",
    "madras": "Chennai",
    "gurgaon": "Gurugram",
    "poona": "Pune",
    "new delhi": "Delhi",
    "baroda": "Vadodara",
    "trivandrum": "Thiruvananthapuram",
    "mysore": "Mysuru",
}

YES = {"yes", "y", "true", "t", "1", "returned"}
NO = {"no", "n", "false", "f", "0", "not returned", ""}

MAX_ROWS = 1_000_000


class DataError(ValueError):
    """Raised when an uploaded file cannot be used; message is user-facing."""


@dataclass
class CleanReport:
    rows_in: int = 0
    rows_out: int = 0
    notes: list[str] = field(default_factory=list)
    reconciliation: dict | None = None
    optional_missing: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# Loading, validation and cleaning
# --------------------------------------------------------------------------

def _canon(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def read_csv_bytes(data: bytes) -> pd.DataFrame:
    """Parse CSV bytes held in memory. Raises DataError with a friendly message."""
    if not data:
        raise DataError("The uploaded file is empty.")
    if b"\x00" in data[:4096]:
        raise DataError("This does not look like a text CSV file (binary content detected).")
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    df = None
    for sep in (",", ";", "\t"):
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False,
                             skipinitialspace=True)
        except Exception as exc:  # pandas raises several parser error types
            err = type(exc).__name__
            df = None
            continue
        if df.shape[1] >= 2:
            break
    if df is None:
        raise DataError(f"The file could not be read as a CSV ({err}).")
    if df.shape[1] < 2:
        raise DataError("Only one column was found. Please upload a comma-separated CSV file.")
    if len(df) == 0:
        raise DataError("The CSV has a header row but no data rows.")
    if len(df) > MAX_ROWS:
        raise DataError(f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,}.")
    return df


def _match_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map uploaded headers to the expected names, ignoring case/spaces/underscores."""
    expected = {_canon(c): c for c in REQUIRED + OPTIONAL}
    rename = {}
    for col in df.columns:
        key = _canon(col)
        if key in expected and expected[key] not in rename.values():
            rename[col] = expected[key]
    return df.rename(columns=rename)


def validate_columns(df: pd.DataFrame) -> list[str]:
    missing = [c for c in REQUIRED if c not in df.columns]
    if not any(c in df.columns for c in GROSS_ALTERNATIVES):
        missing.append("Gross_Sales_INR (or List_Price_INR)")
    return missing


def _clean_text(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    s = s.replace({"": np.nan, "nan": np.nan, "NaN": np.nan, "None": np.nan, "NA": np.nan, "N/A": np.nan})
    return s


def _unify_case(s: pd.Series) -> tuple[pd.Series, int]:
    """Merge values that differ only by letter case (keeps the most common spelling)."""
    vals = s.dropna()
    if vals.empty:
        return s, 0
    counts = vals.value_counts()
    best = {}
    for v in counts.index:  # most frequent first
        best.setdefault(v.lower(), v)
    mapped = s.map(lambda v: best.get(v.lower(), v) if isinstance(v, str) else v)
    changed = int((s.notna() & (mapped != s)).sum())
    return mapped, changed


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleanReport]:
    """Validate and clean a raw (all-string) DataFrame. Never mutates `raw`."""
    rep = CleanReport(rows_in=len(raw))
    df = _match_columns(raw.copy())
    missing = validate_columns(df)
    if missing:
        raise DataError(
            "The file is missing required column(s): " + ", ".join(missing)
            + ". Column names are matched ignoring case, spaces and underscores."
        )
    df = df[[c for c in df.columns if c in REQUIRED + OPTIONAL]]
    rep.optional_missing = [c for c in OPTIONAL if c not in df.columns]

    # Text columns
    for c in [*DIMENSIONS, "Return_Reason", "Order_ID", "Returned"]:
        if c in df.columns:
            df[c] = _clean_text(df[c])
    if "City" in df.columns:
        before = df["City"].copy()
        df["City"] = df["City"].map(lambda v: CITY_ALIASES.get(v.lower(), v) if isinstance(v, str) else v)
        n = int((df["City"] != before).fillna(False).sum())
        if n:
            rep.notes.append(f"Standardised {n:,} city names written in alternative spellings "
                             "(e.g. old and new names of the same city).")
    for c in DIMENSIONS + ["Return_Reason"]:
        if c in df.columns:
            df[c], n = _unify_case(df[c])
            if n:
                rep.notes.append(f"Merged {n:,} '{LABELS.get(c, c)}' values that differed only in letter case.")
            if c in DIMENSIONS:
                n_blank = int(df[c].isna().sum())
                if n_blank:
                    df[c] = df[c].fillna("Unknown")
                    rep.notes.append(f"{n_blank:,} blank '{LABELS.get(c, c)}' values labelled 'Unknown'.")

    # Numbers
    for c in NUMERIC:
        if c in df.columns:
            s = df[c].astype(str).str.replace(r"[₹,%\s]", "", regex=True)
            df[c] = pd.to_numeric(s.replace("", np.nan), errors="coerce")

    # Returned flag
    r = df["Returned"].fillna("").str.lower()
    bad_flag = ~r.isin(YES | NO)
    df["Returned"] = r.isin(YES)

    # Dates
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce", format="mixed", dayfirst=False)

    # Gross sales
    if "Gross_Sales_INR" not in df.columns:
        df["Gross_Sales_INR"] = df["List_Price_INR"] * df["Units"]
        rep.notes.append("Gross sales derived as List price x Units.")
    elif "List_Price_INR" in df.columns:
        fill = df["Gross_Sales_INR"].isna() & df["List_Price_INR"].notna() & df["Units"].notna()
        df.loc[fill, "Gross_Sales_INR"] = df.loc[fill, "List_Price_INR"] * df.loc[fill, "Units"]

    # Rows that cannot be used
    core = ["Order_Date", "Units", "Gross_Sales_INR", "Net_Sales_INR",
            "Unit_Cost_INR", "Delivery_Cost_INR", "Return_Handling_Cost_INR"]
    bad = df[core].isna().any(axis=1) | bad_flag
    bad |= (df["Units"] <= 0) | (df["Gross_Sales_INR"] <= 0) | (df["Net_Sales_INR"] < 0)
    bad |= (df[["Unit_Cost_INR", "Delivery_Cost_INR", "Return_Handling_Cost_INR"]] < 0).any(axis=1)
    bad |= df["Net_Sales_INR"] > df["Gross_Sales_INR"] * 1.01  # net cannot exceed gross
    if bad.any():
        rep.notes.append(f"Excluded {int(bad.sum()):,} rows with missing, unreadable or impossible "
                         "core values (dates, units, sales, costs or return flag).")
        df = df[~bad]

    # Duplicates
    n_dup = int(df.duplicated().sum())
    if n_dup:
        df = df.drop_duplicates()
        rep.notes.append(f"Removed {n_dup:,} exact duplicate rows.")
    if "Order_ID" in df.columns:
        d = df["Order_ID"].notna() & df["Order_ID"].duplicated(keep="first")
        if d.any():
            df = df[~d]
            rep.notes.append(f"Removed {int(d.sum()):,} rows with a repeated Order ID (first occurrence kept).")

    if df.empty:
        raise DataError("No usable rows remain after validation. Check that the numeric "
                        "columns contain numbers and that dates are valid.")

    # Return handling should only apply to returned orders; flag inconsistencies.
    odd = (~df["Returned"]) & (df["Return_Handling_Cost_INR"] > 0)
    if odd.any():
        rep.notes.append(f"{int(odd.sum()):,} non-returned orders carry a return-handling cost; "
                         "it is kept as recorded.")

    # Optional numeric sanity
    if "Customer_Rating" in df.columns:
        out = df["Customer_Rating"].notna() & ~df["Customer_Rating"].between(1, 5)
        if out.any():
            df.loc[out, "Customer_Rating"] = np.nan
            rep.notes.append(f"{int(out.sum()):,} ratings outside 1-5 treated as missing.")
        n_na = int(df["Customer_Rating"].isna().sum())
        if n_na:
            rep.notes.append(f"{n_na:,} orders ({n_na / len(df):.0%}) have no customer rating; "
                             "averages use rated orders only.")
    for c in ("Promised_Delivery_Hours", "Actual_Delivery_Hours"):
        if c in df.columns:
            neg = df[c] < 0
            if neg.any():
                df.loc[neg, c] = np.nan
                rep.notes.append(f"{int(neg.sum()):,} negative '{c}' values treated as missing.")
    if "Return_Reason" in df.columns:
        df.loc[~df["Returned"], "Return_Reason"] = np.nan
        df.loc[df["Returned"] & df["Return_Reason"].isna(), "Return_Reason"] = "Not stated"

    df = add_derived(df)
    rep.reconciliation = reconcile(df)
    rep.rows_out = len(df)
    return df.reset_index(drop=True), rep


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    ret = df["Returned"]
    df["Discount_Amount"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    # Effective discount from the actual prices (exact, unlike a rounded % column)
    df["Discount_Eff_Pct"] = (1 - df["Net_Sales_INR"] / df["Gross_Sales_INR"]) * 100
    if "Discount_Pct" not in df.columns:
        df["Discount_Pct"] = df["Discount_Eff_Pct"].round(1)
    df["Refund"] = np.where(ret, df["Net_Sales_INR"], 0.0)
    df["Net_Revenue"] = df["Net_Sales_INR"] - df["Refund"]
    df["Product_Cost"] = df["Unit_Cost_INR"] * df["Units"]
    df["Profit"] = (df["Net_Revenue"] - df["Product_Cost"]
                    - df["Delivery_Cost_INR"] - df["Return_Handling_Cost_INR"])
    bins = [-np.inf, 10, 20, 30, 40, np.inf]
    labels = ["0-10%", "10-20%", "20-30%", "30-40%", "40%+"]
    df["Discount_Band"] = pd.cut(df["Discount_Eff_Pct"], bins=bins, labels=labels, right=False).astype(str)
    if {"Promised_Delivery_Hours", "Actual_Delivery_Hours"} <= set(df.columns):
        delay = df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
        df["Delay_Hours"] = delay
        df["Late"] = (delay > 0).where(delay.notna())
        df["Delay_Band"] = pd.cut(delay, [-np.inf, 0, 6, 12, np.inf],
                                  labels=["On time", "Late 0-6h", "Late 6-12h", "Late 12h+"]).astype(str)
        df.loc[delay.isna(), "Delay_Band"] = "Unknown"
    if "Order_Date" in df.columns:
        df["Week"] = df["Order_Date"].dt.to_period("W-SUN").dt.start_time
    return df


def reconcile(df: pd.DataFrame) -> dict | None:
    """Compare our profit formula with a supplied profit column, if present."""
    if "Contribution_Profit_INR" not in df.columns:
        return None
    given = df["Contribution_Profit_INR"]
    ok = given.notna()
    diff = (df.loc[ok, "Profit"] - given[ok]).abs()
    return {
        "rows_compared": int(ok.sum()),
        "max_abs_diff": float(diff.max()) if len(diff) else 0.0,
        "rows_off_by_more_than_1": int((diff > 1).sum()),
        "total_given": float(given[ok].sum()),
        "total_computed": float(df.loc[ok, "Profit"].sum()),
    }


def load(data: bytes) -> tuple[pd.DataFrame, CleanReport]:
    return clean(read_csv_bytes(data))


# --------------------------------------------------------------------------
# Measures
# --------------------------------------------------------------------------

def safe_div(a, b):
    return float(a) / float(b) if b else float("nan")


def kpis(df: pd.DataFrame) -> dict:
    n = len(df)
    out = {
        "orders": n,
        "units": float(df["Units"].sum()),
        "gross_sales": float(df["Gross_Sales_INR"].sum()),
        "discounts": float(df["Discount_Amount"].sum()),
        "net_sales": float(df["Net_Sales_INR"].sum()),
        "refunds": float(df["Refund"].sum()),
        "net_revenue": float(df["Net_Revenue"].sum()),
        "product_cost": float(df["Product_Cost"].sum()),
        "delivery_cost": float(df["Delivery_Cost_INR"].sum()),
        "return_cost": float(df["Return_Handling_Cost_INR"].sum()),
        "profit": float(df["Profit"].sum()),
        "returns": int(df["Returned"].sum()),
        "loss_orders": int((df["Profit"] < 0).sum()),
    }
    out["margin"] = safe_div(out["profit"], out["net_revenue"])
    out["return_rate"] = safe_div(out["returns"], n)
    out["avg_discount"] = safe_div(out["discounts"], out["gross_sales"])
    out["aov"] = safe_div(out["net_sales"], n)
    out["loss_share"] = safe_div(out["loss_orders"], n)
    if "Late" in df.columns and df["Late"].notna().any():
        out["on_time_rate"] = 1 - float(df["Late"].dropna().astype(float).mean())
        out["avg_delay"] = float(df["Delay_Hours"].clip(lower=0).mean())
    if "Customer_Rating" in df.columns and df["Customer_Rating"].notna().any():
        out["rating"] = float(df["Customer_Rating"].mean())
        out["rating_coverage"] = float(df["Customer_Rating"].notna().mean())
    return out


def segment_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True, dropna=False)
    t = pd.DataFrame({
        "Orders": g.size(),
        "Net sales": g["Net_Sales_INR"].sum(),
        "Net revenue": g["Net_Revenue"].sum(),
        "Discounts": g["Discount_Amount"].sum(),
        "Gross sales": g["Gross_Sales_INR"].sum(),
        "Profit": g["Profit"].sum(),
        "Return rate": g["Returned"].mean(),
    })
    t["Margin"] = t["Profit"] / t["Net revenue"].replace(0, np.nan)
    t["Avg discount"] = t["Discounts"] / t["Gross sales"].replace(0, np.nan)
    t["Share of profit"] = t["Profit"] / t["Profit"].sum() if t["Profit"].sum() else np.nan
    if "Late" in df.columns:
        t["On-time rate"] = 1 - g["Late"].apply(lambda s: s.dropna().astype(float).mean())
    if "Customer_Rating" in df.columns:
        t["Avg rating"] = g["Customer_Rating"].mean()
    return t.drop(columns=["Gross sales"]).sort_values("Margin")


def profit_bridge(k: dict) -> list[tuple[str, float]]:
    return [
        ("Gross sales", k["gross_sales"]),
        ("Discounts", -k["discounts"]),
        ("Refunds (returns)", -k["refunds"]),
        ("Product cost", -k["product_cost"]),
        ("Delivery cost", -k["delivery_cost"]),
        ("Return handling", -k["return_cost"]),
    ]


# --------------------------------------------------------------------------
# What-if scenario model
# --------------------------------------------------------------------------

@dataclass
class Scenario:
    discount_cap: float | None = None          # max discount % allowed (None = no cap)
    cap_scope: list[str] | None = None         # campaigns the cap applies to (None = all)
    volume_loss_per_10pp: float = 0.0          # % of affected orders lost per 10pp discount removed
    return_reduction: float = 0.0              # % of in-scope returns avoided
    return_reasons: list[str] | None = None    # reasons in scope (None = all)
    delivery_cost_reduction: float = 0.0       # % reduction in delivery cost per order
    product_cost_reduction: float = 0.0        # % reduction in unit cost

    def is_baseline(self) -> bool:
        return (self.discount_cap is None and self.return_reduction == 0
                and self.delivery_cost_reduction == 0 and self.product_cost_reduction == 0)


def simulate(df: pd.DataFrame, s: Scenario) -> dict:
    """Expected outcome of a scenario, evaluated order by order.

    All levers act on the same orders at once, so interactions are captured
    and nothing is counted twice: an order that is lost (volume response)
    earns nothing, a return that is avoided earns the *capped* net sales,
    and cost reductions apply only to orders that still happen.
    """
    net = df["Net_Sales_INR"].to_numpy(float)
    gross = df["Gross_Sales_INR"].to_numpy(float)
    disc = df["Discount_Eff_Pct"].to_numpy(float)
    ret = df["Returned"].to_numpy(bool)
    pc = df["Product_Cost"].to_numpy(float) * (1 - s.product_cost_reduction / 100)
    dc = df["Delivery_Cost_INR"].to_numpy(float) * (1 - s.delivery_cost_reduction / 100)
    hc = df["Return_Handling_Cost_INR"].to_numpy(float)

    # 1. Discount cap
    new_net = net.copy()
    weight = np.ones(len(df))
    if s.discount_cap is not None:
        scope = np.ones(len(df), bool)
        if s.cap_scope is not None and "Campaign" in df.columns:
            scope = df["Campaign"].isin(s.cap_scope).to_numpy()
        hit = scope & (disc > s.discount_cap + 1e-9)
        new_net = np.where(hit, gross * (1 - s.discount_cap / 100), net)
        removed_pp = np.where(hit, disc - s.discount_cap, 0.0)
        weight = np.clip(1 - (s.volume_loss_per_10pp / 100) * removed_pp / 10, 0, 1)

    # 2. Avoided returns: probability that a historical return still happens
    p_ret = ret.astype(float)
    if s.return_reduction:
        in_scope = ret.copy()
        if s.return_reasons is not None and "Return_Reason" in df.columns:
            in_scope &= df["Return_Reason"].isin(s.return_reasons).to_numpy()
        p_ret = np.where(in_scope, 1 - s.return_reduction / 100, p_ret)

    kept_rev = (1 - p_ret) * new_net
    profit = weight * (kept_rev - pc - dc - p_ret * hc)
    revenue = float((weight * kept_rev).sum())
    orders = float(weight.sum())
    exp_returns = float((weight * p_ret).sum())
    gross_w = float((weight * gross).sum())
    return {
        "orders": orders,
        "net_sales": float((weight * new_net).sum()),
        "net_revenue": revenue,
        "profit": float(profit.sum()),
        "margin": safe_div(profit.sum(), revenue),
        "return_rate": safe_div(exp_returns, orders),
        "avg_discount": safe_div(gross_w - float((weight * new_net).sum()), gross_w),
        "product_cost": float((weight * pc).sum()),
        "delivery_cost": float((weight * dc).sum()),
        "return_cost": float((weight * p_ret * hc).sum()),
        "orders_lost": float(len(df) - orders),
    }


def lever_breakdown(df: pd.DataFrame, s: Scenario) -> pd.DataFrame:
    """Stand-alone effect of each active lever plus the interaction term,
    so that the parts add up exactly to the combined change."""
    base = simulate(df, Scenario())["profit"]
    parts = []
    if s.discount_cap is not None:
        parts.append(("Discount cap", Scenario(discount_cap=s.discount_cap, cap_scope=s.cap_scope,
                                               volume_loss_per_10pp=s.volume_loss_per_10pp)))
    if s.return_reduction:
        parts.append(("Fewer returns", Scenario(return_reduction=s.return_reduction,
                                                return_reasons=s.return_reasons)))
    if s.delivery_cost_reduction:
        parts.append(("Cheaper delivery", Scenario(delivery_cost_reduction=s.delivery_cost_reduction)))
    if s.product_cost_reduction:
        parts.append(("Lower product cost", Scenario(product_cost_reduction=s.product_cost_reduction)))
    rows = [(name, simulate(df, sc)["profit"] - base) for name, sc in parts]
    total = simulate(df, s)["profit"] - base
    standalone = sum(v for _, v in rows)
    if len(rows) > 1:
        rows.append(("Interaction between levers", total - standalone))
    out = pd.DataFrame(rows, columns=["Lever", "Profit change"])
    out.attrs["total"] = total
    return out


# --------------------------------------------------------------------------
# Goal seeking
# --------------------------------------------------------------------------

@dataclass
class GoalResult:
    status: str               # "already_met" | "found" | "unattainable" | "not_found"
    intensity: float | None   # 0..1 share of the allowed range used
    scenario: Scenario | None
    outcome: dict | None
    best_outcome: dict
    method: str
    message: str


def scenario_at(t: float, levers: dict, fixed: Scenario, max_discount: float) -> Scenario:
    """Interpolate each selected lever from 'no change' (t=0) to its limit (t=1)."""
    s = Scenario(**{**fixed.__dict__})
    if "discount_cap" in levers:
        floor = levers["discount_cap"]
        s.discount_cap = max_discount - t * (max_discount - floor)
        if t == 0:
            s.discount_cap = None
    if "return_reduction" in levers:
        s.return_reduction = t * levers["return_reduction"]
    if "delivery_cost_reduction" in levers:
        s.delivery_cost_reduction = t * levers["delivery_cost_reduction"]
    if "product_cost_reduction" in levers:
        s.product_cost_reduction = t * levers["product_cost_reduction"]
    return s


def goal_seek(df: pd.DataFrame, metric: str, target: float, levers: dict,
              fixed: Scenario | None = None, tol: float = 1e-4) -> GoalResult:
    """Find the smallest common intensity t in [0, 1] at which all selected
    levers, moved together towards their limits, reach the target.

    metric: "profit" (INR) or "margin" (fraction).
    levers: {lever_name: limit}, e.g. {"discount_cap": 30, "return_reduction": 25}.
    fixed:  settings of levers that are not being solved for (e.g. volume response).

    When the volume response is zero every lever can only raise profit and
    margin, so the outcome is non-decreasing in t: bisection is exact and a
    shortfall at t = 1 proves the target is out of reach within the limits.
    With a volume response the outcome may rise and then fall, so a grid
    search is used and a miss is reported as "not found" rather than proven.
    """
    fixed = fixed or Scenario()
    if not levers:
        raise ValueError("Select at least one lever.")
    max_disc = float(np.ceil(df["Discount_Eff_Pct"].max()))
    f = lambda t: simulate(df, scenario_at(t, levers, fixed, max_disc))  # noqa: E731
    met = lambda o: o[metric] >= target - (1e-9 if metric == "margin" else 0.5)  # noqa: E731

    o0 = f(0.0)
    monotone = fixed.volume_loss_per_10pp == 0 or "discount_cap" not in levers
    if met(o0):
        return GoalResult("already_met", 0.0, scenario_at(0, levers, fixed, max_disc), o0, o0,
                          "none", "The target is already met with no change to the selected levers.")
    if monotone:
        o1 = f(1.0)
        if not met(o1):
            return GoalResult("unattainable", None, None, None, o1, "bisection (monotone)",
                              "Not achievable: even with every selected lever at its limit the "
                              "target is missed. Because each lever can only improve the result "
                              "under these assumptions, this is a proven shortfall within the "
                              "stated limits (not a search failure).")
        lo, hi = 0.0, 1.0
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if met(f(mid)):
                hi = mid
            else:
                lo = mid
        return GoalResult("found", hi, scenario_at(hi, levers, fixed, max_disc), f(hi), o1,
                          "bisection (monotone)", "Target reached.")
    grid = np.linspace(0, 1, 401)
    outs = [f(t) for t in grid]
    best = max(outs, key=lambda o: o[metric])
    for t, o in zip(grid, outs):
        if met(o):
            return GoalResult("found", float(t), scenario_at(t, levers, fixed, max_disc), o, best,
                              "grid search (401 points)", "Target reached.")
    return GoalResult("not_found", None, None, None, best, "grid search (401 points)",
                      "No solution was found by the grid search. Because the assumed volume "
                      "response can make results fall as discounts are cut, this is not a proof "
                      "that the target is impossible: try different limits or lever mixes.")


# --------------------------------------------------------------------------
# Insights (all computed from the data in hand)
# --------------------------------------------------------------------------

def fmt_inr(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(x)
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:,.2f} Cr"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:,.2f} L"
    return f"{sign}₹{a:,.0f}"


def insights(df: pd.DataFrame) -> list[dict]:
    """Ranked findings computed from the current data. Each item:
    {title, detail, impact (INR, for ranking), area}."""
    out: list[dict] = []
    if len(df) < 20:
        return out
    k = kpis(df)

    # Discount depth
    band = segment_table(df, "Discount_Band")
    neg = band[band["Profit"] < 0]
    if not neg.empty:
        out.append({
            "area": "Discounting",
            "title": f"Orders discounted {', '.join(neg.index)} lose money",
            "detail": (f"They make up {neg['Orders'].sum() / k['orders']:.0%} of orders but lose "
                       f"{fmt_inr(-neg['Profit'].sum())} (margin {neg['Profit'].sum() / neg['Net revenue'].sum():.0%}). "
                       f"Return rate in these bands is {(df[df['Discount_Band'].isin(neg.index)]['Returned'].mean()):.0%} "
                       f"vs {k['return_rate']:.0%} overall."),
            "impact": float(-neg["Profit"].sum()),
        })
    lo, hi = band["Margin"].idxmax(), band["Margin"].idxmin()
    if lo != hi:
        out.append({
            "area": "Discounting",
            "title": "Margin falls steeply as discounts deepen",
            "detail": (f"Margin is {band.loc[lo, 'Margin']:.0%} at {lo} discount but {band.loc[hi, 'Margin']:.0%} "
                       f"at {hi}. Discounts total {fmt_inr(k['discounts'])}, "
                       f"{k['avg_discount']:.0%} of gross sales."),
            "impact": float(k["discounts"]) * 0.1,
        })

    # Returns
    if k["returns"]:
        r = df[df["Returned"]]
        lost = float(r["Net_Sales_INR"].sum() + r["Return_Handling_Cost_INR"].sum())
        txt = (f"{k['return_rate']:.0%} of orders are returned. Returned orders lose "
               f"{fmt_inr(-r['Profit'].sum())} in total (refunded sales, written-off product cost, "
               f"two-way logistics).")
        if "Return_Reason" in df.columns:
            rr = r.groupby("Return_Reason")["Profit"].sum().sort_values()
            txt += f" Largest reason by loss: {rr.index[0]} ({fmt_inr(-rr.iloc[0])})."
        out.append({"area": "Returns", "title": "Returns are the largest single profit leak",
                    "detail": txt, "impact": lost})

    # Dimensions
    for dim in DIMENSIONS:
        if dim not in df.columns or df[dim].nunique() < 2:
            continue
        t = segment_table(df, dim)
        t = t[t["Orders"] >= max(10, 0.01 * len(df))]
        if len(t) < 2:
            continue
        worst, best = t.index[0], t.index[-1]
        spread = t.loc[best, "Margin"] - t.loc[worst, "Margin"]
        # Profit uplift if worst segment reached overall margin
        gap = (k["margin"] - t.loc[worst, "Margin"]) * t.loc[worst, "Net revenue"]
        lossy = t[t["Profit"] < 0]
        title = (f"{LABELS[dim]}: {worst} is loss-making" if t.loc[worst, "Profit"] < 0
                 else f"{LABELS[dim]}: {worst} has the weakest margin")
        detail = (f"{worst}: margin {t.loc[worst, 'Margin']:.1%}, return rate {t.loc[worst, 'Return rate']:.0%}, "
                  f"avg discount {t.loc[worst, 'Avg discount']:.0%} vs {best}: margin {t.loc[best, 'Margin']:.1%}. ")
        if len(lossy) > 1:
            detail += f"{len(lossy)} {LABELS[dim].lower()} values are loss-making in total. "
        if gap > 0:
            detail += f"Bringing {worst} to the overall margin would add about {fmt_inr(gap)}."
        out.append({"area": LABELS[dim], "title": title, "detail": detail,
                    "impact": float(max(gap, 0)) + (abs(t.loc[worst, 'Profit']) if t.loc[worst, 'Profit'] < 0 else 0),
                    "spread": float(spread)})

    # Delivery
    if "Delay_Band" in df.columns and df["Late"].notna().any():
        d = segment_table(df[df["Delay_Band"] != "Unknown"], "Delay_Band")
        if "On time" in d.index and len(d) > 1:
            late = df["Late"] == True  # noqa: E712
            detail = (f"{late.mean():.0%} of orders arrive after the promised time. ")
            if "Customer_Rating" in df.columns and df["Customer_Rating"].notna().any():
                detail += (f"Average rating is {df.loc[~late, 'Customer_Rating'].mean():.2f} for on-time "
                           f"vs {df.loc[late, 'Customer_Rating'].mean():.2f} for late orders; ")
            detail += (f"return rate {df.loc[~late, 'Returned'].mean():.0%} vs {df.loc[late, 'Returned'].mean():.0%}, "
                       f"margin {d.loc['On time', 'Margin']:.0%} vs "
                       f"{df.loc[late, 'Profit'].sum() / df.loc[late, 'Net_Revenue'].sum():.0%}.")
            out.append({"area": "Delivery", "title": "Late deliveries go with lower ratings and more returns",
                        "detail": detail,
                        "impact": float(max(0, (df.loc[late, 'Returned'].mean() - df.loc[~late, 'Returned'].mean()))
                                        * late.sum() * df['Net_Sales_INR'].mean())})

    # Loss-making orders
    if k["loss_orders"]:
        lo_df = df[df["Profit"] < 0]
        out.append({"area": "Order economics",
                    "title": f"{k['loss_share']:.0%} of orders lose money",
                    "detail": (f"Loss-making orders cost {fmt_inr(-lo_df['Profit'].sum())}; without them profit would be "
                               f"{fmt_inr(df.loc[df['Profit'] >= 0, 'Profit'].sum())} instead of {fmt_inr(k['profit'])}. "
                               f"{lo_df['Returned'].mean():.0%} of them are returns and their average discount "
                               f"is {lo_df['Discount_Amount'].sum() / lo_df['Gross_Sales_INR'].sum():.0%}."),
                    "impact": float(-lo_df["Profit"].sum())})
    out.sort(key=lambda x: x["impact"], reverse=True)
    return out


def filter_df(df: pd.DataFrame, dims: dict[str, list[str]], date_range=None) -> pd.DataFrame:
    m = np.ones(len(df), bool)
    for c, vals in dims.items():
        if c in df.columns and vals is not None:
            m &= df[c].isin(vals).to_numpy()
    if date_range is not None:
        a, b = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        m &= ((df["Order_Date"] >= a) & (df["Order_Date"] < b + pd.Timedelta(days=1))).to_numpy()
    return df[m]
