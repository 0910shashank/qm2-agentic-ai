"""Profitability Decision-Support App (Streamlit).

Run locally:  .venv/bin/python -m streamlit run app.py
Data is uploaded by the user, held only in this browser session's memory,
and never written to disk or sent anywhere.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics as A

st.set_page_config(page_title="Profitability Decision Support", page_icon="🦇", layout="wide")

# ---------------------------------------------------------------- styling
# Vampire theme. Chart colours come from a CVD-validated dark-mode palette:
# moonlit violet = profit / magnitude, blood red = loss, pale silver = totals.
BG, BONE, CRIMSON = "#0d0608", "#eadfd3", "#c1121f"
POS, NEG, GREY, SILVER = "#9887ef", "#eb6263", "#8a7f86", "#c9c3d6"
CATEGORICAL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
DIVERGING = [[0, "#eb6263"], [0.5, "#3a3236"], [1, "#9887ef"]]

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@500;700&family=Pirata+One&display=swap');
      .stApp {background:
            radial-gradient(ellipse at top, rgba(139,0,0,0.28) 0%, rgba(13,6,8,0) 55%),
            radial-gradient(ellipse at bottom right, rgba(75,0,30,0.25) 0%, rgba(13,6,8,0) 60%), #0d0608;}
      section[data-testid="stSidebar"] {background: linear-gradient(180deg, #1c0b10 0%, #0d0608 100%);
            border-right: 1px solid rgba(193,18,31,0.35);}
      h1 {font-family: 'Pirata One', 'UnifrakturCook', Georgia, serif !important; color: #e0313d !important;
            letter-spacing: 0.04em; font-weight: 400 !important; text-shadow: 0 0 18px rgba(193,18,31,0.55);}
      h2, h3, h4 {font-family: 'Cinzel', Georgia, serif !important; color: #eadfd3 !important;
            letter-spacing: 0.03em;}
      h2::after, h3::after {content: ""; display: block; width: 72px; height: 2px; margin-top: 6px;
            background: linear-gradient(90deg, #c1121f, transparent);}
      button[data-baseweb="tab"] p {font-family: 'Cinzel', Georgia, serif; letter-spacing: 0.02em;}
      button[data-baseweb="tab"][aria-selected="true"] p {color: #e0313d;}
      div[data-baseweb="tab-highlight"] {background-color: #c1121f;}
      div[data-testid="stMetric"] {background: linear-gradient(160deg, rgba(60,8,16,0.55), rgba(20,8,12,0.85));
            border-radius: 6px; padding: 10px 14px; border: 1px solid rgba(193,18,31,0.35);
            box-shadow: inset 0 0 18px rgba(0,0,0,0.6), 0 0 10px rgba(139,0,0,0.18);}
      div[data-testid="stMetricLabel"] p {font-size: 0.85rem; font-family: 'Cinzel', Georgia, serif;
            color: #bfb2a6; letter-spacing: 0.02em;}
      div[data-testid="stMetricValue"] {color: #f3e9de;}
      .insight {border-left: 3px solid #c1121f; padding: 8px 14px; margin: 6px 0 12px 0;
            background: linear-gradient(90deg, rgba(139,0,0,0.22), rgba(20,8,12,0.2)); border-radius: 3px;}
      .hyp {border-left: 3px solid #9887ef; padding: 8px 14px; background: rgba(152,135,239,0.09);
            border-radius: 3px; margin-bottom: 10px;}
      hr {border-color: rgba(193,18,31,0.35) !important;}
      div[data-testid="stFileUploaderDropzone"] {border: 1px dashed rgba(193,18,31,0.6);
            background: rgba(60,8,16,0.35);}
    </style>
    """,
    unsafe_allow_html=True,
)


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=10, r=10, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(size=13, color=BONE, family="Georgia, serif"),
                      hoverlabel=dict(font_size=13, bgcolor="#1c0b10", bordercolor=CRIMSON, font_color=BONE),
                      legend=dict(orientation="h", y=-0.18),
                      title_font=dict(size=16, family="Cinzel, Georgia, serif", color=BONE))
    fig.update_xaxes(showgrid=False, linecolor="rgba(234,223,211,0.25)")
    fig.update_yaxes(gridcolor="rgba(234,223,211,0.08)", zerolinecolor="rgba(234,223,211,0.35)")
    return fig


def inr(x) -> str:
    return A.fmt_inr(x)


def pct(x, d=1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def delta_inr(new, old) -> str:
    return ("+" if new - old >= 0 else "") + inr(new - old)


def delta_pp(new, old) -> str:
    return f"{(new - old) * 100:+.1f} pp"


# ---------------------------------------------------------------- session data
DATA_KEYS = ("data", "report", "file_sig", "saved_scenarios", "goal_result")
WIDGET_PREFIXES = ("f_", "sc_", "gs_", "ap_")


def clear_session_data() -> None:
    for k in list(st.session_state.keys()):
        if k in DATA_KEYS or k.startswith(WIDGET_PREFIXES):
            del st.session_state[k]


with st.sidebar:
    st.title("🦇 Profit Decision Support")
    st.caption("Upload an order-level CSV to analyse what drives profitability.")
    st.warning("**Public classroom app.** Do not upload confidential or personal data. "
               "Uploads stay in this session's memory only and are cleared when removed.", icon="🔒")
    upload = st.file_uploader("Upload orders CSV", type=["csv", "txt"], key="uploader",
                              help="Any filename is accepted if the required columns are present.")

if upload is None:
    clear_session_data()
else:
    raw_bytes = upload.getvalue()
    sig = hashlib.sha256(raw_bytes).hexdigest() + str(getattr(upload, "file_id", upload.name))
    if st.session_state.get("file_sig") != sig:
        clear_session_data()
        st.session_state["file_sig"] = sig
        try:
            df_all, report = A.load(raw_bytes)
            st.session_state["data"], st.session_state["report"] = df_all, report
        except A.DataError as e:
            st.session_state["data"], st.session_state["report"] = None, str(e)
        except Exception as e:  # noqa: BLE001 - never show raw data in errors
            st.session_state["data"], st.session_state["report"] = None, (
                f"Unexpected problem while reading the file ({type(e).__name__}). "
                "Please check it is a valid CSV with the required columns.")
    del raw_bytes


def show_expected_columns() -> None:
    req = pd.DataFrame({
        "Column": A.REQUIRED + ["Gross_Sales_INR or List_Price_INR"],
        "Meaning": ["Order date", "Units ordered", "Sales value after discount (₹)", "Product cost per unit (₹)",
                    "Outbound delivery cost (₹)", "Reverse-logistics cost if returned (₹)",
                    "Yes / No", "Sales before discount, or list price per unit (₹)"],
    })
    opt = ", ".join(c for c in A.OPTIONAL if c not in ("Gross_Sales_INR", "List_Price_INR"))
    st.dataframe(req, hide_index=True, width="stretch")
    st.caption(f"Optional columns that unlock more analysis: {opt}. "
               "Names are matched ignoring case, spaces and underscores.")


if upload is None:
    st.title("🦇 Profitability Decision Support")
    st.info("👈 **Upload your orders CSV in the sidebar to begin.** Nothing is pre-loaded: "
            "the app analyses only the file you upload, in your session only.", icon="📤")
    st.markdown("#### What the app does")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("**Diagnose**<br>Sales, discounts, returns, costs and profit, reconciled order by order.",
                unsafe_allow_html=True)
    c2.markdown("**Explain**<br>Which categories, campaigns, products, channels and cities drive losses.",
                unsafe_allow_html=True)
    c3.markdown("**Test decisions**<br>What-if scenarios for discounts, returns and costs.", unsafe_allow_html=True)
    c4.markdown("**Set targets**<br>Goal-seek the changes needed to reach a profit or margin target.",
                unsafe_allow_html=True)
    st.markdown("#### Expected file format")
    show_expected_columns()
    st.stop()

df_all = st.session_state.get("data")
report = st.session_state.get("report")
if df_all is None:
    st.title("🦇 Profitability Decision Support")
    st.error(f"**This file can't be used.** {report}", icon="⚠️")
    st.markdown("#### Expected file format")
    show_expected_columns()
    st.stop()

# ---------------------------------------------------------------- filters
dims = [d for d in A.DIMENSIONS if d in df_all.columns]
color_maps = {d: {v: CATEGORICAL[i % len(CATEGORICAL)] for i, v in enumerate(sorted(df_all[d].unique()))}
              for d in dims}

with st.sidebar:
    st.success(f"Loaded **{len(df_all):,}** orders from *{upload.name}*", icon="✅")
    st.header("Filters")
    st.caption("Filters apply to every tab, including scenarios and goal seeking.")
    dmin, dmax = df_all["Order_Date"].min().date(), df_all["Order_Date"].max().date()
    date_range = st.date_input("Order date range", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                               key="f_dates", format="YYYY-MM-DD")
    if not isinstance(date_range, (list, tuple)) or len(date_range) != 2:
        st.caption("Select both a start and an end date.")
        date_range = (dmin, dmax)
    selections = {}
    for d in dims:
        opts = sorted(df_all[d].unique())
        sel = st.multiselect(A.LABELS[d], opts, default=[], key=f"f_{d}", placeholder="All")
        selections[d] = sel or None
    ret_filter = st.radio("Orders", ["All", "Kept only", "Returned only"], horizontal=True, key="f_ret")
    if st.button("Reset filters"):
        for k in [k for k in st.session_state if k.startswith("f_")]:
            del st.session_state[k]
        st.rerun()

df = A.filter_df(df_all, selections, date_range)
if ret_filter == "Kept only":
    df = df[~df["Returned"]]
elif ret_filter == "Returned only":
    df = df[df["Returned"]]

st.title("🦇 Profitability Decision Support")
filtered = len(df) != len(df_all)
st.caption(f"Analysing **{len(df):,}** of {len(df_all):,} orders"
           + (" (filtered)" if filtered else "") + f" · {date_range[0]} to {date_range[1]} · "
           "All figures are **actual historical results** unless labelled *scenario*.")

if df.empty:
    st.warning("No orders match the current filters. Widen the filters or press **Reset filters** in the sidebar.",
               icon="🔎")
    st.stop()

K = A.kpis(df)

tabs = st.tabs(["🦇 Overview", "🩸 Profit drivers", "⚰️ Returns & delivery", "📜 Management insights",
                "⚗️ What-if scenarios", "🗡️ Goal seek", "🕯️ Action plan", "📖 Definitions & data"])


# ================================================================ OVERVIEW
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Net sales (after discount)", inr(K["net_sales"]), help="Value of all orders after discount, before returns.")
    c[1].metric("Net revenue (after returns)", inr(K["net_revenue"]), help="Net sales minus refunds on returned orders.")
    c[2].metric("Contribution profit", inr(K["profit"]))
    c[3].metric("Profit margin", pct(K["margin"]), help="Contribution profit ÷ Net revenue (after returns).")
    c = st.columns(4)
    c[0].metric("Orders", f"{K['orders']:,}", help=f"{K['units']:,.0f} units")
    c[1].metric("Return rate", pct(K["return_rate"]), help="Returned orders ÷ all orders")
    c[2].metric("On-time delivery", pct(K.get("on_time_rate")), help="Delivered within the promised hours")
    c[3].metric("Avg customer rating", f"{K['rating']:.2f} / 5" if "rating" in K else "n/a",
                help=f"Rated orders only ({pct(K.get('rating_coverage'), 0)} of orders have a rating)")
    c = st.columns(4)
    c[0].metric("Gross sales (list value)", inr(K["gross_sales"]))
    c[1].metric("Discounts given", inr(K["discounts"]), help=f"{pct(K['avg_discount'])} of gross sales")
    c[2].metric("Loss-making orders", pct(K["loss_share"]), help=f"{K['loss_orders']:,} orders with negative profit")
    c[3].metric("Average order value", inr(K["aov"]), help="Net sales ÷ orders")

    left, right = st.columns([1.1, 1])
    with left:
        steps = A.profit_bridge(K)
        fig = go.Figure(go.Waterfall(
            x=[s[0] for s in steps] + ["Contribution profit"],
            y=[s[1] for s in steps] + [K["profit"]],
            measure=["absolute"] + ["relative"] * (len(steps) - 1) + ["total"],
            increasing=dict(marker_color=POS), decreasing=dict(marker_color=NEG),
            totals=dict(marker_color=SILVER), connector=dict(line=dict(color=GREY, width=1)),
            text=[inr(s[1]) for s in steps] + [inr(K["profit"])], textposition="outside",
            hovertemplate="%{x}: %{text}<extra></extra>"))
        style(fig, 420).update_layout(title="Where gross sales go: profit bridge", showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Of every ₹100 of list value, ₹{K['profit'] / K['gross_sales'] * 100:.1f} remains as "
                   f"contribution profit. Discounts take ₹{K['discounts'] / K['gross_sales'] * 100:.1f}, "
                   f"refunds ₹{K['refunds'] / K['gross_sales'] * 100:.1f}, product cost "
                   f"₹{K['product_cost'] / K['gross_sales'] * 100:.1f}.")
    with right:
        wk = df.groupby("Week").agg(net=("Net_Sales_INR", "sum"), rev=("Net_Revenue", "sum"),
                                    profit=("Profit", "sum"), n=("Units", "size")).reset_index()
        wk["margin"] = wk["profit"] / wk["rev"]
        fig = px.bar(wk, x="Week", y="net", title="Weekly net sales",
                     labels={"net": "Net sales (₹)", "Week": "Week starting"})
        fig.update_traces(marker_color=POS, hovertemplate="Week of %{x|%d %b}<br>Net sales ₹%{y:,.0f}<extra></extra>")
        st.plotly_chart(style(fig, 200), width="stretch")
        fig = px.line(wk, x="Week", y="margin", markers=True, title="Weekly profit margin",
                      labels={"margin": "Margin", "Week": "Week starting"})
        fig.update_traces(line=dict(color=POS, width=2), marker=dict(size=8),
                          hovertemplate="Week of %{x|%d %b}<br>Margin %{y:.1%}<extra></extra>")
        fig.update_yaxes(tickformat=".0%")
        fig.add_hline(y=0, line_color=GREY, line_width=1)
        st.plotly_chart(style(fig, 200), width="stretch")
        st.caption("Partial first/last weeks contain fewer days. Sales and margin are shown on separate charts "
                   "so each has its own scale.")


# ================================================================ DRIVERS
with tabs[1]:
    options = dims + ["Discount_Band"] + (["Delay_Band"] if "Delay_Band" in df.columns else [])
    dim = st.radio("Break down profitability by", options, format_func=lambda d: A.LABELS[d],
                   horizontal=True, key="f_driver_dim")
    t = A.segment_table(df, dim)
    if dim == "Discount_Band":
        t = t.reindex([b for b in ["0-10%", "10-20%", "20-30%", "30-40%", "40%+"] if b in t.index])
    elif dim == "Delay_Band":
        t = t.reindex([b for b in ["On time", "Late 0-6h", "Late 6-12h", "Late 12h+", "Unknown"] if b in t.index])
    else:
        t = t.sort_values("Profit")
    tt = t.reset_index().rename(columns={dim: A.LABELS[dim]})
    lab = A.LABELS[dim]
    a, b = st.columns(2)
    with a:
        colors = [POS if v >= 0 else NEG for v in tt["Profit"]]
        fig = go.Figure(go.Bar(y=tt[lab].astype(str), x=tt["Profit"], orientation="h", marker_color=colors,
                               text=[inr(v) for v in tt["Profit"]], textposition="auto",
                               customdata=np.stack([tt["Orders"], tt["Net revenue"]], axis=1),
                               hovertemplate="<b>%{y}</b><br>Profit ₹%{x:,.0f}<br>Orders %{customdata[0]:,}"
                                             "<br>Net revenue ₹%{customdata[1]:,.0f}<extra></extra>"))
        style(fig, max(300, 34 * len(tt) + 100)).update_layout(title=f"Contribution profit by {lab.lower()}",
                                                                xaxis_title="Contribution profit (₹)")
        st.plotly_chart(fig, width="stretch")
    with b:
        colors = [POS if v >= 0 else NEG for v in tt["Margin"]]
        fig = go.Figure(go.Bar(y=tt[lab].astype(str), x=tt["Margin"], orientation="h", marker_color=colors,
                               text=[pct(v) for v in tt["Margin"]], textposition="auto",
                               hovertemplate="<b>%{y}</b><br>Margin %{x:.1%}<extra></extra>"))
        fig.add_vline(x=K["margin"], line_dash="dot", line_color=GREY,
                      annotation_text=f"Overall {pct(K['margin'])}", annotation_position="top")
        style(fig, max(300, 34 * len(tt) + 100)).update_layout(title=f"Profit margin by {lab.lower()}",
                                                                xaxis_title="Margin on net revenue")
        fig.update_xaxes(tickformat=".0%")
        st.plotly_chart(fig, width="stretch")

    st.markdown(f"**Segment scorecard: {lab.lower()}** (red = below overall margin)")
    show = tt.copy()
    fmt = {"Net sales": "₹{:,.0f}", "Net revenue": "₹{:,.0f}", "Discounts": "₹{:,.0f}", "Profit": "₹{:,.0f}",
           "Return rate": "{:.1%}", "Margin": "{:.1%}", "Avg discount": "{:.1%}", "Share of profit": "{:.1%}",
           "On-time rate": "{:.1%}", "Avg rating": "{:.2f}", "Orders": "{:,}"}
    st.dataframe(show.style.format({k: v for k, v in fmt.items() if k in show.columns}, na_rep="–")
                 .map(lambda v: f"color: {NEG}" if isinstance(v, float) and v < K["margin"] else "",
                      subset=["Margin"]),
                 hide_index=True, width="stretch")

    st.divider()
    st.subheader("Relationships behind the margins")
    a, b = st.columns(2)
    with a:
        if len(dims) >= 2:
            r1 = st.selectbox("Rows", dims, index=0, format_func=lambda d: A.LABELS[d], key="f_hm_r")
            r2 = st.selectbox("Columns", [d for d in dims if d != r1], index=0,
                              format_func=lambda d: A.LABELS[d], key="f_hm_c")
            g = df.groupby([r1, r2]).agg(p=("Profit", "sum"), r=("Net_Revenue", "sum"), n=("Profit", "size"))
            g["m"] = np.where(g["r"] > 0, g["p"] / g["r"].where(g["r"] > 0), np.nan)
            g.loc[g["n"] < 20, "m"] = np.nan
            piv = g["m"].unstack()
            npiv = g["n"].unstack()
            lim = max(0.05, float(np.nanmax(np.abs(piv.to_numpy()))) if np.isfinite(piv.to_numpy()).any() else 0.05)
            fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns.astype(str), y=piv.index.astype(str),
                                       zmin=-lim, zmax=lim, colorscale=DIVERGING, xgap=2, ygap=2,
                                       customdata=npiv.values,
                                       text=[[pct(v, 0) if np.isfinite(v) else "" for v in row] for row in piv.values],
                                       texttemplate="%{text}",
                                       hovertemplate="%{y} × %{x}<br>Margin %{z:.1%}<br>Orders %{customdata}<extra></extra>",
                                       colorbar=dict(tickformat=".0%", title="Margin")))
            style(fig, max(320, 30 * len(piv) + 120)).update_layout(
                title=f"Margin heatmap: {A.LABELS[r1]} × {A.LABELS[r2]}")
            st.plotly_chart(fig, width="stretch")
            st.caption("Red = loss-making combinations, blue = profitable. Cells with fewer than 20 orders are blank.")
    with b:
        if "Product" in df.columns:
            p = df.groupby("Product").agg(disc=("Discount_Amount", "sum"), gross=("Gross_Sales_INR", "sum"),
                                          ret=("Returned", "mean"), profit=("Profit", "sum"),
                                          rev=("Net_Revenue", "sum"), n=("Profit", "size")).reset_index()
            p["disc"] = p["disc"] / p["gross"]
            p["margin"] = p["profit"] / p["rev"]
            p["Result"] = np.where(p["profit"] >= 0, "Profitable", "Loss-making")
            fig = px.scatter(p, x="ret", y="margin", size="n", hover_name="Product", color="Result",
                             color_discrete_map={"Profitable": POS, "Loss-making": NEG},
                             custom_data=["disc", "n", "profit"],
                             title="Products: return rate vs margin (bubble = orders)")
            fig.update_traces(marker=dict(line=dict(width=2, color=BG)),
                              hovertemplate="<b>%{hovertext}</b><br>Return rate %{x:.1%}<br>Margin %{y:.1%}"
                                            "<br>Avg discount %{customdata[0]:.1%}<br>Orders %{customdata[1]:,}"
                                            "<br>Profit ₹%{customdata[2]:,.0f}<extra></extra>")
            fig.update_xaxes(tickformat=".0%", title="Return rate")
            fig.update_yaxes(tickformat=".0%", title="Margin")
            st.plotly_chart(style(fig, 420), width="stretch")
    band = A.segment_table(df, "Discount_Band").reindex(
        [x for x in ["0-10%", "10-20%", "20-30%", "30-40%", "40%+"] if x in df["Discount_Band"].unique()])
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(x=band.index, y=band["Margin"], marker_color=[POS if v >= 0 else NEG for v in band["Margin"]],
                               text=[pct(v) for v in band["Margin"]], textposition="outside",
                               customdata=band["Orders"],
                               hovertemplate="Discount %{x}<br>Margin %{y:.1%}<br>Orders %{customdata:,}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%")
        style(fig, 320).update_layout(title="Margin by discount depth", xaxis_title="Discount band")
        st.plotly_chart(fig, width="stretch")
    with b:
        fig = go.Figure(go.Bar(x=band.index, y=band["Return rate"], marker_color=POS,
                               text=[pct(v) for v in band["Return rate"]], textposition="outside",
                               hovertemplate="Discount %{x}<br>Return rate %{y:.1%}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%")
        style(fig, 320).update_layout(title="Return rate by discount depth", xaxis_title="Discount band")
        st.plotly_chart(fig, width="stretch")
    st.caption("These are historical associations, not proof of cause: deep discounts may coincide with "
               "particular campaigns, products or customers that also behave differently.")


# ================================================================ RETURNS & DELIVERY
with tabs[2]:
    rd = df[df["Returned"]]
    c = st.columns(4)
    c[0].metric("Returned orders", f"{K['returns']:,}", help=pct(K["return_rate"]) + " of orders")
    c[1].metric("Refunded sales", inr(K["refunds"]))
    c[2].metric("Loss on returned orders", inr(rd["Profit"].sum()),
                help="Total contribution profit of returned orders (refund + written-off product + logistics)")
    c[3].metric("Return handling cost", inr(K["return_cost"]))
    a, b = st.columns(2)
    with a:
        if "Return_Reason" in df.columns and not rd.empty:
            rr = rd.groupby("Return_Reason").agg(n=("Profit", "size"), loss=("Profit", "sum")).reset_index()
            rr["loss"] = -rr["loss"]
            rr = rr.sort_values("loss")
            fig = go.Figure(go.Bar(y=rr["Return_Reason"], x=rr["loss"], orientation="h", marker_color=NEG,
                                   text=[inr(v) for v in rr["loss"]], textposition="auto", customdata=rr["n"],
                                   hovertemplate="%{y}<br>Profit lost ₹%{x:,.0f}<br>Returns %{customdata:,}<extra></extra>"))
            style(fig, 340).update_layout(title="Profit lost on returns, by reason", xaxis_title="Loss (₹)")
            st.plotly_chart(fig, width="stretch")
        elif rd.empty:
            st.info("No returned orders in the current selection.")
    with b:
        rdim = st.selectbox("Return rate by", dims or ["Discount_Band"], format_func=lambda d: A.LABELS[d],
                            key="f_ret_dim")
        rt = df.groupby(rdim).agg(rate=("Returned", "mean"), n=("Returned", "size")).sort_values("rate").reset_index()
        fig = go.Figure(go.Bar(y=rt[rdim].astype(str), x=rt["rate"], orientation="h", marker_color=POS,
                               text=[pct(v) for v in rt["rate"]], textposition="auto", customdata=rt["n"],
                               hovertemplate="%{y}<br>Return rate %{x:.1%}<br>Orders %{customdata:,}<extra></extra>"))
        fig.add_vline(x=K["return_rate"], line_dash="dot", line_color=GREY,
                      annotation_text=f"Overall {pct(K['return_rate'])}")
        fig.update_xaxes(tickformat=".0%")
        style(fig, max(300, 30 * len(rt) + 100)).update_layout(title=f"Return rate by {A.LABELS[rdim].lower()}")
        st.plotly_chart(fig, width="stretch")
    if "Return_Reason" in df.columns and dims and not rd.empty:
        cdim = st.selectbox("Return reasons within", dims, format_func=lambda d: A.LABELS[d], key="f_ret_mix")
        mix = rd.groupby([cdim, "Return_Reason"]).size().reset_index(name="Returns")
        reasons = sorted(rd["Return_Reason"].unique())
        fig = px.bar(mix, x=cdim, y="Returns", color="Return_Reason", category_orders={"Return_Reason": reasons},
                     color_discrete_sequence=CATEGORICAL, title=f"Return reasons by {A.LABELS[cdim].lower()}")
        fig.update_layout(bargap=0.3, legend_title_text="Reason")
        fig.update_traces(marker_line_color=BG, marker_line_width=2)
        st.plotly_chart(style(fig, 360), width="stretch")

    if "Delay_Band" in df.columns:
        st.subheader("Delivery performance")
        dl = df[df["Delay_Band"] != "Unknown"]
        order = [x for x in ["On time", "Late 0-6h", "Late 6-12h", "Late 12h+"] if x in dl["Delay_Band"].unique()]
        g = dl.groupby("Delay_Band").agg(n=("Profit", "size"), ret=("Returned", "mean"),
                                         rating=("Customer_Rating", "mean") if "Customer_Rating" in dl else ("Profit", "size"),
                                         profit=("Profit", "sum"), rev=("Net_Revenue", "sum")).reindex(order)
        g["margin"] = g["profit"] / g["rev"]
        c = st.columns(3)
        if "Customer_Rating" in dl.columns:
            fig = go.Figure(go.Bar(x=g.index, y=g["rating"], marker_color=POS, text=[f"{v:.2f}" for v in g["rating"]],
                                   textposition="outside", customdata=g["n"],
                                   hovertemplate="%{x}<br>Avg rating %{y:.2f}<br>Orders %{customdata:,}<extra></extra>"))
            fig.update_yaxes(range=[0, 5.3])
            c[0].plotly_chart(style(fig, 300).update_layout(title="Avg customer rating"), width="stretch")
        fig = go.Figure(go.Bar(x=g.index, y=g["ret"], marker_color=POS, text=[pct(v) for v in g["ret"]],
                               textposition="outside", hovertemplate="%{x}<br>Return rate %{y:.1%}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%")
        c[1].plotly_chart(style(fig, 300).update_layout(title="Return rate"), width="stretch")
        fig = go.Figure(go.Bar(x=g.index, y=g["margin"], marker_color=[POS if v >= 0 else NEG for v in g["margin"]],
                               text=[pct(v) for v in g["margin"]], textposition="outside",
                               hovertemplate="%{x}<br>Margin %{y:.1%}<extra></extra>"))
        fig.update_yaxes(tickformat=".0%")
        c[2].plotly_chart(style(fig, 300).update_layout(title="Profit margin"), width="stretch")
        if dims:
            odim = st.selectbox("On-time rate by", dims, index=len(dims) - 1, format_func=lambda d: A.LABELS[d],
                                key="f_ot_dim")
            ot = dl.groupby(odim).agg(ot=("Late", lambda s: 1 - s.astype(float).mean()),
                                      delay=("Delay_Hours", lambda s: s.clip(lower=0).mean())).sort_values("ot").reset_index()
            fig = go.Figure(go.Bar(x=ot[odim].astype(str), y=ot["ot"], marker_color=POS,
                                   text=[pct(v, 0) for v in ot["ot"]], textposition="outside", customdata=ot["delay"],
                                   hovertemplate="%{x}<br>On-time %{y:.1%}<br>Avg delay %{customdata:.1f} h<extra></extra>"))
            fig.update_yaxes(tickformat=".0%", range=[0, 1.1])
            st.plotly_chart(style(fig, 300).update_layout(title=f"On-time delivery rate by {A.LABELS[odim].lower()}"),
                            width="stretch")
        st.caption("Late = actual delivery hours exceed promised hours. Ratings use rated orders only. "
                   "Associations between lateness, ratings and returns are not proof of cause.")


# ================================================================ INSIGHTS
with tabs[3]:
    st.subheader("Management Insights")
    st.caption("Generated automatically from the data currently selected, ranked by estimated profit at stake. "
               "They describe historical patterns; they do not prove cause and effect.")
    ins = A.insights(df)
    if not ins:
        st.info("Too few orders in the current selection to produce reliable insights (minimum 20).")
    hl = st.columns(3)
    hl[0].metric("Contribution profit", inr(K["profit"]), help="Actual, historical")
    hl[1].metric("Margin on net revenue", pct(K["margin"]))
    hl[2].metric("Profit lost on returned orders", inr(-df.loc[df["Returned"], "Profit"].sum()))
    for i, item in enumerate(ins, 1):
        st.markdown(f"<div class='insight'><b>{i}. [{item['area']}] {item['title']}</b><br>{item['detail']}</div>",
                    unsafe_allow_html=True)
    if ins:
        st.markdown("**What this suggests management should look at first:** the items at the top of this list. "
                    "Use **What-if scenarios** to size possible fixes and **Goal seek** to test what it would take "
                    "to reach a target.")


# ================================================================ WHAT-IF
def scenario_controls(prefix: str, data: pd.DataFrame) -> A.Scenario:
    max_d = float(np.ceil(data["Discount_Eff_Pct"].max()))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1 · Discount policy**")
        use_cap = st.toggle("Cap the maximum discount", key=f"{prefix}use_cap")
        cap, scope, vol = None, None, 0.0
        if use_cap:
            cap = st.slider("Maximum discount allowed (%)", 0.0, max_d, min(30.0, max_d), 0.5, key=f"{prefix}cap")
            if "Campaign" in data.columns:
                camps = sorted(data["Campaign"].unique())
                sc = st.multiselect("Apply cap to campaigns", camps, default=camps, key=f"{prefix}scope",
                                    help="Leave all selected to apply the cap to every order.")
                scope = sc if sc and len(sc) < len(camps) else (sc if sc else [])
                if not sc:
                    st.caption("No campaigns selected: the cap affects no orders.")
            vol = st.slider("Orders lost per 10 pp of discount removed (%)", 0.0, 50.0, 0.0, 1.0, key=f"{prefix}vol",
                            help="Assumption about customers who would not buy at the smaller discount. "
                                 "0 = no customer reaction (optimistic). Lost orders earn nothing.")
        st.markdown("**2 · Returns**")
        rr = st.slider("Returns avoided (%)", 0.0, 100.0, 0.0, 1.0, key=f"{prefix}ret",
                       help="Share of historical returns (in the reasons chosen) that would become kept orders.")
        reasons = None
        if "Return_Reason" in data.columns and data["Returned"].any():
            all_r = sorted(data.loc[data["Returned"], "Return_Reason"].unique())
            sel = st.multiselect("Return reasons targeted", all_r, default=all_r, key=f"{prefix}reasons")
            reasons = sel if len(sel) < len(all_r) else None
            if not sel:
                reasons = []
    with c2:
        st.markdown("**3 · Delivery cost**")
        dc = st.slider("Delivery cost reduction per order (%)", 0.0, 50.0, 0.0, 1.0, key=f"{prefix}dc",
                       help="e.g. better carrier rates, route density, packaging.")
        st.markdown("**4 · Product cost**")
        pc = st.slider("Product (unit) cost reduction (%)", 0.0, 30.0, 0.0, 0.5, key=f"{prefix}pc",
                       help="e.g. supplier negotiation. Applies to all units, including returned ones.")
    return A.Scenario(discount_cap=cap, cap_scope=scope, volume_loss_per_10pp=vol, return_reduction=rr,
                      return_reasons=reasons, delivery_cost_reduction=dc, product_cost_reduction=pc)


with tabs[4]:
    st.subheader("What-if scenario analysis")
    st.markdown("<div class='hyp'><b>Hypothetical estimates.</b> Each lever is applied order by order to the "
                f"<b>{len(df):,} orders currently selected</b>. Levers interact (e.g. an avoided return earns the "
                "<i>capped</i> price), so nothing is double-counted. Results are expected values under the stated "
                "assumptions, not forecasts or guarantees.</div>", unsafe_allow_html=True)
    S = scenario_controls("sc_", df)
    base = A.simulate(df, A.Scenario())
    res = A.simulate(df, S)
    st.markdown("#### Current (actual) vs scenario (estimated)")
    c = st.columns(5)
    c[0].metric("Contribution profit", inr(res["profit"]), delta_inr(res["profit"], base["profit"]))
    c[1].metric("Profit margin", pct(res["margin"]), delta_pp(res["margin"], base["margin"]))
    c[2].metric("Net revenue", inr(res["net_revenue"]), delta_inr(res["net_revenue"], base["net_revenue"]))
    c[3].metric("Return rate", pct(res["return_rate"]), delta_pp(res["return_rate"], base["return_rate"]),
                delta_color="inverse")
    c[4].metric("Orders", f"{res['orders']:,.0f}", f"{res['orders'] - base['orders']:+,.0f}")

    comp = pd.DataFrame({
        "Measure": ["Orders", "Net sales", "Net revenue", "Product cost", "Delivery cost", "Return handling",
                    "Contribution profit", "Profit margin", "Return rate", "Avg discount"],
        "Actual (historical)": [base["orders"], base["net_sales"], base["net_revenue"], base["product_cost"],
                                base["delivery_cost"], base["return_cost"], base["profit"], base["margin"],
                                base["return_rate"], base["avg_discount"]],
        "Scenario (estimated)": [res["orders"], res["net_sales"], res["net_revenue"], res["product_cost"],
                                 res["delivery_cost"], res["return_cost"], res["profit"], res["margin"],
                                 res["return_rate"], res["avg_discount"]],
    })
    comp["Change"] = comp["Scenario (estimated)"] - comp["Actual (historical)"]

    def fmt_row(row):
        m = row["Measure"]
        if m in ("Profit margin", "Return rate", "Avg discount"):
            return [m, pct(row.iloc[1]), pct(row.iloc[2]), f"{row.iloc[3] * 100:+.1f} pp"]
        if m == "Orders":
            return [m, f"{row.iloc[1]:,.0f}", f"{row.iloc[2]:,.0f}", f"{row.iloc[3]:+,.0f}"]
        return [m, inr(row.iloc[1]), inr(row.iloc[2]), delta_inr(row.iloc[2], row.iloc[1])]

    a, b = st.columns([1, 1.2])
    with a:
        st.dataframe(pd.DataFrame([fmt_row(r) for _, r in comp.iterrows()], columns=comp.columns),
                     hide_index=True, width="stretch")
        if S.is_baseline():
            st.caption("✔ No levers changed: the scenario equals the actual baseline.")
    with b:
        bd = A.lever_breakdown(df, S)
        if bd.empty:
            st.info("Move a lever to see how much each one contributes.")
        else:
            fig = go.Figure(go.Waterfall(
                x=["Actual profit"] + bd["Lever"].tolist() + ["Scenario profit"],
                y=[base["profit"]] + bd["Profit change"].tolist() + [res["profit"]],
                measure=["absolute"] + ["relative"] * len(bd) + ["total"],
                increasing=dict(marker_color=POS), decreasing=dict(marker_color=NEG),
                totals=dict(marker_color=SILVER), connector=dict(line=dict(color=GREY, width=1)),
                text=[inr(base["profit"])] + [delta_inr(v, 0) for v in bd["Profit change"]] + [inr(res["profit"])],
                textposition="outside", hovertemplate="%{x}: %{text}<extra></extra>"))
            style(fig, 380).update_layout(title="Profit change by lever (stand-alone + interaction)", showlegend=False)
            st.plotly_chart(fig, width="stretch")
            st.caption("Each bar is the lever's effect on its own; 'Interaction' is the extra (or overlap) "
                       "when levers are combined, so the bars add up exactly to the scenario total.")

    st.markdown("#### Save and compare scenarios")
    saved = st.session_state.setdefault("saved_scenarios", {})
    c1, c2, c3 = st.columns([2, 1, 1])
    name = c1.text_input("Scenario name", value=f"Scenario {len(saved) + 1}", key="sc_name", max_chars=40)
    if c2.button("💾 Save scenario", width="stretch"):
        nm = (name or "").strip() or f"Scenario {len(saved) + 1}"
        saved[nm] = S
        st.toast(f"Saved '{nm}'")
    if c3.button("🗑️ Clear saved", width="stretch", disabled=not saved):
        saved.clear()
        st.rerun()
    if saved:
        rows = [{"Scenario": "Actual (historical)", "Profit": base["profit"], "Margin": base["margin"],
                 "Net revenue": base["net_revenue"], "Return rate": base["return_rate"], "Orders": base["orders"],
                 "Settings": "–"}]
        for nm, sc in saved.items():
            o = A.simulate(df, sc)
            desc = []
            if sc.discount_cap is not None:
                desc.append(f"cap {sc.discount_cap:g}%" + (f" ({len(sc.cap_scope)} campaigns)" if sc.cap_scope is not None else "")
                            + (f", vol −{sc.volume_loss_per_10pp:g}%/10pp" if sc.volume_loss_per_10pp else ""))
            if sc.return_reduction:
                desc.append(f"returns −{sc.return_reduction:g}%")
            if sc.delivery_cost_reduction:
                desc.append(f"delivery −{sc.delivery_cost_reduction:g}%")
            if sc.product_cost_reduction:
                desc.append(f"product cost −{sc.product_cost_reduction:g}%")
            rows.append({"Scenario": nm, "Profit": o["profit"], "Margin": o["margin"], "Net revenue": o["net_revenue"],
                         "Return rate": o["return_rate"], "Orders": o["orders"], "Settings": "; ".join(desc) or "no change"})
        cmp_df = pd.DataFrame(rows)
        st.dataframe(cmp_df.style.format({"Profit": "₹{:,.0f}", "Net revenue": "₹{:,.0f}", "Margin": "{:.1%}",
                                          "Return rate": "{:.1%}", "Orders": "{:,.0f}"}),
                     hide_index=True, width="stretch")
        fig = go.Figure(go.Bar(x=cmp_df["Scenario"], y=cmp_df["Profit"],
                               marker_color=[GREY] + [POS] * (len(cmp_df) - 1),
                               text=[inr(v) for v in cmp_df["Profit"]], textposition="outside",
                               hovertemplate="%{x}<br>Profit ₹%{y:,.0f}<extra></extra>"))
        st.plotly_chart(style(fig, 320).update_layout(title="Contribution profit: actual vs saved scenarios"),
                        width="stretch")
        st.caption("Saved scenarios are re-evaluated on the current filter selection.")

    with st.expander("Sensitivity: how profit responds to each lever on its own"):
        lever = st.selectbox("Lever", ["Maximum discount", "Returns avoided", "Delivery cost reduction",
                                       "Product cost reduction"], key="sc_sens")
        max_d = float(np.ceil(df["Discount_Eff_Pct"].max()))
        if lever == "Maximum discount":
            xs = np.linspace(max_d, 0, 41)
            mk = lambda x: A.Scenario(discount_cap=x, volume_loss_per_10pp=S.volume_loss_per_10pp)  # noqa: E731
            xl = "Maximum discount allowed (%)"
        elif lever == "Returns avoided":
            xs = np.linspace(0, 100, 41)
            mk = lambda x: A.Scenario(return_reduction=x)  # noqa: E731
            xl = "Returns avoided (%)"
        elif lever == "Delivery cost reduction":
            xs = np.linspace(0, 50, 41)
            mk = lambda x: A.Scenario(delivery_cost_reduction=x)  # noqa: E731
            xl = "Delivery cost reduction (%)"
        else:
            xs = np.linspace(0, 30, 41)
            mk = lambda x: A.Scenario(product_cost_reduction=x)  # noqa: E731
            xl = "Product cost reduction (%)"
        sens = pd.DataFrame([{"x": x, "profit": A.simulate(df, mk(x))["profit"]} for x in xs])
        fig = px.line(sens, x="x", y="profit", markers=False)
        fig.update_traces(line=dict(color=POS, width=2),
                          hovertemplate=xl + " %{x:.1f}<br>Profit ₹%{y:,.0f}<extra></extra>")
        fig.add_hline(y=base["profit"], line_dash="dot", line_color=GREY, annotation_text="Actual profit")
        if lever == "Maximum discount":
            fig.update_xaxes(autorange="reversed")
        st.plotly_chart(style(fig, 320).update_layout(title=f"Estimated profit vs {xl.lower()}",
                                                      xaxis_title=xl, yaxis_title="Profit (₹)"), width="stretch")
        if lever == "Maximum discount":
            st.caption(f"Uses the volume-response assumption currently set above "
                       f"({S.volume_loss_per_10pp:g}% of orders lost per 10 pp). Reading left to right = tighter cap.")


# ================================================================ GOAL SEEK
with tabs[5]:
    st.subheader("Goal seek: what would it take to hit a target?")
    st.markdown("<div class='hyp'><b>How it works.</b> Choose a target and the levers management is willing to use, "
                "each with a <b>limit</b> (the most it could realistically change). The app moves all chosen levers "
                "together, in proportion, from <i>no change</i> towards their limits, and finds the <b>smallest</b> "
                "move that reaches the target. Results are estimates under the same assumptions as the What-if tab.</div>",
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        metric = st.radio("Target type", ["Profit margin", "Contribution profit"], horizontal=True, key="gs_metric")
        if metric == "Profit margin":
            tgt = st.number_input("Target margin (% of net revenue)", min_value=-100.0, max_value=99.0,
                                  value=round(min(99.0, K["margin"] * 100 + 5), 1), step=0.5, key="gs_tm")
            target, mkey = tgt / 100, "margin"
            st.caption(f"Current margin: {pct(K['margin'])}")
        else:
            tgt = st.number_input("Target contribution profit (₹)", value=float(round(K["profit"] * 1.25, -3)),
                                  step=10000.0, format="%.0f", key="gs_tp")
            target, mkey = tgt, "profit"
            st.caption(f"Current profit: {inr(K['profit'])}")
    with c2:
        st.markdown("**Levers and their limits**")
        max_d = float(np.ceil(df["Discount_Eff_Pct"].max()))
        levers = {}
        if st.checkbox("Discount cap", value=True, key="gs_use_cap"):
            levers["discount_cap"] = st.slider("Lowest acceptable maximum discount (%)", 0.0, max_d,
                                               min(20.0, max_d), 0.5, key="gs_cap")
        if st.checkbox("Avoid returns", value=True, key="gs_use_ret"):
            levers["return_reduction"] = st.slider("At most this share of returns avoided (%)", 0.0, 100.0, 30.0,
                                                   1.0, key="gs_ret")
        if st.checkbox("Cut delivery cost", key="gs_use_dc"):
            levers["delivery_cost_reduction"] = st.slider("At most (%)", 0.0, 50.0, 10.0, 1.0, key="gs_dc")
        if st.checkbox("Cut product cost", key="gs_use_pc"):
            levers["product_cost_reduction"] = st.slider("At most (%) ", 0.0, 30.0, 5.0, 0.5, key="gs_pc")
        vol = st.slider("Assumed orders lost per 10 pp of discount removed (%)", 0.0, 50.0, 0.0, 1.0, key="gs_vol",
                        help="0 = customers do not react to smaller discounts. A positive value is more cautious.")

    if not levers:
        st.warning("Select at least one lever.")
    else:
        gr = A.goal_seek(df, mkey, target, levers, A.Scenario(volume_loss_per_10pp=vol))
        show_v = (lambda o: pct(o["margin"])) if mkey == "margin" else (lambda o: inr(o["profit"]))
        if gr.status == "already_met":
            st.success(f"✅ **Already met.** Actual {metric.lower()} is {show_v(gr.best_outcome)}, at or above the target.")
        elif gr.status == "found":
            s = gr.scenario
            st.success(f"✅ **Target reachable** using {gr.intensity:.0%} of the allowed range of each lever "
                       f"(method: {gr.method}).")
            rows = []
            if "discount_cap" in levers:
                rows.append(("Maximum discount", "no cap" , f"{s.discount_cap:.1f}%",
                             f"{(df['Discount_Eff_Pct'] > s.discount_cap + 1e-9).mean():.0%} of orders affected"))
            if "return_reduction" in levers:
                rows.append(("Returns avoided", "0%", f"{s.return_reduction:.1f}%",
                             f"≈{s.return_reduction / 100 * K['returns']:,.0f} fewer returns"))
            if "delivery_cost_reduction" in levers:
                rows.append(("Delivery cost per order", "0%", f"−{s.delivery_cost_reduction:.1f}%", ""))
            if "product_cost_reduction" in levers:
                rows.append(("Product unit cost", "0%", f"−{s.product_cost_reduction:.1f}%", ""))
            st.dataframe(pd.DataFrame(rows, columns=["Lever", "Today", "Required change", "Note"]),
                         hide_index=True, width="stretch")
            o = gr.outcome
            c = st.columns(4)
            c[0].metric("Estimated profit", inr(o["profit"]), delta_inr(o["profit"], K["profit"]))
            c[1].metric("Estimated margin", pct(o["margin"]), delta_pp(o["margin"], K["margin"]))
            c[2].metric("Estimated return rate", pct(o["return_rate"]), delta_pp(o["return_rate"], K["return_rate"]),
                        delta_color="inverse")
            c[3].metric("Estimated orders", f"{o['orders']:,.0f}", f"{o['orders'] - K['orders']:+,.0f}")
            bd = A.lever_breakdown(df, s)
            if not bd.empty:
                st.dataframe(bd.assign(**{"Profit change": bd["Profit change"].map(lambda v: delta_inr(v, 0))}),
                             hide_index=True, width="stretch")
        elif gr.status == "unattainable":
            st.error(f"❌ **Not achievable within these limits (proven).** The best possible result with every "
                     f"selected lever at its limit is {show_v(gr.best_outcome)}. {gr.message}")
        else:
            st.warning(f"⚠️ **No solution found (not proven impossible).** Best result found: "
                       f"{show_v(gr.best_outcome)}. {gr.message}")

        # Feasibility curve
        max_dd = float(np.ceil(df["Discount_Eff_Pct"].max()))
        ts = np.linspace(0, 1, 26)
        curve = pd.DataFrame([{"t": t, "v": A.simulate(df, A.scenario_at(t, levers, A.Scenario(volume_loss_per_10pp=vol),
                                                                         max_dd))[mkey]} for t in ts])
        fig = px.line(curve, x="t", y="v")
        fig.update_traces(line=dict(color=POS, width=2),
                          hovertemplate="Share of allowed range %{x:.0%}<br>" +
                                        ("Margin %{y:.1%}" if mkey == "margin" else "Profit ₹%{y:,.0f}") + "<extra></extra>")
        fig.add_hline(y=target, line_dash="dash", line_color=NEG, annotation_text="Target")
        fig.update_xaxes(tickformat=".0%", title="How far each lever is moved towards its limit")
        fig.update_yaxes(tickformat=".0%" if mkey == "margin" else ",.0f", title=metric)
        st.plotly_chart(style(fig, 320).update_layout(title="Estimated result as levers are moved together"),
                        width="stretch")
        with st.expander("Method and assumptions"):
            st.markdown(f"""
- **Search:** all selected levers move together by the same share *t* (0 → 100%) of their allowed range; the
  smallest *t* meeting the target is reported. Method used here: **{gr.method}**.
- **Proven vs not found:** with no assumed volume loss, every lever can only raise profit and margin, so the result
  rises steadily with *t*. If the target is missed at 100%, it is **proven unattainable within these limits**.
  When a volume loss is assumed, cutting discounts can reduce orders and the curve can turn down, so a grid search
  is used and a miss means **no solution was found**, not that none exists.
- **Scope:** the {len(df):,} orders in the current filter selection; historical mix of products, prices and costs.
- **Not causal:** it assumes the levers can be changed without other effects (e.g. capping discounts does not
  change return behaviour, apart from the volume assumption). Results are estimates, not guarantees.
""")


# ================================================================ ACTION PLAN
with tabs[6]:
    st.subheader("Intervention priorities")
    st.caption("Candidate interventions are generated from the problem areas found in the selected data and "
               "sized with the same scenario model. Edit the settings, feasibility and confidence to reflect "
               "management's judgement; the priority score updates automatically.")
    cands = []
    max_d = float(np.ceil(df["Discount_Eff_Pct"].max()))
    band = A.segment_table(df, "Discount_Band")
    loss_bands = [b for b in ["40%+", "30-40%", "20-30%", "10-20%"] if b in band.index and band.loc[b, "Profit"] < 0]
    cap_default = {"40%+": 40.0, "30-40%": 30.0, "20-30%": 20.0, "10-20%": 10.0}.get(loss_bands[-1], 40.0) if loss_bands else 40.0
    cands.append(dict(Intervention=f"Cap discounts at {cap_default:g}% on all orders", Lever="cap_all", Setting=cap_default))
    if "Campaign" in df.columns and df["Campaign"].nunique() > 1:
        ct = A.segment_table(df, "Campaign")
        worst = ct.index[0]
        cands.append(dict(Intervention=f"Cap discounts at 20% in the '{worst}' campaign (lowest margin)",
                          Lever=f"cap_campaign::{worst}", Setting=20.0))
    if K["returns"]:
        if "Return_Reason" in df.columns:
            rr = df[df["Returned"]].groupby("Return_Reason")["Profit"].sum().sort_values()
            top = rr.index[:2].tolist()
            cands.append(dict(Intervention=f"Reduce returns for '{top[0]}'" + (f" and '{top[1]}'" if len(top) > 1 else "")
                              + " by 25% (e.g. better product information, quality checks)",
                              Lever="ret::" + "|".join(top), Setting=25.0))
        cands.append(dict(Intervention="Reduce all returns by 10%", Lever="ret_all", Setting=10.0))
    cands.append(dict(Intervention="Cut delivery cost per order by 10%", Lever="dc", Setting=10.0))
    cands.append(dict(Intervention="Negotiate product cost down by 3%", Lever="pc", Setting=3.0))

    def cand_scenario(lever: str, v: float) -> A.Scenario:
        if lever == "cap_all":
            return A.Scenario(discount_cap=v)
        if lever.startswith("cap_campaign::"):
            return A.Scenario(discount_cap=v, cap_scope=[lever.split("::", 1)[1]])
        if lever == "ret_all":
            return A.Scenario(return_reduction=v)
        if lever.startswith("ret::"):
            return A.Scenario(return_reduction=v, return_reasons=lever.split("::", 1)[1].split("|"))
        if lever == "dc":
            return A.Scenario(delivery_cost_reduction=v)
        return A.Scenario(product_cost_reduction=v)

    vol_ap = st.slider("Assumed orders lost per 10 pp of discount removed (%) for discount caps", 0.0, 50.0, 10.0, 1.0,
                       key="ap_vol", help="A cautious default is used here so discount actions are not overstated.")
    feas_default = {"cap_all": 4, "cap_campaign": 5, "ret": 3, "ret_all": 3, "dc": 3, "pc": 2}
    cd = pd.DataFrame(cands)
    cd["Feasibility (1-5)"] = [feas_default.get(l.split("::")[0], 3) for l in cd["Lever"]]
    cd["Confidence (1-5)"] = [4 if l.startswith("cap") else 3 for l in cd["Lever"]]
    edited = st.data_editor(
        cd, hide_index=True, width="stretch", key="ap_editor", disabled=["Intervention", "Lever"],
        column_config={
            "Lever": None,
            "Setting": st.column_config.NumberColumn("Setting (cap % or reduction %)", min_value=0.0, max_value=100.0,
                                                     step=0.5, help="For caps: the maximum discount. Otherwise: % reduction."),
            "Feasibility (1-5)": st.column_config.NumberColumn(min_value=1, max_value=5, step=1,
                                                               help="5 = easy, fast, cheap to implement"),
            "Confidence (1-5)": st.column_config.NumberColumn(min_value=1, max_value=5, step=1,
                                                              help="5 = confident the change is achievable as set"),
        })
    base_p = K["profit"]
    out = []
    for _, r in edited.iterrows():
        v = float(r["Setting"]) if pd.notna(r["Setting"]) else 0.0
        sc = cand_scenario(r["Lever"], v)
        if sc.discount_cap is not None:
            sc.volume_loss_per_10pp = vol_ap
        o = A.simulate(df, sc)
        f = int(r["Feasibility (1-5)"]) if pd.notna(r["Feasibility (1-5)"]) else 3
        cf = int(r["Confidence (1-5)"]) if pd.notna(r["Confidence (1-5)"]) else 3
        gain = o["profit"] - base_p
        out.append({"Intervention": r["Intervention"], "Est. profit change": gain,
                    "Est. margin change (pp)": (o["margin"] - K["margin"]) * 100,
                    "Orders affected / lost": o["orders_lost"], "Feasibility": f, "Confidence": cf,
                    "Priority score": max(gain, 0) * f * cf / 25})
    pr = pd.DataFrame(out).sort_values("Priority score", ascending=False).reset_index(drop=True)
    pr.index = pr.index + 1
    st.dataframe(pr.style.format({"Est. profit change": lambda v: delta_inr(v, 0), "Est. margin change (pp)": "{:+.1f}",
                                  "Orders affected / lost": "{:,.0f}", "Priority score": "₹{:,.0f}"}),
                 width="stretch")
    st.caption("Priority score = estimated profit gain × (feasibility × confidence ÷ 25): a risk-adjusted gain. "
               "Impacts are stand-alone; combining actions is not simply additive. Test combinations in "
               "**What-if scenarios**. 'Orders lost' reflects the volume assumption above.")
    fig = go.Figure(go.Bar(y=pr["Intervention"][::-1], x=pr["Est. profit change"][::-1], orientation="h",
                           marker_color=[POS if v >= 0 else NEG for v in pr["Est. profit change"][::-1]],
                           text=[delta_inr(v, 0) for v in pr["Est. profit change"][::-1]], textposition="auto",
                           hovertemplate="%{y}<br>Est. profit change ₹%{x:,.0f}<extra></extra>"))
    st.plotly_chart(style(fig, 60 * len(pr) + 120).update_layout(title="Estimated stand-alone profit impact (hypothetical)"),
                    width="stretch")
    st.markdown("**Suggested next steps for management**")
    st.markdown(
        "1. Start with the top-ranked actions; pilot them in one segment before a full roll-out.\n"
        "2. Track contribution margin, return rate and order volume weekly against the actual baseline shown here.\n"
        "3. Use a controlled test (e.g. cap discounts in some cities or weeks only) to measure the real customer "
        "response, then update the volume assumption.")


# ================================================================ DEFINITIONS
with tabs[7]:
    st.subheader("Measure definitions")
    st.markdown("""
| Measure | Calculation |
|---|---|
| **Gross sales** | List price × Units (value before any discount) |
| **Discounts** | Gross sales − Net sales |
| **Net sales** | Value of all orders after discount, before returns ("sales") |
| **Refunds** | Net sales of returned orders (returns assumed fully refunded) |
| **Net revenue** | Net sales − Refunds: revenue actually kept |
| **Product cost** | Unit cost × Units, for **all** orders, returned goods included (assumed written off, not resold) |
| **Delivery cost** | Outbound delivery cost, all orders |
| **Return handling cost** | Reverse-logistics cost, returned orders |
| **Contribution profit** | Net revenue − Product cost − Delivery cost − Return handling cost |
| **Profit margin** | Contribution profit ÷ **Net revenue** (after returns) |
| **Return rate** | Returned orders ÷ all orders |
| **On-time rate** | Orders with actual delivery hours ≤ promised hours ÷ orders with both values |
| **Avg rating** | Mean customer rating of rated orders only |
| **Avg discount** | Discounts ÷ Gross sales (value-weighted) |
""")
    st.markdown("Every rupee of gross sales is accounted for exactly once:")
    rec = pd.DataFrame({
        "Line": ["Gross sales", "− Discounts", "= Net sales", "− Refunds", "= Net revenue", "− Product cost",
                 "− Delivery cost", "− Return handling", "= Contribution profit"],
        "Amount": [K["gross_sales"], -K["discounts"], K["net_sales"], -K["refunds"], K["net_revenue"],
                   -K["product_cost"], -K["delivery_cost"], -K["return_cost"], K["profit"]],
    })
    check = K["gross_sales"] - K["discounts"] - K["refunds"] - K["product_cost"] - K["delivery_cost"] - K["return_cost"]
    rec["Amount"] = rec["Amount"].map(inr)
    st.dataframe(rec, hide_index=True, width="content")
    st.caption(f"Check: bridge total minus reported profit = ₹{check - K['profit']:,.2f}.")

    st.subheader("Data quality and reconciliation")
    rep = report
    c = st.columns(3)
    c[0].metric("Rows in file", f"{rep.rows_in:,}")
    c[1].metric("Rows used", f"{rep.rows_out:,}")
    c[2].metric("Rows excluded", f"{rep.rows_in - rep.rows_out:,}")
    if rep.reconciliation:
        r = rep.reconciliation
        if r["rows_off_by_more_than_1"] == 0:
            st.success(f"✔ The file's own profit column matches this app's formula on all {r['rows_compared']:,} rows "
                       f"(largest difference ₹{r['max_abs_diff']:.2f}). This confirms returned orders earn no revenue "
                       "and their product cost is not recovered.")
        else:
            st.warning(f"The file's profit column differs from the app's formula by more than ₹1 on "
                       f"{r['rows_off_by_more_than_1']:,} of {r['rows_compared']:,} rows (file total "
                       f"{inr(r['total_given'])} vs computed {inr(r['total_computed'])}). The app uses its own, "
                       "documented formula.")
    else:
        st.info("No profit column supplied, so the formula could not be cross-checked against the file.")
    for n in rep.notes:
        st.markdown(f"- {n}")
    if rep.optional_missing:
        st.caption("Optional columns not present (related analysis is hidden): " + ", ".join(rep.optional_missing))
    st.markdown("""
**Assumptions**
- Each row is one order; values are in Indian rupees (₹).
- The discount used in scenarios is computed from net and gross sales (the rounded discount % column is not used).
- Customer ratings are missing for some orders; averages exclude them rather than treating them as zero.
- Analysis is descriptive: patterns show *association*, not proven *causation*.
- Scenario and goal-seek figures are hypothetical estimates; actual results are always labelled *actual*.
""")
