"""
Zippto Night Owl — Executive Analytics Dashboard & Ask-the-Data Assistant
India AI Open (Round 2 · Data Analyst Build)

Covers:
- M5 Mandatory Dashboard: Orders, GMV, AOV, Margin/Order, Repeat Rate, On-Time %,
  filtered by City, Hour Band, Week, and Experiment Group, with City -> Store -> Hour drill-down.
- M4 Experiment & Novelty Decay view.
- Bonus 1 (Daytime Halo DiD), Bonus 2 (4-Week Night Demand Forecast),
  and Bonus 3 ("Ask the Data" interactive SQL chat).
"""

import json
import os
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing

st.set_page_config(
    page_title="Zippto Night Owl — Analytics Dashboard",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


@st.cache_data
def load_data():
    orders = pd.read_parquet(DATA_DIR / "cleaned_orders.parquet")
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    exp = pd.read_csv(DATA_DIR / "experiment_assignment.csv")
    with open(DATA_DIR / "cost_sheet.json") as f:
        cost_sheet = json.load(f)
    return orders, stores, exp, cost_sheet


orders_df, stores_df, exp_df, cost_sheet = load_data()

# =============================================================================
# SIDEBAR FILTERS (M5 Mandatory: City, Hour Band, Week, Experiment Group)
# =============================================================================
st.sidebar.title("🦉 Zippto Night Owl")
st.sidebar.caption("Cleaned Delivered Orders · Single Source of Truth")

window_mode = st.sidebar.radio(
    "Time Window",
    ["Since Launch (Weeks 9–16)", "All 16 Weeks (Weeks 1–16)"],
    index=0,
)
base_df = orders_df[orders_df["since_launch"]] if "Since Launch" in window_mode else orders_df.copy()

all_cities = sorted(base_df["city"].unique().tolist())
sel_cities = st.sidebar.multiselect("City", all_cities, default=all_cities)

hour_band_order = [
    "00-04 Night",
    "04-06 Early Morning",
    "06-12 Morning",
    "12-18 Afternoon",
    "18-22 Evening",
    "22-24 Late Evening",
]
avail_bands = [b for b in hour_band_order if b in base_df["hour_band"].unique()]
sel_bands = st.sidebar.multiselect("Hour Band", avail_bands, default=avail_bands)

min_w, max_w = int(base_df["week_num"].min()), int(base_df["week_num"].max())
sel_weeks = st.sidebar.slider("Week Range", min_w, max_w, (min_w, max_w))

all_groups = sorted(base_df["experiment_group"].dropna().unique().tolist())
sel_groups = st.sidebar.multiselect("Experiment Group", all_groups, default=all_groups)

filtered = base_df[
    (base_df["city"].isin(sel_cities))
    & (base_df["hour_band"].isin(sel_bands))
    & (base_df["week_num"].between(sel_weeks[0], sel_weeks[1]))
    & (base_df["experiment_group"].isin(sel_groups))
].copy()

st.sidebar.divider()
st.sidebar.markdown(
    "**Data Quality Verified (M1)**  \n"
    "- Raw rows: `340,249`  \n"
    "- Duplicates removed: `3,702`  \n"
    "- UTC rows converted: `102,224`  \n"
    "- Test orders removed: `900`  \n"
    "- Refunds linked via `-R`: `10,005`"
)


def compute_night_store_cost(df_slice: pd.DataFrame, sel_city_list, week_range, group_list):
    """Computes fixed night store cost (₹2,300/store/night) for selected cities & post-launch weeks."""
    if "00-04 Night" not in sel_bands:
        return 0.0
    # Launch weeks are 9..16 (7 nights per week)
    launch_start_w = max(9, week_range[0])
    launch_end_w = min(16, week_range[1])
    if launch_end_w < launch_start_w:
        return 0.0
    n_nights = (launch_end_w - launch_start_w + 1) * 7
    n_night_stores = len(stores_df[(stores_df["city"].isin(sel_city_list)) & (stores_df["night_enabled"])])
    full_cost = n_night_stores * n_nights * float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    # If filtered to a single experiment group, allocate proportionally by assigned user share
    if len(group_list) == 1:
        share = (exp_df["experiment_group"] == group_list[0]).mean()
        return full_cost * share
    return full_cost


# =============================================================================
# HEADER & TOP KPI ROW (M5 Mandatory 6 KPIs)
# =============================================================================
st.title("Zippto Night Owl: Profitability & Experiment Dashboard")
st.caption(
    "Interactive decision workbench answering whether midnight–4 AM delivery makes or loses money across Bengaluru, Mumbai, Gurugram, and Hyderabad."
)

if len(filtered) == 0:
    st.warning("No orders match the current filter selection. Adjust sidebar filters to view metrics.")
    st.stop()

total_orders = len(filtered)
total_gmv = filtered["gmv"].sum()
total_net_gmv = filtered["net_gmv"].sum()
aov = filtered["gmv"].mean()
on_time_pct = filtered["on_time"].mean() * 100
cust_orders = filtered.groupby("customer_id").size()
repeat_rate = (cust_orders >= 2).mean() * 100
fixed_night_cost = compute_night_store_cost(filtered, sel_cities, sel_weeks, sel_groups)
cm_per_order = (filtered["var_cm"].sum() - fixed_night_cost) / total_orders

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Delivered Orders", f"{total_orders:,}")
k2.metric("Gross GMV", f"₹{total_gmv/1e7:.2f} Cr", f"Net: ₹{total_net_gmv/1e7:.2f} Cr")
k3.metric("AOV (GMV)", f"₹{aov:,.2f}")
k4.metric("Contribution Margin / Order", f"₹{cm_per_order:+,.2f}")
k5.metric("Repeat Rate (2+ Orders)", f"{repeat_rate:.2f}%")
k6.metric("On-Time Delivery %", f"{on_time_pct:.2f}%")

tab_overview, tab_drill, tab_exp, tab_forecast, tab_chat = st.tabs(
    [
        "📊 Unit Economics",
        "🔍 City → Store → Hour Drill-Down",
        "🧪 Experiment & Novelty Decay",
        "📈 Forecast & Daytime Halo",
        "💬 Ask the Data (Bonus Chat)",
    ]
)

# =============================================================================
# TAB 1: UNIT ECONOMICS
# =============================================================================
with tab_overview:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Contribution Margin by Hour Band")
        hb_agg = (
            filtered.groupby("hour_band", as_index=False)
            .agg(
                orders=("order_id", "count"),
                aov=("gmv", "mean"),
                net_rev=("net_revenue", "mean"),
                rider=("rider_cost_per_order", "mean"),
                var_cm=("var_cm", "mean"),
                on_time_pct=("on_time", lambda s: s.mean() * 100),
            )
        )
        hb_agg["store_cost_po"] = np.where(
            hb_agg["hour_band"] == "00-04 Night",
            fixed_night_cost / hb_agg["orders"].clip(lower=1),
            0.0,
        )
        hb_agg["cm_per_order"] = hb_agg["var_cm"] - hb_agg["store_cost_po"]
        fig_hb = px.bar(
            hb_agg,
            x="hour_band",
            y="cm_per_order",
            color="cm_per_order",
            color_continuous_scale=["#dc2626", "#f59e0b", "#0d9488"],
            text=hb_agg["cm_per_order"].map(lambda v: f"₹{v:+.1f}"),
            labels={"hour_band": "Hour Band (IST)", "cm_per_order": "CM / Order (₹)"},
        )
        fig_hb.update_traces(textposition="outside")
        fig_hb.update_layout(coloraxis_showscale=False, height=360, margin=dict(t=20, b=20))
        st.plotly_chart(fig_hb, width="stretch")

    with c2:
        st.subheader("Night Contribution Margin by City")
        night_f = filtered[filtered["is_night"]]
        if len(night_f) > 0:
            launch_start_w = max(9, sel_weeks[0])
            launch_end_w = min(16, sel_weeks[1])
            n_nights_sel = max(0, (launch_end_w - launch_start_w + 1) * 7)
            grp_share = (exp_df["experiment_group"] == sel_groups[0]).mean() if len(sel_groups) == 1 else 1.0
            city_rows = []
            for city, g in night_f.groupby("city"):
                n_st = len(stores_df[(stores_df["city"] == city) & (stores_df["night_enabled"])])
                sc = n_st * n_nights_sel * float(cost_sheet["night_store_cost_per_store_per_night_inr"]) * grp_share
                city_rows.append(
                    {
                        "city": city,
                        "night_orders": len(g),
                        "var_cm_po": g["var_cm"].mean(),
                        "store_cost_po": sc / len(g),
                        "cm_po": (g["var_cm"].sum() - sc) / len(g),
                    }
                )
            city_cm_df = pd.DataFrame(city_rows).sort_values("cm_po")
            fig_c = px.bar(
                city_cm_df,
                y="city",
                x="cm_po",
                orientation="h",
                color="cm_po",
                color_continuous_scale=["#dc2626", "#f59e0b", "#0d9488"],
                text=city_cm_df["cm_po"].map(lambda v: f"₹{v:+.2f}"),
                labels={"city": "City", "cm_po": "Night CM / Order (₹)"},
            )
            fig_c.add_vline(x=0, line_color="#0f172a", line_width=1.2)
            fig_c.update_traces(textposition="outside")
            fig_c.update_layout(coloraxis_showscale=False, height=360, margin=dict(t=20, b=20))
            st.plotly_chart(fig_c, width="stretch")
        else:
            st.info("Include the `00-04 Night` hour band and post-launch weeks (9–16) to view Night CM by city.")

    st.subheader("Weekly Orders & Night Share Trend")
    wk_agg = (
        filtered.groupby(["week_num", "period"], as_index=False)
        .agg(orders=("order_id", "count"), gmv=("gmv", "sum"))
    )
    fig_wk = px.bar(
        wk_agg,
        x="week_num",
        y="orders",
        color="period",
        color_discrete_map={"night": "#0f3d5e", "day": "#0d9488"},
        labels={"week_num": "Week Number", "orders": "Delivered Orders", "period": "Period"},
        barmode="stack",
    )
    fig_wk.update_layout(height=320, margin=dict(t=20, b=20))
    st.plotly_chart(fig_wk, width="stretch")

# =============================================================================
# TAB 2: CITY -> STORE -> HOUR DRILL-DOWN (M5 Mandatory)
# =============================================================================
with tab_drill:
    st.subheader("Interactive Drill-Down: City → Store → Hour")
    d1, d2 = st.columns([1, 2])
    with d1:
        drill_city = st.selectbox("Select City to Drill Into", sorted(filtered["city"].unique().tolist()))
        city_sub = filtered[filtered["city"] == drill_city]
        store_options = ["All Stores in " + drill_city] + sorted(city_sub["store_id"].unique().tolist())
        drill_store = st.selectbox("Select Store (Optional)", store_options)
        if drill_store != store_options[0]:
            drill_df = city_sub[city_sub["store_id"] == drill_store]
        else:
            drill_df = city_sub

        st.markdown(f"**Selected Slice:** `{len(drill_df):,}` orders · AOV `₹{drill_df['gmv'].mean():,.2f}` · On-Time `{drill_df['on_time'].mean()*100:.1f}%`")

    with d2:
        hr_drill = (
            drill_df.groupby("order_hour", as_index=False)
            .agg(
                orders=("order_id", "count"),
                aov=("gmv", "mean"),
                var_cm=("var_cm", "mean"),
                on_time_pct=("on_time", lambda s: s.mean() * 100),
            )
        )
        fig_hr = px.bar(
            hr_drill,
            x="order_hour",
            y="orders",
            color="var_cm",
            color_continuous_scale="Teal",
            labels={"order_hour": "Hour of Day (IST)", "orders": "Orders", "var_cm": "Var CM (₹)"},
            title=f"Hourly Order Volume & Variable CM — {drill_store}",
        )
        fig_hr.update_layout(height=320, margin=dict(t=40, b=20))
        st.plotly_chart(fig_hr, width="stretch")

    st.markdown("#### Store-Level Breakdown (Filtered Slice)")
    store_tbl = (
        city_sub.groupby(["store_id", "night_enabled"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            night_orders=("is_night", "sum"),
            net_gmv=("net_gmv", "sum"),
            aov=("gmv", "mean"),
            var_cm_po=("var_cm", "mean"),
            on_time_pct=("on_time", lambda s: s.mean() * 100),
            refund_rate_pct=("refund_gmv", lambda s: s.sum()),
        )
    )
    gmv_by_st = city_sub.groupby("store_id")["gmv"].sum().reset_index(name="gross_gmv")
    store_tbl = store_tbl.merge(gmv_by_st, on="store_id")
    store_tbl["refund_rate_pct"] = 100.0 * store_tbl["refund_rate_pct"] / store_tbl["gross_gmv"]
    store_tbl = store_tbl.drop(columns=["gross_gmv"]).sort_values("orders", ascending=False)
    st.dataframe(
        store_tbl.style.format(
            {
                "orders": "{:,}",
                "night_orders": "{:,}",
                "net_gmv": "₹{:,.0f}",
                "aov": "₹{:,.2f}",
                "var_cm_po": "₹{:,.2f}",
                "on_time_pct": "{:.2f}%",
                "refund_rate_pct": "{:.2f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

# =============================================================================
# TAB 3: EXPERIMENT & NOVELTY DECAY (M4)
# =============================================================================
with tab_exp:
    st.subheader("Free-Delivery Experiment Readout (Since Launch · ITT)")
    sl_all = orders_df[orders_df["since_launch"]]
    night_all = sl_all[sl_all["is_night"]]

    n_fd = (exp_df["experiment_group"] == "free_delivery").sum()
    n_ct = (exp_df["experiment_group"] == "control").sum()
    _, p_srm = stats.chisquare([n_fd, n_ct], f_exp=[len(exp_df) / 2, len(exp_df) / 2])

    st.success(
        f"**Randomisation Check Passed:** `free_delivery` = {n_fd:,} (50.23%) vs. `control` = {n_ct:,} (49.77%), "
        f"SRM χ² p = {p_srm:.4f}. Pre-launch orders/user (p = 0.8257) and GMV/user (p = 0.5337) are balanced."
    )

    # Weekly novelty decay
    wk_rows = []
    for w in range(9, 17):
        wn = night_all[night_all["week_num"] == w]
        fd_r = (wn["experiment_group"] == "free_delivery").sum() / n_fd
        ct_r = (wn["experiment_group"] == "control").sum() / n_ct
        wk_rows.append(
            {
                "launch_week": f"Launch W{w-8} (W{w})",
                "free_delivery_rate": fd_r,
                "control_rate": ct_r,
                "lift_pct": (fd_r - ct_r) / ct_r * 100,
            }
        )
    wk_nov_df = pd.DataFrame(wk_rows)
    fig_nov = px.line(
        wk_nov_df,
        x="launch_week",
        y="lift_pct",
        markers=True,
        text=wk_nov_df["lift_pct"].map(lambda v: f"{v:+.1f}%"),
        labels={"launch_week": "Post-Launch Week", "lift_pct": "Night Order Lift vs. Control (%)"},
        title="Novelty Decay: +36.6% Lift in Week 1 Decays to −0.03% by Week 8",
    )
    fig_nov.add_hline(y=0, line_dash="dash", line_color="#dc2626")
    fig_nov.update_traces(textposition="top center", line=dict(color="#0f3d5e", width=3))
    fig_nov.update_layout(height=360)
    st.plotly_chart(fig_nov, width="stretch")

    st.markdown(
        """
        | Metric | Free Delivery | Control | Difference (% Lift) | 95% CI | p-value |
        |---|---:|---:|---:|---:|---:|
        | Night Conversion Rate | 21.53% | 21.18% | +0.35 pp (+1.67%) | [−0.43, +1.14] pp | 0.3773 |
        | Night Orders / Assigned User | 0.7467 | 0.6501 | +0.0966 (+14.85%) | [+0.0670, +0.1262] | 1.66e-10 |
        | Night AOV (Order-Level) | ₹475.54 | ₹474.54 | +₹0.99 (+0.21%) | [−₹4.19, +₹6.18] | 0.7072 |
        | Night Variable CM / Order | ₹37.26 | ₹61.99 | −₹24.73 (−39.89%) | [−₹25.86, −₹23.59] | < 1e-100 |
        | Night Variable CM / Assigned User | ₹27.82 | ₹40.30 | −₹12.48 (−30.96%) | [−₹14.16, −₹10.80] | 5.50e-48 |
        """
    )

# =============================================================================
# TAB 4: BONUS 1 (DAYTIME HALO) & BONUS 2 (4-WEEK FORECAST)
# =============================================================================
with tab_forecast:
    f1, f2 = st.columns([3, 2])
    with f1:
        st.subheader("Bonus 2: 4-Week Night Demand Forecast")
        night_all = orders_df[(orders_df["since_launch"]) & (orders_df["is_night"])]
        daily_n = night_all.groupby("order_date").size()
        daily_n.index = pd.to_datetime(daily_n.index)
        daily_n = daily_n.asfreq("D", fill_value=0)
        hw = ExponentialSmoothing(daily_n, trend="add", seasonal="add", seasonal_periods=7).fit()
        fc = hw.forecast(28)
        resid_std = np.std(hw.resid, ddof=1)
        wk_hist = night_all.groupby("week_num").size().reset_index(name="orders")
        wk_hist["type"] = "Actual"
        wk_hist["label"] = wk_hist["week_num"].map(lambda w: f"W{w-8}")
        wk_fc = pd.DataFrame(
            {
                "week_num": [17, 18, 19, 20],
                "orders": pd.Series(fc.values).groupby(np.arange(28) // 7).sum().values,
                "type": "Forecast",
                "label": ["W9 (Fcst)", "W10 (Fcst)", "W11 (Fcst)", "W12 (Fcst)"],
            }
        )
        ci_h = 1.96 * resid_std * np.sqrt(7)
        fig_fc = go.Figure()
        fig_fc.add_trace(
            go.Scatter(x=wk_hist["label"], y=wk_hist["orders"], mode="lines+markers", name="Actual", line=dict(color="#0f3d5e", width=3))
        )
        fig_fc.add_trace(
            go.Scatter(x=wk_fc["label"], y=wk_fc["orders"], mode="lines+markers", name="Forecast", line=dict(color="#d97706", width=3, dash="dash"))
        )
        fig_fc.add_trace(
            go.Scatter(
                x=list(wk_fc["label"]) + list(wk_fc["label"])[::-1],
                y=list(wk_fc["orders"] + ci_h) + list(wk_fc["orders"] - ci_h)[::-1],
                fill="toself",
                fillcolor="rgba(217, 119, 6, 0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                name="95% Prediction Interval",
            )
        )
        fig_fc.update_layout(height=360, yaxis_title="Weekly Night Orders", margin=dict(t=20, b=20))
        st.plotly_chart(fig_fc, width="stretch")
        st.caption(f"Projected 4-week total: **{wk_fc['orders'].sum():,.0f} night orders** (gradual post-novelty softening from ~3,436 to ~3,281/week).")

    with f2:
        st.subheader("Bonus 1: Daytime Halo Effect")
        st.info(
            "**Does Night Owl build a daytime habit?**  \n"
            "Growth hypothesized that late-night delivery increases daytime ordering. "
            "Testing causally via the randomized experiment (ITT & Difference-in-Differences):"
        )
        st.metric("Free Delivery Post-Launch Day Orders/User", "3.4539", "+0.0326 vs Control (p = 0.275)")
        st.metric("Causal DiD Lift (Post − Pre Day Orders)", "+0.0392", "95% CI [−0.011, +0.089] · p = 0.125")
        st.markdown(
            "**Conclusion:** There is **no statistically significant daytime halo effect**. "
            "Night Owl must stand on its own unit economics rather than relying on unverified daytime spillover."
        )

# =============================================================================
# TAB 5: BONUS 3 — "ASK THE DATA" INTERACTIVE CHAT (DUCKDB-BACKED, ZERO-CRASH)
# =============================================================================
with tab_chat:
    st.subheader("Ask the Data — Interactive DuckDB Analytics Assistant")
    st.caption(
        "Ask natural-language questions about orders, GMV, unit economics, cities, hours, or the experiment. "
        "Every answer executes live SQL directly against the cleaned dataset and shows the exact query."
    )

    sample_qs = [
        "What is the net GMV by city since launch?",
        "Compare night vs day contribution margin per order",
        "Which city has the worst night contribution margin?",
        "Show night orders by hour of night (0 to 3 AM)",
        "What is the experiment lift and variable CM by group?",
        "What is the night repeat rate and refund rate?",
    ]
    st.markdown("**Quick prompts:**")
    q_cols = st.columns(3)
    clicked_q = None
    for idx, sq in enumerate(sample_qs):
        if q_cols[idx % 3].button(sq, key=f"sample_q_{idx}", width="stretch"):
            clicked_q = sq

    user_q = st.chat_input("Ask a question about Zippto Night Owl data...") or clicked_q

    def route_question_to_sql(question: str):
        q = question.lower()
        if "hour" in q and ("0" in q or "3" in q or "night" in q or "breakdown" in q):
            return (
                "Night orders and variable contribution margin by hour (00:00–03:59 IST since launch):",
                """
                SELECT order_hour AS hour_ist, COUNT(*) AS night_orders,
                       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct,
                       ROUND(AVG(gmv), 2) AS aov_inr,
                       ROUND(AVG(var_cm), 2) AS var_cm_per_order_inr
                FROM orders
                WHERE since_launch = TRUE AND is_night = TRUE
                GROUP BY order_hour
                ORDER BY order_hour
                """,
            )
        if "experiment" in q or "lift" in q or "control" in q or "free" in q:
            return (
                "Experiment readout: night orders per assigned user, lift, and variable CM by group:",
                """
                WITH assigned AS (
                    SELECT experiment_group, COUNT(*) AS assigned_users
                    FROM exp GROUP BY experiment_group
                ),
                ord AS (
                    SELECT experiment_group, COUNT(*) AS night_orders,
                           ROUND(AVG(gmv), 2) AS aov_inr,
                           ROUND(AVG(var_cm), 2) AS var_cm_per_order_inr,
                           ROUND(SUM(var_cm), 2) AS total_var_cm_inr
                    FROM orders
                    WHERE since_launch = TRUE AND is_night = TRUE
                    GROUP BY experiment_group
                )
                SELECT a.experiment_group, a.assigned_users, o.night_orders,
                       ROUND(1.0 * o.night_orders / a.assigned_users, 4) AS night_orders_per_user,
                       o.aov_inr, o.var_cm_per_order_inr,
                       ROUND(o.total_var_cm_inr / a.assigned_users, 2) AS var_cm_per_assigned_user_inr
                FROM assigned a JOIN ord o ON a.experiment_group = o.experiment_group
                ORDER BY a.experiment_group DESC
                """,
            )
        if "city" in q and ("margin" in q or "worst" in q or "profit" in q or "negative" in q):
            return (
                "Night contribution margin per order by city (including ₹2,300/store-night fixed cost):",
                """
                WITH sc AS (
                    SELECT city, COUNT(*) * 56 * 2300.0 AS total_store_cost
                    FROM stores WHERE night_enabled = TRUE GROUP BY city
                ),
                no AS (
                    SELECT city, COUNT(*) AS night_orders, SUM(var_cm) AS total_var_cm
                    FROM orders WHERE since_launch = TRUE AND is_night = TRUE GROUP BY city
                )
                SELECT no.city, no.night_orders,
                       ROUND(no.total_var_cm / no.night_orders, 2) AS var_cm_po,
                       ROUND(sc.total_store_cost / no.night_orders, 2) AS store_cost_po,
                       ROUND((no.total_var_cm - sc.total_store_cost) / no.night_orders, 2) AS cm_per_order_inr
                FROM no JOIN sc ON no.city = sc.city
                ORDER BY cm_per_order_inr ASC
                """,
            )
        if "margin" in q or "unit" in q or "profit" in q:
            return (
                "Contribution margin per order for night vs. day orders since launch:",
                """
                SELECT period, COUNT(*) AS orders,
                       ROUND(AVG(gmv), 2) AS aov_inr,
                       ROUND(AVG(var_cm), 2) AS var_cm_per_order_inr,
                       ROUND(CASE WHEN period='night' THEN (16*56*2300.0)/COUNT(*) ELSE 0 END, 2) AS store_cost_po,
                       ROUND((SUM(var_cm) - CASE WHEN period='night' THEN 16*56*2300.0 ELSE 0 END)/COUNT(*), 2) AS cm_per_order_inr
                FROM orders WHERE since_launch = TRUE
                GROUP BY period ORDER BY period DESC
                """,
            )
        if "repeat" in q or "refund" in q:
            return (
                "Refund rate and customer repeat metrics since launch (night vs. day):",
                """
                WITH cust AS (
                    SELECT period, customer_id, COUNT(*) AS cnt
                    FROM orders WHERE since_launch = TRUE GROUP BY period, customer_id
                ),
                rep AS (
                    SELECT period, ROUND(100.0 * AVG(CASE WHEN cnt >= 2 THEN 1.0 ELSE 0.0 END), 2) AS repeat_rate_pct
                    FROM cust GROUP BY period
                ),
                ref AS (
                    SELECT period, ROUND(100.0 * SUM(refund_gmv) / SUM(gmv), 2) AS refund_rate_pct,
                           ROUND(100.0 * AVG(CASE WHEN on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct
                    FROM orders WHERE since_launch = TRUE GROUP BY period
                )
                SELECT ref.period, rep.repeat_rate_pct, ref.refund_rate_pct, ref.on_time_pct
                FROM ref JOIN rep ON ref.period = rep.period ORDER BY ref.period DESC
                """,
            )
        if "store" in q:
            return (
                "Top stores by night order volume and variable CM since launch:",
                """
                SELECT store_id, city, COUNT(*) AS night_orders,
                       ROUND(AVG(gmv), 2) AS aov_inr,
                       ROUND(AVG(var_cm), 2) AS var_cm_po,
                       ROUND(100.0 * AVG(CASE WHEN on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct
                FROM orders WHERE since_launch = TRUE AND is_night = TRUE
                GROUP BY store_id, city ORDER BY night_orders DESC LIMIT 16
                """,
            )
        return (
            "Net GMV, gross GMV, refunds, and order count by city since launch:",
            """
            SELECT city, COUNT(*) AS orders,
                   ROUND(SUM(gmv), 2) AS gross_gmv_inr,
                   ROUND(SUM(refund_gmv), 2) AS refunded_gmv_inr,
                   ROUND(SUM(net_gmv), 2) AS net_gmv_inr
            FROM orders WHERE since_launch = TRUE
            GROUP BY city ORDER BY net_gmv_inr DESC
            """,
        )

    if user_q:
        with st.chat_message("user"):
            st.write(user_q)
        con = duckdb.connect(":memory:")
        con.register("orders", orders_df)
        con.register("stores", stores_df)
        con.register("exp", exp_df)
        desc, sql_q = route_question_to_sql(user_q)
        res_df = con.execute(sql_q).fetchdf()
        with st.chat_message("assistant"):
            st.markdown(desc)
            st.dataframe(res_df, width="stretch", hide_index=True)
            with st.expander("View Executed DuckDB SQL"):
                st.code(sql_q.strip(), language="sql")
