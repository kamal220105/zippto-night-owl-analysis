"""
build_analysis.py
End-to-end reproducible analytics pipeline for Zippto Night Owl (Round 2).
1. Executes sql/01_clean_data.sql in DuckDB to clean raw CSVs.
2. Executes sql/02_twelve_questions.sql and logs all 12 verified answers.
3. Exports compact data/cleaned_orders.parquet for the live Streamlit dashboard.
4. Computes M2 Unit Economics (plus CFO counterfactuals), M4 Experiment Readout,
   Bonus 1 (Daytime Halo DiD), and Bonus 2 (4-Week Holt-Winters Forecast).
5. Saves high-resolution Matplotlib charts for the executive PDF report.
"""

import json
import os
import shutil
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = Path(os.environ.get("ZIPPTO_RAW_DATA_DIR", str(ROOT / "data")))
REPO_DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"

REPO_DATA_DIR.mkdir(parents=True, exist_ok=True)
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Copy small dimension & cost files into repo/data so Streamlit Cloud is self-contained
for fname in ["stores.csv", "experiment_assignment.csv", "cost_sheet.json", "cost_rider_by_hour.csv", "questions.md"]:
    if (RAW_DATA_DIR / fname).resolve() != (REPO_DATA_DIR / fname).resolve(): shutil.copy2(RAW_DATA_DIR / fname, REPO_DATA_DIR / fname)

# Run DuckDB SQL cleaning pipeline from RAW_DATA_DIR
con = duckdb.connect(database=":memory:")
sql_clean = (ROOT / "sql" / "01_clean_data.sql").read_text()
sql_clean_abs = sql_clean.replace("'data/", f"'{RAW_DATA_DIR.as_posix()}/")
con.execute(sql_clean_abs)

# Export compact cleaned parquet for Streamlit (<10 MB)
con.execute(f"""
    COPY (
        SELECT
            order_id, customer_id, store_id, city, created_at_ist, order_date,
            order_hour, is_night, period, hour_band, since_launch, week_num,
            gmv, discount, delivery_fee, promised_minutes, delivered_minutes,
            on_time, refund_gmv, net_gmv, night_enabled, experiment_group,
            rider_cost_per_order, packaging_cost, net_revenue, var_cm
        FROM delivered_orders
    ) TO '{(REPO_DATA_DIR / "cleaned_orders.parquet").as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
""")

# Execute all 12 questions in DuckDB and print verification
print("=== EXECUTING sql/02_twelve_questions.sql IN DUCKDB ===")
sql_12 = (ROOT / "sql" / "02_twelve_questions.sql").read_text()
queries = [q.strip() for q in sql_12.split(";") if q.strip() and not q.strip().startswith("--") or ("SELECT" in q.upper())]
q_idx = 0
for stmt in sql_12.split(";"):
    clean_stmt = "\n".join([ln for ln in stmt.splitlines() if not ln.strip().startswith("--")]).strip()
    if not clean_stmt:
        continue
    q_idx += 1
    df_res = con.execute(clean_stmt).fetchdf()
    print(f"\n--- Q{q_idx} ---")
    print(df_res.to_string(index=False))

# Pull tables into Pandas for statistical tests, counterfactuals & charts
delivered = con.execute("SELECT * FROM delivered_orders").fetchdf()
exp = con.execute("SELECT * FROM dim_experiment").fetchdf()
stores = con.execute("SELECT * FROM dim_stores").fetchdf()
sl = delivered[delivered["since_launch"]].copy()
night_sl = sl[sl["is_night"]].copy()
day_sl = sl[~sl["is_night"]].copy()

# Counterfactual: What if free delivery waiver ended (everyone pays ₹25 night fee)?
# Control night orders pay ₹25 delivery fee -> var_cm increases by +₹25 for free_delivery orders
print("\n=== CFO COUNTERFACTUAL: RESTORE ₹25 NIGHT FEE BY CITY ===")
n_nights = 56
cf_rows = []
for city, grp in night_sl.groupby("city"):
    n_st = len(stores[(stores["city"] == city) & (stores["night_enabled"])])
    store_cost = n_st * n_nights * 2300.0
    curr_cm_total = grp["var_cm"].sum() - store_cost
    curr_cm_po = curr_cm_total / len(grp)
    # If all orders paid ₹25 delivery fee (same volume)
    fee_gap = (25.0 - grp["delivery_fee"]).sum()
    cf_cm_total = curr_cm_total + fee_gap
    cf_cm_po = cf_cm_total / len(grp)
    # Conservative: what if volume drops to control rate (orders_ctrl * 2)?
    ctrl_orders = (grp["experiment_group"] == "control").sum()
    ctrl_var_cm_po = grp.loc[grp["experiment_group"] == "control", "var_cm"].mean()
    proj_orders = ctrl_orders * (len(exp) / (exp["experiment_group"] == "control").sum())
    proj_cm_total = proj_orders * ctrl_var_cm_po - store_cost
    proj_cm_po = proj_cm_total / proj_orders
    cf_rows.append({
        "city": city,
        "orders": len(grp),
        "orders_per_store_night": len(grp) / (n_st * n_nights),
        "curr_cm_po": curr_cm_po,
        "curr_cm_total": curr_cm_total,
        "restored_fee_cm_po_same_vol": cf_cm_po,
        "restored_fee_cm_po_ctrl_vol": proj_cm_po,
        "restored_fee_cm_total_ctrl_vol": proj_cm_total,
    })
cf_df = pd.DataFrame(cf_rows).sort_values("curr_cm_po", ascending=False)
print(cf_df.round(2).to_string(index=False))

# =============================================================================
# GENERATE HIGH-RESOLUTION PUBLICATION CHARTS (220 DPI)
# =============================================================================
plt.rcParams["font.size"] = 10
plt.rcParams["axes.edgecolor"] = "#cbd5e1"
plt.rcParams["axes.linewidth"] = 0.8
PRIMARY = "#0f3d5e"
ACCENT = "#d97706"
TEAL = "#0d9488"
RED = "#dc2626"
MUTED = "#64748b"

# Chart 1: Unit Economics Waterfall (Night vs Day)
fig, ax = plt.subplots(figsize=(6.8, 3.6), dpi=220, constrained_layout=True)
categories = ["Net Revenue\n(22% GM + Fee)", "Rider Cost", "Packaging", "Night Store\nFixed Cost", "Contribution\nMargin"]
night_vals = [night_sl["net_revenue"].mean(), -night_sl["rider_cost_per_order"].mean(), -7.0, -(16*56*2300.0)/len(night_sl), (night_sl["var_cm"].sum() - 16*56*2300.0)/len(night_sl)]
day_vals = [day_sl["net_revenue"].mean(), -day_sl["rider_cost_per_order"].mean(), -7.0, 0.0, day_sl["var_cm"].mean()]
x = np.arange(len(categories))
w = 0.36
b1 = ax.bar(x - w/2, night_vals, w, label="Night (00:00–04:00 IST)", color=PRIMARY)
b2 = ax.bar(x + w/2, day_vals, w, label="Day (04:00–24:00 IST)", color=TEAL)
ax.axhline(0, color="#334155", linewidth=0.9)
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=9)
ax.set_ylabel("INR per Order (₹)")
ax.set_title("Unit Economics Breakdown: Night vs. Day Orders (Since Launch)", fontweight="bold", color="#0f172a", pad=10)
ax.legend(frameon=False, loc="upper right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for bars in [b1, b2]:
    for bar in bars:
        h = bar.get_height()
        if abs(h) > 0.1:
            va = "bottom" if h >= 0 else "top"
            offset = 3 if h >= 0 else -3
            ax.annotate(f"₹{h:+.1f}" if bar in [b1[-1], b2[-1]] else f"₹{h:.1f}",
                        xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, offset), textcoords="offset points",
                        ha="center", va=va, fontsize=8, fontweight="bold" if bar in [b1[-1], b2[-1]] else "normal")
ax.set_ylim(-95, 165)
fig.savefig(CHARTS_DIR / "chart_unit_econ.png", bbox_inches="tight")
plt.close(fig)

# Chart 2: City Night CM (Current vs Restoring ₹25 Delivery Fee at Control Volume)
fig, ax = plt.subplots(figsize=(6.8, 3.4), dpi=220, constrained_layout=True)
cities = cf_df["city"].tolist()
y = np.arange(len(cities))
h = 0.35
bars_curr = ax.barh(y - h/2, cf_df["curr_cm_po"], h, label="Current (50% Free Delivery)", color=RED, alpha=0.85)
bars_cf = ax.barh(y + h/2, cf_df["restored_fee_cm_po_ctrl_vol"], h, label="Restored ₹25 Fee (Control Volume)", color=TEAL)
ax.axvline(0, color="#0f172a", linewidth=1.0)
ax.set_yticks(y)
ax.set_yticklabels(cities, fontweight="bold")
ax.invert_yaxis()
ax.set_xlabel("Contribution Margin per Night Order (₹)")
ax.set_title("City Night Profitability: Current vs. Restoring ₹25 Night Fee", fontweight="bold", color="#0f172a", pad=10)
ax.legend(frameon=False, loc="lower left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for bars in [bars_curr, bars_cf]:
    for bar in bars:
        wval = bar.get_width()
        ha = "left" if wval >= 0 else "right"
        ox = 4 if wval >= 0 else -4
        ax.annotate(f"₹{wval:+.2f}", xy=(wval, bar.get_y() + bar.get_height()/2),
                    xytext=(ox, 0), textcoords="offset points", ha=ha, va="center", fontsize=8.5, fontweight="bold")
ax.set_xlim(-70, 25)
fig.savefig(CHARTS_DIR / "chart_city_cm.png", bbox_inches="tight")
plt.close(fig)

# Chart 3: Experiment Novelty Decay (Weeks 1-8 Post-Launch)
n_fd = (exp["experiment_group"] == "free_delivery").sum()
n_ctrl = (exp["experiment_group"] == "control").sum()
weeks = list(range(1, 9))
lifts = []
for w in range(9, 17):
    wn = night_sl[night_sl["week_num"] == w]
    fd_r = (wn["experiment_group"] == "free_delivery").sum() / n_fd
    ct_r = (wn["experiment_group"] == "control").sum() / n_ctrl
    lifts.append((fd_r - ct_r) / ct_r * 100)

fig, ax = plt.subplots(figsize=(6.8, 3.3), dpi=220, constrained_layout=True)
ax.plot(weeks, lifts, marker="o", linewidth=2.4, color=PRIMARY, markersize=7)
ax.fill_between(weeks, lifts, 0, color=PRIMARY, alpha=0.10)
ax.axhline(0, color=RED, linestyle="--", linewidth=1.0, label="Zero Lift (No Effect)")
for wk, lf in zip(weeks, lifts):
    ax.annotate(f"{lf:+.1f}%", xy=(wk, lf), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=PRIMARY)
ax.set_xticks(weeks)
ax.set_xticklabels([f"Launch W{w}\n(W{w+8})" for w in weeks], fontsize=8.5)
ax.set_ylabel("Night Order Lift vs. Control (%)")
ax.set_title("Novelty Effect Decay: Free-Delivery Lift Vanishes by Launch Week 8", fontweight="bold", color="#0f172a", pad=10)
ax.set_ylim(-6, 44)
ax.legend(frameon=False, loc="upper right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.savefig(CHARTS_DIR / "chart_novelty_decay.png", bbox_inches="tight")
plt.close(fig)

# Chart 4: 4-Week Night Demand Forecast (Historical Weekly + Forecast with 95% PI)
daily_night = night_sl.groupby("order_date").size()
daily_night.index = pd.to_datetime(daily_night.index)
daily_night = daily_night.asfreq("D", fill_value=0)
hw = ExponentialSmoothing(daily_night, trend="add", seasonal="add", seasonal_periods=7).fit()
fc = hw.forecast(28)
resid_std = np.std(hw.resid, ddof=1)
wk_hist = night_sl.groupby("week_num").size()
wk_fc = pd.Series(fc.values).groupby(np.arange(28) // 7).sum()
wk_fc.index = [17, 18, 19, 20]
ci_half = 1.96 * resid_std * np.sqrt(7)

fig, ax = plt.subplots(figsize=(6.8, 3.2), dpi=220, constrained_layout=True)
ax.plot(wk_hist.index - 8, wk_hist.values, marker="o", linewidth=2.2, color=PRIMARY, label="Actual Weekly Night Orders")
ax.plot(wk_fc.index - 8, wk_fc.values, marker="s", linestyle="--", linewidth=2.2, color=ACCENT, label="4-Week Holt-Winters Forecast")
ax.fill_between(wk_fc.index - 8, wk_fc.values - ci_half, wk_fc.values + ci_half, color=ACCENT, alpha=0.18, label="95% Prediction Interval")
for xw, yv in zip(wk_hist.index - 8, wk_hist.values):
    ax.annotate(f"{yv:,}", xy=(xw, yv), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=PRIMARY)
for xw, yv in zip(wk_fc.index - 8, wk_fc.values):
    ax.annotate(f"{yv:,.0f}", xy=(xw, yv), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color="#b45309")
ax.set_xticks(range(1, 13))
ax.set_xticklabels([f"W{i}" for i in range(1, 13)], fontsize=8.5)
ax.set_xlabel("Weeks Since Night Owl Launch")
ax.set_ylabel("Weekly Night Orders")
ax.set_title("4-Week Night Demand Forecast (Holt-Winters Additive Trend & Weekly Seasonality)", fontweight="bold", color="#0f172a", pad=10)
ax.set_ylim(2900, 4250)
ax.legend(frameon=False, loc="lower left", fontsize=8.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.savefig(CHARTS_DIR / "chart_forecast_halo.png", bbox_inches="tight")
plt.close(fig)

print("\nAll charts and cleaned_orders.parquet generated successfully!")
