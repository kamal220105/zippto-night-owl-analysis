# Zippto Night Owl: Are Late-Night Orders Making or Losing Money?

**India AI Open · Round 2 · Data Analyst (Gen AI) Build**

## Executive Summary
Over the 8 weeks since launching midnight–4 AM IST delivery (28 Sep – 22 Nov 2026), Zippto Night Owl generated **29,343 delivered night orders** (16.89% of post-launch volume) and **₹1.39 Cr in gross GMV**, but burned **₹6.32 lakh** in contribution margin (**−₹21.52/order** vs. **+₹97.17/order** during the day).

Two root causes explain the loss:
1. **The ₹25 free-delivery waiver destroys margin without building lasting habit:** While free delivery lifted night orders/assigned user by **+14.85%** overall (`0.7467` vs. `0.6501`, $p = 1.66 \times 10^{-10}$), week-by-week analysis reveals a textbook **novelty decay** from **+36.57%** in Launch Week 1 down to **−0.03%** in Launch Week 8. Meanwhile, waiving the ₹25 fee cut variable contribution margin by **−₹24.73/order** and **−₹12.48/assigned user** ($p = 5.5 \times 10^{-48}$). Causal Difference-in-Differences testing also finds **no statistically significant daytime halo effect** ($p = 0.125$).
2. **Low store-night density in Hyderabad and Gurugram:** Variable contribution margin on night orders is positive (**+₹48.71/order**, rising to **+₹61.99/order** with the ₹25 fee), but fixed night store costs (**₹2,300/store-night** across 16 stores × 56 nights = **₹20.61 lakh**) require **37.1 orders/store-night** to break even. Bengaluru (45.0/store-night) flips immediately to **+₹7.64/order** once the ₹25 fee is restored, and Mumbai (40.1/store-night) approaches breakeven, whereas Hyderabad (22.6/store-night, **−₹52.14/order**) and Gurugram (23.4/store-night, **−₹50.65/order**) stay deeply unprofitable.

**CFO Recommendation:** End the free-delivery waiver immediately, keep Night Owl live in Bengaluru and Mumbai, and consolidate or pause night-enabled dark stores in Hyderabad and Gurugram.

## Repository Structure
```text
├── app.py                        # Live Streamlit Dashboard (M5) + Ask-the-Data Chat (Bonus 3)
├── sql/
│   ├── 01_clean_data.sql         # Reproducible DuckDB cleaning pipeline (M1)
│   └── 02_twelve_questions.sql   # Verified SQL queries for all 12 business questions (M3)
├── scripts/
│   └── build_analysis.py         # End-to-end pipeline, experiment stats, forecast & charts
├── data/
│   ├── cleaned_orders.parquet    # Cleaned delivered orders (single source of truth for dashboard)
│   ├── stores.csv                # Store dimension & night_enabled flags
│   ├── experiment_assignment.csv # Customer-level experiment assignments
│   ├── cost_sheet.json           # Margin, packaging & night store cost parameters
│   └── cost_rider_by_hour.csv    # Hourly rider payout schedule
├── Zippto_Night_Owl_Report.pdf   # Executive Report (1-Page CFO Memo, M1–M7 & Bonus)
└── requirements.txt              # Streamlit Cloud dependencies
```

## Running Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
