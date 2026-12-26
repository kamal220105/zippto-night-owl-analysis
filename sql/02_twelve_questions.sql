-- =============================================================================
-- 02_twelve_questions.sql
-- Zippto Night Owl (Round 2) — All 12 Business Questions (DuckDB SQL)
-- Assumes 01_clean_data.sql has been executed.
-- =============================================================================

-- Q1: How many delivered orders are there after cleaning (all 16 weeks)?
SELECT COUNT(*) AS q1_delivered_orders_all_16_weeks
FROM delivered_orders;

-- Q2: What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.
SELECT
    ROW_NUMBER() OVER (ORDER BY SUM(net_gmv) DESC) AS rank,
    city,
    ROUND(SUM(gmv), 2) AS gross_gmv_inr,
    ROUND(SUM(refund_gmv), 2) AS refunded_gmv_inr,
    ROUND(SUM(net_gmv), 2) AS net_gmv_inr
FROM delivered_orders
WHERE since_launch = TRUE
GROUP BY city
ORDER BY net_gmv_inr DESC;

-- Q3: What share of orders since launch are night orders (%)?
SELECT
    SUM(CASE WHEN is_night THEN 1 ELSE 0 END) AS night_orders,
    COUNT(*) AS total_orders_since_launch,
    ROUND(100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_order_share_pct
FROM delivered_orders
WHERE since_launch = TRUE;

-- Q4: What is the average order value (GMV) of night orders and of day orders since launch?
SELECT
    period,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS avg_order_value_inr
FROM delivered_orders
WHERE since_launch = TRUE
GROUP BY period
ORDER BY period DESC;

-- Q5: What is the on-time % (delivered within promised minutes) for night and day orders since launch?
SELECT
    period,
    COUNT(*) AS orders,
    ROUND(100.0 * AVG(CASE WHEN on_time THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct
FROM delivered_orders
WHERE since_launch = TRUE
GROUP BY period
ORDER BY period DESC;

-- Q6: Contribution margin per order for night and day orders since launch
-- (net revenue after discounts, minus rider cost, packaging and night store cost,
--  including store-nights with no orders)
WITH night_fixed AS (
    SELECT SUM(night_store_cost_inr) AS total_night_store_cost
    FROM night_store_calendar
),
agg AS (
    SELECT
        period,
        COUNT(*) AS orders,
        SUM(net_revenue) AS total_net_rev,
        SUM(rider_cost_per_order) AS total_rider_cost,
        SUM(packaging_cost) AS total_pkg_cost,
        SUM(var_cm) AS total_var_cm
    FROM delivered_orders
    WHERE since_launch = TRUE
    GROUP BY period
)
SELECT
    a.period,
    a.orders,
    ROUND(a.total_var_cm / a.orders, 2) AS var_cm_per_order_inr,
    ROUND(CASE WHEN a.period = 'night' THEN nf.total_night_store_cost / a.orders ELSE 0.0 END, 2) AS store_cost_per_order_inr,
    ROUND((a.total_var_cm - CASE WHEN a.period = 'night' THEN nf.total_night_store_cost ELSE 0.0 END) / a.orders, 2) AS contribution_margin_per_order_inr
FROM agg a
CROSS JOIN night_fixed nf
ORDER BY a.period DESC;

-- Q7: Which city has the most negative contribution margin per night order?
WITH city_store_costs AS (
    SELECT
        city,
        COUNT(*) AS store_nights,
        SUM(night_store_cost_inr) AS total_night_store_cost
    FROM night_store_calendar
    GROUP BY city
),
city_night_orders AS (
    SELECT
        city,
        COUNT(*) AS night_orders,
        SUM(var_cm) AS total_var_cm
    FROM delivered_orders
    WHERE since_launch = TRUE AND is_night = TRUE
    GROUP BY city
)
SELECT
    c.city,
    o.night_orders,
    c.store_nights,
    ROUND(o.total_var_cm / o.night_orders, 2) AS var_cm_per_order_inr,
    ROUND(c.total_night_store_cost / o.night_orders, 2) AS store_cost_per_order_inr,
    ROUND((o.total_var_cm - c.total_night_store_cost) / o.night_orders, 2) AS cm_per_night_order_inr
FROM city_store_costs c
JOIN city_night_orders o ON c.city = o.city
ORDER BY cm_per_night_order_inr ASC;

-- Q8: Night repeat rate: of customers with >=1 night order since launch, what % placed 2 or more?
WITH cust_night AS (
    SELECT customer_id, COUNT(*) AS night_order_cnt
    FROM delivered_orders
    WHERE since_launch = TRUE AND is_night = TRUE
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_customers,
    SUM(CASE WHEN night_order_cnt >= 2 THEN 1 ELSE 0 END) AS repeat_night_customers,
    ROUND(100.0 * SUM(CASE WHEN night_order_cnt >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_repeat_rate_pct
FROM cust_night;

-- Q9: Refund rate (refunded GMV as % of GMV) for night and day orders since launch
SELECT
    period,
    ROUND(SUM(gmv), 2) AS total_gmv_inr,
    ROUND(SUM(refund_gmv), 2) AS total_refund_gmv_inr,
    ROUND(100.0 * SUM(refund_gmv) / SUM(gmv), 2) AS refund_rate_pct
FROM delivered_orders
WHERE since_launch = TRUE
GROUP BY period
ORDER BY period DESC;

-- Q10: How many duplicate order rows did you remove?
SELECT
    (SELECT COUNT(*) FROM raw_orders) AS raw_rows,
    (SELECT COUNT(*) FROM dedup_orders) AS dedup_rows,
    (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM dedup_orders) AS duplicate_rows_removed;

-- Q11: How many raw rows have timestamps stamped in UTC?
SELECT COUNT(*) AS raw_utc_rows
FROM raw_orders
WHERE source_system = 'legacy_pos' OR created_at LIKE '%Z';

-- Q12: Experiment: night orders per assigned user in free_delivery vs control since launch, and % lift
WITH assigned AS (
    SELECT experiment_group, COUNT(*) AS assigned_users
    FROM dim_experiment
    GROUP BY experiment_group
),
night_orders_by_group AS (
    SELECT experiment_group, COUNT(*) AS night_orders
    FROM delivered_orders
    WHERE since_launch = TRUE AND is_night = TRUE
    GROUP BY experiment_group
),
rates AS (
    SELECT
        a.experiment_group,
        a.assigned_users,
        o.night_orders,
        1.0 * o.night_orders / a.assigned_users AS night_orders_per_user
    FROM assigned a
    JOIN night_orders_by_group o ON a.experiment_group = o.experiment_group
)
SELECT
    experiment_group,
    assigned_users,
    night_orders,
    ROUND(night_orders_per_user, 4) AS night_orders_per_user,
    ROUND(
        100.0 * (
            MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END) OVER ()
            - MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) OVER ()
        ) / MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) OVER (),
        2
    ) AS lift_pct
FROM rates
ORDER BY experiment_group DESC;
