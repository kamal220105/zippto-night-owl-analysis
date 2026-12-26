-- =============================================================================
-- 01_clean_data.sql
-- Zippto Night Owl (Round 2) — Reproducible Data Cleaning Pipeline (DuckDB SQL)
-- =============================================================================
-- Fixes all 5 planted data quality issues:
--   1. Mixed UTC (legacy_pos, ISO-8601 Z) and IST (app) timestamps -> unified IST
--   2. City spelling variants (13 raw strings -> 4 canonical cities)
--   3. Duplicate order_id rows (3,702 duplicates, including cross-system UTC/IST pairs)
--   4. Test / QA orders (is_test = TRUE, customer_id = 'C_TEST_QA', GMV = ₹1.00)
--   5. Separate negative REFUNDED rows (order_id ending in '-R', stamped +6h later)
--      linked back to parent DELIVERED order_id so night/day & launch attribution is exact.
-- =============================================================================

CREATE OR REPLACE TABLE raw_orders AS
SELECT * FROM read_csv_auto(
    'data/orders.csv',
    header=TRUE,
    types={'created_at': 'VARCHAR'}
);

CREATE OR REPLACE TABLE dim_customers AS
SELECT * FROM read_csv_auto('data/customers.csv', header=TRUE);

CREATE OR REPLACE TABLE dim_stores AS
SELECT * FROM read_csv_auto('data/stores.csv', header=TRUE);

CREATE OR REPLACE TABLE dim_riders AS
SELECT * FROM read_csv_auto('data/riders.csv', header=TRUE);

CREATE OR REPLACE TABLE dim_experiment AS
SELECT * FROM read_csv_auto('data/experiment_assignment.csv', header=TRUE);

CREATE OR REPLACE TABLE cost_rider_by_hour AS
SELECT * FROM read_csv_auto('data/cost_rider_by_hour.csv', header=TRUE);

-- Step 1: Standardize timestamps to IST and canonicalize city names
CREATE OR REPLACE TABLE staged_orders AS
SELECT
    order_id,
    customer_id,
    store_id,
    rider_id,
    city AS raw_city,
    CASE LOWER(TRIM(city))
        WHEN 'bengaluru' THEN 'Bengaluru'
        WHEN 'bangalore' THEN 'Bengaluru'
        WHEN 'blr'       THEN 'Bengaluru'
        WHEN 'mumbai'    THEN 'Mumbai'
        WHEN 'bombay'    THEN 'Mumbai'
        WHEN 'gurugram'  THEN 'Gurugram'
        WHEN 'gurgaon'   THEN 'Gurugram'
        WHEN 'hyderabad' THEN 'Hyderabad'
        WHEN 'hyd'       THEN 'Hyderabad'
        ELSE TRIM(city)
    END AS city,
    created_at AS raw_created_at,
    source_system,
    CASE
        WHEN source_system = 'legacy_pos' THEN
            strptime(created_at, '%Y-%m-%dT%H:%M:%SZ') + INTERVAL 5 HOURS + INTERVAL 30 MINUTES
        ELSE
            strptime(created_at, '%Y-%m-%d %H:%M:%S')
    END AS created_at_ist,
    status,
    CAST(gmv AS DOUBLE) AS gmv,
    CAST(discount AS DOUBLE) AS discount,
    CAST(delivery_fee AS DOUBLE) AS delivery_fee,
    promo_code,
    CAST(promised_minutes AS INTEGER) AS promised_minutes,
    CAST(delivered_minutes AS DOUBLE) AS delivered_minutes,
    CAST(is_test AS BOOLEAN) AS is_test
FROM raw_orders;

-- Step 2: Deduplicate on order_id (preferring 'app' over 'legacy_pos' deterministically)
CREATE OR REPLACE TABLE dedup_orders AS
SELECT * EXCLUDE (rn)
FROM (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY CASE WHEN source_system = 'app' THEN 0 ELSE 1 END, raw_created_at
        ) AS rn
    FROM staged_orders
)
WHERE rn = 1;

-- Step 3: Remove QA / test orders
CREATE OR REPLACE TABLE clean_orders_all_status AS
SELECT *
FROM dedup_orders
WHERE NOT is_test;

-- Step 4: Separate refunds and link to parent DELIVERED order_id
CREATE OR REPLACE TABLE clean_refunds AS
SELECT
    order_id AS refund_row_id,
    REPLACE(order_id, '-R', '') AS parent_order_id,
    ABS(gmv) AS refund_gmv,
    created_at_ist AS refund_created_at_ist
FROM clean_orders_all_status
WHERE status = 'REFUNDED';

-- Step 5: Master analytics table of cleaned DELIVERED orders with joined dimensions & costs
CREATE OR REPLACE TABLE delivered_orders AS
SELECT
    o.order_id,
    o.customer_id,
    o.store_id,
    o.rider_id,
    o.city,
    o.created_at_ist,
    CAST(o.created_at_ist AS DATE) AS order_date,
    EXTRACT(HOUR FROM o.created_at_ist) AS order_hour,
    CASE WHEN EXTRACT(HOUR FROM o.created_at_ist) < 4 THEN TRUE ELSE FALSE END AS is_night,
    CASE WHEN EXTRACT(HOUR FROM o.created_at_ist) < 4 THEN 'night' ELSE 'day' END AS period,
    CASE
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 4  THEN '00-04 Night'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 6  THEN '04-06 Early Morning'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 12 THEN '06-12 Morning'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 18 THEN '12-18 Afternoon'
        WHEN EXTRACT(HOUR FROM o.created_at_ist) < 22 THEN '18-22 Evening'
        ELSE '22-24 Late Evening'
    END AS hour_band,
    CASE WHEN o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00' THEN TRUE ELSE FALSE END AS since_launch,
    CAST(FLOOR(DATE_DIFF('day', DATE '2026-08-03', CAST(o.created_at_ist AS DATE)) / 7) + 1 AS INTEGER) AS week_num,
    o.gmv,
    o.discount,
    o.delivery_fee,
    o.promo_code,
    o.promised_minutes,
    o.delivered_minutes,
    CASE WHEN o.delivered_minutes <= o.promised_minutes THEN TRUE ELSE FALSE END AS on_time,
    COALESCE(r.refund_gmv, 0.0) AS refund_gmv,
    o.gmv - COALESCE(r.refund_gmv, 0.0) AS net_gmv,
    s.night_enabled,
    e.experiment_group,
    rc.rider_cost_per_order,
    7.0 AS packaging_cost,
    0.22 * (o.gmv - o.discount) + o.delivery_fee AS net_revenue,
    (0.22 * (o.gmv - o.discount) + o.delivery_fee) - rc.rider_cost_per_order - 7.0 AS var_cm
FROM clean_orders_all_status o
LEFT JOIN clean_refunds r
    ON o.order_id = r.parent_order_id
LEFT JOIN dim_stores s
    ON o.store_id = s.store_id
LEFT JOIN dim_experiment e
    ON o.customer_id = e.customer_id
LEFT JOIN cost_rider_by_hour rc
    ON EXTRACT(HOUR FROM o.created_at_ist) = rc.hour
WHERE o.status = 'DELIVERED';

-- Step 6: Full store-night calendar spine (including any store-nights with 0 orders)
CREATE OR REPLACE TABLE night_store_calendar AS
WITH launch_dates AS (
    SELECT CAST(d AS DATE) AS night_date
    FROM generate_series(DATE '2026-09-28', DATE '2026-11-22', INTERVAL 1 DAY) t(d)
)
SELECT
    s.store_id,
    s.city,
    ld.night_date,
    2300.0 AS night_store_cost_inr
FROM dim_stores s
CROSS JOIN launch_dates ld
WHERE s.night_enabled = TRUE;
