"""Small historical diagnostics. These comparisons are feasibility checks only."""

import duckdb

from demand_inventory.freshretail_inspection import records


def diagnostic(db: duckdb.DuckDBPyConnection) -> dict:
    db.execute("""
        CREATE TEMP TABLE pilot AS
        WITH roster AS (
          SELECT store_id, product_id FROM development
          WHERE dt BETWEEN '2024-12-09' AND '2025-02-02'
          GROUP BY 1,2 HAVING count(DISTINCT dt)=56 AND avg(sale_amount)>0
          ORDER BY hash(store_id,product_id,20261129), store_id,product_id LIMIT 256
        )
        SELECT d.store_id,d.product_id,d.dt::DATE AS day,d.sale_amount AS y,
            d.stock_hour6_22_cnt AS flags
        FROM development d INNER JOIN roster USING(store_id,product_id)
        WHERE d.dt BETWEEN '2024-12-09' AND '2025-03-30'
    """)
    coverage = records(db, """
        WITH series AS (
            SELECT store_id,product_id, count(DISTINCT day) AS days
            FROM pilot WHERE day >= '2025-02-03' GROUP BY 1,2
        )
        SELECT (SELECT count(DISTINCT (store_id,product_id)) FROM pilot) AS roster,
            count(*) AS represented, count_if(days=56) AS complete_56_day_paths FROM series
    """)[0]
    forecast = records(db, """
        WITH lags AS (
            SELECT *, last_value(y) OVER prior AS lag1, avg(y) OVER recent AS recent28,
                last_value(y) OVER seasonal AS lag7
            FROM pilot
            WINDOW prior AS (PARTITION BY store_id,product_id ORDER BY day
                RANGE BETWEEN INTERVAL 1 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING),
                recent AS (PARTITION BY store_id,product_id ORDER BY day
                RANGE BETWEEN INTERVAL 28 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING),
                seasonal AS (PARTITION BY store_id,product_id ORDER BY day
                RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 7 DAY PRECEDING)
        )
        SELECT count(*) AS matched_cases, corr(y,lag7) AS pooled_lag7_correlation,
            sum(abs(y-lag1))/sum(y) AS lag1_wape,
            sum(abs(y-lag7))/sum(y) AS lag7_wape,
            sum(abs(y-recent28))/sum(y) AS avg28_wape
        FROM lags WHERE day >= '2025-02-03' AND lag1 IS NOT NULL AND lag7 IS NOT NULL
    """)[0]
    newsvendor = records(db, """
        WITH indexed AS (
            SELECT store_id,product_id,day,y,flags,horizon
            FROM pilot CROSS JOIN (VALUES (1),(3),(7)) AS horizons(horizon)
        ), totals AS (
            SELECT a.store_id,a.product_id,a.day,a.horizon,sum(b.y) AS d,
                bool_and(b.flags=0) AS clear
            FROM indexed a JOIN pilot b ON a.store_id=b.store_id
                AND a.product_id=b.product_id AND b.day>=a.day
                AND b.day < a.day+a.horizon
            GROUP BY 1,2,3,4 HAVING count(*)=a.horizon
        ), cases AS (
            SELECT t.store_id,t.product_id,t.day,t.horizon,t.d,t.clear,
                avg(h.d) AS point, quantile_disc(h.d,.8) AS quantile,
                max(h.d) FILTER(WHERE h.day=t.day-7) AS seasonal
            FROM totals t JOIN totals h ON (t.store_id,t.product_id,t.horizon)=
                (h.store_id,h.product_id,h.horizon) AND h.day>=t.day-56
                AND h.day+h.horizon<=t.day AND isodow(h.day)=1
            WHERE t.day >= '2025-02-03' AND isodow(t.day)=1
            GROUP BY ALL HAVING count(*)=8 AND seasonal IS NOT NULL
        ), choices AS (
            SELECT horizon,d,clear,policy,q FROM cases
            UNPIVOT (q FOR policy IN (point,quantile,seasonal))
        )
        SELECT horizon,policy, count(*) AS cases,count_if(clear) AS daytime_clear_cases,
            avg(greatest(q-d,0)+4*greatest(d-q,0)) AS mean_case_loss_4_to_1,
            sum(least(q,d))/nullif(sum(d),0) AS proxy_fill
        FROM choices GROUP BY 1,2 ORDER BY 1,2
    """)
    return {"coverage": coverage, "one_step": forecast, "newsvendor": newsvendor}
