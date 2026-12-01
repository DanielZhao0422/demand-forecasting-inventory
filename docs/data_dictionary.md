# Source data dictionary

## Active dataset · FreshRetailNet-LT

Verified Parquet types and development values below. All 19 columns are schema-nullable with zero observed nulls through March 30. One row per observed store-product-date. Observed hierarchy codes are dimensionless anonymized IDs. See [data contract](data_contract.md) and [verified release card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT/raw/8a9543bee53de0e2edc90881c2bbd2bfb711cc51/README.md).

| Field | Source type | Meaning and availability | Potential use |
| --- | --- | --- | --- |
| city_id | int64 | Encoded city, known for listed stores as of origin | Geography effects |
| store_id | int64 | Encoded store, unique to city in release | Grouping, pooling |
| management_group_id | int64 | Top product hierarchy, as-of catalogue | Pooling |
| first_category_id | int64 | First category, as-of catalogue | Pooling |
| second_category_id | int64 | Second category, as-of catalogue | Pooling |
| third_category_id | int64 | Third category, one code reused across paths | Scope to parent path |
| product_id | int64 | Encoded product, one path per product in release | Series, pooling |
| dt | string | ISO daily date | Calendar and joins |
| sale_amount | double | Nonnegative normalized sales, finalized after day | Label and lagged features |
| hours_sale | list<double> | 24 normalized hour sales slots, available after day in daily design | Lags, timing, masking diagnostics |
| stock_hour6_22_cnt | int32 | Count flagged 06:00–21:59, observed 0–16, known after day | Lagged prevalence, outcome-only mask |
| hours_stock_status | list<int32> | 24 hourly flags, 1 reported stockout and 0 unflagged | Historical duration, exposure summaries |
| activity_flag | int32 | Binary publisher activity indicator, precise event semantics unavailable | Lagged only unless plan evidence |
| discount | double | Ratio, 1 means no discount and 0.9 means 10% off, observed 0.3–1 | Historical price context, plans only if known |
| holiday_flag | int32 | Binary publisher holiday indicator, event rules unpublished | Lagged observed flag. Verified future calendar only |
| precpt | double | Total precipitation, units and aggregation details unspecified | Lagged realized observations |
| avg_temperature | double | Average temperature, source units unspecified | Lagged realized observations |
| avg_humidity | double | Average humidity, source units unspecified | Lagged realized observations |
| avg_wind_level | double | Average wind force, source units unspecified | Lagged realized observations |

Weather may be used contemporaneously only in the benchmark-compatible setting or under separately labeled forecast/scenario inputs. Attribute and audit missingness without assigning undocumented sentinel meanings.

## Historical VN2 verified source data contract


The supplied release contains comma-delimited UTF-8 tables with a header and 599 rows each. `Store` and `Product` are the first two columns everywhere. The anonymized integer domains are 0–66 and 0–296, respectively. `(Store, Product)` is unique, complete and identically ordered in all 13 tables. The master supplies a one-to-one roster lookup. The normalized weekly key is `(store_id, product_id, week_start)`. There are 599 released pairs out of 19,899 possible combinations. Do not create missing cross-product pairs. The roster is a challenge snapshot and does not establish historical assortment dates.

| Physical file | Shape excluding header | Data and typing |
| --- | --- | --- |
| `Week 0 - 2024-04-08 - Sales.csv` | 599 × 159 | 157 Monday dates in ISO format, 2021-04-12–2024-04-08, inclusive. Development quantities are nonnegative whole units, including lexical values such as `0.0`. Parse and validate before casting to integer. |
| `Week 0 - In Stock.csv` | 599 × 167 | 165 Monday dates, 2021-04-12–2024-06-03, inclusive. The first 157 date labels equal the Week 0 sales labels. The eight extra columns are replay-period flags. Development values are exact `True`/`False` tokens. |
| `Week 0 - Master.csv` | 599 × 8 | Anonymized categorical integers. `ProductGroup` (111), `Division` (47), `Department` (26), `DepartmentGroup` (6), `StoreFormat` (3), and `Format` (3). No blanks. |
| `Week 0 - 2024-04-08 - Initial State.csv` | 599 × 12 | Opening state used before the 2024-04-15 decision. Inventory and unit fields contain nonnegative whole units. Costs are EUR-valued numeric fields. |
| `Week 0 - Submission Template.csv` | 599 × 3 | Last column is literally `0`. Use the ordered keys and one nonnegative whole-number column for an actual submission. |
| `Week 1 - 2024-04-15 - Sales.csv` through `Week 8 - 2024-06-03 - Sales.csv` | 599 × 160 through 599 × 167 | Cumulative snapshots. Each successive header appends the new Monday to the previous date prefix. Only header, row width, hash and ordered key compatibility were verified outside replay. Snapshot value equality was not evaluated. |

## Integrity and time availability

The Week 0 sales rectangle has 94,043 structural slots. No duplicate key, missing key, key mismatch, malformed row width, or date gap was found. The 104-week development window ending 2023-04-03 contains 62,296 semantically validated sales/flag pairs with no blanks or invalid values. Later historical sales and stock flags were scanned structurally without value profiling. The final protected window begins 2024-04-15. See the [holdout audit](holdout_and_benchmark.md).

The master maps each product to one product group; each product group maps to a single division, division to department, and department to department group. Stores map to a single `StoreFormat` and `Format` in the snapshot. The snapshot does not include effective dates or category descriptions. Historical feature backtests must account for that limitation.

Sales are observed after the week closes. The organizer defines stock flags as end-of-week stock remaining and warns of errors. In the official policy API, the player projects flags to the same dates as the most recently released sales snapshot. A policy at the start of week `r` may use retailer flags through week `r−1` and its own opening state. The projected policy state is separate from the retailer's historical flags. [Official release and scenario](https://supchains.com/vn2-inventory-competition/)

## Initial state fields

| Field | Meaning at the boundary before Week 1 |
| --- | --- |
| `End Inventory` | Closing on-hand carried forward from Week 0. All 599 values positive, totaling 2,225 units. |
| `In Transit W+1` | Receipts available before Week 1 sales. All zero. |
| `In Transit W+2` | Receipts available before Week 2 sales. 1,699 units across 423 series. |
| `Start Inventory`, `Sales`, `Missed Sales` | All-zero initialization placeholders. They do not describe realized Week 0 balance or sales. |
| `Holding Cost`, `Shortage Cost`, `Cumulative Holding Cost`, `Cumulative Shortage Cost` | All-zero cost initialization. |

Total initial inventory position is 3,924 units. The official Week 0 opening state is allowed for the challenge replay and is future information for historical pseudo-replays. Exact member names, fingerprints and sizes are in the [source manifest](data_sources_and_licensing.md).
