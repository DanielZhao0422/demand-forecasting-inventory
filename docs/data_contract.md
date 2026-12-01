# FreshRetailNet-LT data contract

- Source is the unchanged SHA-256 pinned training Parquet under `data/raw/freshretailnet-lt/`. Parquet fields are nullable. Preserve original lists, numeric precision and date string in raw data. See the [manifest](source_manifest.json) and field definitions below.
- Canonical daily grain is one observed store-product-date. Parse strict ISO dates to DATE. Validate date, key uniqueness, mappings, numeric finiteness, and 24 paired hour positions before joins. Use product and store IDs across this release, and scope the reused third-category identifier to its parent path. Keep joins many-to-one with explicit cardinality checks.
- Missing series-days are missing observations, never zero sales by default. Carry calendar coverage, eligibility and missingness. Distinguish missing arrays, elements, invalid values, nulls and true zeros. The analytical transformation leaves observed values unchanged.
- Use normalized floating quantities and zero-based hour offsets. Validate `sale_amount` against the hourly sum with a numerical tolerance and the daytime total against slots 6 through 21. Preserve a positive sale in a flagged slot.
- The analytical snapshot contains daily observations with compact hour summaries, hierarchy dimensions and series coverage. Features and targets are separate future consumers. A row dated D becomes eligible as a historical input at a later origin after daily data delivery. Replay uses observed normalized sales as the fixed proxy.
- Protected key/date/coverage checks can span the train file. Outcome and covariate checks follow the [evaluation boundaries](methodology.md). Official scoring uses a separate release and evaluator.

## Building a snapshot

From the repository root, after installing the `freshretail` extra:

```powershell
.\.venv\Scripts\python.exe -m demand_inventory.freshretail_analytics --cutoff 2025-03-30
```

The CLI reads the pinned source from [source_manifest.json](source_manifest.json). It checks source size, digest and schema, filters by inclusive date before transforming outcome fields, and validates keyed grain, consistent mappings, finite covariates and hourly reconciliation on the permitted prefix. The default and maximum cutoff are March 30, 2025. The tool rejects later cutoffs before opening the source. The Phase 5 protocol reserves later reads for the isolated evaluation workflow.

| Artifact | Grain and use |
| --- | --- |
| `daily/month=YYYY-MM/*.parquet` | Observed store-product-day. Typed `day`, original normalized sales and covariates, source hierarchy, and compact hourly summaries. Partitions are written in store, product, day order. Query with an explicit sort when order matters. |
| `stores.parquet` | One row per store, city and first observed date in the snapshot. |
| `products.parquet` | One row per product and full category path, with first observed date. Qualify third-category identifiers by their parent path. |
| `series_coverage.parquet` | One row per observed store-product pair, with first and last observation, observed days and interior gaps. Snapshot-wide audit only. Compute eligibility and coverage again as of each forecast origin. |
| `manifest.json` | Source revision and SHA-256, transform version and SHA-256, cutoff, library versions, table counts, and emitted Parquet sizes and digests. |

The daily table records full-day reported flagged hours and count of flagged slots with positive sales. It also records unflagged daytime exposure and normalized sales recorded in those slots. Zero exposure and a true zero observed sale have distinct meanings. Full daily sales always retain observed sales during flagged hours. The build writes a staged directory under the ignored output root and renames it only after validation and artifact hashing. It refuses to overwrite an existing snapshot. Open the daily partitions with Hive partition discovery and join on real dates and stable keys. Actual future weather, promotions, stockouts and sales belong behind the corresponding feature cutoff. Source files and generated snapshots stay local.

The initial snapshot at `data/processed/freshretailnet-lt/v1-through-2025-03-30/` contains 6,734,951 observations, 1,049 stores, 547 products and 21,498 series. Readback verified 22 monthly partitions from June 2023 through March 2025, all 25 Parquet file sizes and SHA-256 values, no unmatched dimension keys or join count changes, and the previously measured 381,683 zero-sales rows. Parquet payload totals 44,503,441 bytes.

## Modeling tables

- `features.parquet` contains one forecast-origin row per eligible store and product, exact-date lags, prior calendar-window aggregates and the padded-to-origin daily history list. The list includes explicit missing positions; consumers left-pad shorter lists with missing values to 56 slots. Forecast-origin and pair columns are keys.
- `labels.parquet` contains separate keyed daily and cumulative labels by origin, kind and horizon. It records the inclusive start and end, label availability date, later-observed daytime-clear scoring field, and fit or score split. Missing daily outcomes and incomplete cumulative windows do not become label rows.
- The March feature and label workflow uses DuckDB date ranges, joins and windows on the bounded sample. The snapshot reconciliation uses nested list operations and monthly control totals. See the [forecasting methodology and evaluation schedule](methodology.md).

## Source fields

| Field |Source type | Meaning and availability | Potential use |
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
