# Task 2 — Time Series Sales Forecasting Report

**Dataset:** Sample Superstore Sales Dataset (US Retail, 2014–2017)  
**Source:** Public mirror of the canonical Tableau/Kaggle Superstore dataset (`raw_superstore_sales.csv`, 9,994 raw rows)  
**Pipeline:** Fully reproducible, strictly chronological, leakage-free Python & Jupyter workflow

---

## 1. Executive Summary

Across **4 full years (2014–2017)** of historical retail sales (**9,993 cleaned order lines**, **5,009 unique orders**, **\$2,296,919.49 total revenue**, **\$286,409.08 profit**), sales exhibit **strong annual seasonality** (STL seasonal strength = **0.591**, trend strength = **0.167**), with Q4 generating **38.23%** of annual revenue and a **5.90× peak-to-trough monthly ratio** (November average **\$88,115** vs. February average **\$14,938**).

On a strict **52-week chronological holdout (all of 2017)** with zero future leakage:
- **Best Weekly Model:** **Ridge Regression (Calendar + Fourier + Trend, Direct)** achieved **MAE = \$4,591.99**, **RMSE = \$6,122.07**, **MAPE = 38.79%**, **WAPE = 32.72%**, and **$R^2 = 0.4223$** — outperforming the Seasonal Naive baseline (**RMSE = \$9,256.28**) by **33.9% in RMSE** and **36.0% in MAE**, with residuals passing both **Ljung-Box white-noise** ($p = 0.4832$) and **Shapiro-Wilk normality** ($p = 0.1410$) tests.
- **Best Monthly-Level Benchmark (12-Month Holdout, 2017):** **SARIMA `(0,1,1)(0,1,1,12)`** led on RMSE (**\$15,491.85**, total annual revenue error **+2.34%**), while **Holt-Winters ETS `(add seasonal, m=12)`** led on MAE (**\$11,451.52**), MAPE (**18.05%**), and WAPE (**18.74%**). Bottom-up aggregation of weekly Ridge predictions also performed competitively (**RMSE = \$16,563.30**, **MAPE = 21.32%**, **WAPE = 20.58%**).
- **Future Forecast:** Full-history refits project **\$826,824.67** in total **2018 revenue (+12.77% YoY vs. 2017's \$733,215.26)** at monthly granularity (peaking in **November 2018 at \$110,649.75**; trough in **February 2018 at \$35,963.31**; Q4 share **34.48%**). At weekly granularity, the next 26 weeks (`2017-12-31` to `2018-06-24`) are forecast at **\$320,735.42** (**+25.46% YoY** across matched pure H1 2018 calendar weeks).

---

## 2. Data Cleaning & Time-Series Preparation

| Audit Step | Result |
|---|---|
| Raw rows × columns | 9,994 × 21 |
| Missing values (raw) | 0 |
| Exact duplicate rows | 0 |
| Business-key duplicate rows removed (excluding `Row ID`) | **1** (`US-2014-150119`, `FUR-CH-10002965`, \$281.37) |
| Invalid dates / negative `ship_days` / invalid sales/qty/discount | 0 |
| Cleaned order lines | **9,993** (`2014-01-03` to `2017-12-30`) |
| Daily calendar series (`D`) | **1,458 days** (**221 zero-order days** filled with \$0, 15.16%) |
| Complete weekly series (`W-SUN`) | **207 weeks** (`2014-01-12` to `2017-12-24`; trimmed 3-day leading & 6-day trailing partial weeks; 0 zero-sales weeks) |
| Monthly series (`MS`) | **48 months** (`2014-01` to `2017-12`; 0 zero-sales months) |

**Why aggregate to Weekly & Monthly?** Daily retail sales exhibit 15.16% zero-sales days and extreme day-to-day noise (mean \$1,575.39, SD \$2,225.64, max \$28,106.72). Aggregating to complete calendar weeks eliminates zero-sales denominators (making MAPE valid), yields **207 observations** suitable for both statistical and ML models, and aligns with practical replenishment cycles. A companion monthly benchmark provides executive-level annual planning accuracy.

---

## 3. Exploratory Analysis, Seasonality & Anomalies

### Yearly Performance

| Year | Sales (USD) | YoY Growth | Profit (USD) | Margin | Unique Orders | Quantity |
|---|---:|---:|---:|---:|---:|---:|
| 2014 | \$483,966.13 | — | \$49,556.03 | 10.24% | 969 | 7,579 |
| 2015 | \$470,532.51 | -2.78% | \$61,618.60 | 13.10% | 1,038 | 7,979 |
| 2016 | \$609,205.60 | +29.47% | \$81,795.17 | 13.43% | 1,315 | 9,837 |
| 2017 | \$733,215.26 | +20.36% | \$93,439.27 | 12.74% | 1,687 | 12,476 |

### Key Seasonal & Segment Patterns
- **Peak vs. Trough Months:** November averages **\$88,115** (followed closely by December and September back-to-business surge), while February averages **\$14,938** (**5.90× ratio**).
- **Q4 Concentration:** Oct–Dec accounts for **38.23%** of total revenue; Nov–Dec alone generates **29.51%**.
- **Day-of-Week Effect:** Monday peaks (**\$2,062/day** average), while Wednesday is the quietest (**\$422/day** average).
- **Mix:** Technology leads categories (**36.40%**, \$836.2k) ahead of Furniture (32.29%) and Office Supplies (31.30%). West (31.58%) and East (29.54%) dominate regions; Consumer leads segments (50.56%), followed by Corporate (30.74%) and Home Office (18.69%).

### Stationarity Diagnostics (ADF & KPSS)
- **Weekly raw sales:** ADF = -5.8813 ($p < 0.0001$), KPSS = 0.9290 ($p = 0.01$) → trend/level drift present (borderline).
- **Weekly first-differenced (`diff=1`):** ADF = -7.6955 ($p < 0.0001$), KPSS = 0.2602 ($p = 0.10$) → **Stationary**.
- **Monthly raw sales:** ADF = -4.4936 ($p = 0.0002$), KPSS = 0.6433 ($p = 0.0187$) → trend-stationary/seasonal drift, motivating differencing in SARIMA (`d=1, D=1, s=12`).

### Unusual Observations (Consensus Anomaly Detection)
Using **IQR fences**, **raw Z-score (`|z| > 2.5`)**, and **standardized STL residual Z-score (`|z_resid| > 2.5`, smoothed `seasonal=13`)**, **14 weekly observations** were flagged (**12 positive spikes, 2 unusual drops**), with **5 high-confidence consensus spikes** triggered by ≥2 methods:

| Week Ending | Sales | Raw Z | Methods | Top Driver Order |
|---|---:|---:|---:|---|
| 2014-03-23 | \$38,176.81 | +3.57 | 2 | `2014-03-18` \| Technology (Machines) \| \$22,638 (Sean Miller) |
| 2017-11-19 | \$35,344.42 | +3.20 | 2 | `2017-11-17` \| Technology (Copiers) \| \$10,500 (Hunter Lopez) |
| 2017-12-03 | \$32,354.57 | +2.81 | 2 | `2017-12-02` \| Technology (Phones) \| \$2,480 (Juliana Krohn) |
| 2014-09-14 | \$31,458.98 | +2.69 | 2 | `2014-09-08` \| Technology (Machines) \| \$8,160 (Becky Martin) |
| 2017-11-05 | \$31,325.57 | +2.67 | 2 | `2017-11-04` \| Technology (Machines) \| \$8,000 (Grant Thornton) |

**Modeling decision:** These spikes reflect legitimate high-ticket B2B/holiday transactions (primarily Technology Machines/Copiers), not corrupted entries, so they were retained in the target series.

---

## 4. Feature Engineering & Leakage Prevention

We engineered **49 strictly forecast-time-safe features** (documented in [feature_dictionary.md](data/feature_dictionary.md)):
- **Time & Calendar (10):** `time_idx`, `year`, `month`, `quarter`, `week_of_year`, `day_of_year`, and cyclical sine/cosine encodings.
- **Fourier Seasonal Harmonics (6):** Orders $k = 1, 2, 3$ for period `52.1775` weeks to capture smooth annual and Q4 retail pulses.
- **Retail Calendar Flags (6):** `is_q4`, `is_nov_dec`, `is_jan_feb`, `is_month_start_week`, `is_month_end_week`, `is_holiday_peak_week`.
- **Lag Features (11):** `lag_1`, `lag_2`, `lag_3`, `lag_4`, `lag_8`, `lag_12`, `lag_13`, `lag_26`, `lag_52`, plus `lag_1_minus_52` and `lag_1_div_52`.
- **Rolling / EWM / Expanding / Momentum (16):** Computed strictly on **`sales.shift(1)`** over windows 4, 8, 12, and 26 weeks (`mean`, `std`, `min/max`, `median`), EWM (`span=4, 12`), expanding mean, and spread/ratio momentum indicators.
- **Excluded to prevent leakage:** Contemporaneous `order_lines`, `unique_orders`, `quantity`, `discount`, and `profit`.

**Validation Design:** Strict chronological split (**155 train weeks: 2014–2016** | **52 test weeks: 2017**; 103 ML train rows after 52-week lag warm-up). Hyperparameters were tuned strictly inside the training window via expanding-window `TimeSeriesSplit`. Tree-based ML models were evaluated via **recursive multi-step forecasting** (feeding only their own prior predictions into future lags/rolling features).

---

## 5. Model Comparison & Evaluation

### Weekly 52-Week Out-of-Sample Leaderboard (2017 Holdout)

| Rank | Model | Type | Train CV RMSE | MAE | RMSE | MAPE | sMAPE | WAPE | $R^2$ | Total Rev Err |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Ridge Regression** | Linear ML (Direct) | \$5,952.57 | **\$4,591.99** | **\$6,122.07** | **38.79%** | **34.38%** | **32.72%** | **0.4223** | -11.43% |
| 2 | Ensemble (Top 3) | Blend Ensemble | — | \$4,968.94 | \$6,548.23 | 41.26% | 37.00% | 35.40% | 0.3391 | -13.02% |
| 3 | Random Forest | Tree ML (Recursive) | \$6,437.48 | \$5,044.12 | \$6,563.30 | 42.67% | 39.00% | 35.94% | 0.3361 | -14.01% |
| 4 | XGBoost | GBDT (Recursive) | \$7,005.95 | \$5,166.10 | \$6,613.34 | 49.77% | 39.41% | 36.81% | 0.3259 | **-3.51%** |
| 5 | SARIMA (Fourier k=3) | Statistical | — | \$5,434.94 | \$6,756.23 | 50.00% | 40.48% | 38.72% | 0.2965 | -6.25% |
| 6 | LightGBM | GBDT (Recursive) | \$6,728.19 | \$5,193.14 | \$6,790.13 | 44.35% | 40.70% | 37.00% | 0.2894 | -12.68% |
| 7 | Holt-Winters ETS | Statistical | — | \$6,178.03 | \$7,917.55 | 49.25% | 51.92% | 44.02% | 0.0338 | -21.36% |
| 8 | Seasonal Naive | Baseline | — | \$7,174.53 | \$9,256.28 | 62.27% | 57.93% | 51.12% | -0.3205 | -16.64% |

**Why did Ridge outperform recursive tree models on 52-week weekly sales?** With only **103 post-lag training rows** and high week-to-week variance driven by occasional large B2B orders, regularized linear regression on **Calendar + Fourier + Trend** avoids overfitting noisy short-term spikes and suffers zero recursive error accumulation over a 52-week horizon. Notably, **XGBoost** achieved the lowest total annual revenue error (**-3.51%**), while Random Forest's top learned drivers were `day_of_year` (26.3%), `lag_52` (12.0%), `time_idx` (7.5%), `week_of_year` (5.4%), and `month` (3.5%).

**Residual Diagnostics (Ridge Regression, 52 test weeks):** Mean error = **+\$1,604.86** (mild under-forecast of 2017 acceleration), SD = **\$5,965.61**, skewness = **0.53**, **Ljung-Box $p = 0.4832$ (white-noise pass)**, **Shapiro-Wilk $p = 0.1410$ (normality pass)**.

### Monthly 12-Month Out-of-Sample Benchmark (2017 Holdout)

| Model | Type | MAE | RMSE | MAPE | sMAPE | WAPE | $R^2$ | Total Rev Err |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SARIMA `(0,1,1)(0,1,1,12)`** | Statistical | \$13,004.25 | **\$15,491.85** | 25.73% | 23.46% | 21.28% | **0.6387** | **+2.34%** |
| **Holt-Winters ETS (m=12)** | Statistical | **\$11,451.52** | \$15,601.71 | **18.05%** | **20.62%** | **18.74%** | 0.6336 | -14.51% |
| Aggregated Weekly (Ridge) | Bottom-Up Weekly | \$12,576.76 | \$16,563.30 | 21.32% | 21.66% | 20.58% | 0.5870 | -11.85% |
| Seasonal Naive (m=12) | Baseline | \$15,467.89 | \$18,985.70 | 24.52% | 28.77% | 25.32% | 0.4574 | -16.91% |

---

## 6. Future Sales Forecast (2018 Outlook)

### 12-Month Blended Forecast (50% Holt-Winters ETS + 50% SARIMA, Jan–Dec 2018)

| Month | Forecast Sales | 80% Lower | 80% Upper |
|---|---:|---:|---:|
| 2018-01 | \$47,622.72 | \$27,470.55 | \$67,774.89 |
| 2018-02 | \$35,963.31 | \$15,513.32 | \$56,413.29 |
| 2018-03 | \$70,367.82 | \$49,620.02 | \$91,115.62 |
| 2018-04 | \$53,367.21 | \$32,321.59 | \$74,412.82 |
| 2018-05 | \$60,086.88 | \$38,743.45 | \$81,430.31 |
| 2018-06 | \$59,478.70 | \$37,837.46 | \$81,119.95 |
| 2018-07 | \$56,858.31 | \$34,919.25 | \$78,797.37 |
| 2018-08 | \$61,906.31 | \$39,669.43 | \$84,143.18 |
| 2018-09 | \$96,048.53 | \$73,513.84 | \$118,583.22 |
| 2018-10 | \$74,258.62 | \$51,426.11 | \$97,091.12 |
| 2018-11 | **\$110,649.75** | \$87,519.42 | \$133,780.07 |
| 2018-12 | \$100,216.51 | \$76,788.37 | \$123,644.65 |
| **Total 2018** | **\$826,824.67** | — | — |

- **Projected Annual Growth:** **+12.77%** above 2017 actuals (**\$733,215.26**).
- **26-Week Weekly Forecast (`2017-12-31` to `2018-06-24`, Ridge refit):** **\$320,735.42** total (**\$12,335.98/week** avg; matched pure H1 2018 weeks **+25.46% YoY**). Note that the higher H1 weekly growth rate reflects Ridge extrapolating the steeper 2016–2017 linear trend; executive annual budgeting should anchor to the conservative **monthly blend (\$826.8k, +12.8% YoY)** with scenario bounds using the 80%/95% intervals.

---

## 7. Observations & Business Recommendations

1. **Inventory & Fulfillment Readiness:** Stage inventory and temporary staffing ahead of the **March corporate pulse**, the **September back-to-business surge (\$96.0k forecast)**, and the **November–December peak (\$210.9k combined forecast)**.
2. **Smooth the Q1 Trough:** Use targeted promotions, bundle discounts, or B2B contract renewals in **January–February** (2018 trough forecast: **\$36.0k in Feb**) to offset predictable post-holiday demand contraction.
3. **Separate B2B Deal Spikes from Baseline Demand:** The largest weekly errors stem from single high-ticket Technology/Copier orders (\$8k–\$23k). Tracking **baseline retail orders separately from enterprise pipeline deals** will materially shrink forecast RMSE and tighten safety-stock buffers.
4. **Operational Cadence:** Retrain both weekly Ridge and monthly ETS/SARIMA models on a rolling monthly schedule, monitoring **WAPE** and **signed bias** to catch regime shifts early.
