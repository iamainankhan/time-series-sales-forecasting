# Feature Dictionary — Weekly Sales Forecasting

All engineered features are strictly **forecast-time safe**:
- **Calendar, cyclical, and Fourier features** depend only on the target week's date.
- **Lag features** use `sales.shift(k)` for `k >= 1`.
- **Rolling, EWM, and expanding features** are computed on `sales.shift(1)` so the target week is never inside its own window.
- Contemporaneous transactional columns (`order_lines`, `unique_orders`, `quantity`, `discount`, `profit`) are **intentionally excluded** to prevent target leakage.

Total engineered features: **49**

| Feature | Category | Description |
|---|---|---|
| `time_idx` | Time/Trend | Monotonic week index from series start (captures linear trend) |
| `year` | Calendar | Calendar year of week ending date |
| `month` | Calendar | Calendar month (1-12) |
| `quarter` | Calendar | Calendar quarter (1-4) |
| `week_of_year` | Calendar | ISO-like week of year (1-53) |
| `day_of_year` | Calendar | Day of year (1-366) |
| `sin_month` | Cyclical | Sine encoding of month (period 12) |
| `cos_month` | Cyclical | Cosine encoding of month (period 12) |
| `sin_woy` | Cyclical | Sine encoding of week of year (period 52.18) |
| `cos_woy` | Cyclical | Cosine encoding of week of year (period 52.18) |
| `fourier_sin_1` | Fourier | 1st harmonic sine term (annual cycle, 52.18 weeks) |
| `fourier_cos_1` | Fourier | 1st harmonic cosine term (annual cycle, 52.18 weeks) |
| `fourier_sin_2` | Fourier | 2nd harmonic sine term (semi-annual cycle) |
| `fourier_cos_2` | Fourier | 2nd harmonic cosine term (semi-annual cycle) |
| `fourier_sin_3` | Fourier | 3rd harmonic sine term (4-month / retail pulse cycle) |
| `fourier_cos_3` | Fourier | 3rd harmonic cosine term (4-month / retail pulse cycle) |
| `is_q4` | Calendar Flag | 1 if Oct-Dec (peak retail quarter), else 0 |
| `is_nov_dec` | Calendar Flag | 1 if Nov-Dec (holiday shopping surge), else 0 |
| `is_jan_feb` | Calendar Flag | 1 if Jan-Feb (post-holiday lull), else 0 |
| `is_month_start_week` | Calendar Flag | 1 if week ends in first 7 days of a month |
| `is_month_end_week` | Calendar Flag | 1 if week ends in last 7 days of a month |
| `is_holiday_peak_week` | Calendar Flag | 1 if week of year in [46, 51] (Black Friday to pre-Christmas) |
| `lag_1` | Lag | Weekly sales 1 week prior |
| `lag_2` | Lag | Weekly sales 2 weeks prior |
| `lag_3` | Lag | Weekly sales 3 weeks prior |
| `lag_4` | Lag | Weekly sales 4 weeks prior (~1 month) |
| `lag_8` | Lag | Weekly sales 8 weeks prior (~2 months) |
| `lag_12` | Lag | Weekly sales 12 weeks prior (~1 quarter) |
| `lag_13` | Lag | Weekly sales 13 weeks prior (exact quarter) |
| `lag_26` | Lag | Weekly sales 26 weeks prior (~6 months) |
| `lag_52` | Lag | Weekly sales 52 weeks prior (exact same week last year) |
| `lag_1_minus_52` | Lag Interaction | Year-over-year delta using strictly known lags: lag_1 - lag_52 |
| `lag_1_div_52` | Lag Interaction | Year-over-year ratio using strictly known lags: lag_1 / lag_52 |
| `roll_mean_4` | Rolling | Trailing 4-week moving average (shifted by 1 week) |
| `roll_std_4` | Rolling | Trailing 4-week rolling std dev (shifted by 1 week) |
| `roll_min_4` | Rolling | Trailing 4-week rolling minimum (shifted by 1 week) |
| `roll_max_4` | Rolling | Trailing 4-week rolling maximum (shifted by 1 week) |
| `roll_mean_8` | Rolling | Trailing 8-week moving average (shifted by 1 week) |
| `roll_std_8` | Rolling | Trailing 8-week rolling std dev (shifted by 1 week) |
| `roll_mean_12` | Rolling | Trailing 12-week moving average (shifted by 1 week) |
| `roll_std_12` | Rolling | Trailing 12-week rolling std dev (shifted by 1 week) |
| `roll_median_12` | Rolling | Trailing 12-week rolling median (shifted by 1 week) |
| `roll_mean_26` | Rolling | Trailing 26-week moving average (shifted by 1 week) |
| `roll_std_26` | Rolling | Trailing 26-week rolling std dev (shifted by 1 week) |
| `ewm_mean_4` | EWM | Exponentially weighted moving average (span=4, shifted by 1 week) |
| `ewm_mean_12` | EWM | Exponentially weighted moving average (span=12, shifted by 1 week) |
| `expanding_mean` | Expanding | Cumulative expanding historical mean (shifted by 1 week) |
| `momentum_4_12` | Momentum | Short- vs medium-term trend spread: roll_mean_4 - roll_mean_12 |
| `momentum_4_26` | Momentum | Short- vs long-term trend ratio: roll_mean_4 / roll_mean_26 |
