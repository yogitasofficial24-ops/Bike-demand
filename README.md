# Bike-Sharing Demand Analysis & Forecasting

End-to-end data science project analyzing 2011–2012 hourly bike-sharing demand from Capital Bikeshare (Washington, D.C.) and forecasting hourly ridership using a leakage-free, time-split Random Forest Regressor paired with an interactive Streamlit dashboard.

## Project Structure

```text
bike-demand/
  data/
    hour.csv              # Original UCI hourly dataset (id=275)
    bikes_clean.csv       # Cleaned dataset with readable labels & real-unit weather
  notebooks/
    bike_analysis.ipynb   # Complete EDA, statistical checks, modeling, & error analysis
  bike_model.joblib       # Trained Random Forest model (69.35 MB)
  app.py                  # Interactive Streamlit + Plotly dashboard
  requirements.txt        # Python dependencies
  README.md               # Project documentation & results
  report.md               # Executive report with operational recommendations
```

## Setup & How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the analysis notebook (optional — already executed):**
   ```bash
   jupyter notebook notebooks/bike_analysis.ipynb
   ```

3. **Launch the interactive Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

> **Note on What-If Predictor Assumptions:** The interactive predictor in `app.py` fixes wind speed at `10 km/h`, sets feels-like temperature equal to actual temperature, fixes year to `2012`, sets `holiday = 0`, and maps `weekday` to Wednesday (working day) or Sunday (weekend/holiday).

## Model Comparison (Test Set: Sep–Dec 2012, 2,888 hours)

All models were trained strictly on `date < 2012-09-01` (14,491 hours) and evaluated on `date >= 2012-09-01` (2,888 hours) with `casual`, `registered`, `instant`, and `dteday` excluded to prevent data leakage. Negative predictions are clipped to `0`.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline (Historical `hr` × `workingday` mean) | 94.78 | 138.53 | 0.60 |
| Linear Regression (One-Hot Encoded) | 97.25 | 132.31 | 0.63 |
| **Random Forest Regressor** | **48.12** | **73.53** | **0.89** |

The Random Forest model reduces Mean Absolute Error by **49.2%** compared to the historical average baseline.

## Key Findings

- **Scale & Growth:** Across 2011–2012, Capital Bikeshare logged **3,292,679** total rides (**4,504.3** rides/day on average), growing **+64.9%** from 2011 (`1,243,103`) to 2012 (`2,049,576`).
- **Two Distinct Daily Rhythms:** Working days show sharp bimodal commuter peaks at **08:00** and **17:00–18:00** (driven by registered members), while weekends/holidays exhibit a single broad afternoon peak (**12:00–16:00**) with high casual ridership (**18.8%** overall casual share).
- **Weather Sensitivity:** Hourly demand drops **45.5%** in light rain/snow (`111.6` rides/hr across 1,419 hours) compared to clear weather (`204.9` rides/hr across 11,413 hours), and rises steadily with temperature up to ~28–32°C.
- **Hidden Data Quality Issue:** Auditing against the full 2-year hourly calendar (`17,544` hours) reveals **165 missing hours**, led by **2012-10-29** (23 missing hours) during Hurricane Sandy.

## Limitations

- Historical data is from **2011–2012** in a **single city** (Washington, D.C.) and predates e-bikes, dockless systems, and post-2012 network expansion.
- **165 missing hours** (e.g., Hurricane Sandy outage on 2012-10-29) are not imputed.
- Data is aggregated system-wide without **station-level** origin/destination granularity.
- Observed relationships (e.g., weather/temperature vs. ridership) reflect correlation rather than strict causal intervention.

## Data Citation

Fanaee-T, H. (2013). *Bike Sharing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
