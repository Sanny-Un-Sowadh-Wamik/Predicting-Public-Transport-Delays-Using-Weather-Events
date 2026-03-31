# Predicting Public Transport Delays Using Weather Events

A comprehensive data science project analyzing how weather conditions, city events, and temporal patterns affect public transport delays, with predictive modeling and time series forecasting.

## Dataset

The dataset (`public_transport_delays.csv`) contains **2,000 trip records** across 22 days (Jan 1-22, 2023) with 24 features including:

- **Transport**: Bus, Metro, Train, Tram across 20 routes and 50 stations
- **Weather**: Condition (Clear/Cloudy/Fog/Rain/Snow/Storm), temperature, humidity, wind speed, precipitation
- **Events**: Type (Concert/Festival/Parade/Protest/Sports), estimated attendance
- **Temporal**: Date, time, peak hour, weekday, season, holiday flag
- **Target**: `delayed` (binary), `actual_arrival_delay_min` (continuous)

## Project Structure

```
├── public_transport_delays.csv     # Raw dataset
├── requirements.txt                # Python dependencies
├── src/
│   └── utils.py                    # Shared utilities (data loading, plotting)
├── notebooks/
│   ├── 01_EDA_and_Analysis.ipynb   # Exploratory analysis & visualizations
│   ├── 02_ML_Models.ipynb          # Prediction models & clustering
│   └── 03_Time_Series.ipynb        # Time series forecasting
└── outputs/
    ├── figures/                    # Saved visualization PNGs
    ├── models/                     # Serialized ML models
    └── results/                    # CSV result files (risk scores, etc.)
```

## Analyses Performed

### Notebook 01: EDA & Analysis
1. **Weather Impact Analysis** — How rain, snow, storms, and extreme temperatures affect delays
2. **City Event Analysis** — Whether concerts, festivals, sports events increase delay probability
3. **Time-Based Behavior** — Morning rush vs evening rush, weekdays vs weekends, holidays vs normal days
4. **Weather Sensitivity per Transport Line** — Which routes/transport types are most sensitive to weather
5. **Delay Risk Score** — Composite risk score (0-100) per route and station
6. **Heatmaps** — Origin-destination delays, station-by-hour patterns, feature correlations

### Notebook 02: ML Models & Clustering
7. **Prediction Models** — Linear Regression, Random Forest, and XGBoost to predict delay duration
8. **K-Means Clustering** — Unsupervised pattern detection with cluster profiling and PCA visualization

### Notebook 03: Time Series Forecasting
9. **ARIMA** — Autoregressive forecasting of hourly delay trends
10. **Prophet** — Facebook's time series model with daily seasonality
11. **LSTM** — Deep learning sequence-to-sequence forecasting

## Setup

```bash
pip install -r requirements.txt
```

## Running

Open and run the notebooks in order:

```bash
cd notebooks
jupyter notebook 01_EDA_and_Analysis.ipynb
jupyter notebook 02_ML_Models.ipynb
jupyter notebook 03_Time_Series.ipynb
```

Or run all at once:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_EDA_and_Analysis.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_ML_Models.ipynb
jupyter nbconvert --to notebook --execute notebooks/03_Time_Series.ipynb
```

## Key Technologies

- **Data**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **ML**: scikit-learn, XGBoost
- **Time Series**: statsmodels (ARIMA), Prophet, TensorFlow/Keras (LSTM)
- **Clustering**: scikit-learn (K-Means, PCA)
