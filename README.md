# ML Weather Forecaster

A lightweight Python machine learning pipeline that fetches real-time weather data and predicts the next 7 days (168 hours) using an autoregressive Random Forest model.

## Features
* **Live API Integration:** Fetches historical training data and live current data via the Open-Meteo API.
* **Time-Series Engineering:** Creates 3-hour and 24-hour lag ("memory") features using `pandas`.
* **Autoregressive Loop:** The model predicts $t+1$, and feeds its own prediction back into itself to step forward up to $t+168$.
* **Data Visualization:** Generates a formatted 4-panel `matplotlib` dashboard comparing actuals vs. predictions.

## Forecast Output
![Forecast Plot](./forecast_plot.png)

## Quick Start

Install dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib requests
```

Run the pipeline (takes ~30 seconds to train and predict):
```bash
python forecast.py
```

## Developer Note
While Random Forest works great as a proof-of-concept here (well, relatively...), autoregressive loops suffer from **error accumulation** (day 7 is less accurate than day 1). In a production environment, this pipeline would easily adapt to neural networks or Direct Multi-Step forecasting to minimize error drift.

## License
MIT License
