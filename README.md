
# Deep Time Series Forecasting for Energy Load Balancing

## 1. Project Overview

This project develops a deep learning-based system for short-term electricity load forecasting and energy load balancing decision support.

It uses historical hourly electricity demand data to predict electricity consumption for the next 24 hours. Multiple forecasting approaches are evaluated, and the best-performing model is used to identify potential peak-demand periods and generate advisory load-shifting recommendations.

The project extends the study of short-term electricity load forecasting using NeuralProphet and CNN-LSTM by exploring a CNN-GRU architecture, seasonal naive benchmarking, peak-load detection, and load-shifting decision support.

## 2. Objectives

- Forecast electricity demand for the next 24 hours.
- Compare deep learning, time-series forecasting, and baseline approaches.
- Identify potential peak-demand hours using a historical demand threshold.
- Generate advisory recommendations for shifting flexible loads from predicted peak periods to lower-demand periods.
- Present model results and recommendations through an interactive dashboard.

## 3. Dataset

**Dataset:** PJM East (PJME) hourly electricity consumption dataset.

**Target variable:** `PJME_MW`

**Frequency:** Hourly


**Dataset source:** [Hourly Energy Consumption – Kaggle](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)

**Dataset licence:** [CC0: Public Domain (CC0 1.0)](https://creativecommons.org/publicdomain/zero/1.0/)

The dataset is used in accordance with the licence stated on its Kaggle dataset page.

The dataset contains historical electricity demand measurements. It is cleaned, checked for duplicate timestamps and missing observations, and divided chronologically into training, validation, and test sets.

Missing target values are not artificially interpolated for model training or evaluation. Duplicate timestamps are handled during cleaning, and aggregated records are excluded from strict observed-target evaluation.

The dataset contains daylight-saving-time irregularities. The regularized hourly timeline is an approximation, and original local timestamps do not provide enough information to reconstruct every repeated hour unambiguously.

## 4. Methodology

### 4.1 Data preprocessing

- Inspect and clean the raw dataset.
- Handle duplicate timestamps.
- Create a continuous hourly timeline while preserving missing target values.
- Generate calendar-based features.
- Split the dataset chronologically into training, validation, and test sets.
- Prepare separate input formats for NeuralProphet and CNN-GRU.

### 4.2 Forecasting models

**NeuralProphet**

A time-series forecasting model configured with 168 historical hourly lags and a 24-hour forecast horizon.

**CNN-GRU**

The proposed deep learning forecasting model combines:
- One-dimensional convolutional layers to extract local temporal patterns.
- GRU layers to learn sequential dependencies.
- A fully connected output layer to predict the next 24 hourly demand values.

The model uses 168 hours of historical demand as input and produces 24 hourly predictions.

**Seasonal Naive**

A baseline that uses the corresponding hour from the previous day as the prediction.

## 5. Model Evaluation

The models are compared using the same 19,818 common test forecast origins.

| Model | MAE (MW) | RMSE (MW) | MAPE |
|---|---:|---:|---:|
| CNN-GRU | 1,372.64 | 1,942.03 | 4.36% |
| Seasonal Naive | 2,180.54 | 2,985.04 | 6.99% |
| NeuralProphet | 3,729.65 | 4,992.62 | 11.84% |

CNN-GRU achieved the lowest MAE, RMSE, and MAPE among the evaluated approaches on the common test forecast origins.

The rolling forecast windows overlap. Therefore, the reported forecast-point count represents overlapping predictions, not unique calendar hours.

## 6. Peak-Load Detection

Peak-load detection identifies predicted demand values that reach or exceed the 90th percentile (P90) threshold calculated from strictly observed training data.

**Training-derived P90 threshold:** 40,851 MW

Test results:

- Precision: 78.76%
- Recall: 80.35%
- F1-score: 79.55%
- Accuracy: 96.67%

Precision, recall, and F1-score are included because accuracy alone can be misleading when non-peak observations dominate.

## 7. Load-Shifting Recommendations

The system generates advisory recommendations using predicted demand.

The approach:
1. Identifies predicted peak-demand hours.
2. Identifies lower-demand hours below the P90 threshold.
3. Pairs higher-demand periods with lower-demand periods.
4. Avoids reusing the same destination hour within a forecast window.
5. Marks peak periods without an available destination as unmatched.

The predicted load gap and destination headroom are indicators for decision support. They do not represent actual shifted electricity, guaranteed peak reduction, or confirmed energy savings.

The recommendations are based on historical test forecasts and are evaluated retrospectively. Real-world implementation would require information about flexible loads, operational constraints, and user availability.

## 8. Interactive Dashboard

The Streamlit dashboard presents four main sections:

1. **Overview & Model Comparison** – model performance and comparison charts.
2. **24-Hour Forecast Explorer** – interactive inspection of forecast windows and hourly predictions.
3. **Peak-Load Detection** – predicted peak periods and detection performance.
4. **Load-Shifting Recommendations** – recommendation records, filters, and summary statistics.

The dashboard reads precomputed CSV outputs and does not retrain models when launched.

## 9. Project Structure

```text
Energy_Load_Forecasting/
│
├── dashboard/
│   ├── app.py
│   ├── charts.py
│   └── data_loader.py
│
├── dataset/
│   ├── raw/
│   │   └── PJME_hourly.csv
│   └── processed/
│       ├── CNN-GRU prepared datasets
│       ├── NeuralProphet prepared datasets
│       └── train, validation, and test datasets
│
├── models/
│   ├── cnn_gru_model.py
│   ├── train_cnn_gru.py
│   ├── neuralprophet_model.py
│   ├── compare_models.py
│   ├── evaluate_cnn_gru.py
│   ├── evaluate_seasonal_naive.py
│   ├── peak_load_detection.py
│   └── load_shifting_recommendations.py
│
├── preprocessing/
│   ├── clean_dataset.py
│   ├── feature_engineering.py
│   ├── split_dataset.py
│   ├── prepare_model_data.py
│   ├── prepare_neuralprophet_data.py
│   ├── prepare_cnn_gru_data.py
│   └── verification scripts
│
├── outputs/
│   ├── model comparison results
│   ├── forecasting predictions and metrics
│   ├── peak-load detection results
│   └── load-shifting recommendations
│
├── saved_models/
│   ├── cnn_gru_model.pth
│   ├── cnn_gru_scaler.pkl
│   ├── cnn_gru_checkpoint.pth
│   └── neuralprophet_model/
│
├── requirements.txt
└── README.md
```

## 10. Installation and Execution

### Prerequisites

- Python 3.11
- Visual Studio Code
- Git (optional)

### Create and activate the virtual environment

```powershell
python -m venv .venv311
.\.venv311\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

For a fresh CPU-only PyTorch installation, use the official PyTorch CPU wheel instructions appropriate for the selected Python and operating system before installing the remaining project dependencies.

### Run the dashboard

From the project root directory:

```powershell
.\.venv311\Scripts\streamlit.exe run dashboard/app.py
```

The dashboard uses existing output files. Complete preprocessing, model training, evaluation, and recommendation-generation steps before launching it if the output files are not already available.

## 11. Important Notes and Limitations

- Forecasting results are based on the PJM East historical dataset and may not generalize directly to other electricity networks.
- The evaluation uses common forecast origins to ensure a fair comparison between the three forecasting approaches.
- Forecast windows overlap, so forecast-point totals must not be interpreted as unique hourly observations.
- Missing target values and aggregated duplicate timestamps are excluded from strict model training and evaluation windows.
- The hourly timeline has daylight-saving-time limitations.
- Load-shifting recommendations are advisory and do not control real electrical loads.
- The dashboard uses precomputed results rather than loading and retraining the saved models.
- CNN-GRU training logs currently preserve continuation metrics for epochs 30–36, not a complete original training history.
- The saved NeuralProphet model is large and is not required to run the dashboard.

## 12. Future Enhancements

- Evaluate the system on additional electricity demand datasets.
- Explore probabilistic forecasting and prediction intervals.
- Incorporate weather and holiday information.
- Improve load-shifting recommendations using flexible-load constraints.
- Add live data integration and automated forecast updates.
- Evaluate deployment and scalability for practical energy-management applications.

## 13. Project Status

The core preprocessing, forecasting, model comparison, peak-load detection, load-shifting recommendation, and interactive dashboard components have been implemented and verified.

Further work can focus on documentation, reproducibility, additional testing, and final project presentation.

