# S&P 500 Stock Market Prediction

This repository contains a Machine Learning project designed to predict the daily direction of the S&P 500 index (`^GSPC`). Using historical data fetched via the Yahoo Finance API, the project builds, evaluates, and optimizes a predictive classification pipeline to determine whether the market will close higher on the following day.

## Project Overview

Stock market prediction is inherently challenging due to its high noise-to-signal ratio. This project moves away from predicting exact prices and instead frames the problem as a robust binary classification task (Market Up vs. Market Down). The primary focus is maximizing **precision** to ensure that when the model signals a market increase, it is highly accurate, thereby mitigating financial risk.

## Key Features & Workflow

* **Data Acquisition:** Dynamically downloads full historical data for the S&P 500 index utilizing the `yfinance` library.
* **Data Preprocessing & Target Engineering:** Cleans historical anomalies, eliminates irrelevant columns, and constructs a robust binary target variable based on next-day closing prices.
* **Baseline Modeling:** Implements an initial `RandomForestClassifier` to establish a benchmark for predictive power.
* **Time-Series Backtesting:** Avoids standard cross-validation pitfalls (which cause look-ahead bias in financial data) by building a custom, rolling-window backtesting framework that accurately simulates historical trading across multiple years.
* **Advanced Feature Engineering:** Computes multi-horizon rolling averages (2-day, 5-day, 60-day, 250-day, and 1000-day trends) and calculates close price ratios alongside cumulative directional trends.
* **Probability Threshold Optimization:** Tweaks the model's decision boundary (e.g., predicting an increase only when confidence exceeds 60%) to drastically reduce false positives and optimize precision.

## Technology Stack

* **Language:** Python
* **Data Libraries:** Pandas, NumPy
* **Machine Learning:** Scikit-learn (`RandomForestClassifier`)
* **Data Source:** Yahoo Finance API (`yfinance`)

## How to Run

1. Clone this repository.
2. Install the required dependencies:
   ```bash
   pip install yfinance pandas scikit-learn