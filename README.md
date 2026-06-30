# 🌫️ PM2.5 Forecasting using XGBoost

## Overview

This project predicts PM2.5 concentration using machine learning techniques with XGBoost in R.

The workflow includes:

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Model Training
- Model Evaluation
- Result Visualization

---

## Technologies

- R
- XGBoost
- dplyr
- ggplot2
- caret

---

## Dataset

Beijing Multi-Site Air Quality Dataset

---

## Workflow

1. Data Cleaning
2. Missing Value Handling
3. Feature Engineering
4. Train/Test Split
5. Train XGBoost Model
6. Performance Evaluation
7. Visualization

---

## Evaluation Metrics

- RMSE
- MAE
- R² Score

---

## Project Structure

```text
PM2.5-Forecasting-using-XGBoost/
│
├── data/
├── outputs/
├── scripts/
├── README.md
└── requirements.txt
```

---

## Results

Add your figures here.

Example

![](outputs/prediction_plot.png)

![](outputs/feature_importance.png)

---

## Installation

```r
install.packages(c(
"xgboost",
"caret",
"dplyr",
"ggplot2",
"Metrics"
))
```

Run

```r
source("scripts/pm25_hybrid_forecasting.R")
```

---

## Future Work

- Hyperparameter tuning
- Compare with LSTM
- Deploy as Shiny application

---

## Author

Tú Lê

FPT University
