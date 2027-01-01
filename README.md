# House Price Prediction using Machine Learning in Python

This project predicts house prices using machine learning regression models based on property features (location/zone, lot size, building type, condition, year built, basement area, etc.).

It follows the GeeksforGeeks workflow: data loading, EDA, cleaning, one-hot encoding, train/test split, and model comparison (SVR, Random Forest, Linear Regression).

## Dataset

The project expects `data/HousePricePrediction.xlsx` with these columns:

- `Id` - Unique identifier
- `MSSubClass` - Type of dwelling involved in the sale
- `MSZoning` - General zoning classification
- `LotArea` - Lot size (sq ft)
- `LotConfig` - Lot configuration
- `BldgType` - Type of dwelling
- `OverallCond` - Overall condition rating
- `YearBuilt` - Original construction year
- `YearRemodAdd` - Remodel year
- `Exterior1st` - Exterior covering
- `BsmtFinSF2` - Type 2 finished basement (sq ft)
- `TotalBsmtSF` - Total basement area (sq ft)
- `SalePrice` - Target (house price)

> Note: A sample `data/HousePricePrediction.xlsx` is included so the project runs out of the box. Replace it with the original dataset for real results.

## Project Structure

```text
house-price-prediction/
├── data/
│   ├── HousePricePrediction.xlsx   # dataset
│   └── make_dataset.py             # regenerates the sample dataset
├── models/                         # saved trained model (created on run)
├── House_Price_Prediction.ipynb    # notebook version
├── main.py                         # runnable end-to-end script
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Run (CLI)

```bash
python main.py
```

This will:
1. Load and inspect the dataset
2. Show EDA plots (correlation heatmap, categorical distributions)
3. Clean data and encode categorical features
4. Train SVR, Random Forest, and Linear Regression models
5. Print Mean Absolute Percentage Error (MAPE) for each model
6. Save the best-performing model to `models/best_model.pkl`

## Run (Live Web App)

```bash
streamlit run app.py
```

This launches a local web app where you can enter house features and get a predicted price using the saved best model.

## Models & Metric

- **SVR (Support Vector Regressor)**
- **RandomForestRegressor**
- **LinearRegression**

Evaluation metric: **MAPE (Mean Absolute Percentage Error)** — lower is better.

## Reference

- GeeksforGeeks: *House Price Prediction using Machine Learning in Python* (Last Updated: 19 Jan, 2026)
