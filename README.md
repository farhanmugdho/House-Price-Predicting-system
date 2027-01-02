# House Price Prediction System

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=farhanmugdho/House-Price-Predicting-system&branch=main&mainModule=app.py)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E.svg)](https://scikit-learn.org/)

A machine learning project that predicts house prices based on property features such as zoning, lot area, building type, overall condition, construction year, and basement size.

It includes a **live Streamlit web app**, a **training/evaluation script**, and a **Jupyter notebook** walkthrough.

---

## Use the Project

- **Deploy / use online (1-click):** https://share.streamlit.io/deploy?repository=farhanmugdho/House-Price-Predicting-system&branch=main&mainModule=app.py  
  *(Sign in with GitHub on Streamlit Community Cloud, then click **Deploy**. After deployment you’ll get a public URL such as `https://house-price-predicting-system.streamlit.app`.)*

- **Run the web app locally:**
  ```bash
  streamlit run app.py
  ```

- **GitHub repository:** https://github.com/farhanmugdho/House-Price-Predicting-system

> Note: A temporary demo tunnel may be used during development, but the permanent way to use the project online is the Streamlit Community Cloud deploy link above.

---

## Project Overview

Predicting house prices is an important real-estate problem. This project uses supervised machine learning regression models to estimate a house’s **SalePrice** from its features.

The project follows a complete ML workflow:
1. Load the dataset
2. Explore and understand the data (EDA)
3. Clean missing values
4. Encode categorical variables (one-hot encoding)
5. Split data into training and validation sets
6. Train and compare multiple regression models
7. Evaluate using **MAPE / MAE / R²**
8. Save the best model and serve predictions through a web app

---

## Features

- End-to-end ML pipeline (`main.py`)
- Interactive **Streamlit web app** for live predictions (`app.py`)
- Built-in **About** panel in the app with project details
- Jupyter notebook version of the workflow (`House_Price_Prediction.ipynb`)
- Automatic model training + best-model selection (lowest MAPE)
- Saved model artifact for reuse (`models/best_model.pkl`)
- EDA plots saved automatically (correlation heatmap, category distributions)
- Handles categorical encoding consistently during training and prediction
- “Retrain model” button in the app sidebar

---

## Models Used

| Model | Why it’s used |
|---|---|
| **Linear Regression** | Baseline regression model; simple and interpretable |
| **Random Forest Regressor** | Ensemble model that captures non-linear patterns |
| **SVR (Support Vector Regressor)** | Margin-based regressor useful for comparison |

**Evaluation metrics:**
- **MAPE** (Mean Absolute Percentage Error) — *primary metric, lower is better*
- **MAE** (Mean Absolute Error)
- **R²** (Coefficient of determination)

---

## Dataset

The project expects: `data/HousePricePrediction.xlsx`

### Columns (13 features)

| Column | Description |
|---|---|
| `Id` | Unique record ID |
| `MSSubClass` | Type of dwelling involved in the sale |
| `MSZoning` | General zoning classification |
| `LotArea` | Lot size (square feet) |
| `LotConfig` | Lot configuration |
| `BldgType` | Type of dwelling |
| `OverallCond` | Overall condition rating of the house |
| `YearBuilt` | Original construction year |
| `YearRemodAdd` | Remodel year (or construction year if no remodel) |
| `Exterior1st` | Exterior covering on house |
| `BsmtFinSF2` | Type 2 finished basement area (sq ft) |
| `TotalBsmtSF` | Total basement area (sq ft) |
| `SalePrice` | **Target variable** (house price) |

> **Note:** A schema-compatible sample dataset is included so the project runs out of the box. Replace `data/HousePricePrediction.xlsx` with the original dataset to reproduce original-dataset results.

---

## Project Structure

```text
House-Price-Predicting-system/
├── app.py                                 # Streamlit web app (live predictions)
├── main.py                                # Training + evaluation pipeline
├── House_Price_Prediction.ipynb           # Notebook (clean workflow)
├── House_Price_Prediction_original.ipynb  # Original uploaded notebook
├── requirements.txt                       # Python dependencies
├── README.md                              # Project documentation
├── .gitignore
├── .streamlit/
│   └── config.toml                        # Streamlit theme config
├── data/
│   ├── HousePricePrediction.xlsx          # Dataset (sample included)
│   └── make_dataset.py                    # Script to regenerate sample dataset
└── models/
    ├── best_model.pkl                     # Saved best model + encoder + metadata
    ├── correlation_heatmap.png            # EDA: correlation heatmap
    ├── categorical_unique_counts.png      # EDA: categorical unique counts
    └── categorical_distributions.png      # EDA: categorical distributions
```

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/farhanmugdho/House-Price-Predicting-system.git
cd House-Price-Predicting-system
```

### 2. (Optional) Create a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## How to Run

### A. Run the Live Web App (Recommended)
```bash
streamlit run app.py
```
Then open the local URL shown in the terminal (usually `http://localhost:8501`).

In the app you can:
- Enter house details (lot area, year built, condition, zoning, etc.)
- Click **Predict Price**
- See the estimated sale price
- View model metrics and comparison
- Open the **About** panel for project details
- Retrain the model from the sidebar

### B. Train / Evaluate from Command Line
```bash
python main.py
```
This will:
- load and inspect the dataset
- generate EDA plots in `models/`
- clean and encode the data
- train SVR, Random Forest, and Linear Regression
- print MAPE/MAE/R² for each model
- save the best model to `models/best_model.pkl`

### C. Run the Notebook
Open `House_Price_Prediction.ipynb` in Jupyter / VS Code / Google Colab and run the cells.

---

## Example Output (Sample Dataset Run)

Model comparison (lower MAPE is better):

| Model | MAPE | MAE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.063879 | 20,971.22 | 0.9459 |
| Random Forest Regressor | 0.079151 | 25,634.87 | 0.9195 |
| SVR | 0.318570 | 94,654.88 | 0.0034 |

*Results will vary when you use the original/full dataset.*

---

## EDA Visualizations

The training script saves EDA plots to the `models/` folder:

### Correlation Heatmap (Numerical Features)
![Correlation Heatmap](models/correlation_heatmap.png)

### Categorical Feature Unique Counts
![Categorical Unique Counts](models/categorical_unique_counts.png)

### Categorical Feature Distributions
![Categorical Distributions](models/categorical_distributions.png)

---

## Tech Stack

- **Python**
- **Pandas, NumPy** — data handling
- **Matplotlib, Seaborn** — visualization
- **Scikit-learn** — preprocessing, models, evaluation
- **Joblib** — model saving/loading
- **Streamlit** — live web app

---

## Future Improvements

- Add feature scaling (especially helpful for SVR)
- Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
- Try stronger models (Gradient Boosting, XGBoost, CatBoost)
- Add input validation and outlier handling
- Add model explainability (feature importance / SHAP)
- Deploy a permanent public demo (Streamlit Community Cloud)

---

## Reference

- GeeksforGeeks: *House Price Prediction using Machine Learning in Python* (Last Updated: 19 Jan, 2026)

---

## Author

**Farhan Intesar Mugdho**  
GitHub: https://github.com/farhanmugdho
