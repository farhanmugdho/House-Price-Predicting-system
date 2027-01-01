"""
House Price Prediction using Machine Learning in Python
--------------------------------------------------------
End-to-end script:
  1. Load dataset
  2. Preprocess & EDA
  3. Clean data
  4. One-hot encode categoricals
  5. Train/test split
  6. Train & evaluate models (SVR, Random Forest, Linear Regression)
  7. Save the best model + encoder metadata

Dataset: data/HousePricePrediction.xlsx
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn import svm
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path(__file__).resolve().parent / "data" / "HousePricePrediction.xlsx"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "best_model.pkl"


def _categorical_cols(df: pd.DataFrame):
    # pandas 2.x uses 'object'; pandas 3+ may use 'string' dtype.
    cols = list(df.select_dtypes(include=["object", "category", "string"]).columns)
    # Fallback: anything not numeric
    if not cols:
        cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    return cols


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_excel(path)
    print("=== Dataset loaded ===")
    print(df.head(5).to_string())
    print(f"\nShape: {df.shape}")
    return df


def summarize_types(df: pd.DataFrame) -> None:
    obj_cols = _categorical_cols(df)
    int_cols = list(df.select_dtypes(include=["int64", "int32", "int16", "int8"]).columns)
    float_cols = list(df.select_dtypes(include=["float64", "float32"]).columns)
    print("\n=== Feature types ===")
    print(f"Categorical variables ({len(obj_cols)}): {obj_cols}")
    print(f"Integer variables ({len(int_cols)}): {int_cols}")
    print(f"Float variables ({len(float_cols)}): {float_cols}")


def run_eda(df: pd.DataFrame, show_plots: bool = True) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    numerical_dataset = df.select_dtypes(include=["number"])

    plt.figure(figsize=(12, 6))
    sns.heatmap(
        numerical_dataset.corr(),
        cmap="BrBG",
        fmt=".2f",
        linewidths=2,
        annot=True,
    )
    plt.title("Correlation Heatmap of Numerical Features")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "correlation_heatmap.png", dpi=150)
    if show_plots:
        plt.show()
    else:
        plt.close()

    object_cols = _categorical_cols(df)
    if object_cols:
        unique_values = [df[col].nunique() for col in object_cols]
        plt.figure(figsize=(10, 6))
        plt.title("No. of Unique Values of Categorical Features")
        plt.xticks(rotation=90)
        sns.barplot(x=object_cols, y=unique_values)
        plt.tight_layout()
        plt.savefig(MODEL_DIR / "categorical_unique_counts.png", dpi=150)
        if show_plots:
            plt.show()
        else:
            plt.close()

        plt.figure(figsize=(12, 8))
        plt.suptitle("Categorical Features: Distribution")
        for i, col in enumerate(object_cols, start=1):
            y = df[col].value_counts()
            plt.subplot(2, 2, i)
            plt.xticks(rotation=90)
            sns.barplot(x=list(y.index), y=y.values)
            plt.title(col)
        plt.tight_layout()
        plt.savefig(MODEL_DIR / "categorical_distributions.png", dpi=150)
        if show_plots:
            plt.show()
        else:
            plt.close()

    print(f"\nEDA plots saved to: {MODEL_DIR}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop Id column (not useful for prediction)
    if "Id" in df.columns:
        df = df.drop(["Id"], axis=1)

    # Fill missing SalePrice with mean (as per the article)
    if "SalePrice" in df.columns and df["SalePrice"].isna().any():
        mean_price = df["SalePrice"].mean()
        df["SalePrice"] = df["SalePrice"].fillna(mean_price)
        print(f"\nFilled missing SalePrice values with mean: {mean_price:.2f}")

    # Drop rows with remaining null values
    before = len(df)
    df = df.dropna()
    after = len(df)
    print(f"Dropped {before - after} rows with null values. Remaining: {after}")

    print("\nNull values after cleaning:")
    print(df.isnull().sum().to_string())
    return df


def build_preprocessor(df: pd.DataFrame):
    """Fit a OneHotEncoder on categorical columns and return (encoder, object_cols)."""
    object_cols = _categorical_cols(df)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    if object_cols:
        encoder.fit(df[object_cols])
    return encoder, object_cols


def encode_features(df: pd.DataFrame, encoder: OneHotEncoder, object_cols):
    """One-hot encode categorical features using a fitted encoder. Returns X, Y."""
    if object_cols:
        OH_cols = pd.DataFrame(encoder.transform(df[object_cols]))
        OH_cols.index = df.index
        OH_cols.columns = encoder.get_feature_names_out(object_cols)
        df_final = df.drop(object_cols, axis=1)
        df_final = pd.concat([df_final, OH_cols], axis=1)
    else:
        df_final = df.copy()

    X = df_final.drop(["SalePrice"], axis=1)
    Y = df_final["SalePrice"]
    return X, Y


def prepare_input(raw_input: dict, feature_columns, encoder: OneHotEncoder, object_cols):
    """Prepare a single-row dataframe for prediction."""
    row = pd.DataFrame([raw_input])
    if object_cols:
        OH_cols = pd.DataFrame(encoder.transform(row[object_cols]))
        OH_cols.columns = encoder.get_feature_names_out(object_cols)
        row = row.drop(object_cols, axis=1)
        row = pd.concat([row.reset_index(drop=True), OH_cols.reset_index(drop=True)], axis=1)
    # align columns
    row = row.reindex(columns=feature_columns, fill_value=0)
    return row


def evaluate_model(name, model, X_valid, Y_valid):
    preds = model.predict(X_valid)
    mape = mean_absolute_percentage_error(Y_valid, preds)
    mae = mean_absolute_error(Y_valid, preds)
    r2 = r2_score(Y_valid, preds)
    print(f"\n{name}")
    print(f"  MAPE : {mape:.6f}")
    print(f"  MAE  : {mae:.2f}")
    print(f"  R^2  : {r2:.4f}")
    return {"name": name, "model": model, "mape": mape, "mae": mae, "r2": r2}


def train(show_plots: bool = False, data_path: Path = DATA_PATH):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Load
    df = load_data(data_path)

    # Step 2: Preprocess overview / EDA
    summarize_types(df)
    run_eda(df, show_plots=show_plots)

    # Step 4: Cleaning
    df = clean_data(df)

    # Step 5: One-hot encoding
    encoder, object_cols = build_preprocessor(df)
    X, Y = encode_features(df, encoder, object_cols)
    print(f"Final feature matrix shape: {X.shape}")

    # Step 6: Split
    X_train, X_valid, Y_train, Y_valid = train_test_split(
        X, Y, train_size=0.8, test_size=0.2, random_state=0
    )
    print(f"\nTrain size: {X_train.shape}  |  Validation size: {X_valid.shape}")

    # Step 7: Train & evaluate
    results = []

    model_svr = svm.SVR()
    model_svr.fit(X_train, Y_train)
    results.append(evaluate_model("SVM (SVR)", model_svr, X_valid, Y_valid))

    model_rfr = RandomForestRegressor(n_estimators=10, random_state=0)
    model_rfr.fit(X_train, Y_train)
    results.append(evaluate_model("Random Forest Regressor", model_rfr, X_valid, Y_valid))

    model_lr = LinearRegression()
    model_lr.fit(X_train, Y_train)
    results.append(evaluate_model("Linear Regression", model_lr, X_valid, Y_valid))

    # Pick best by MAPE (lowest)
    best = min(results, key=lambda r: r["mape"])
    print("\n=== Best model ===")
    print(f"{best['name']} (MAPE = {best['mape']:.6f})")

    artifact = {
        "model": best["model"],
        "model_name": best["name"],
        "feature_columns": list(X.columns),
        "categorical_columns": object_cols,
        "encoder": encoder,
        "metrics": {k: best[k] for k in ("mape", "mae", "r2")},
        "comparison": [
            {k: r[k] for k in ("name", "mape", "mae", "r2")} for r in results
        ],
    }
    joblib.dump(artifact, MODEL_PATH)
    print(f"Saved best model to: {MODEL_PATH}")

    # Also print a small comparison table
    print("\n=== Model comparison ===")
    comparison = pd.DataFrame(artifact["comparison"]).sort_values("mape")
    print(comparison.to_string(index=False))

    return artifact


def main(show_plots: bool = False):
    return train(show_plots=show_plots, data_path=DATA_PATH)


if __name__ == "__main__":
    # Set show_plots=True if you want interactive windows.
    main(show_plots=False)
