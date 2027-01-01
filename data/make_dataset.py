import pandas as pd
import numpy as np

def make_dataset(path="HousePricePrediction.xlsx", n=2919, seed=42):
    rng = np.random.default_rng(seed)
    mszoning = ["RL", "RM", "C (all)", "FV", "RH"]
    lotconfig = ["Inside", "FR2", "Corner", "CulDSac", "FR3"]
    bldgtype = ["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"]
    exterior = ["VinylSd", "MetalSd", "Wd Sdng", "HdBoard", "BrkFace",
                "WdShing", "CemntBd", "Plywood", "AsbShng", "Stucco",
                "BrkComm", "AsphShn", "Stone", "ImStucc", "CBlock"]

    df = pd.DataFrame({
        "Id": np.arange(n),
        "MSSubClass": rng.choice([20,30,40,45,50,60,70,75,80,85,90,120,160,180,190], size=n),
        "MSZoning": rng.choice(mszoning, size=n, p=[0.78,0.15,0.01,0.04,0.02]),
        "LotArea": rng.integers(1300, 215000, size=n),
        "LotConfig": rng.choice(lotconfig, size=n, p=[0.72,0.03,0.18,0.06,0.01]),
        "BldgType": rng.choice(bldgtype, size=n, p=[0.83,0.03,0.04,0.07,0.03]),
        "OverallCond": rng.integers(1, 10, size=n),
        "YearBuilt": rng.integers(1872, 2011, size=n),
        "YearRemodAdd": rng.integers(1950, 2011, size=n),
        "Exterior1st": rng.choice(exterior, size=n),
        "BsmtFinSF2": rng.choice([0.0, 0.0, 0.0, 0.0, rng.integers(0,1500)], size=n).astype(float),
        "TotalBsmtSF": rng.integers(0, 6100, size=n).astype(float),
        "SalePrice": np.nan,  # filled below
    })
    # make remodel year >= year built
    df["YearRemodAdd"] = np.maximum(df["YearRemodAdd"], df["YearBuilt"])
    # realistic-ish price formula + noise
    base = (
        20000
        + df["LotArea"] * 1.5
        + df["OverallCond"] * 5000
        + (df["YearBuilt"] - 1870) * 300
        + (df["YearRemodAdd"] - 1950) * 150
        + df["TotalBsmtSF"] * 40
        - df["BsmtFinSF2"] * 5
        + (df["BldgType"] == "1Fam").astype(int) * 15000
        - (df["MSZoning"] == "C (all)").astype(int) * 20000
        + (df["MSSubClass"].isin([60, 75, 120])).astype(int) * 10000
    )
    noise = rng.normal(0, 25000, size=n)
    df["SalePrice"] = (base + noise).clip(30000, 800000).round(0)
    # mimic original: last 1459 rows have missing SalePrice (test-like rows) in some versions,
    # but the GeeksforGeeks article uses the full set and fills mean. We'll keep SalePrice present
    # for all rows to make the project fully runnable, but add a few NaNs to exercise cleaning.
    nan_idx = rng.choice(df.index, size=20, replace=False)
    df.loc[nan_idx, "SalePrice"] = np.nan
    # add a few missing values in other cols to exercise dropna
    for col in ["BsmtFinSF2", "TotalBsmtSF", "MSZoning"]:
        idx = rng.choice(df.index, size=5, replace=False)
        df.loc[idx, col] = np.nan

    df.to_excel(path, index=False)
    print(f"Wrote {path}  shape={df.shape}")
    return df

if __name__ == "__main__":
    make_dataset()
