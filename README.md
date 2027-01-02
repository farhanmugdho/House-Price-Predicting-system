# 🏠 House Price Prediction System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel&logoColor=white)](https://house-predicting.vercel.app)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

An end-to-end supervised machine learning regression project that estimates a property's **SalePrice** from structural and location features. It compares three regression models (**Linear Regression, Random Forest, and SVR**), automatically selects the best model by **MAPE**, and serves predictions through **two web interfaces**: an instant browser-based web app and an interactive Python **Streamlit** app.

---

## 🔗 Live Demos & Quick Links

| Resource | Link | Notes |
|---|---|---|
| **🌐 Live Web App (Vercel)** | **https://house-predicting.vercel.app** | Instant in-browser predictions — always on, **no sign-in, no server needed** |
| **💻 GitHub Repository** | https://github.com/farhanmugdho/House-Price-Predicting-system | Full source code, notebooks, and model pipeline |
| **📓 Notebook (Clean Walkthrough)** | [View on nbviewer](https://nbviewer.org/github/farhanmugdho/House-Price-Predicting-system/blob/main/House_Price_Prediction.ipynb) | Rendered in browser — no login required |
| **📓 Original Notebook** | [View on nbviewer](https://nbviewer.org/github/farhanmugdho/House-Price-Predicting-system/blob/main/House_Price_Prediction_original.ipynb) | Original exploration version |
| **⚡ Streamlit Python App** | Run locally with [`python -m streamlit run app.py`](#-quick-start--all-commands) | Or [deploy free on Streamlit Community Cloud](https://share.streamlit.io/deploy?repository=farhanmugdho/House-Price-Predicting-system&branch=main&mainModule=app.py) *(deploys your own copy; sign-in required)* |

---

## 📊 At a Glance (Recruiter Summary)

| Item | Details |
|---|---|
| **Problem Type** | Supervised Machine Learning — Regression (tabular data) |
| **Target Variable** | `SalePrice` (house sale price) |
| **Models Compared** | Linear Regression, Random Forest Regressor, Support Vector Regressor (SVR) |
| **Best Model** | **Linear Regression** — MAPE **6.39%**, MAE **$20,971**, R² **0.946** *(sample dataset)* |
| **Primary Metric** | **MAPE** (Mean Absolute Percentage Error — lower is better) |
| **Web Interfaces** | 1) Static client-side inference in JavaScript (`web/index.html`, hosted on Vercel)<br>2) Interactive Python **Streamlit** dashboard (`app.py`) with live retraining |
| **Core Stack** | Python, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib, Streamlit, HTML/CSS/JavaScript, Jupyter, Vercel |

### Model Comparison Results

| Model | MAPE ↓ | MAE ↓ | R² ↑ |
|---|---:|---:|---:|
| **Linear Regression (Best)** | **0.0639** | **20,971.22** | **0.9459** |
| Random Forest Regressor (`n_estimators=10`) | 0.0792 | 25,634.87 | 0.9195 |
| SVR (Support Vector Regressor) | 0.3186 | 94,654.88 | 0.0033 |

> **Dataset transparency:** To keep the repo self-contained and runnable out of the box, `data/HousePricePrediction.xlsx` is a **schema-compatible sample dataset** (2,919 rows) with realistic feature distributions and noise. Metrics above are from this sample run and will vary when you substitute the full original Ames housing dataset (see [Dataset](#-dataset)).

### Workflow & Engineering Highlights

```text
Excel Dataset (.xlsx)
        │
        ▼
Data Cleaning (drop Id, fill missing SalePrice with mean, drop remaining null rows)
        │
        ▼
EDA & Visualization (correlation heatmap, categorical distributions saved as PNGs)
        │
        ▼
Feature Encoding (OneHotEncoder with handle_unknown="ignore" for unseen categories)
        │
        ▼
Train/Test Split (80% train / 20% validation, random_state=0)
        │
        ▼
Model Training & Comparison (SVR, Random Forest, Linear Regression) ──► Select lowest MAPE
        │
        ▼
Persist Artifact (Joblib: model + encoder + feature columns + metrics)
        │
        ├──► Streamlit Web App (live inputs, retrain button, dataset preview, model metrics)
        └──► Browser Web App (exported weights run instant client-side inference on Vercel)
```

- **Consistent preprocessing at inference time:** the fitted `OneHotEncoder` and exact feature column order are saved inside `models/best_model.pkl`, so single-row user inputs are encoded identically to training data.
- **Two deployment patterns demonstrated:** server-side ML inference with Streamlit and lightweight client-side regression inference in pure JavaScript for zero-latency, zero-cost static hosting.
- **Reproducibility:** fixed `random_state=0` train/test split and scripted sample dataset generation (`data/make_dataset.py`).

---

## 🗂 Project Structure

```text
House-Price-Predicting-system/
├── app.py                                  # Streamlit interactive web app
├── main.py                                 # Training, EDA, evaluation & model export pipeline
├── House_Price_Prediction.ipynb            # Clean notebook walkthrough
├── House_Price_Prediction_original.ipynb   # Original notebook version
├── requirements.txt                        # Python dependencies
├── README.md                               # Project documentation & commands
├── .gitignore
├── .streamlit/
│   └── config.toml                         # Streamlit theme configuration
├── web/
│   ├── index.html                          # Self-contained browser web demo (client-side Linear Regression)
│   └── .gitignore                          # Ignores local .vercel folder
├── data/
│   ├── HousePricePrediction.xlsx           # Dataset (sample included)
│   └── make_dataset.py                     # Script to regenerate the sample dataset
└── models/
    ├── best_model.pkl                      # Saved best model + encoder + metrics
    ├── correlation_heatmap.png             # EDA plot: numerical correlations
    ├── categorical_unique_counts.png       # EDA plot: category cardinality
    └── categorical_distributions.png       # EDA plot: categorical value distributions
```

---

## 🚀 Quick Start — All Commands

> Run these commands from a terminal. After cloning, **all `python` commands below assume you are in the repository root folder** (`House-Price-Predicting-system/`).

### 0. Prerequisites Check

Requires **Python 3.9+** and **Git** installed ([Download Python](https://www.python.org/downloads/) — on Windows, tick **"Add python.exe to PATH"** during installation).

```bash
git --version
python --version
```

### 1. Clone the Repository & Enter Folder

```bash
git clone https://github.com/farhanmugdho/House-Price-Predicting-system.git
cd House-Price-Predicting-system
```

*(Note: on Windows PowerShell, Git's `Cloning into ...` progress line appears in red even when cloning succeeds — that is normal, not an error.)*

### 2. Create & Activate a Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
> If PowerShell blocks activation with an execution-policy error, run this once and then re-run `Activate.ps1`:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

**Windows (Command Prompt / CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux (bash / zsh):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Run the Interactive Streamlit Web App (Main Python App)

**Using `python -m` (most reliable on Windows — avoids PATH issues):**
```bash
python -m streamlit run app.py
```

**Standard equivalent (if `streamlit` is on your PATH):**
```bash
streamlit run app.py
```

**Optional flags:**
```bash
# Run on a custom port (e.g., if 8501 is busy)
python -m streamlit run app.py --server.port 8502

# Run without opening a browser automatically (e.g., on a server)
python -m streamlit run app.py --server.headless true
```

Once running, open **`http://localhost:8501`** in your browser.
**What you can do in the app:**
- Enter numeric house features (`LotArea`, `YearBuilt`, `OverallCond`, `MSSubClass`, `TotalBsmtSF`, etc.) and categorical features (`MSZoning`, `LotConfig`, `BldgType`, `Exterior1st`).
- Click **Predict Price** to get an instant estimated `SalePrice`.
- View best-model info, MAPE/MAE/R², and a full model comparison table in the sidebar.
- Click **Retrain model** in the sidebar to re-run training inside the app.
- Browse a dataset preview and the built-in **About** panel.

### 5. Train & Evaluate Models from the Command Line

The repository already includes a pre-trained `models/best_model.pkl`, so this step is **optional** unless you change the dataset or want to retrain:

```bash
python main.py
```

This script will:
1. Load `data/HousePricePrediction.xlsx` and print dataset shape and column types.
2. Generate and save 3 EDA charts into `models/`.
3. Clean missing values and apply one-hot encoding.
4. Train **SVR, Random Forest, and Linear Regression** and print MAPE, MAE, and R² for each.
5. Save the best model (lowest MAPE) plus its encoder and metadata to `models/best_model.pkl`.

### 6. Run the Browser Web Demo Locally (`web/index.html`)

This version runs **directly in the browser** using pre-exported Linear Regression coefficients — **no Python installation or server required**.

**Option A — Open directly (simplest):**
- Double-click `web/index.html` in File Explorer/Finder, **or** run:
  - Windows (PowerShell / CMD):
    ```bash
    start web/index.html
    ```
  - macOS:
    ```bash
    open web/index.html
    ```
  - Linux:
    ```bash
    xdg-open web/index.html
    ```

**Option B — Serve over a local HTTP server (recommended for clean URLs):**
```bash
python -m http.server 8000 --directory web
```
Then open **`http://localhost:8000`** in your browser (press `Ctrl + C` in the terminal to stop).

### 7. Run the Jupyter Notebooks

`notebook` / `jupyter` is not in the base `requirements.txt`, so install it first if you want to run notebooks locally:

```bash
python -m pip install notebook ipykernel
```

**Open interactively (run from the repository root so `data/HousePricePrediction.xlsx` resolves correctly):**
```bash
# Clean walkthrough notebook
python -m notebook House_Price_Prediction.ipynb

# Or start Jupyter and pick any .ipynb from the browser file list
python -m notebook
```
Then click **Kernel → Restart & Run All**.

**Execute a notebook non-interactively from the terminal:**
```bash
jupyter nbconvert --to notebook --execute --inplace House_Price_Prediction.ipynb
```

### 8. Regenerate the Sample Dataset (Optional)

> ⚠️ This **overwrites** `data/HousePricePrediction.xlsx` with newly generated synthetic data. The default script writes to the current directory, so use this exact command from the repo root to write into `data/`:

```bash
python -c "import sys; sys.path.insert(0, 'data'); from make_dataset import make_dataset; make_dataset('data/HousePricePrediction.xlsx')"
```

After regenerating the dataset, retrain the model so `models/best_model.pkl` matches:
```bash
python main.py
```

**Undo and restore the original dataset file from git:**
```bash
git restore data/HousePricePrediction.xlsx
python main.py
```

### 9. Quick Code Sanity Check (Syntax Validation)

```bash
python -m py_compile main.py app.py
```

### 10. Run in GitHub Codespaces (No Local Installation Needed)

1. Open **https://codespaces.new/farhanmugdho/House-Price-Predicting-system** and create a codespace (sign in with any GitHub account).
2. In the codespace terminal, run:
   ```bash
   python -m pip install -r requirements.txt
   python -m streamlit run app.py
   ```
3. Open the forwarded **port `8501`** from the **Ports** tab in VS Code.

---

## ☁️ Deployment — Permanent Public Links

### A. Deploy the Streamlit App on Streamlit Community Cloud (Free)

1. Go to **https://share.streamlit.io/** and sign in with GitHub.
2. Click **Create app → Deploy a public app from GitHub** and enter:
   - **Repository:** `farhanmugdho/House-Price-Predicting-system`
   - **Branch:** `main`
   - **Main file path:** `app.py`
3. Click **Deploy**. After deployment, go to **App settings → Sharing** and set access to **Public** so anyone with the link can open it without requesting access.
4. **Tip:** the model pickle was saved with **scikit-learn 1.9.0**. If Streamlit Cloud installs a different version and warns about pickle compatibility, simply click **Retrain model** in the app's sidebar — it regenerates `best_model.pkl` on the server with the installed library version. Alternatively, pin `scikit-learn==1.9.0` in `requirements.txt`.
5. Paste your live `https://<your-app>.streamlit.app` URL into the GitHub repo **About → Website** field and in the **Live Demos** table above.

### B. Deploy the Browser Web App on Vercel (`web/index.html`)

The project is configured on Vercel as:
- **Framework Preset:** `Other`
- **Root Directory:** `web`
- **Output Directory:** default (`public` if it exists, otherwise `.` — `web/index.html` is served directly at `/`)

**Via Vercel CLI (run from the repository root unless noted):**
```bash
npm install -g vercel
vercel login

# 1. Point the Vercel project at the web/ subfolder (one-time project setting)
vercel project update house-predicting --root-directory web --auto-detect output-directory --framework other --yes

# 2. Link the local web/ folder and deploy to production
vercel link --cwd web --yes --project house-predicting
vercel deploy --cwd web --prod --yes
```

Once pushed to GitHub `main`, Vercel's GitHub integration also **auto-deploys on every push** because `web/index.html` is tracked in the repository.

---

## 🖼 EDA Visualizations

Generated automatically by `python main.py` and saved into `models/`:

| Correlation Heatmap | Categorical Unique Counts | Categorical Distributions |
|---|---|---|
| ![Correlation Heatmap](models/correlation_heatmap.png) | ![Categorical Unique Counts](models/categorical_unique_counts.png) | ![Categorical Distributions](models/categorical_distributions.png) |

---

## 📦 Dataset

- **File:** `data/HousePricePrediction.xlsx`
- **Size included in repo:** 2,919 rows × 13 columns (schema-compatible sample dataset).

| Column | Type | Description |
|---|---|---|
| `Id` | Numeric | Unique record identifier (dropped during training) |
| `MSSubClass` | Numeric | Type of dwelling involved in the sale |
| `MSZoning` | Categorical | General zoning classification (`RL`, `RM`, `FV`, `RH`, `C (all)`) |
| `LotArea` | Numeric | Lot size in square feet |
| `LotConfig` | Categorical | Lot configuration (`Inside`, `Corner`, `CulDSac`, `FR2`, `FR3`) |
| `BldgType` | Categorical | Type of dwelling (`1Fam`, `2fmCon`, `Duplex`, `Twnhs`, `TwnhsE`) |
| `OverallCond` | Numeric (1–10) | Overall condition rating |
| `YearBuilt` | Numeric | Original construction year |
| `YearRemodAdd` | Numeric | Remodel year (or construction year if no remodel) |
| `Exterior1st` | Categorical | Exterior covering on house |
| `BsmtFinSF2` | Numeric | Type 2 finished basement area (sq ft) |
| `TotalBsmtSF` | Numeric | Total basement area (sq ft) |
| `SalePrice` | Numeric (**target**) | House sale price — the value the models predict |

**To train on your own full dataset:**
1. Replace `data/HousePricePrediction.xlsx` with your dataset (keep the same column names).
2. Run `python main.py` to retrain and overwrite `models/best_model.pkl`.
3. Restart the Streamlit app (`python -m streamlit run app.py`) — it loads the updated model and dataset automatically.
4. *(Note: `web/index.html` uses hardcoded pre-exported Linear Regression weights matching the included dataset; update the `MODEL` object in `web/index.html` if you want it to reflect a retrained model.)*

---

## 🔧 Troubleshooting — Common Errors & Fixes

| Symptom / Error | Cause | Copy-paste Fix |
|---|---|---|
| `'streamlit' is not recognized` (Windows) | Python `Scripts` folder not on `PATH` | `python -m streamlit run app.py` |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | PowerShell execution policy | `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` then `.venv\Scripts\Activate.ps1` |
| `ModuleNotFoundError: No module named 'pandas'` (or `sklearn`, `openpyxl`) | Dependencies not installed in active environment | Activate `.venv` (step 2), then `python -m pip install -r requirements.txt` |
| `Unable to open file data/HousePricePrediction.xlsx` when running notebooks | Jupyter started from a subfolder | Stop Jupyter, `cd` to the repository root, and run `python -m notebook House_Price_Prediction.ipynb` |
| `UserWarning: Trying to unpickle estimator ... InconsistentVersionWarning` | `best_model.pkl` saved with a different scikit-learn version | Run `python main.py` to retrain locally, or click **Retrain model** in the Streamlit sidebar |
| `Address already in use` / port `8501` busy | Another process is using port 8501 | `python -m streamlit run app.py --server.port 8502` |
| `python` not recognized on Windows | Python not installed or not on `PATH` | Use `py -3` in place of `python` (e.g. `py -3 -m streamlit run app.py`), or reinstall Python with **Add to PATH** checked |

---

## 🔭 Future Improvements

- Add feature scaling (`StandardScaler`) inside a unified scikit-learn `Pipeline` (especially for SVR, whose R² is sensitive to feature scale).
- Add hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) and stronger gradient-boosting models (XGBoost, LightGBM, Gradient Boosting).
- Automate exporting retrained weights to `web/index.html` so both demos always stay in sync.
- Add unit tests and a GitHub Actions CI workflow to validate training and inference on every push.

---

## 👤 Author

**Farhan Intesar Mugdho**

- **GitHub:** [@farhanmugdho](https://github.com/farhanmugdho)
- **Email:** intesarmugdho@gmail.com
- **Live Project Demo:** https://house-predicting.vercel.app
