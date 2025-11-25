import os
import re
import joblib
import math
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import r2_score, mean_absolute_error

# ---------- Configuration ----------
DATA_PATH = r"C:\Users\sanja\Downloads\Untitled_spreadsheet - Sheet1.csv"
MODEL_OUTPATH = r"C:\Users\sanja\OneDrive\Desktop\power_prediction\output.txt"
RANDOM_STATE = 42
TEST_SIZE = 0.15

# Candidate names to detect columns (case-insensitive)
NETLIST_NAME_CANDIDATES = ["netlist", "net list", "rtl", "verilog", "vhdl", "design"]
target_name_candidates = {
    "leakage_power": ["leakage_power", "leakage", "leakage_pwr", "leakage power"],
    "internal_power": ["internal_power", "internal", "internal_pwr", "internal power"],
    "switching_power": ["switching_power", "switching", "switching_pwr", "switching power"],
    "total_power": ["total_power", "total", "total_pwr", "total power", "power_total"],
    "cell_count": ["cell_count", "cells", "cell count", "cell_count_total", "cellcount"],
    "total_area": ["total_area", "area", "total area", "die_area"]
}

# ---------- Helpers ----------
def find_column_by_candidates(df, candidate_list):
    cols = df.columns.tolist()
    lower_cols = [c.lower() for c in cols]
    # exact match
    for cand in candidate_list:
        cand_l = cand.lower()
        if cand_l in lower_cols:
            return cols[lower_cols.index(cand_l)]
    # substring match
    for cand in candidate_list:
        for i, lc in enumerate(lower_cols):
            if cand.lower() in lc:
                return cols[i]
    return None

class TextAndNumericUnion(BaseEstimator, TransformerMixin):
    """
    Takes rows of the form [text, numeric1, numeric2, ...]
    Produces a sparse hstack of CountVectorizer(text) and numeric columns.
    """
    def __init__(self, max_features=4000, ngram_range=(1,2), token_pattern=r"[A-Za-z0-9_\.]+"):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.token_pattern = token_pattern
        self.vectorizer = CountVectorizer(token_pattern=self.token_pattern,
                                          max_features=self.max_features,
                                          ngram_range=self.ngram_range)
        self.numeric_col_count = None

    def _ensure_list_like(self, X):
        # Accept numpy arrays, lists of lists, pandas Series objects
        if hasattr(X, "tolist") and not isinstance(X, list):
            return X.tolist()
        return list(X)

    def fit(self, X, y=None):
        X = self._ensure_list_like(X)
        if len(X) == 0:
            raise ValueError("No rows provided to TextAndNumericUnion.fit")
        texts = [row[0] for row in X]
        self.vectorizer.fit(texts)
        # determine how many numeric columns exist
        first_row = X[0]
        self.numeric_col_count = max(0, len(first_row) - 1)
        return self

    def transform(self, X):
        from scipy import sparse
        X = self._ensure_list_like(X)
        texts = [row[0] for row in X]
        X_text = self.vectorizer.transform(texts)
        # build numeric array with safe conversion
        numeric_rows = []
        for row in X:
            nums = []
            # If row shorter than expected, pad with zeros
            for i in range(self.numeric_col_count):
                try:
                    v = row[1 + i]
                except IndexError:
                    v = 0.0
                # safe numeric conversion
                try:
                    if v is None or (isinstance(v, float) and math.isnan(v)):
                        nums.append(0.0)
                    else:
                        nums.append(float(v))
                except Exception:
                    # fallback if cannot convert, put zero
                    nums.append(0.0)
            numeric_rows.append(nums)
        numeric = np.array(numeric_rows, dtype=float) if numeric_rows else np.zeros((len(X), 0))
        if numeric.size == 0:
            numeric_sparse = sparse.csr_matrix((len(X), 0))
        else:
            numeric_sparse = sparse.csr_matrix(numeric)
        X_combined = sparse.hstack([X_text, numeric_sparse], format="csr")
        return X_combined

# ---------- Main ----------
def load_dataset(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Please put your CSV/XLSX file there.")
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in [".xls", ".xlsx"]:
        # prefer openpyxl for .xlsx
        engine = "openpyxl" if ext == ".xlsx" else None
        try:
            df = pd.read_excel(path, engine=engine)
        except ValueError as e:
            # fallback attempt without engine argument
            df = pd.read_excel(path)
    else:
        raise ValueError(f"Unsupported file extension '{ext}'. Please provide .csv, .xls or .xlsx file.")
    if df is None or df.shape[0] == 0:
        raise ValueError("Loaded dataset is empty.")
    return df

def main():
    try:
        df = load_dataset(DATA_PATH)
    except Exception as e:
        print(f"[ERROR] Failed to load dataset: {e}")
        return

    # 2) Find netlist/text column
    netlist_col = find_column_by_candidates(df, NETLIST_NAME_CANDIDATES)
    if netlist_col is None:
        object_cols = [c for c in df.columns if df[c].dtype == object]
        if len(object_cols) == 0:
            print("[ERROR] Could not detect a netlist/text column and there are no object dtype columns.")
            print("Please add a column containing netlist text (e.g. 'netlist') or ensure the column has string values.")
            return
        netlist_col = object_cols[0]
        print(f"[WARNING] Netlist column auto-picked as '{netlist_col}' (first object dtype column).")

    # 3) Find target columns
    targets = []
    target_order = ["leakage_power","internal_power","switching_power","total_power","cell_count","total_area"]
    for key in target_order:
        col = find_column_by_candidates(df, target_name_candidates[key])
        if col is None:
            # some fallback substring checking
            found = None
            for c in df.columns:
                if key.replace("_", " ") in c.lower() or key in c.lower():
                    found = c
                    break
            if found is None:
                print(f"[ERROR] Could not detect target column for '{key}'. Please ensure your spreadsheet contains a column for this target.")
                print("Columns found:", list(df.columns))
                return
            col = found
        targets.append(col)

    print("Using columns:")
    print(" Netlist column:", netlist_col)
    for k, c in zip(target_order, targets):
        print(f" {k} -> {c}")

    # keep only required columns
    df = df[[netlist_col] + targets].copy()
    # fill missing netlist with empty string and cast to str
    df[netlist_col] = df[netlist_col].fillna("").astype(str)

    # convert targets to numeric, coercing errors to NaN
    y = df[targets].apply(pd.to_numeric, errors="coerce")
    mask = ~y.isna().any(axis=1)
    if mask.sum() != len(df):
        print(f"[INFO] Dropping {len(df) - mask.sum()} rows with missing/invalid target values.")
    df = df[mask].reset_index(drop=True)
    y = y[mask].values

    if df.shape[0] < 2:
        print("[ERROR] Not enough valid rows after dropping missing targets. Need at least 2 rows to train/test.")
        return

    # Build intermediate features from netlist text
    def make_intermediate(netlist_series):
        intermediate = []
        for s in netlist_series:
            s_str = str(s)
            tokens = re.findall(r"[A-Za-z0-9_\.]+", s_str)
            intermediate.append([s_str, len(s_str), len(tokens), len(set(tokens))])
        return intermediate

    X_intermediate = make_intermediate(df[netlist_col])

    # prepare transformer and model
    text_num_union = TextAndNumericUnion(max_features=5000, ngram_range=(1,2))
    base_reg = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    multi_reg = MultiOutputRegressor(base_reg, n_jobs=-1)

    print("[INFO] Fitting vectorizer and preparing features...")
    try:
        text_num_union.fit(X_intermediate)
        X_features = text_num_union.transform(X_intermediate)
    except Exception as e:
        print(f"[ERROR] Failed while creating features: {e}")
        return

    # Split and train
    try:
        X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    except Exception as e:
        print(f"[ERROR] Train/test split failed: {e}")
        return

    print("[INFO] Training model...")
    try:
        multi_reg.fit(X_train, y_train)
    except Exception as e:
        print(f"[ERROR] Model training failed: {e}")
        return

    print("[INFO] Evaluating on test set...")
    try:
        y_pred = multi_reg.predict(X_test)
        r2s = [r2_score(y_test[:, i], y_pred[:, i]) for i in range(y_test.shape[1])]
        maes = [mean_absolute_error(y_test[:, i], y_pred[:, i]) for i in range(y_test.shape[1])]
        for name, r2v, maev in zip(target_order, r2s, maes):
            print(f" {name}: R2 = {r2v:.4f}   MAE = {maev:.6g}")
    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}")
        return

    # Ensure output directory exists and save model bundle
    try:
        model_bundle = {
            "netlist_col": netlist_col,
            "targets": targets,
            "text_num_union": text_num_union,
            "model": multi_reg
        }
        outdir = Path(MODEL_OUTPATH).parent
        outdir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_bundle, MODEL_OUTPATH)
        print(f"[INFO] Trained model saved to: {MODEL_OUTPATH}")
    except Exception as e:
        print(f"[ERROR] Failed to save model: {e}")
        return

    # ---------- Added Section ----------
    # Take user input netlist via console
    print("\nEnter your Verilog/RTL netlist below (end with an empty line):")
    user_lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "":
            break
        user_lines.append(line)
    user_netlist = "\n".join(user_lines)

    if not user_netlist.strip():
        print("[WARNING] No netlist entered. Exiting.")
        return

    # Predict for the provided netlist
    print("\n[INFO] Predicting for the provided netlist...")
    tokens = re.findall(r"[A-Za-z0-9_\.]+", user_netlist)
    intermediate = [[user_netlist, len(user_netlist), len(tokens), len(set(tokens))]]
    try:
        X_feat = text_num_union.transform(intermediate)
        pred = multi_reg.predict(X_feat)[0]
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        return

    print("\nPredicted Results for Provided Netlist:")
    for name, val in zip(targets, pred):
        if "cell" in name.lower():
            try:
                print(f" {name}: {int(round(val))}")
            except Exception:
                print(f" {name}: {val}")
        else:
            # Print with reasonable precision
            try:
                print(f" {name}: {val:.12f}")
            except Exception:
                print(f" {name}: {val}")

if __name__ == "__main__":
    main()
