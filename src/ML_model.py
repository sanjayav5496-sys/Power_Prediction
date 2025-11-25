
import os 
import re
import joblib
import numpy as np
import pandas as pd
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
    for cand in candidate_list:
        cand_l = cand.lower()
        if cand_l in lower_cols:
            return cols[lower_cols.index(cand_l)]
    # fallback: try substring match
    for cand in candidate_list:
        for i, lc in enumerate(lower_cols):
            if cand.lower() in lc:
                return cols[i]
    return None

class TextAndNumericUnion(BaseEstimator, TransformerMixin):
    def __init__(self, max_features=4000, ngram_range=(1,2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = CountVectorizer(token_pattern=r"[A-Za-z0-9_\.]+", max_features=self.max_features, ngram_range=self.ngram_range)
    
    def fit(self, X, y=None):
        texts = [row[0] for row in X]
        self.vectorizer.fit(texts)
        return self

    def transform(self, X):
        texts = [row[0] for row in X]
        X_text = self.vectorizer.transform(texts)
        numeric = np.array([[float(v) for v in row[1:]] for row in X], dtype=float)
        from scipy import sparse
        numeric_sparse = sparse.csr_matrix(numeric)
        X_combined = sparse.hstack([X_text, numeric_sparse], format="csr")
        return X_combined

# ---------- Main ----------
def main():
    # 1) Load dataset
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please put your Excel file there.")
    df = pd.read_excel(DATA_PATH)

    # 2) Find netlist/text column
    netlist_col = find_column_by_candidates(df, NETLIST_NAME_CANDIDATES)
    if netlist_col is None:
        object_cols = [c for c in df.columns if df[c].dtype == object]
        if len(object_cols) == 0:
            raise ValueError("Could not detect a netlist/text column. Add a column containing netlist text (e.g. 'netlist').")
        netlist_col = object_cols[0]
        print(f"[WARNING] Netlist column auto-picked as '{netlist_col}' (first object dtype column).")

    # 3) Find target columns
    targets = []
    target_order = ["leakage_power","internal_power","switching_power","total_power","cell_count","total_area"]
    for key in target_order:
        col = find_column_by_candidates(df, target_name_candidates[key])
        if col is None:
            found = None
            for c in df.columns:
                if key.replace("_", " ") in c.lower() or key in c.lower():
                    found = c
                    break
            if found is None:
                raise ValueError(f"Could not detect target column for '{key}'. Please ensure your spreadsheet contains a column for this target.")
            col = found
        targets.append(col)

    print("Using columns:")
    print(" Netlist column:", netlist_col)
    for k, c in zip(target_order, targets):
        print(f" {k} -> {c}")

    df = df[[netlist_col] + targets].copy()
    df[netlist_col] = df[netlist_col].fillna("").astype(str)
    y = df[targets].apply(pd.to_numeric, errors="coerce")
    mask = ~y.isna().any(axis=1)
    if mask.sum() != len(df):
        print(f"[INFO] Dropping {len(df) - mask.sum()} rows with missing target values.")
    df = df[mask]
    y = y[mask].values

    def make_intermediate(netlist_series):
        intermediate = []
        for s in netlist_series:
            tokens = re.findall(r"[A-Za-z0-9_\.]+", str(s))
            intermediate.append([str(s), len(str(s)), len(tokens), len(set(tokens))])
        return intermediate

    X_intermediate = make_intermediate(df[netlist_col])

    text_num_union = TextAndNumericUnion(max_features=5000, ngram_range=(1,2))
    base_reg = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    from sklearn.multioutput import MultiOutputRegressor
    multi_reg = MultiOutputRegressor(base_reg, n_jobs=-1)

    print("[INFO] Fitting vectorizer and preparing features...")
    text_num_union.fit(X_intermediate)
    X_features = text_num_union.transform(X_intermediate)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_features, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    print("[INFO] Training model...")
    multi_reg.fit(X_train, y_train)

    print("[INFO] Evaluating on test set...")
    from sklearn.metrics import r2_score, mean_absolute_error
    y_pred = multi_reg.predict(X_test)
    r2s = [r2_score(y_test[:, i], y_pred[:, i]) for i in range(y_test.shape[1])]
    maes = [mean_absolute_error(y_test[:, i], y_pred[:, i]) for i in range(y_test.shape[1])]
    for name, r2v, maev in zip(target_order, r2s, maes):
        print(f" {name}: R2 = {r2v:.4f}   MAE = {maev:.4g}")

    import joblib
    model_bundle = {
        "netlist_col": netlist_col,
        "targets": targets,
        "text_num_union": text_num_union,
        "model": multi_reg
    }
    joblib.dump(model_bundle, MODEL_OUTPATH)
    print(f"[INFO] Trained model saved to: {MODEL_OUTPATH}")

    # ---------- Added Section ----------
    # <<< Added >>> Hardcoded sample netlist
    hardcoded_netlist = """
module johnson_counter_32(clk, reset, count);
  input clk, reset;
  output [31:0] count;
  wire clk, reset;
  wire [31:0] count;
  wire n_0, n_1, n_2, n_3, n_4, n_5, n_6, n_7;
  wire n_8, n_9, n_10, n_11, n_12, n_13, n_14, n_15;
  wire n_16, n_17, n_18, n_19, n_20, n_21, n_22, n_23;
  wire n_24, n_25, n_26, n_27, n_28, n_29, n_30, n_31;
  DFFQX1 \count_reg[0] (.CK (clk), .D (n_31), .Q (count[0]));
  NOR2XL g5__2398(.A (reset), .B (count[31]), .Y (n_31));
  DFFQX1 \count_reg[31] (.CK (clk), .D (n_30), .Q (count[31]));
  NOR2BXL g7__5107(.AN (count[30]), .B (reset), .Y (n_30));
  DFFQX1 \count_reg[30] (.CK (clk), .D (n_29), .Q (count[30]));
  NOR2BXL g9__6260(.AN (count[29]), .B (reset), .Y (n_29));
  DFFQX1 \count_reg[29] (.CK (clk), .D (n_28), .Q (count[29]));
  NOR2BXL g11__4319(.AN (count[28]), .B (reset), .Y (n_28));
  DFFQX1 \count_reg[28] (.CK (clk), .D (n_27), .Q (count[28]));
  NOR2BXL g13__8428(.AN (count[27]), .B (reset), .Y (n_27));
  DFFQX1 \count_reg[27] (.CK (clk), .D (n_26), .Q (count[27]));
  NOR2BXL g15__5526(.AN (count[26]), .B (reset), .Y (n_26));
  DFFQX1 \count_reg[26] (.CK (clk), .D (n_25), .Q (count[26]));
  NOR2BXL g17__6783(.AN (count[25]), .B (reset), .Y (n_25));
  DFFQX1 \count_reg[25] (.CK (clk), .D (n_24), .Q (count[25]));
  NOR2BXL g19__3680(.AN (count[24]), .B (reset), .Y (n_24));
  DFFQX1 \count_reg[24] (.CK (clk), .D (n_23), .Q (count[24]));
  NOR2BXL g21__1617(.AN (count[23]), .B (reset), .Y (n_23));
  DFFQX1 \count_reg[23] (.CK (clk), .D (n_22), .Q (count[23]));
  NOR2BXL g23__2802(.AN (count[22]), .B (reset), .Y (n_22));
  DFFQX1 \count_reg[22] (.CK (clk), .D (n_21), .Q (count[22]));
  NOR2BXL g25__1705(.AN (count[21]), .B (reset), .Y (n_21));
  DFFQX1 \count_reg[21] (.CK (clk), .D (n_20), .Q (count[21]));
  NOR2BXL g27__5122(.AN (count[20]), .B (reset), .Y (n_20));
  DFFQX1 \count_reg[20] (.CK (clk), .D (n_19), .Q (count[20]));
  NOR2BXL g29__8246(.AN (count[19]), .B (reset), .Y (n_19));
  DFFQX1 \count_reg[19] (.CK (clk), .D (n_18), .Q (count[19]));
  NOR2BXL g31__7098(.AN (count[18]), .B (reset), .Y (n_18));
  DFFQX1 \count_reg[18] (.CK (clk), .D (n_17), .Q (count[18]));
  NOR2BXL g33__6131(.AN (count[17]), .B (reset), .Y (n_17));
  DFFQX1 \count_reg[17] (.CK (clk), .D (n_16), .Q (count[17]));
  NOR2BXL g35__1881(.AN (count[16]), .B (reset), .Y (n_16));
  DFFQX1 \count_reg[16] (.CK (clk), .D (n_15), .Q (count[16]));
  NOR2BXL g37__5115(.AN (count[15]), .B (reset), .Y (n_15));
  DFFQX1 \count_reg[15] (.CK (clk), .D (n_14), .Q (count[15]));
  NOR2BXL g39__7482(.AN (count[14]), .B (reset), .Y (n_14));
  DFFQX1 \count_reg[14] (.CK (clk), .D (n_13), .Q (count[14]));
  NOR2BXL g41__4733(.AN (count[13]), .B (reset), .Y (n_13));
  DFFQX1 \count_reg[13] (.CK (clk), .D (n_12), .Q (count[13]));
  NOR2BXL g43__6161(.AN (count[12]), .B (reset), .Y (n_12));
  DFFQX1 \count_reg[12] (.CK (clk), .D (n_11), .Q (count[12]));
  NOR2BXL g45__9315(.AN (count[11]), .B (reset), .Y (n_11));
  DFFQX1 \count_reg[11] (.CK (clk), .D (n_10), .Q (count[11]));
  NOR2BXL g47__9945(.AN (count[10]), .B (reset), .Y (n_10));
  DFFQX1 \count_reg[10] (.CK (clk), .D (n_9), .Q (count[10]));
  NOR2BXL g49__2883(.AN (count[9]), .B (reset), .Y (n_9));
  DFFQX1 \count_reg[9] (.CK (clk), .D (n_8), .Q (count[9]));
  NOR2BXL g51__2346(.AN (count[8]), .B (reset), .Y (n_8));
  DFFQX1 \count_reg[8] (.CK (clk), .D (n_7), .Q (count[8]));
  NOR2BXL g53__1666(.AN (count[7]), .B (reset), .Y (n_7));
  DFFQX1 \count_reg[7] (.CK (clk), .D (n_6), .Q (count[7]));
  NOR2BXL g55__7410(.AN (count[6]), .B (reset), .Y (n_6));
  DFFQX1 \count_reg[6] (.CK (clk), .D (n_5), .Q (count[6]));
  NOR2BXL g57__6417(.AN (count[5]), .B (reset), .Y (n_5));
  DFFQX1 \count_reg[5] (.CK (clk), .D (n_4), .Q (count[5]));
  NOR2BXL g59__5477(.AN (count[4]), .B (reset), .Y (n_4));
  DFFQX1 \count_reg[4] (.CK (clk), .D (n_3), .Q (count[4]));
  NOR2BXL g61__2398(.AN (count[3]), .B (reset), .Y (n_3));
  DFFQX1 \count_reg[3] (.CK (clk), .D (n_2), .Q (count[3]));
  NOR2BXL g63__5107(.AN (count[2]), .B (reset), .Y (n_2));
  DFFQX1 \count_reg[2] (.CK (clk), .D (n_1), .Q (count[2]));
  NOR2BXL g65__6260(.AN (count[1]), .B (reset), .Y (n_1));
  DFFQX1 \count_reg[1] (.CK (clk), .D (n_0), .Q (count[1]));
  NOR2BXL g67__4319(.AN (count[0]), .B (reset), .Y (n_0));
endmodule



"""

    # <<< Added >>> Predict directly and print result
    print("\n[INFO] Predicting for hardcoded netlist:")
    tokens = re.findall(r"[A-Za-z0-9_\.]+", hardcoded_netlist)
    intermediate = [[hardcoded_netlist, len(hardcoded_netlist), len(tokens), len(set(tokens))]]
    X_feat = text_num_union.transform(intermediate)
    pred = multi_reg.predict(X_feat)[0]

    print("\nPredicted Results for Provided Netlist:")
    for name, val in zip(targets, pred):
        if "cell" in name.lower():
            print(f" {name}: {int(round(val))}")  # Show as integer
        else:
            print(f" {name}: {val:.12f}")         # 12 decimal points for others


    # ---------- End of Added Section ----------


if __name__ == "__main__":
    main()
