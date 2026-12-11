# ============================================================
# FILE: unsupervised_exercises.py (Final Fixed Version)
# ============================================================

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time, random, warnings, gc
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
MAX_ROWS = 20000

# ============================================================
# 1. SMART DATA LOADING
# ============================================================
def load_sample(path, nrows=MAX_ROWS):
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", encoding_errors="replace", 
                        nrows=100000, low_memory=False)
        df.columns = df.columns.astype(str).str.strip()
        if "Label" in df.columns:
            df["Label"] = df["Label"].astype(str).str.replace('�', ' ', regex=False).str.strip()
        if len(df) > nrows:
            df = df.sample(n=nrows, random_state=SEED).reset_index(drop=True)
        return df
    except Exception as e:
        return None

print("Searching for data files...")

# UNSW
unsw_files = [f for f in BASE_DIR.rglob("*train*.csv") if "unsw" in str(f).lower()]
if not unsw_files:
    unsw_files = list(BASE_DIR.rglob("*train*.csv"))

if unsw_files:
    print(f"Found UNSW file: {unsw_files[0].name}")
    unsw_df = load_sample(unsw_files[0])
else:
    unsw_df = None

# CICIDS (تحميل آمن)
cic_files = list(BASE_DIR.rglob("*WorkingHours*.csv"))
cic_dfs = []
if cic_files:
    print(f"Found {len(cic_files)} CICIDS files. Attempting to load...")
    for f in cic_files:
        df = load_sample(f, nrows=2000)
        if df is not None:
            cic_dfs.append(df)
            print(f"  Success: {f.name}")
        else:
            print(f"  Skipped (Failed): {f.name}")
    cic_df = pd.concat(cic_dfs, ignore_index=True) if cic_dfs else None
else:
    cic_df = None

print(f"\nUNSW loaded: {unsw_df.shape if unsw_df is not None else 'Failed'}")
print(f"CICIDS loaded: {cic_df.shape if cic_df is not None else 'Failed'}")

# ============================================================
# PART A: PREPARATION
# ============================================================
def clean_common(df):
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    limit = len(df) * 0.95
    df = df.dropna(axis=1, thresh=limit)
    df = df.drop_duplicates()
    return df

def prepare_unsw(df):
    df = clean_common(df)
    id_cols = ["srcip", "dstip", "sport", "dsport", "stime", "ltime"]
    noisy   = ["stcpb", "dtcpb"] 
    redun   = ["tcprt"]
    near_const = ["is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "is_sm_ips_ports"]
    
    is_attack = df["label"].astype(int).values
    attack_family = df["attack_cat"].fillna("Normal").astype(str).str.strip().values
    drop_labels = ["label", "attack_cat"]
    
    drop = [c for c in id_cols + noisy + redun + near_const + drop_labels if c in df.columns]
    X = df.drop(columns=drop)
    return X, is_attack, attack_family

def prepare_cic(df):
    df = clean_common(df)
    id_cols = ["Source Port", "Destination Port"]
    const_cols = ["Bwd PSH Flags","Bwd URG Flags","Fwd Avg Bytes/Bulk","Fwd Avg Packets/Bulk",
                  "Fwd Avg Bulk Rate","Bwd Avg Bytes/Bulk","Bwd Avg Packets/Bulk","Bwd Avg Bulk Rate"]
    redun = ["Fwd Header Length.1","Subflow Fwd Packets","Subflow Bwd Packets","Subflow Fwd Bytes",
             "Subflow Bwd Bytes","Avg Fwd Segment Size","Avg Bwd Segment Size"]

    is_attack = (df["Label"].astype(str).str.strip().str.lower() != "benign").astype(int).values
    attack_family = df["Label"].astype(str).str.strip().values
    
    drop = [c for c in id_cols + const_cols + redun + ["Label"] if c in df.columns]
    X = df.drop(columns=drop)
    return X, is_attack, attack_family

# ============================================================
# A.5 SPLITS & SCALING
# ============================================================
def split_unsupervised(X, is_attack, attack_family, scale=False):
    X_benign = X[is_attack == 0]
    X_attack = X[is_attack == 1]
    fam_attack = attack_family[is_attack == 1]
    
    if len(X_benign) < 50 or len(X_attack) < 50:
        return None, None, None, None, None, None, None
        
    X_b_train, X_b_temp = train_test_split(X_benign, test_size=0.4, random_state=SEED)
    X_b_val, X_b_test = train_test_split(X_b_temp, test_size=0.5, random_state=SEED)
    
    X_a_sel, X_a_test, fam_a_sel, fam_a_test = train_test_split(
        X_attack, fam_attack, test_size=0.8, stratify=fam_attack, random_state=SEED
    )
    
    cat_cols = X_b_train.select_dtypes(include=["object", "category"]).columns.tolist()
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if cat_cols:
        X_b_train[cat_cols] = enc.fit_transform(X_b_train[cat_cols].astype(str))
        X_b_val[cat_cols] = enc.transform(X_b_val[cat_cols].astype(str))
        X_b_test[cat_cols] = enc.transform(X_b_test[cat_cols].astype(str))
        X_a_sel[cat_cols] = enc.transform(X_a_sel[cat_cols].astype(str))
        X_a_test[cat_cols] = enc.transform(X_a_test[cat_cols].astype(str))
    
    var = X_b_train.var()
    zero_var = var[var == 0].index.tolist()
    X_b_train = X_b_train.drop(columns=zero_var, errors="ignore")
    X_b_val = X_b_val.drop(columns=zero_var, errors="ignore")
    X_b_test = X_b_test.drop(columns=zero_var, errors="ignore")
    X_a_sel = X_a_sel.drop(columns=zero_var, errors="ignore")
    X_a_test = X_a_test.drop(columns=zero_var, errors="ignore")
    
    if scale:
        scaler = RobustScaler()
        X_b_train_s = pd.DataFrame(scaler.fit_transform(X_b_train), columns=X_b_train.columns)
        X_b_val_s = pd.DataFrame(scaler.transform(X_b_val), columns=X_b_val.columns)
        X_b_test_s = pd.DataFrame(scaler.transform(X_b_test), columns=X_b_test.columns)
        X_a_sel_s = pd.DataFrame(scaler.transform(X_a_sel), columns=X_a_sel.columns)
        X_a_test_s = pd.DataFrame(scaler.transform(X_a_test), columns=X_a_test.columns)
        
        for df_s in [X_b_train_s, X_b_val_s, X_b_test_s, X_a_sel_s, X_a_test_s]:
            df_s.clip(-10, 10, inplace=True)
            
        return X_b_train_s, X_b_val_s, X_b_test_s, X_a_sel_s, X_a_test_s, fam_a_test, scaler
    
    return X_b_train, X_b_val, X_b_test, X_a_sel, X_a_test, fam_a_test, None

def get_random_features(cols, k=8, seeds=(1,2,3,4,5)):
    actual_k = min(k, len(cols))
    return [random.Random(s).sample(list(cols), actual_k) for s in seeds]

# ============================================================
# A.10 EVALUATION METRICS
# ============================================================
def evaluate_unsupervised(scores_ben_val, scores_ben_test, scores_att, fams_att, fpr_target=0.05):
    thr = np.quantile(scores_ben_val, 1 - fpr_target)
    y_true = np.r_[np.zeros(len(scores_ben_test)), np.ones(len(scores_att))]
    y_scores = np.r_[scores_ben_test, scores_att]
    
    roc_auc = roc_auc_score(y_true, y_scores)
    pr_auc = average_precision_score(y_true, y_scores)
    fpr_test = float((scores_ben_test > thr).mean())
    det_rate = float((scores_att > thr).mean())
    
    per_family = {}
    for f in np.unique(fams_att):
        mask = (fams_att == f)
        if mask.sum() > 0:
            per_family[f] = float((scores_att[mask] > thr).mean())
            
    return {"roc_auc": roc_auc, "pr_auc": pr_auc, "fpr_test": fpr_test, "det_rate": det_rate, "per_family": per_family}

# ============================================================
# EXERCISE 1: ISOLATION FOREST
# ============================================================
def run_iforest(name, X, is_attack, attack_family):
    print(f"\n{'='*70}\nISOLATION FOREST - {name}\n{'='*70}")
    
    X_b_train, X_b_val, X_b_test, X_a_sel, X_a_test, fam_a_test, _ = split_unsupervised(X, is_attack, attack_family, scale=False)
    if X_b_train is None: 
        print("Not enough data to split.")
        return

    print(f"Benign Train: {X_b_train.shape}, Val: {X_b_val.shape}, Test: {X_b_test.shape}")
    safe_fams = [str(f).encode('ascii', 'ignore').decode('ascii') for f in np.unique(fam_a_test)]
    print(f"Attack Test: {X_a_test.shape} (Families: {safe_fams})")
    
    rnd_sets = get_random_features(X_b_train.columns, k=8)
    results_way1 = []
    
    for i, cols in enumerate(rnd_sets, 1):
        iso = IsolationForest(n_estimators=50, max_samples=256, contamination="auto", random_state=SEED, n_jobs=1)
        iso.fit(X_b_train[cols])
        
        score_fn = lambda X: -iso.score_samples(X)
        s_val = score_fn(X_b_val[cols])
        s_test_b = score_fn(X_b_test[cols])
        s_test_a = score_fn(X_a_test[cols])
        
        metrics = evaluate_unsupervised(s_val, s_test_b, s_test_a, fam_a_test, fpr_target=0.05)
        metrics["seed"] = i
        results_way1.append(metrics)
        print(f"  Seed {i} | ROC-AUC: {metrics['roc_auc']:.4f} | Det Rate @5% FPR: {metrics['det_rate']:.4f}")

    df_res = pd.DataFrame(results_way1)
    print("\nWay 1 (Random 8) Mean +- Std:")
    print(df_res[["roc_auc", "pr_auc", "fpr_test", "det_rate"]].agg(["mean", "std"]).round(4))

# ============================================================
# EXERCISE 2: AUTOENCODER (via MLPRegressor)
# ============================================================
def run_autoencoder(name, X, is_attack, attack_family):
    print(f"\n{'='*70}\nAUTOENCODER (MLP) - {name}\n{'='*70}")
    
    X_b_train, X_b_val, X_b_test, X_a_sel, X_a_test, fam_a_test, _ = split_unsupervised(X, is_attack, attack_family, scale=True)
    if X_b_train is None: 
        print("Not enough data to split.")
        return

    print(f"Benign Train: {X_b_train.shape}, Val: {X_b_val.shape}, Test: {X_b_test.shape}")
    safe_fams = [str(f).encode('ascii', 'ignore').decode('ascii') for f in np.unique(fam_a_test)]
    print(f"Attack Test: {X_a_test.shape} (Families: {safe_fams})")
    
    rnd_sets = get_random_features(X_b_train.columns, k=8)
    results_way1 = []
    
    for i, cols in enumerate(rnd_sets, 1):
        X_tr = X_b_train[cols].values
        X_v = X_b_val[cols].values
        X_t_b = X_b_test[cols].values
        X_t_a = X_a_test[cols].values
        
        ae = MLPRegressor(hidden_layer_sizes=(6, 3, 6), activation='relu', 
                          solver='adam', max_iter=100, early_stopping=True, 
                          n_iter_no_change=3, random_state=SEED)
        
        ae.fit(X_tr, X_tr)
        
        err_fn = lambda X: np.mean((X - ae.predict(X)) ** 2, axis=1)
        
        s_val = err_fn(X_v)
        s_test_b = err_fn(X_t_b)
        s_test_a = err_fn(X_t_a)
        
        metrics = evaluate_unsupervised(s_val, s_test_b, s_test_a, fam_a_test, fpr_target=0.05)
        metrics["seed"] = i
        results_way1.append(metrics)
        print(f"  Seed {i} | ROC-AUC: {metrics['roc_auc']:.4f} | Det Rate @5% FPR: {metrics['det_rate']:.4f}")

    df_res = pd.DataFrame(results_way1)
    print("\nWay 1 (Random 8) Mean +- Std:")
    print(df_res[["roc_auc", "pr_auc", "fpr_test", "det_rate"]].agg(["mean", "std"]).round(4))
    
    print("\nPer-Family Detection Rate (Seed 1):")
    for f, rate in results_way1[0]["per_family"].items():
        safe_f = str(f).encode('ascii', 'ignore').decode('ascii')
        print(f"  {safe_f}: {rate:.4f}")

# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    print("\n" + "#" * 65)
    print("STARTING UNSUPERVISED IDS (ISOLATION FOREST & AUTOENCODER)")
    print("#" * 65)

    if unsw_df is not None:
        X_unsw, y_unsw, fam_unsw = prepare_unsw(unsw_df)
        run_iforest("UNSW-NB15", X_unsw, y_unsw, fam_unsw)
        run_autoencoder("UNSW-NB15", X_unsw, y_unsw, fam_unsw)
        del X_unsw, y_unsw, fam_unsw, unsw_df
        gc.collect()

    if cic_df is not None:
        X_cic, y_cic, fam_cic = prepare_cic(cic_df)
        run_iforest("CICIDS2017", X_cic, y_cic, fam_cic)
        run_autoencoder("CICIDS2017", X_cic, y_cic, fam_cic)
        del X_cic, y_cic, fam_cic, cic_df
        gc.collect()

    print("\nExercises 1 & 2 (Isolation Forest & Autoencoder) Completed!")