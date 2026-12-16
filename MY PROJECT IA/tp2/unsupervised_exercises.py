# ============================================================
# FILE: tp2/unsupervised_exercises_full.py (NaN Fixed)
# ============================================================

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time, random, warnings, gc
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, RobustScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
import joblib

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
MAX_ROWS = 20000
OUTPUT_DIR = "IDS_Unsupervised_Results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
unsw_files = [f for f in BASE_DIR.rglob("*train*.csv") if "unsw" in str(f).lower()]
if not unsw_files:
    unsw_files = list(BASE_DIR.rglob("*train*.csv"))
if unsw_files:
    unsw_df = load_sample(unsw_files[0])
else:
    unsw_df = None

cic_files = list(BASE_DIR.rglob("*WorkingHours*.csv"))
cic_dfs = []
if cic_files:
    for f in cic_files:
        df = load_sample(f, nrows=2000)
        if df is not None: cic_dfs.append(df)
    cic_df = pd.concat(cic_dfs, ignore_index=True) if cic_dfs else None
else:
    cic_df = None

print(f"UNSW loaded: {unsw_df.shape if unsw_df is not None else 'Failed'}")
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
    # ملء القيم المفقودة (Imputation)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)
    cat_cols = df.select_dtypes(include=['object', 'category', 'str']).columns
    df[cat_cols] = df[cat_cols].fillna("unknown")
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
# A.5 SPLITS & SCALING & FEATURE SELECTION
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
    
    # ملء أي NaN متبقية
    for df_tmp in [X_b_train, X_b_val, X_b_test, X_a_sel, X_a_test]:
        df_tmp.fillna(0, inplace=True)
    
    if scale:
        scaler = RobustScaler()
        X_b_train_s = pd.DataFrame(scaler.fit_transform(X_b_train), columns=X_b_train.columns)
        X_b_val_s = pd.DataFrame(scaler.transform(X_b_val), columns=X_b_val.columns)
        X_b_test_s = pd.DataFrame(scaler.transform(X_b_test), columns=X_b_test.columns)
        X_a_sel_s = pd.DataFrame(scaler.transform(X_a_sel), columns=X_a_sel.columns)
        X_a_test_s = pd.DataFrame(scaler.transform(X_a_test), columns=X_a_test.columns)
        
        for df_s in [X_b_train_s, X_b_val_s, X_b_test_s, X_a_sel_s, X_a_test_s]:
            df_s.clip(-10, 10, inplace=True)
            df_s.fillna(0, inplace=True)
            
        return X_b_train_s, X_b_val_s, X_b_test_s, X_a_sel_s, X_a_test_s, fam_a_test, scaler
    
    return X_b_train, X_b_val, X_b_test, X_a_sel, X_a_test, fam_a_test, None

def get_random_features(cols, k=8, seeds=(1,2,3,4,5)):
    actual_k = min(k, len(cols))
    return [random.Random(s).sample(list(cols), actual_k) for s in seeds]

def get_label_informed_features(X_b_train, X_a_sel, y_b_train, y_a_sel):
    X_mix = pd.concat([X_b_train, X_a_sel], axis=0)
    y_mix = np.r_[y_b_train, y_a_sel]
    
    rf = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=SEED, n_jobs=-1)
    rf.fit(X_mix, y_mix)
    imp = pd.Series(rf.feature_importances_, index=X_mix.columns).sort_values(ascending=False)
    return imp.head(8).index.tolist()

def get_unsupervised_features(X_b_train, k=8):
    stds = X_b_train.std().sort_values(ascending=False)
    return stds.head(k).index.tolist()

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
# EXERCISE 1: ISOLATION FOREST (ALL WAYS)
# ============================================================
def run_iforest_all(name, X, is_attack, attack_family):
    print(f"\n{'='*70}\nEXERCISE 1: ISOLATION FOREST - {name}\n{'='*70}")
    
    X_b_train, X_b_val, X_b_test, X_a_sel, X_a_test, fam_a_test, _ = split_unsupervised(X, is_attack, attack_family, scale=False)
    if X_b_train is None:
        print("Not enough data.")
        return

    print(f"Benign Train: {X_b_train.shape}, Val: {X_b_val.shape}, Test: {X_b_test.shape}")
    print(f"Attack Test: {X_a_test.shape}")
    
    rnd_sets = get_random_features(X_b_train.columns, k=8)
    
    X_label_mix_b = X_b_val.copy()
    X_label_mix_a = X_a_sel.copy()
    y_label_b = np.zeros(len(X_label_mix_b))
    y_label_a = np.ones(len(X_label_mix_a))
    top8_2A = get_label_informed_features(X_label_mix_b, X_label_mix_a, y_label_b, y_label_a)
    
    top8_2B = get_unsupervised_features(X_b_train, k=8)
    
    all_cols = X_b_train.columns.tolist()
    
    feature_sets = {
        "Way 2A: Label-informed": top8_2A,
        "Way 2B: Unsupervised": top8_2B,
        "Baseline: All features": all_cols
    }
    
    results_all = []
    
    # Way 1
    rnd_results = []
    for i, cols in enumerate(rnd_sets, 1):
        iso = IsolationForest(n_estimators=200, max_samples=256, contamination="auto", random_state=SEED, n_jobs=1)
        iso.fit(X_b_train[cols])
        
        score_fn = lambda X: -iso.score_samples(X)
        s_val = score_fn(X_b_val[cols])
        s_test_b = score_fn(X_b_test[cols])
        s_test_a = score_fn(X_a_test[cols])
        
        metrics = evaluate_unsupervised(s_val, s_test_b, s_test_a, fam_a_test, fpr_target=0.05)
        metrics["seed"] = i
        rnd_results.append(metrics)
        print(f"  Way 1 Seed {i} | ROC-AUC: {metrics['roc_auc']:.4f} | Det Rate @5% FPR: {metrics['det_rate']:.4f}")

    df_rnd = pd.DataFrame(rnd_results)
    print("\nWay 1 (Random 8) Mean ± Std:")
    print(df_rnd[["roc_auc", "pr_auc", "fpr_test", "det_rate"]].agg(["mean", "std"]).round(4))
    
    results_all.append({"Method": "Way 1: Random 8", "ROC-AUC": df_rnd["roc_auc"].mean(), 
                        "Det Rate @5% FPR": df_rnd["det_rate"].mean(), "FPR": df_rnd["fpr_test"].mean()})
    
    for method_name, cols in feature_sets.items():
        iso = IsolationForest(n_estimators=200, max_samples=256, contamination="auto", random_state=SEED, n_jobs=1)
        iso.fit(X_b_train[cols])
        
        score_fn = lambda X: -iso.score_samples(X)
        s_val = score_fn(X_b_val[cols])
        s_test_b = score_fn(X_b_test[cols])
        s_test_a = score_fn(X_a_test[cols])
        
        metrics = evaluate_unsupervised(s_val, s_test_b, s_test_a, fam_a_test, fpr_target=0.05)
        print(f"  {method_name} | ROC-AUC: {metrics['roc_auc']:.4f} | Det Rate @5% FPR: {metrics['det_rate']:.4f}")
        
        results_all.append({"Method": method_name, "ROC-AUC": metrics['roc_auc'], 
                            "Det Rate @5% FPR": metrics['det_rate'], "FPR": metrics['fpr_test']})
        
        if "Label-informed" in method_name:
            print("\n  Per-Family Detection Rate (Way 2A):")
            for f, rate in metrics["per_family"].items():
                safe_f = str(f).encode('ascii', 'ignore').decode('ascii')
                print(f"    {safe_f}: {rate:.4f}")

    print("\n--- Tuning Tests (Isolation Forest) ---")
    for n_est in [50, 100, 200, 500]:
        iso = IsolationForest(n_estimators=n_est, max_samples=256, random_state=SEED, n_jobs=1)
        iso.fit(X_b_train[top8_2A])
        score_fn = lambda X: -iso.score_samples(X)
        metrics = evaluate_unsupervised(score_fn(X_b_val[top8_2A]), 
                                         score_fn(X_b_test[top8_2A]), 
                                         score_fn(X_a_test[top8_2A]), fam_a_test)
        print(f"  n_estimators={n_est} | ROC-AUC: {metrics['roc_auc']:.4f} | Det Rate: {metrics['det_rate']:.4f}")
    
    return results_all

# ============================================================
# EXERCISE 2: AUTOENCODER (ALL WAYS)
# ============================================================
def run_autoencoder_all(name, X, is_attack, attack_family):
    print(f"\n{'='*70}\nEXERCISE 2: AUTOENCODER - {name}\n{'='*70}")
    
    X_b_train, X_b_val, X_b_test, X_a_sel, X_a_test, fam_a_test, _ = split_unsupervised(X, is_attack, attack_family, scale=True)
    if X_b_train is None:
        print("Not enough data.")
        return

    print(f"Benign Train: {X_b_train.shape}, Val: {X_b_val.shape}, Test: {X_b_test.shape}")
    print(f"Attack Test: {X_a_test.shape}")
    
    rnd_sets = get_random_features(X_b_train.columns, k=8)
    
    X_label_mix_b = X_b_val.copy()
    X_label_mix_a = X_a_sel.copy()
    y_label_b = np.zeros(len(X_label_mix_b))
    y_label_a = np.ones(len(X_label_mix_a))
    top8_2A = get_label_informed_features(X_label_mix_b, X_label_mix_a, y_label_b, y_label_a)
    
    top8_2B = get_unsupervised_features(X_b_train, k=8)
    
    all_cols = X_b_train.columns.tolist()
    
    feature_sets = {
        "Way 2A: Label-informed": top8_2A,
        "Way 2B: Unsupervised": top8_2B,
        "Baseline: All features": all_cols
    }
    
    results_all = []
    
    # Way 1
    rnd_results = []
    for i, cols in enumerate(rnd_sets, 1):
        ae = MLPRegressor(hidden_layer_sizes=(6, 3, 6), activation='relu', 
                          solver='adam', max_iter=100, early_stopping=True, 
                          n_iter_no_change=3, random_state=SEED)
        ae.fit(X_b_train[cols], X_b_train[cols])
        
        err_fn = lambda X: np.mean((X - ae.predict(X)) ** 2, axis=1)
        s_val = err_fn(X_b_val[cols])
        s_test_b = err_fn(X_b_test[cols])
        s_test_a = err_fn(X_a_test[cols])
        
        metrics = evaluate_unsupervised(s_val, s_test_b, s_test_a, fam_a_test, fpr_target=0.05)
        metrics["seed"] = i
        rnd_results.append(metrics)
        print(f"  Way 1 Seed {i} | ROC-AUC: {metrics['roc_auc']:.4f} | Det Rate @5% FPR: {metrics['det_rate']:.4f}")

    df_rnd = pd.DataFrame(rnd_results)
    print("\nWay 1 (Random 8) Mean ± Std:")
    print(df_rnd[["roc_auc", "pr_auc", "fpr_test", "det_rate"]].agg(["mean", "std"]).round(4))
    
    results_all.append({"Method": "Way 1: Random 8", "ROC-AUC": df_rnd["roc_auc"].mean(), 
                        "Det Rate @5% FPR": df_rnd["det_rate"].mean(), "FPR": df_rnd["fpr_test"].mean()})
    
    for method_name, cols in feature_sets.items():
        ae = MLPRegressor(hidden_layer_sizes=(6, 3, 6), activation='relu', 
                          solver='adam', max_iter=100, early_stopping=True, 
                          n_iter_no_change=3, random_state=SEED)
        ae.fit(X_b_train[cols], X_b_train[cols])
        
        err_fn = lambda X: np.mean((X - ae.predict(X)) ** 2, axis=1)
        s_val = err_fn(X_b_val[cols])
        s_test_b = err_fn(X_b_test[cols])
        s_test_a = err_fn(X_a_test[cols])
        
        metrics = evaluate_unsupervised(s_val, s_test_b, s_test_a, fam_a_test, fpr_target=0.05)
        print(f"  {method_name} | ROC-AUC: {metrics['roc_auc']:.4f} | Det Rate @5% FPR: {metrics['det_rate']:.4f}")
        
        results_all.append({"Method": method_name, "ROC-AUC": metrics['roc_auc'], 
                            "Det Rate @5% FPR": metrics['det_rate'], "FPR": metrics['fpr_test']})
        
        if "Label-informed" in method_name:
            print("\n  Per-Family Detection Rate (Way 2A):")
            for f, rate in metrics["per_family"].items():
                safe_f = str(f).encode('ascii', 'ignore').decode('ascii')
                print(f"    {safe_f}: {rate:.4f}")

    print("\n--- Tuning Tests (Autoencoder) ---")
    for bottleneck in [2, 3, 4, 6]:
        ae = MLPRegressor(hidden_layer_sizes=(6, bottleneck, 6), activation='relu', 
                          solver='adam', max_iter=100, early_stopping=True, random_state=SEED)
        ae.fit(X_b_train[top8_2A], X_b_train[top8_2A])
        err_fn = lambda X: np.mean((X - ae.predict(X)) ** 2, axis=1)
        metrics = evaluate_unsupervised(err_fn(X_b_val[top8_2A]), 
                                         err_fn(X_b_test[top8_2A]), 
                                         err_fn(X_a_test[top8_2A]), fam_a_test)
        print(f"  bottleneck={bottleneck} | ROC-AUC: {metrics['roc_auc']:.4f} | Det Rate: {metrics['det_rate']:.4f}")
    
    return results_all

# ============================================================
# MAIN EXECUTION
# ============================================================
if __name__ == "__main__":
    print("\n" + "#" * 65)
    print("STARTING UNSUPERVISED IDS - FULL EXERCISES (ALL WAYS)")
    print("#" * 65)

    all_results = {}

    if unsw_df is not None:
        X_unsw, y_unsw, fam_unsw = prepare_unsw(unsw_df)
        all_results["UNSW_IF"] = run_iforest_all("UNSW-NB15", X_unsw, y_unsw, fam_unsw)
        all_results["UNSW_AE"] = run_autoencoder_all("UNSW-NB15", X_unsw, y_unsw, fam_unsw)
        del X_unsw, y_unsw, fam_unsw, unsw_df
        gc.collect()

    if cic_df is not None:
        X_cic, y_cic, fam_cic = prepare_cic(cic_df)
        all_results["CIC_IF"] = run_iforest_all("CICIDS2017", X_cic, y_cic, fam_cic)
        all_results["CIC_AE"] = run_autoencoder_all("CICIDS2017", X_cic, y_cic, fam_cic)
        del X_cic, y_cic, fam_cic, cic_df
        gc.collect()

    print("\n" + "=" * 70)
    print("ALL EXERCISES (Way 1, Way 2A, Way 2B, Baseline, Tuning) COMPLETED!")
    print("=" * 70)
