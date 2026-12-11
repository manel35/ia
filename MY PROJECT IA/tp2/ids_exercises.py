# ============================================================
# FILE: tp2/ids_exercises.py
# ============================================================

# ---------- BLOCK 1: imports (Part A header) ----------
import time, random, warnings, gc
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                            f1_score, classification_report, confusion_matrix,
                            roc_auc_score, average_precision_score,
                            ConfusionMatrixDisplay, roc_curve)
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
import lightgbm as lgb
from lightgbm import LGBMClassifier
import joblib

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED)

# ---------- BLOCK 2: load the three DataFrames from Assignment 1 ----------
import dat 
unsw_df = dat.unsw_df
ton_df  = dat.ton_df
cic_df  = dat.cic_df

# ---------- BLOCK 3: cleaning + drop lists (A.2–A.3) ----------
def clean_common(df):
    df = df.copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    limit = len(df) * 0.95
    df = df.dropna(axis=1, thresh=limit)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)
    cat_cols = df.select_dtypes(include=['object', 'category', 'str']).columns
    df[cat_cols] = df[cat_cols].fillna("unknown")
    df = df.drop_duplicates()
    return df

def prepare_unsw(df, task="A"):
    df = clean_common(df)
    id_cols = ["srcip", "dstip", "sport", "dsport", "stime", "ltime"]
    noisy   = ["stcpb", "dtcpb"]
    redun   = ["tcprt"]
    near_const = ["is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "is_sm_ips_ports"]

    if task == "A":
        y = df["label"].astype(int).values
        drop_labels = ["label", "attack_cat"]
    else:
        df["attack_cat"] = df["attack_cat"].fillna("Normal").astype(str).str.strip()
        le = LabelEncoder()
        y = le.fit_transform(df["attack_cat"])
        drop_labels = ["label", "attack_cat"]

    drop = [c for c in id_cols + noisy + redun + near_const + drop_labels if c in df.columns]
    X = df.drop(columns=drop)
    return X, y, drop, (le.classes_.tolist() if task == "B" else ["Normal","Attack"])

def prepare_ton(df, task="A"):
    df = clean_common(df)
    id_cols = ["date", "time", "src_ip", "dst_ip", "src_port"]
    if task == "A":
        y = (df["label"].astype(str).str.lower() != "normal").astype(int).values
        drop_labels = ["label", "type"]
    else:
        df["type"] = df["type"].fillna("normal").astype(str).str.strip().str.lower()
        le = LabelEncoder()
        y = le.fit_transform(df["type"])
        drop_labels = ["label", "type"]

    high_card = ["http_uri","http_user_agent","dns_query","ssl_subject","ssl_issuer","weird_addl"]
    drop = [c for c in id_cols + high_card + drop_labels if c in df.columns]
    X = df.drop(columns=drop)
    return X, y, drop, (le.classes_.tolist() if task == "B" else ["Normal","Attack"])

def prepare_cic(df, task="A"):
    df = clean_common(df)
    id_cols = ["Source Port", "Destination Port"]
    const_cols = ["Bwd PSH Flags","Bwd URG Flags","Fwd Avg Bytes/Bulk","Fwd Avg Packets/Bulk",
                  "Fwd Avg Bulk Rate","Bwd Avg Bytes/Bulk","Bwd Avg Packets/Bulk","Bwd Avg Bulk Rate"]
    redun = ["Fwd Header Length.1","Subflow Fwd Packets","Subflow Bwd Packets","Subflow Fwd Bytes",
             "Subflow Bwd Bytes","Avg Fwd Segment Size","Avg Bwd Segment Size"]

    if task == "A":
        y = (df["Label"].astype(str).str.strip().str.lower() != "benign").astype(int).values
        drop_labels = ["Label"]
    else:
        df["Label"] = df["Label"].astype(str).str.strip()
        counts = df["Label"].value_counts()
        rare = counts[counts < 100].index
        df.loc[df["Label"].isin(rare), "Label"] = "Rare"
        le = LabelEncoder()
        y = le.fit_transform(df["Label"])
        drop_labels = ["Label"]

    drop = [c for c in id_cols + const_cols + redun + drop_labels if c in df.columns]
    X = df.drop(columns=drop)
    return X, y, drop, (le.classes_.tolist() if task == "B" else ["Normal","Attack"])

# ---------- BLOCK 4: split + encode + prune (A.5) ----------
def split_and_prune(X, y, task, seed=SEED):
    strat = y 
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=strat, random_state=seed)

    cat_cols = X_tr.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X_tr.columns if c not in cat_cols]

    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if cat_cols:
        X_tr[cat_cols] = enc.fit_transform(X_tr[cat_cols].astype(str))
        X_te[cat_cols] = enc.transform(X_te[cat_cols].astype(str))

    var = X_tr[num_cols].var()
    zero_var = var[var == 0].index.tolist()
    
    corr = X_tr[num_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    corr_drop = [c for c in upper.columns if (upper[c] > 0.95).any()]

    drop = list(set(zero_var + corr_drop))
    X_tr = X_tr.drop(columns=drop, errors="ignore")
    X_te = X_te.drop(columns=drop, errors="ignore")

    print(f"[{task}] train={X_tr.shape}, test={X_te.shape}, dropped={len(drop)} cols")
    return X_tr, X_te, y_tr, y_te, drop

# ---------- BLOCK 5: feature selection (A.4) ----------
def random_feature_sets(cols, k=8, seeds=(1,2,3,4,5)):
    actual_k = min(k, len(cols))
    return [random.Random(s).sample(list(cols), actual_k) for s in seeds]

def top_k_by_importance(model, cols, k=8, importance_type='gain'):
    if hasattr(model, 'feature_importances_'):
        imp = pd.Series(model.feature_importances_, index=cols).sort_values(ascending=False)
    else:
        imp = pd.Series(model.booster_.feature_importance(importance_type=importance_type), index=cols).sort_values(ascending=False)
    return imp.head(k).index.tolist(), imp

# ---------- BLOCK 6: evaluate helper (A.5) ----------
def evaluate(y_true, y_pred, y_score=None, average="macro"):
    out = {"acc": accuracy_score(y_true, y_pred),
           "prec": precision_score(y_true, y_pred, average=average, zero_division=0),
           "rec": recall_score(y_true, y_pred, average=average, zero_division=0),
           "f1": f1_score(y_true, y_pred, average=average, zero_division=0)}
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return out

# ---------- BLOCK 7: Exercise 1 - Decision Tree ----------
def run_dt_dataset(name, X, y, task):
    print(f"\n{'='*70}\nDT — {name} — task {task}\n{'='*70}")
    X_tr, X_te, y_tr, y_te, _ = split_and_prune(X, y, task)

    sc = StandardScaler()
    X_tr_s = pd.DataFrame(sc.fit_transform(X_tr), columns=X_tr.columns)
    X_te_s = pd.DataFrame(sc.transform(X_te),  columns=X_te.columns)

    rnd_sets = random_feature_sets(X_tr.columns, k=8)
    rnd_results = []
    for i, cols in enumerate(rnd_sets, 1):
        clf = DecisionTreeClassifier(criterion="gini", max_depth=15,
                                     random_state=SEED, class_weight="balanced")
        clf.fit(X_tr_s[cols], y_tr)
        pred = clf.predict(X_te_s[cols])
        proba = clf.predict_proba(X_te_s[cols])[:,1] if task=="A" and clf.classes_.shape[0]>1 else None
        m = evaluate(y_te, pred, proba)
        m["seed"] = i; m["cols"] = cols
        rnd_results.append(m)

    rnd_df = pd.DataFrame(rnd_results)
    print("\nRandom-8 DT mean ± std:")
    print(rnd_df[["acc","prec","rec","f1"]].agg(["mean","std"]).round(4))

    full = DecisionTreeClassifier(criterion="gini", max_depth=15,
                                  random_state=SEED, class_weight="balanced")
    full.fit(X_tr_s, y_tr)
    top8, imp_series = top_k_by_importance(full, X_tr_s.columns, k=8)
    print("\nTop-8 features:", top8)

    clf8 = DecisionTreeClassifier(criterion="gini", max_depth=15,
                                  random_state=SEED, class_weight="balanced")
    clf8.fit(X_tr_s[top8], y_tr)
    pred8 = clf8.predict(X_te_s[top8])
    proba8 = clf8.predict_proba(X_te_s[top8])[:,1] if task=="A" and clf8.classes_.shape[0]>1 else None
    
    top_metrics = evaluate(y_te, pred8, proba8)
    print("Top-8 metrics:", {k:round(v,4) for k,v in top_metrics.items() if isinstance(v,float)})
    print(f"\nDepth: {clf8.get_depth()}  Leaves: {clf8.get_n_leaves()}")

    fig, ax = plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay.from_predictions(y_te, pred8, ax=ax, cmap="Blues")
    ax.set_title(f"DT Confusion — {name} task {task} (top-8)")
    plt.tight_layout(); plt.show()

    plt.figure(figsize=(8,4))
    imp_series.head(15).plot(kind="bar")
    plt.title(f"DT importance (all features) — {name} task {task}")
    plt.tight_layout(); plt.show()

    return {"random": rnd_df, "top8": top_metrics, "top8_cols": top8,
            "depth": clf8.get_depth(), "leaves": clf8.get_n_leaves(),
            "model": clf8}

# ---------- BLOCK 8: Exercise 2 - Random Forest ----------
def run_rf_dataset(name, X, y, task):
    print(f"\n{'='*70}\nRF — {name} — task {task}\n{'='*70}")
    X_tr, X_te, y_tr, y_te, _ = split_and_prune(X, y, task)

    sc = StandardScaler()
    X_tr_s = pd.DataFrame(sc.fit_transform(X_tr), columns=X_tr.columns)
    X_te_s = pd.DataFrame(sc.transform(X_te),  columns=X_te.columns)

    rnd_sets = random_feature_sets(X_tr.columns, k=8)
    rnd_results = []
    for i, cols in enumerate(rnd_sets, 1):
        clf = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=SEED, 
                                     n_jobs=-1, oob_score=True, class_weight="balanced_subsample")
        clf.fit(X_tr_s[cols], y_tr)
        pred = clf.predict(X_te_s[cols])
        proba = clf.predict_proba(X_te_s[cols])[:,1] if task=="A" and clf.classes_.shape[0]>1 else None
        m = evaluate(y_te, pred, proba)
        m["seed"] = i; m["cols"] = cols; m["oob"] = clf.oob_score_
        rnd_results.append(m)

    rnd_df = pd.DataFrame(rnd_results)
    print("\nRandom-8 RF mean ± std:")
    print(rnd_df[["acc","prec","rec","f1"]].agg(["mean","std"]).round(4))
    print(f"OOB Score (mean): {rnd_df['oob'].mean():.4f}")

    full = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=SEED, 
                                  n_jobs=-1, class_weight="balanced_subsample")
    full.fit(X_tr_s, y_tr)
    top8, imp_series = top_k_by_importance(full, X_tr_s.columns, k=8)
    print("\nTop-8 features:", top8)

    clf8 = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=SEED, 
                                  n_jobs=-1, class_weight="balanced_subsample")
    clf8.fit(X_tr_s[top8], y_tr)
    pred8 = clf8.predict(X_te_s[top8])
    proba8 = clf8.predict_proba(X_te_s[top8])[:,1] if task=="A" and clf8.classes_.shape[0]>1 else None
    
    top_metrics = evaluate(y_te, pred8, proba8)
    print("Top-8 metrics:", {k:round(v,4) for k,v in top_metrics.items() if isinstance(v,float)})

    if (name, task) in results_dt:
        dt_top8 = results_dt[(name,task)]["top8_cols"]
        overlap = set(dt_top8).intersection(set(top8))
        print(f"\nOverlap between DT and RF top-8 features: {len(overlap)} features")
        print(f"Shared features: {list(overlap)}")

    fig, ax = plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay.from_predictions(y_te, pred8, ax=ax, cmap="Greens")
    ax.set_title(f"RF Confusion — {name} task {task} (top-8)")
    plt.tight_layout(); plt.show()

    return {"random": rnd_df, "top8": top_metrics, "top8_cols": top8}

# ---------- BLOCK 9: Exercise 3 - LightGBM ----------
def run_lgbm_dataset(name, X, y, task):
    print(f"\n{'='*70}\nLGBM — {name} — task {task}\n{'='*70}")
    
    X_tr_full, X_te, y_tr_full, y_te, _ = split_and_prune(X, y, task)
    rnd_sets = random_feature_sets(X_tr_full.columns, k=8)
    rnd_results = []
    for i, cols in enumerate(rnd_sets, 1):
        clf = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, 
                             random_state=SEED, n_jobs=-1, verbose=-1, class_weight="balanced")
        clf.fit(X_tr_full[cols], y_tr_full)
        pred = clf.predict(X_te[cols])
        proba = clf.predict_proba(X_te[cols])[:,1] if task=="A" and clf.classes_.shape[0]>1 else None
        m = evaluate(y_te, pred, proba)
        m["seed"] = i; m["cols"] = cols
        rnd_results.append(m)

    rnd_df = pd.DataFrame(rnd_results)
    print("\nRandom-8 LGBM mean ± std:")
    print(rnd_df[["acc","prec","rec","f1"]].agg(["mean","std"]).round(4))

    full = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, 
                          random_state=SEED, n_jobs=-1, verbose=-1, class_weight="balanced")
    full.fit(X_tr_full, y_tr_full)
    top8_gain, imp_series = top_k_by_importance(full, X_tr_full.columns, k=8, importance_type='gain')
    print("\nTop-8 features (Gain):", top8_gain)

    clf8 = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, 
                          random_state=SEED, n_jobs=-1, verbose=-1, class_weight="balanced")
    clf8.fit(X_tr_full[top8_gain], y_tr_full)
    pred8 = clf8.predict(X_te[top8_gain])
    proba8 = clf8.predict_proba(X_te[top8_gain])[:,1] if task=="A" and clf8.classes_.shape[0]>1 else None
    
    top_metrics = evaluate(y_te, pred8, proba8)
    print("Top-8 metrics (Gain):", {k:round(v,4) for k,v in top_metrics.items() if isinstance(v,float)})

    if (name, task) in results_rf:
        rf_top8 = results_rf[(name,task)]["top8_cols"]
        overlap_rf = set(rf_top8).intersection(set(top8_gain))
        print(f"\nOverlap between RF and LGBM top-8 features: {len(overlap_rf)} features")
        print(f"Shared features: {list(overlap_rf)}")

    fig, ax = plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay.from_predictions(y_te, pred8, ax=ax, cmap="Oranges")
    ax.set_title(f"LGBM Confusion — {name} task {task} (top-8)")
    plt.tight_layout(); plt.show()

    return {"random": rnd_df, "top8": top_metrics, "top8_cols": top8_gain}

# ---------- BLOCK 10: Exercise 4 - Zero-Day Detection (Isolation Forest) ----------
def run_zero_day(name, X, y, classes, task="B"):
    print(f"\n{'='*70}\nZERO-DAY (UNSUPERVISED) — {name} — Task {task}\n{'='*70}")
    
    normal_idx = classes.index("Normal") if "Normal" in classes else (classes.index("normal") if "normal" in classes else 0)
    attack_classes = [i for i in range(len(classes)) if i != normal_idx]
    
    if not attack_classes:
        print("No attack classes available for testing.")
        return

    zero_day_class = attack_classes[0]
    zero_day_name = classes[zero_day_class]
    
    print(f"Zero-Day Attack Tested: {zero_day_name}")
    
    X_tr_full, X_te, y_tr_full, y_te, _ = split_and_prune(X, y, task)
    
    X_train_normal = X_tr_full[y_tr_full == normal_idx]
    X_val_normal, _ = train_test_split(X_train_normal, test_size=0.2, random_state=SEED)
    
    iso = IsolationForest(n_estimators=100, max_samples='auto', contamination=0.05, random_state=SEED, n_jobs=-1)
    iso.fit(X_train_normal)
    
    y_val_scores = iso.decision_function(X_val_normal)
    threshold = np.percentile(y_val_scores, 5)
    
    y_te_scores = iso.decision_function(X_te)
    y_te_pred = (y_te_scores < threshold).astype(int)
    
    is_zero_day = (y_te == zero_day_class).astype(int)
    
    detection_rate = y_te_pred[is_zero_day == 1].mean() if is_zero_day.sum() > 0 else 0
    
    is_normal = (y_te == normal_idx).astype(int)
    fpr = y_te_pred[is_normal == 1].mean() if is_normal.sum() > 0 else 0
    
    print(f"Detection Rate for {zero_day_name}: {detection_rate:.4f}")
    print(f"False Positive Rate (FPR): {fpr:.4f}")
    
    if is_zero_day.sum() > 0:
        auc = roc_auc_score(is_zero_day, -y_te_scores)
        print(f"ROC-AUC (Normal vs {zero_day_name}): {auc:.4f}")

    return {"detection_rate": detection_rate, "fpr": fpr, "zero_day": zero_day_name}

# ---------- BLOCK 11: RUN ALL EXERCISES ----------
if __name__ == "__main__":
    print("\n" + "#" * 65)
    print("STARTING IDS EXERCISES - 1, 2, 3 & 4")
    print("#" * 65)

    results_dt = {}
    results_rf = {}
    results_lgbm = {}

    for name, prep, df in [
        ("UNSW-NB15", prepare_unsw, unsw_df),
        # ("ToN-IoT",   prepare_ton,  ton_df), 
        ("CICIDS2017",prepare_cic,  cic_df),
    ]:
        for task in ["A","B"]:
            X, y, dropped, classes = prep(df, task=task)
            print(f"\n>>> {name} task {task}: {X.shape}, classes={classes}")
            
            if X.shape[1] == 0:
                print(f"Skipping {name} - not enough features.")
                continue
                
            results_dt[(name,task)] = run_dt_dataset(name, X, y, task)
            results_rf[(name,task)] = run_rf_dataset(name, X, y, task)
            results_lgbm[(name,task)] = run_lgbm_dataset(name, X, y, task)
            
            if task == "B":
                run_zero_day(name, X, y, classes, task="B")
            
            del X, y, dropped, classes
            gc.collect()

    print("\nExercises 1, 2, 3 & 4 Completed!")