"""
FedFusion-IDS: Phase 1c — TON_IoT Preprocessing (native attack-type labels)
=============================================================================
Dataset : TON_IoT (UNSW Sydney, 2020)
Download: https://research.unsw.edu.au/projects/toniot-datasets
File    : Train_Test_Network_dataset.csv
          OR Train_Network.csv + Test_Network.csv

CHANGE FROM PREVIOUS VERSION:
  The previous version mapped TON_IoT's 9 attack types down to NSL-KDD's
  5 families (Normal/DoS/Probe/R2L/U2R) for cross-dataset comparability.
  Diagnostic testing showed this made "R2L" an incoherent label — it
  merged 5 unrelated attacks (injection, xss, password, backdoor,
  ransomware) with no shared signature, and despite R2L being the
  LARGEST class in the real test set (46%), the model could not learn
  to recognize it at all (recall ~0.0000), even in a plain centralized
  (non-federated) baseline with no class-split, no aggregation involved.

  This version uses TON_IoT's own attack types directly as classes —
  each attack keeps its own coherent feature signature. Class names and
  count are now derived dynamically from the data (not hardcoded), and
  saved alongside the preprocessed arrays so Phase 3/4 can load them
  rather than assuming NSL-KDD's 5-class scheme.

  NOTE: this means TON_IoT and NSL-KDD results are no longer directly
  comparable class-for-class. That's an intentional trade-off — forcing
  comparability was producing an incoherent label and a broken model.
  In the paper, report both datasets' own native class structure and
  discuss comparability at the level of overall detection capability
  and federated behavior, not per-class name matching.
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import BorderlineSMOTE
from collections import Counter
import joblib

warnings.filterwarnings("ignore")

BASE = "/content/drive/MyDrive/FedFusion"
os.makedirs(f"{BASE}/outputs/figures",     exist_ok=True)
os.makedirs(f"{BASE}/outputs/data_toniot", exist_ok=True)

# ─────────────────────────────────────────────
# 1. COLUMNS TO DROP
# ─────────────────────────────────────────────
DROP_COLS = [
    "ts",               # timestamp — leaks temporal attack info
    "src_ip",           # source IP — not a generalizable feature
    "dst_ip",           # destination IP
    "src_mac",          # MAC addresses
    "dst_mac",
    "src_port",         # optional — can keep for IDS context
    "label",            # raw binary label — redundant with "type"
    "type",             # raw attack type string — this becomes our target
]

# ─────────────────────────────────────────────
# 2. LOAD DATA
# ─────────────────────────────────────────────
def load_toniot(data_dir=None):
    """
    Load TON_IoT network dataset.
    Handles two possible file structures:
      Option A: Single combined file (Train_Test_Network_dataset.csv)
      Option B: Separate train/test files (Train_Network.csv + Test_Network.csv)
    """
    if data_dir is None:
        data_dir = f"{BASE}/TON_IoT"

    combined_path = os.path.join(data_dir, "train_test_network.csv")
    train_path    = os.path.join(data_dir, "Train_Network.csv")
    test_path     = os.path.join(data_dir, "Test_Network.csv")

    if os.path.exists(combined_path):
        print(f"[INFO] Loading combined TON_IoT file...")
        df = pd.read_csv(combined_path, low_memory=False)
        print(f"[INFO] Loaded: {len(df):,} rows, {df.shape[1]} columns")
        return df, None
    elif os.path.exists(train_path) and os.path.exists(test_path):
        print(f"[INFO] Loading separate train/test TON_IoT files...")
        df_train = pd.read_csv(train_path, low_memory=False)
        df_test  = pd.read_csv(test_path,  low_memory=False)
        print(f"[INFO] Train: {len(df_train):,}  Test: {len(df_test):,}")
        return df_train, df_test
    else:
        raise FileNotFoundError(
            f"\nTON_IoT files not found in {data_dir}\n"
            "Download from: https://research.unsw.edu.au/projects/toniot-datasets\n"
            "Upload one of:\n"
            "  Train_Test_Network_dataset.csv  (combined)\n"
            "  Train_Network.csv + Test_Network.csv  (separate)\n"
            f"to your Drive at: {data_dir}"
        )


# ─────────────────────────────────────────────
# 3. CLEANING
# ─────────────────────────────────────────────
def clean_toniot(df):
    """
    Clean TON_IoT DataFrame:
      - Strip whitespace from string columns
      - Replace Inf/-Inf with NaN
      - Fill NaN with column median
    """
    print(f"[CLEAN] Input shape: {df.shape}")
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"[CLEAN] Removed {before-after:,} duplicate rows")

    df.columns = df.columns.str.strip().str.lower()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip().str.lower()

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    nan_total = df.isnull().sum().sum()
    if nan_total > 0:
        print(f"[CLEAN] NaN/Inf values found: {nan_total:,} — filling with median")
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    print(f"[CLEAN] Output shape: {df.shape}")
    return df


# ─────────────────────────────────────────────
# 4. LABEL ENCODING — native TON_IoT attack types
# ─────────────────────────────────────────────
def build_label_encoding(df):
    """
    Build a stable class encoding from TON_IoT's own "type" values,
    with "normal" pinned to index 0 if present (for readability), and
    all attack types sorted alphabetically after it. No merging into
    external categories — each attack type is its own class.
    """
    raw_types = sorted(df["type"].dropna().unique().tolist())
    if "normal" in raw_types:
        raw_types.remove("normal")
        class_names = ["normal"] + raw_types
    else:
        class_names = raw_types
    label_enc = {name: i for i, name in enumerate(class_names)}
    return label_enc, class_names


# ─────────────────────────────────────────────
# 5. PREPROCESSING PIPELINE
# ─────────────────────────────────────────────
def preprocess_toniot(df_train_raw, label_enc, class_names, df_test_raw=None):
    """
    Full preprocessing pipeline for TON_IoT using native attack-type labels.
    If df_test_raw is None, splits df_train_raw 80/20.
    If df_test_raw is provided, uses it as the test set.
    """
    label_col = "type"
    n_class = len(class_names)

    print("\n[INFO] Native attack type counts (train):")
    print(df_train_raw[label_col].value_counts())

    df_train_raw["label_id"] = df_train_raw[label_col].map(label_enc)
    unmapped = df_train_raw["label_id"].isnull().sum()
    if unmapped:
        print(f"[WARNING] {unmapped:,} rows had an attack type not in the "
              f"label encoding (dropping these rows).")
        df_train_raw = df_train_raw.dropna(subset=["label_id"])
    df_train_raw["label_id"] = df_train_raw["label_id"].astype(int)

    drop_cols_present = [c for c in DROP_COLS if c in df_train_raw.columns]
    feature_cols = [
        c for c in df_train_raw.columns
        if c not in drop_cols_present + ["label_id"]
    ]

    cat_cols = df_train_raw[feature_cols].select_dtypes(include="object").columns.tolist()
    encoders = {}
    if cat_cols:
        print(f"\n[INFO] Encoding categorical columns: {cat_cols}")
        for col in cat_cols:
            le = LabelEncoder()
            le.fit(df_train_raw[col].astype(str))
            df_train_raw[col] = le.transform(df_train_raw[col].astype(str))
            encoders[col] = le

    X_all = df_train_raw[feature_cols].values.astype(np.float32)
    y_all = df_train_raw["label_id"].values.astype(np.int64)

    if df_test_raw is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)
        print(f"\n[SPLIT] 80/20 stratified split applied")
    else:
        X_train, y_train = X_all, y_all
        df_test_raw["label_id"] = df_test_raw[label_col].map(label_enc)
        unmapped_test = df_test_raw["label_id"].isnull().sum()
        if unmapped_test:
            print(f"[WARNING] {unmapped_test:,} test rows had an unmapped "
                  f"attack type (dropping these rows).")
            df_test_raw = df_test_raw.dropna(subset=["label_id"])
        df_test_raw["label_id"] = df_test_raw["label_id"].astype(int)

        for col in cat_cols:
            le = encoders[col]
            df_test_raw[col] = df_test_raw[col].astype(str).apply(
                lambda x: x if x in le.classes_ else le.classes_[0])
            df_test_raw[col] = le.transform(df_test_raw[col])

        X_test = df_test_raw[feature_cols].values.astype(np.float32)
        y_test = df_test_raw["label_id"].values.astype(np.int64)

    print(f"[INFO] X_train: {X_train.shape}  X_test: {X_test.shape}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"\n[SMOTE] Class distribution before:")
    before = Counter(y_train)
    for i, name in enumerate(class_names):
        print(f"  {name}: {before.get(i, 0):,}")

    sm = BorderlineSMOTE(random_state=42, k_neighbors=5)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    print(f"[SMOTE] Class distribution after:")
    after = Counter(y_train_res)
    for i, name in enumerate(class_names):
        print(f"  {name}: {after.get(i, 0):,}")

    return (X_train_res, y_train_res, X_test, y_test,
            scaler, feature_cols, encoders)


# ─────────────────────────────────────────────
# 6. EDA
# ─────────────────────────────────────────────
def run_eda_toniot(df, class_names):
    """Publication-quality EDA figures for TON_IoT, class-count agnostic."""
    palette = {name: cm.tab10(i % 10) for i, name in enumerate(class_names)}

    fig, ax = plt.subplots(figsize=(max(8, len(class_names) * 0.9), 4))
    counts = df["type"].value_counts().reindex(class_names).fillna(0)
    bars = ax.bar(counts.index, counts.values,
                  color=[palette.get(l, "gray") for l in counts.index],
                  edgecolor="white")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=8)
    ax.set_title("TON_IoT Class Distribution (Training Set, Native Types)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Attack Type")
    ax.set_ylabel("Sample Count")
    plt.xticks(rotation=30, ha="right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/toniot_01_class_distribution.png", dpi=150)
    plt.close()
    print("[EDA] Saved: toniot_01_class_distribution.png")

    num_df = df.select_dtypes(include=np.number)
    num_df = num_df.loc[:, num_df.std() > 0.01]
    if "label_id" in num_df.columns:
        top_feats = (num_df.corr()["label_id"].abs().nlargest(21).index.tolist())
        top_feats = [f for f in top_feats if f != "label_id"][:15]
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(num_df[top_feats].corr(), cmap="RdBu_r", center=0,
                    vmin=-1, vmax=1, ax=ax, linewidths=0.3, annot=False)
        ax.set_title("TON_IoT Feature Correlation (Top-15)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{BASE}/outputs/figures/toniot_02_feature_correlation.png", dpi=150)
        plt.close()
        print("[EDA] Saved: toniot_02_feature_correlation.png")


# ─────────────────────────────────────────────
# 7. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("FedFusion-IDS | Phase 1c: TON_IoT Preprocessing (native labels)")
    print("=" * 60)

    df_raw, df_test_raw = load_toniot()
    df_raw = clean_toniot(df_raw)
    if df_test_raw is not None:
        df_test_raw = clean_toniot(df_test_raw)

    label_enc, class_names = build_label_encoding(df_raw)
    n_class = len(class_names)
    print(f"\n[INFO] Detected {n_class} native classes: {class_names}")

    df_raw["label_id"] = df_raw["type"].map(label_enc)

    print("\n[EDA] Running EDA...")
    run_eda_toniot(df_raw, class_names)

    print("\n[PREPROCESS] Running preprocessing pipeline...")
    X_tr, y_tr, X_te, y_te, scaler, feature_cols, encoders = \
        preprocess_toniot(df_raw, label_enc, class_names, df_test_raw)

    np.save(f"{BASE}/outputs/data_toniot/X_train.npy", X_tr)
    np.save(f"{BASE}/outputs/data_toniot/y_train.npy", y_tr)
    np.save(f"{BASE}/outputs/data_toniot/X_test.npy",  X_te)
    np.save(f"{BASE}/outputs/data_toniot/y_test.npy",  y_te)
    joblib.dump(scaler,       f"{BASE}/outputs/data_toniot/scaler.pkl")
    joblib.dump(feature_cols, f"{BASE}/outputs/data_toniot/feature_cols.pkl")
    joblib.dump(encoders,     f"{BASE}/outputs/data_toniot/encoders.pkl")
    joblib.dump(label_enc,    f"{BASE}/outputs/data_toniot/label_encoder.pkl")
    joblib.dump(class_names,  f"{BASE}/outputs/data_toniot/class_names.pkl")

    print(f"\n[DONE] TON_IoT preprocessed shapes:")
    print(f"  X_train: {X_tr.shape}  y_train: {y_tr.shape}")
    print(f"  X_test : {X_te.shape}  y_test : {y_te.shape}")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Classes ({n_class}): {class_names}")
    print(f"\nNOTE: class_names.pkl and label_encoder.pkl now define the")
    print(f"class scheme for this dataset — Phase 3/4 should load these")
    print(f"instead of hardcoding the old 5-class NSL-KDD scheme.")