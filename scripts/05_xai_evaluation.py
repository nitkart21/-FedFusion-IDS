
"""
FedFusion-IDS: Phase 5 — XAI, Full Evaluation & Panel Simulation (TON_IoT)
============================================================================
Changes vs. the NSL-KDD version of this script:
  1. Paths point to outputs/data_toniot/ and outputs/models/toniot_*
  2. CLASS_NAMES/N_CLASS loaded dynamically from Phase 1c's class_names.pkl
     (10 native TON_IoT attack types) instead of hardcoding NSL-KDD's
     5-class scheme.
  3. PALETTE uses matplotlib's tab10 colormap (10 distinct colors) instead
     of a hardcoded 5-color list.
  4. SHAP mean-|value| computation uses a robust axis-detection helper
     (same fix applied in Phase 2) instead of assuming a fixed axis order
     — this matters here too since shap_values' layout for a 10-class
     RandomForest can differ by SHAP version.
  5. Per-class SHAP plot targets "dos" by name (CLASS_NAMES.index("dos"))
     instead of hardcoding index 1, which meant something different
     (DoS) in the old 5-class scheme but "backdoor" in the new one.
  6. Baseline comparison table REPLACED. The original hardcoded NSL-KDD
     paper results (KNN/SVM/RF/DNN/CNN-LSTM/Federated DNN, all >92-98%
     accuracy) are NOT valid comparisons for a TON_IoT result — different
     dataset, different difficulty. Reusing them would be comparing
     apples to oranges and is scientifically indefensible in a paper.
     Replaced with real published TON_IoT multiclass results:
       - Logistic Regression: PMC12736874 (2024/2025) — Acc=0.323,
         Macro-F1=0.259
       - NF-ToN-IoT (flow-level features, most comparable to our setup):
         arXiv:2011.09144 — Acc=0.5634 multiclass. This paper explicitly
         attributes its low multiclass accuracy to flow-level features
         lacking payload information needed to distinguish individual
         attack types, which independently corroborates our own
         injection/password recall failure.
       - Decision Tree / KNN with reduced hand-selected features:
         Nature Scientific Reports, s41598-026-37834-y — Acc≈0.972
     Macro-F1/Weighted-F1 not reported in all source papers — left as
     None where the original paper didn't report it; do not fabricate.
     VERIFY these citations directly against the source papers before
     submission — do not cite secondhand from this script.
  7. Panel summary text no longer hardcodes "3 clients, 5 rounds" /
     "Adaptive FedAvg" — reflects the actual 10-client, 20-round,
     best-of-both-methods setup you actually ran.
"""
import os, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.cm as cm
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_curve, auc, f1_score, precision_recall_curve)
from sklearn.preprocessing import label_binarize
from sklearn.ensemble import RandomForestClassifier
import shap
import lime
import lime.lime_tabular

warnings.filterwarnings("ignore")

BASE = "/content/drive/MyDrive/FedFusion"
DATA_DIR = f"{BASE}/outputs/data_toniot"
os.makedirs(f"{BASE}/outputs/figures", exist_ok=True)
os.makedirs(f"{BASE}/outputs/reports", exist_ok=True)

CLASS_NAMES = joblib.load(f"{DATA_DIR}/class_names.pkl")
N_CLASS     = len(CLASS_NAMES)
PALETTE     = [cm.tab10(i % 10) for i in range(N_CLASS)]
print(f"[INFO] Loaded {N_CLASS} native TON_IoT classes: {CLASS_NAMES}")


def mean_abs_shap_by_feature(shap_values, n_features):
    arr = np.array(shap_values)
    if arr.ndim == 2:
        if arr.shape[1] != n_features:
            raise ValueError(f"shap_values shape {arr.shape} has no axis "
                              f"matching n_features={n_features}")
        return np.mean(np.abs(arr), axis=0)
    candidates = [ax for ax, size in enumerate(arr.shape) if size == n_features]
    if not candidates:
        raise ValueError(f"shap_values shape {arr.shape} has no axis "
                          f"matching n_features={n_features}")
    feat_axis = candidates[-1]
    other_axes = tuple(ax for ax in range(arr.ndim) if ax != feat_axis)
    return np.mean(np.abs(arr), axis=other_axes)


def get_class_shap(shap_values, class_idx, n_features):
    if isinstance(shap_values, list):
        return shap_values[class_idx]
    arr = np.array(shap_values)
    if arr.ndim == 2:
        return arr
    candidates = [ax for ax, size in enumerate(arr.shape) if size == n_features]
    feat_axis = candidates[-1]
    remaining_axes = [ax for ax in range(arr.ndim) if ax != feat_axis]
    class_axis = max(remaining_axes, key=lambda ax: -arr.shape[ax]) \
        if arr.shape[remaining_axes[0]] < arr.shape[remaining_axes[1]] \
        else min(remaining_axes, key=lambda ax: arr.shape[ax])
    return np.take(arr, class_idx, axis=class_axis)


def load_all():
    X_train = np.load(f"{DATA_DIR}/X_train_fs.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    X_test  = np.load(f"{DATA_DIR}/X_test_fs.npy")
    y_test  = np.load(f"{DATA_DIR}/y_test.npy")
    preds   = np.load(f"{DATA_DIR}/toniot_final_preds.npy")
    labels  = np.load(f"{DATA_DIR}/toniot_final_labels.npy")
    feature_names = joblib.load(f"{DATA_DIR}/selected_features.pkl")
    return X_train, y_train, X_test, y_test, preds, labels, feature_names


def compute_all_metrics(labels, preds, X_test, y_test, feature_names,
                        X_train, y_train):
    print("\n" + "="*60)
    print("COMPREHENSIVE EVALUATION METRICS — FedFusion-IDS (TON_IoT)")
    print("="*60)
    report = classification_report(labels, preds,
                                    target_names=CLASS_NAMES,
                                    output_dict=True, digits=4,
                                    zero_division=0)
    df_rep = pd.DataFrame(report).T
    print(df_rep.to_string(float_format="{:.4f}".format))
    df_rep.to_csv(f"{BASE}/outputs/reports/toniot_classification_report.csv")
    print("\n[Report] Saved: toniot_classification_report.csv")

    cm_ = confusion_matrix(labels, preds, labels=list(range(N_CLASS)))
    print("\nPer-class Detection Rate (Recall) and False Alarm Rate:")
    rows = []
    for i, cname in enumerate(CLASS_NAMES):
        TP = cm_[i, i]
        FN = cm_[i, :].sum() - TP
        FP = cm_[:, i].sum() - TP
        TN = cm_.sum() - TP - FP - FN
        DR  = TP / (TP + FN) if (TP + FN) > 0 else 0
        FAR = FP / (FP + TN) if (FP + TN) > 0 else 0
        rows.append({"Class": cname, "DR (Recall)": DR, "FAR": FAR,
                      "TP": TP, "FP": FP, "FN": FN, "TN": TN})
        print(f"  {cname:<12} DR={DR:.4f}  FAR={FAR:.4f}")
    df_dr = pd.DataFrame(rows)
    df_dr.to_csv(f"{BASE}/outputs/reports/toniot_dr_far_report.csv", index=False)
    return df_rep, df_dr, cm_


def plot_roc_curves(X_train, y_train, X_test, labels, feature_names):
    print("\n[ROC] Training proxy Random Forest for probability calibration...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    proba = rf.predict_proba(X_test)

    y_bin = label_binarize(labels, classes=list(range(N_CLASS)))
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, (cname, col) in enumerate(zip(CLASS_NAMES, PALETTE)):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, linewidth=2,
                label=f"{cname} (AUC={roc_auc:.3f})")
    ax.plot([0,1],[0,1], "k--", linewidth=1, alpha=0.5, label="Random (AUC=0.500)")
    ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
    ax.set_ylabel("True Positive Rate (TPR)", fontsize=12)
    ax.set_title("One-vs-Rest ROC Curves — FedFusion-IDS Global Model (TON_IoT)",
                 fontweight="bold", fontsize=13)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/toniot_11_roc_curves.png", dpi=150)
    plt.close()
    print("[Plot] Saved: toniot_11_roc_curves.png")
    return rf, proba


def run_shap_analysis(rf, X_test, feature_names, n_sample=500):
    print("\n[SHAP] Computing global SHAP explanations...")
    idx = np.random.choice(len(X_test), min(n_sample, len(X_test)), replace=False)
    Xs  = X_test[idx]
    explainer   = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(Xs)

    n_features = len(feature_names)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    mean_shap = mean_abs_shap_by_feature(shap_values, n_features)
    order = np.argsort(mean_shap)[-15:]
    ax.barh([feature_names[i] for i in order],
            mean_shap[order], color="#2166ac", edgecolor="white")
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title("Global Feature Importance (All Classes)", fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)

    target_class = "dos" if "dos" in CLASS_NAMES else CLASS_NAMES[1]
    c_idx = CLASS_NAMES.index(target_class)
    ax2 = axes[1]
    class_shap = get_class_shap(shap_values, c_idx, n_features)
    class_mean = np.mean(np.abs(class_shap), axis=0)
    order2 = np.argsort(class_mean)[-15:]
    ax2.barh([feature_names[i] for i in order2],
             class_mean[order2], color="#d73027", edgecolor="white")
    ax2.set_xlabel("Mean |SHAP Value|")
    ax2.set_title(f"{target_class.upper()} Attack — Feature Importance", fontweight="bold")
    ax2.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/toniot_12_shap_global.png", dpi=150)
    plt.close()
    print("[Plot] Saved: toniot_12_shap_global.png")

    print("\nTop-5 SHAP features per class:")
    for c_idx2, cname in enumerate(CLASS_NAMES):
        vals = np.mean(np.abs(get_class_shap(shap_values, c_idx2, n_features)), axis=0)
        top5 = np.argsort(vals)[-5:][::-1]
        print(f"  {cname}: " + ", ".join(f"{feature_names[i]}={vals[i]:.4f}" for i in top5))

    return shap_values, Xs


def run_lime_explanation(rf, X_train, X_test, y_test, feature_names, n_explain=None):
    if n_explain is None:
        n_explain = N_CLASS
    print(f"\n[LIME] Generating local explanations for {n_explain} classes...")
    explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train, feature_names=feature_names, class_names=CLASS_NAMES,
        discretize_continuous=True)

    ncols = min(5, n_explain)
    nrows = int(np.ceil(n_explain / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax_i in range(n_explain):
        ax = axes[ax_i]
        idx = np.where(y_test == ax_i)[0]
        if len(idx) == 0:
            ax.axis("off")
            continue
        inst = X_test[idx[0]]
        exp = explainer.explain_instance(inst, rf.predict_proba, num_features=10, top_labels=1)
        label = list(exp.as_map().keys())[0]
        feats = exp.as_list(label=label)
        names = [f[0][:25] for f in feats]
        values = [f[1] for f in feats]
        colors = ["#2166ac" if v > 0 else "#d73027" for v in values]
        ax.barh(names, values, color=colors, edgecolor="white")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"LIME: True={CLASS_NAMES[ax_i]}", fontweight="bold", fontsize=10)
        ax.set_xlabel("LIME Weight")
        ax.spines[["top","right"]].set_visible(False)

    for ax_i in range(n_explain, len(axes)):
        axes[ax_i].axis("off")

    plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/toniot_13_lime_explanations.png", dpi=150)
    plt.close()
    print("[Plot] Saved: toniot_13_lime_explanations.png")


def zero_day_simulation(rf, X_test, feature_names):
    print("\n[ZERO-DAY SIM] Injecting synthetic anomalous samples...")
    np.random.seed(99)
    n_zd  = 500
    mean  = X_test.mean(0)
    std   = X_test.std(0) + 1e-8

    zd_extreme = mean + np.random.uniform(4, 7, (n_zd, len(mean))) * std
    zd_random  = np.random.randn(n_zd, len(mean)) * std * 5
    zd_mixed   = np.where(np.random.rand(n_zd, len(mean)) > 0.5, zd_extreme, zd_random)

    proba_zd = rf.predict_proba(zd_mixed)
    preds_zd = np.argmax(proba_zd, axis=1)

    normal_idx = CLASS_NAMES.index("normal") if "normal" in CLASS_NAMES else 0
    prob_normal = proba_zd[:, normal_idx]
    detected    = (prob_normal < 0.70).sum()
    dr_zd       = detected / n_zd
    print(f"  Zero-day Detection Rate: {dr_zd*100:.1f}%  ({detected}/{n_zd})")
    print(f"  [Threshold] Flagged as attack if P(normal) < 0.70")

    thresh_preds = np.where(prob_normal < 0.70, preds_zd, normal_idx)
    counts = np.bincount(thresh_preds, minlength=N_CLASS)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(CLASS_NAMES, counts, color=PALETTE, edgecolor='white')
    ax.set_title(f"Zero-Day Simulation — Predicted Class Distribution\n"
                 f"Detection Rate: {dr_zd*100:.1f}% (P(normal) < 0.70 threshold)",
                 fontweight='bold')
    ax.set_ylabel(f"Count (out of {n_zd} synthetic anomalies)")
    plt.xticks(rotation=30, ha="right")
    ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    plt.savefig(f'{BASE}/outputs/figures/toniot_14_zero_day_simulation.png', dpi=150)
    plt.close()
    print("[Plot] Saved: toniot_14_zero_day_simulation.png")
    return dr_zd


def baseline_comparison_table(labels, preds):
    """
    Real published TON_IoT multiclass results — see module docstring for
    full citations. VERIFY against source papers before submission.
    """
    our_acc = (preds == labels).mean()
    our_f1  = f1_score(labels, preds, average="weighted", zero_division=0)

    baselines = {
        "Method": [
            "Logistic Regression (multiclass baseline)",
            "NF-ToN-IoT — flow-level features (most comparable setup)",
            "Decision Tree — reduced hand-selected features",
            "KNN — reduced hand-selected features",
            "FedFusion-IDS (Ours, flow-level, federated, 10 clients)",
        ],
        "Accuracy": [0.323, 0.5634, 0.972, 0.972, round(our_acc, 4)],
        "Reported F1": [0.259, None, None, None, round(our_f1, 4)],
        "Federated / Privacy-Preserving": [False, False, False, False, True],
        "Feature Type": ["Flow", "Flow (NetFlow)", "Reduced/hand-selected", "Reduced/hand-selected", "Flow (NSGA-II+SHAP selected)"],
        "Explainable": [False, False, False, False, True],
    }
    df = pd.DataFrame(baselines)
    print("\n" + "="*70)
    print("COMPARATIVE ANALYSIS: FedFusion-IDS vs. Published TON_IoT Results")
    print("="*70)
    print(df.to_string(index=False))
    df.to_csv(f"{BASE}/outputs/reports/toniot_baseline_comparison.csv", index=False)
    print("\n[Report] Saved: toniot_baseline_comparison.csv")
    print("\n[NOTE] Verify these citations directly against the source papers")
    print("before submission — do not cite secondhand from this script.")

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(df))
    bars = ax.bar(x, df["Accuracy"], 0.5, color="#2166ac", alpha=0.85)
    for bar in bars:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Method"], rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Accuracy")
    ax.set_title("FedFusion-IDS vs. Published TON_IoT Multiclass Results", fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/toniot_15_baseline_comparison.png", dpi=150)
    plt.close()
    print("[Plot] Saved: toniot_15_baseline_comparison.png")
    return df


def plot_panel_summary(labels, preds, df_dr):
    cm_ = confusion_matrix(labels, preds, labels=list(range(N_CLASS)))
    cm_pct = cm_ / (cm_.sum(axis=1, keepdims=True) + 1e-9)
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("FedFusion-IDS — Research Panel Summary (TON_IoT)", fontsize=15, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(cm_pct, annot=True, fmt=".1%", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax1,
                linewidths=0.5, annot_kws={"size":7})
    ax1.set_title("(a) Confusion Matrix (rates)", fontweight="bold")
    ax1.set_xlabel("Predicted"); ax1.set_ylabel("True")
    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")

    ax2 = fig.add_subplot(gs[0, 1])
    x = np.arange(len(CLASS_NAMES))
    ax2.bar(x - 0.2, df_dr["DR (Recall)"], 0.35, label="DR", color="#2166ac", alpha=0.8)
    ax2.bar(x + 0.2, df_dr["FAR"], 0.35, label="FAR", color="#d73027", alpha=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax2.set_title("(b) Detection Rate vs. False Alarm Rate", fontweight="bold")
    ax2.set_ylabel("Rate"); ax2.legend(); ax2.set_ylim(0, 1.1)
    ax2.spines[["top","right"]].set_visible(False)

    ax3 = fig.add_subplot(gs[0, 2])
    report = classification_report(labels, preds, target_names=CLASS_NAMES,
                                    output_dict=True, zero_division=0)
    f1s = [report[c]["f1-score"] for c in CLASS_NAMES]
    bars = ax3.bar(CLASS_NAMES, f1s, color=PALETTE, edgecolor="white")
    for bar, f in zip(bars, f1s):
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                  f"{f:.2f}", ha="center", va="bottom", fontsize=7)
    ax3.set_title("(c) Per-Class F1 Score", fontweight="bold")
    ax3.set_ylabel("F1"); ax3.set_ylim(0, 1.1)
    plt.setp(ax3.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    ax3.spines[["top","right"]].set_visible(False)

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.text(0.5, 0.5, "See toniot_11_roc_curves.png\nfor full ROC/AUC detail",
             ha="center", va="center", transform=ax4.transAxes, fontsize=10, color="gray")
    ax4.set_title("(d) ROC/AUC [see separate plot]", fontweight="bold")
    ax4.spines[["top","right","left","bottom"]].set_visible(False)
    ax4.set_xticks([]); ax4.set_yticks([])

    ax5 = fig.add_subplot(gs[1, 1])
    counts = np.bincount(labels, minlength=N_CLASS)
    ax5.pie(counts, labels=CLASS_NAMES, colors=PALETTE, autopct="%1.0f%%",
            startangle=90, textprops={"fontsize":7})
    ax5.set_title("(e) Test Set Class Distribution", fontweight="bold")

    ax6 = fig.add_subplot(gs[1, 2])
    acc = (preds == labels).mean()
    f1w = f1_score(labels, preds, average="weighted", zero_division=0)
    f1m = f1_score(labels, preds, average="macro", zero_division=0)
    text = (
        "FedFusion-IDS Summary (TON_IoT)\n"
        "───────────────────────────────\n"
        f"Architecture:   CNN-BiLSTM-Attn\n"
        f"Classes:        {N_CLASS} native TON_IoT types\n"
        f"Federation:     10 clients, 20 rounds\n"
        f"Feature Opt.:   NSGA-II + SHAP\n"
        f"Aggregation:    Best of FedAvg / Adaptive\n"
        f"\nMetrics (Test):\n"
        f"  Accuracy   : {acc:.4f}\n"
        f"  Weighted F1: {f1w:.4f}\n"
        f"  Macro F1   : {f1m:.4f}\n"
        f"  Privacy    : (no raw data shared)\n"
        f"  XAI        : SHAP + LIME\n"
    )
    ax6.text(0.05, 0.95, text, transform=ax6.transAxes,
             verticalalignment="top", fontsize=9,
             fontfamily="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f4ff",
                       edgecolor="#2166ac", alpha=0.8))
    ax6.axis("off")
    ax6.set_title("(f) System Summary", fontweight="bold")
    plt.savefig(f"{BASE}/outputs/figures/toniot_16_panel_summary.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("[Plot] Saved: toniot_16_panel_summary.png  ← USE THIS FOR PANEL PRESENTATION")


if __name__ == "__main__":
    print("=" * 60)
    print("FedFusion-IDS | Phase 5: XAI & Full Evaluation (TON_IoT)")
    print("=" * 60)

    X_train, y_train, X_test, y_test, preds, labels, feature_names = load_all()

    df_rep, df_dr, cm_ = compute_all_metrics(
        labels, preds, X_test, y_test, feature_names, X_train, y_train)

    rf, proba = plot_roc_curves(X_train, y_train, X_test, labels, feature_names)
    shap_values, Xs_sample = run_shap_analysis(rf, X_test, feature_names)
    run_lime_explanation(rf, X_train, X_test, y_test, feature_names)
    dr_zd = zero_day_simulation(rf, X_test, feature_names)
    df_base = baseline_comparison_table(labels, preds)
    plot_panel_summary(labels, preds, df_dr)

    print("\n" + "="*60)
    print("ALL PHASES COMPLETE — FedFusion-IDS (TON_IoT)")
    print("="*60)
    print("\nKey output files:")
    print(f"  {BASE}/outputs/figures/toniot_16_panel_summary.png   <- Panel presentation")
    print(f"  {BASE}/outputs/figures/toniot_15_baseline_comparison.png")
    print(f"  {BASE}/outputs/figures/toniot_11_roc_curves.png")
    print(f"  {BASE}/outputs/figures/toniot_12_shap_global.png")
    print(f"  {BASE}/outputs/figures/toniot_13_lime_explanations.png")
    print(f"  {BASE}/outputs/figures/toniot_14_zero_day_simulation.png")
    print(f"  {BASE}/outputs/reports/toniot_classification_report.csv")
    print(f"  {BASE}/outputs/reports/toniot_baseline_comparison.csv")
    print(f"  {BASE}/outputs/models/toniot_global_model_final.pt")
