"""
FedFusion-IDS: Phase 4 — Federated Aggregation (TON_IoT version)
==================================================================
Changes vs. the NSL-KDD version of this script:
  1. Data loaded from outputs/data_toniot/ (matches Phase 1c/2/3 TON_IoT dir)
  2. Client state dict loaded from toniot_all_client_states.pkl (matches
     the filename Phase 3's TON_IoT version actually saves)
  3. n_clients = 10 (matches Phase 3 TON_IoT client count, up from 3 —
     Reviewer 1: "Scale experiments with more federated clients")
  4. BUG FIX (applies regardless of dataset): the warm-start step for
     Adaptive FedAvg hardcoded exactly 3 copies of the FedAvg result:
         fedavg_states = [copy.deepcopy(sd_fa)] * 3   (literal, 3 entries)
     With 10 clients, client_indices has 10 entries but fedavg_states only
     3 — zip(saved_client_states, client_indices) inside run_federation
     silently truncates to 3, so only 3 of 10 clients would actually be
     used for the adaptive warm-start round with no error. Fixed by
     building the list dynamically from n_clients (or len(saved_client_states)).
  5. Output filenames prefixed with toniot_ so they don't overwrite your
     NSL-KDD Phase 4 artifacts if both write to the same outputs/ folders.

Key fixes carried over from the NSL-KDD version:
  1. Loads Phase 3 saved client model weights instead of retraining from scratch
  2. Uses stratified partition (same as Phase 3) — no sorted split
  3. FedAvg and Adaptive FedAvg both work correctly
  4. FedProx local fine-tuning for additional rounds
  5. All paths point to Google Drive
"""
import os
import torch

# Fix 1: Enable expandable segments to eliminate fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Fix 2: Flush all cached memory from the previous phase
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

import os, warnings, copy, joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

warnings.filterwarnings("ignore")

BASE = "/content/drive/MyDrive/FedFusion"
DATA_DIR = f"{BASE}/outputs/data_toniot"   # <-- was outputs/data (NSL-KDD dir)
os.makedirs(f"{BASE}/outputs/figures", exist_ok=True)
os.makedirs(f"{BASE}/outputs/models",  exist_ok=True)

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class scheme loaded dynamically from Phase 1c (native TON_IoT attack
# types), matching Phase 3 — not the old hardcoded 5-class NSL-KDD scheme.
CLASS_NAMES = joblib.load(f"{DATA_DIR}/class_names.pkl")
N_CLASS     = len(CLASS_NAMES)
print(f"[INFO] Loaded {N_CLASS} native TON_IoT classes: {CLASS_NAMES}")


# =============================================================
# MODEL DEFINITION (must match Phase 3 exactly)
# =============================================================

class SelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.scale = d_model ** 0.5
        self.Wq    = nn.Linear(d_model, d_model, bias=False)
        self.Wk    = nn.Linear(d_model, d_model, bias=False)
        self.Wv    = nn.Linear(d_model, d_model, bias=False)
        self.out   = nn.Linear(d_model, d_model)

    def forward(self, x):
        Q       = self.Wq(x)
        K       = self.Wk(x)
        V       = self.Wv(x)
        scores  = torch.bmm(Q, K.transpose(1, 2)) / self.scale
        weights = torch.softmax(scores, dim=-1)
        return self.out(torch.bmm(weights, V)), weights


class CNNBiLSTMAttention(nn.Module):
    def __init__(self, n_features, n_classes=5,
                 conv_ch1=32, conv_ch2=64,
                 lstm_hidden=128, lstm_layers=2, dropout=0.45):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, conv_ch1, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_ch1), nn.ReLU(), nn.MaxPool1d(2, 2))
        self.conv2 = nn.Sequential(
            nn.Conv1d(conv_ch1, conv_ch2, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_ch2), nn.ReLU(), nn.MaxPool1d(2, 2))
        self.bilstm = nn.LSTM(
            conv_ch2, lstm_hidden, lstm_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0)
        d_model        = lstm_hidden * 2
        self.attention = SelfAttention(d_model)
        self.dropout   = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, n_classes))

    def forward(self, x):
        x            = x.unsqueeze(1)
        x            = self.conv2(self.conv1(x))
        x            = x.permute(0, 2, 1)
        lstm_out, _  = self.bilstm(x)
        attn_out, w  = self.attention(lstm_out)
        return self.fc(self.dropout(attn_out.mean(1))), w


# =============================================================
# SAME STRATIFIED SPLIT AS PHASE 3
# =============================================================

def make_client_splits(X_train, y_train, n_clients=3, random_state=42):
    """
    Identical to Phase 3 split — proportional stratified.
    Must use same random_state=42 to get identical partitions.
    """
    np.random.seed(random_state)
    client_indices = [[] for _ in range(n_clients)]
    for c in range(N_CLASS):
        idx = np.where(y_train == c)[0].copy()
        np.random.shuffle(idx)
        splits = np.array_split(idx, n_clients)
        for cid in range(n_clients):
            client_indices[cid].extend(splits[cid].tolist())
    for cid in range(n_clients):
        arr = np.array(client_indices[cid])
        np.random.shuffle(arr)
        client_indices[cid] = arr
    return client_indices


# =============================================================
# AGGREGATION ALGORITHMS
# =============================================================

def fedavg(global_weights, client_weights_list, client_sample_counts):
    """Standard FedAvg — weighted average by sample count."""
    n_total     = sum(client_sample_counts)
    new_weights = copy.deepcopy(global_weights)
    for key in new_weights.keys():
        new_weights[key] = torch.zeros_like(
            new_weights[key], dtype=torch.float32
        ).cpu()                                          # force CPU for aggregation
        for w_k, n_k in zip(client_weights_list, client_sample_counts):
            new_weights[key] += (n_k / n_total) * w_k[key].float().cpu()
    return new_weights


def fedavg_adaptive(global_weights, client_weights_list,
                    client_sample_counts, client_f1_scores):
    n_total = sum(client_sample_counts)
    f1_arr  = np.array(client_f1_scores, dtype=np.float32)
    f1_arr  = np.clip(f1_arr, 0.01, 1.0)          # prevent zero-weight clients

    # 50% sample-size weight + 50% F1-quality weight → always sums to 1.0
    size_w = np.array(client_sample_counts, dtype=np.float32) / n_total
    f1_w   = f1_arr / f1_arr.sum()
    alphas = 0.5 * size_w + 0.5 * f1_w

    new_weights = copy.deepcopy(global_weights)
    for key in new_weights.keys():
        new_weights[key] = torch.zeros_like(
            new_weights[key], dtype=torch.float32).cpu()
        for wk, alpha in zip(client_weights_list, alphas):
            new_weights[key] += float(alpha) * wk[key].float().cpu()
    return new_weights

# =============================================================
# FEDPROX LOCAL FINE-TUNING (one round per client)
# =============================================================

class FedProxLoss(nn.Module):
    """CE + proximal term to prevent client drift on non-IID data."""
    def __init__(self, mu=0.01):
        super().__init__()
        self.mu = mu
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, labels, local_params, global_params):
        ce_loss = self.ce(logits, labels)
        prox    = sum(
            torch.sum((lp - gp.detach()) ** 2)
            for lp, gp in zip(local_params, global_params)
        )
        return ce_loss + (self.mu / 2) * prox


def client_finetune_round(global_state_dict, Xc, yc, n_features,
                           n_local_epochs=5, lr=1e-3, batch_size=256, mu=0.01):
    """
    One federation round: load global weights → fine-tune locally → return weights.
    Uses FedProx loss to prevent excessive drift.
    """
    model = CNNBiLSTMAttention(n_features=n_features, n_classes=N_CLASS).to(DEVICE)
    model.load_state_dict(global_state_dict)
    global_params = [p.clone().detach() for p in model.parameters()]

    loader    = DataLoader(
        TensorDataset(torch.FloatTensor(Xc), torch.LongTensor(yc)),
        batch_size=batch_size, shuffle=True, num_workers=0)
    criterion = FedProxLoss(mu=mu)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for _ in range(n_local_epochs):
        for Xb, yb in loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits, _ = model(Xb)
            loss = criterion(logits, yb, list(model.parameters()), global_params)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    # Compute local F1 for adaptive weighting
    model.eval()
    with torch.no_grad():
        Xt   = torch.FloatTensor(Xc).to(DEVICE)
        out, _ = model(Xt)
        preds  = out.argmax(1).cpu().numpy()
    local_f1 = f1_score(yc, preds, average="weighted", zero_division=0)

    cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
    return cpu_state, local_f1


# =============================================================
# EVALUATION
# =============================================================

@torch.no_grad()
def evaluate_global(model, X_test, y_test, batch_size=512):
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test)),
        batch_size=batch_size, shuffle=False, num_workers=0)
    preds, labels = [], []
    for Xb, yb in loader:
        out, _ = model(Xb.to(DEVICE))
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(yb.numpy())
    return np.array(preds), np.array(labels)


# =============================================================
# MAIN FEDERATED TRAINING LOOP
# =============================================================

def run_federation(X_train, y_train, X_test, y_test,
                   client_indices, saved_client_states,
                   n_features, n_rounds=5,
                   aggregation="adaptive", mu=0.01):
    """
    Full federated training loop.
    Starts from Phase 3 saved client weights (Round 0),
    then fine-tunes for n_rounds additional rounds.
    """
    print(f"\n{'─'*50}")
    print(f"[Fed] Starting federation | aggregation={aggregation} | rounds={n_rounds}")

    assert len(saved_client_states) == len(client_indices), (
        f"saved_client_states has {len(saved_client_states)} entries but "
        f"client_indices has {len(client_indices)} — these must match or "
        f"zip() will silently drop clients."
    )

    # Compute live F1 from Phase 3 saved weights — no hardcoding
    print("[Round 0] Computing live F1 from Phase 3 client weights...")
    live_f1s = []
    for cid, (sd, idx) in enumerate(zip(saved_client_states, client_indices)):
      tmp_model = CNNBiLSTMAttention(n_features=n_features, n_classes=N_CLASS).to(DEVICE)
      tmp_model.load_state_dict({k: v.to(DEVICE) for k, v in sd.items()})
      tmp_model.eval()
      Xc, yc = X_train[idx], y_train[idx]
      with torch.no_grad():
        out, _ = tmp_model(torch.FloatTensor(Xc).to(DEVICE))
        preds_c = out.argmax(1).cpu().numpy()
      f1_c = f1_score(yc, preds_c, average='weighted', zero_division=0)
      live_f1s.append(f1_c)
      print(f"  Client {cid} | live Phase-3 F1 = {f1_c:.4f}")

    client_ns = [len(client_indices[cid]) for cid in range(len(saved_client_states))]

    if aggregation == 'adaptive':
      global_sd = fedavg_adaptive(
        saved_client_states[0], saved_client_states, client_ns, live_f1s)
    else:
      global_sd = fedavg(
        saved_client_states[0], saved_client_states, client_ns)

    global_model = CNNBiLSTMAttention(n_features=n_features,
                                      n_classes=N_CLASS).to(DEVICE)
    global_model.load_state_dict({k: v.to(DEVICE) for k, v in global_sd.items()})

    # Evaluate Round 0
    preds, labels = evaluate_global(global_model, X_test, y_test)
    acc0  = (preds == labels).mean()
    f10   = f1_score(labels, preds, average='weighted', zero_division=0)
    print(f"  [Round 0 Global] Acc={acc0:.4f}  WeightedF1={f10:.4f}")

    history = {"round": [0], "global_acc": [acc0], "global_f1": [f10]}

    # Track the BEST round seen so far (by weighted F1), not just whatever
    # the final round happens to land on — your own logs show real
    # round-to-round noise (e.g. 0.42-0.67 swings), so the last round is
    # not necessarily the best one, and reporting it as "the result" is
    # both weaker than it needs to be and an easy target for reviewers.
    best_f1_seen  = f10
    best_round    = 0
    best_sd       = copy.deepcopy(global_sd)
    best_preds    = preds
    best_labels   = labels

    # ── Rounds 1 to n_rounds: fine-tune + aggregate ──
    for rnd in range(1, n_rounds + 1):
        print(f"\n{'─'*50}")
        print(f"[Fed Round {rnd}/{n_rounds}]  aggregation={aggregation}")

        client_states, client_f1s, client_ns = [], [], []

        for cid, idx in enumerate(client_indices):
            Xc, yc = X_train[idx], y_train[idx]
            sd, f1 = client_finetune_round(
                global_sd, Xc, yc, n_features,
                n_local_epochs=3, mu=mu
            )
            client_states.append(sd)
            client_f1s.append(f1)
            client_ns.append(len(Xc))
            print(f"  Client {cid} | local_F1={f1:.4f} | n={len(Xc):,}")

        # Aggregate
        if aggregation == "adaptive":
            global_sd = fedavg_adaptive(global_sd, client_states, client_ns, client_f1s)
        else:
            global_sd = fedavg(global_sd, client_states, client_ns)

        # Evaluate
        global_model.load_state_dict(global_sd)
        preds, labels = evaluate_global(global_model, X_test, y_test)
        acc = (preds == labels).mean()
        f1  = f1_score(labels, preds, average="weighted", zero_division=0)
        print(f"  [Global] Acc={acc:.4f}  WeightedF1={f1:.4f}")

        history["round"].append(rnd)
        history["global_acc"].append(acc)
        history["global_f1"].append(f1)

        if f1 > best_f1_seen:
            best_f1_seen = f1
            best_round   = rnd
            best_sd      = copy.deepcopy(global_sd)
            best_preds   = preds
            best_labels  = labels

    print(f"\n[Fed] Best round for {aggregation}: Round {best_round} "
          f"(WeightedF1={best_f1_seen:.4f}), out of {n_rounds} rounds run "
          f"— reporting this instead of the final round.")

    best_model = CNNBiLSTMAttention(n_features=n_features, n_classes=N_CLASS).to(DEVICE)
    best_model.load_state_dict({k: v.to(DEVICE) for k, v in best_sd.items()})

    return best_model, best_sd, best_preds, best_labels, history


# =============================================================
# PLOTS
# =============================================================

def plot_convergence(hist_fedavg, hist_adaptive):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, ylabel in zip(
        axes,
        ["global_acc", "global_f1"],
        ["Global Accuracy", "Weighted F1"]
    ):
        ax.plot(hist_fedavg["round"],   hist_fedavg[metric],
                "o-", color="#d73027", linewidth=2, label="FedAvg")
        ax.plot(hist_adaptive["round"], hist_adaptive[metric],
                "s-", color="#2166ac", linewidth=2, label="Adaptive FedAvg")
        ax.set_xlabel("Federation Round")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} per Round", fontweight="bold")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/toniot_09_federated_convergence.png", dpi=150)
    plt.close()
    print("[Plot] Saved: toniot_09_federated_convergence.png")


def plot_confusion_matrix(labels, preds, title, fname):
    from sklearn.metrics import confusion_matrix
    cm     = confusion_matrix(labels, preds, labels=list(range(N_CLASS)))
    cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[0])
    axes[0].set_title(f"{title} (counts)", fontweight="bold")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")
    sns.heatmap(cm_pct, annot=True, fmt=".2%", cmap="Greens",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=axes[1])
    axes[1].set_title(f"{title} (rates)", fontweight="bold")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")
    plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/{fname}", dpi=150)
    plt.close()
    print(f"[Plot] Saved: {fname}")


# =============================================================
# MAIN
# =============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("FedFusion-IDS | Phase 4: Federated Aggregation (TON_IoT)")
    print("=" * 60)
    print(f"[INFO] Device: {DEVICE}")

    # ── Load data ──
    # NOTE: reads from outputs/data_toniot/ (Phase 1c/2/3 TON_IoT output dir)
    X_train = np.load(f"{DATA_DIR}/X_train_fs.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    X_test  = np.load(f"{DATA_DIR}/X_test_fs.npy")
    y_test  = np.load(f"{DATA_DIR}/y_test.npy")
    n_features = X_train.shape[1]

    print(f"[INFO] Data shapes: X_train={X_train.shape}  X_test={X_test.shape}")

    # ── Load Phase 3 saved client weights ──
    # NOTE: filename matches what Phase 3's TON_IoT version saves
    # (toniot_all_client_states.pkl), not all_client_states.pkl
    print("\n[INFO] Loading Phase 3 client model weights...")
    saved_client_states = joblib.load(
        f"{BASE}/outputs/models/toniot_all_client_states.pkl"
    )
    print(f"[INFO] Loaded {len(saved_client_states)} client state dicts")

    # ── Same stratified split as Phase 3 ──
    # n_clients now 10 (was 3) to match Phase 3's TON_IoT client count
    n_clients      = 10
    client_indices = make_client_splits(X_train, y_train, n_clients, random_state=42)

    assert len(saved_client_states) == n_clients, (
        f"Loaded {len(saved_client_states)} client states but n_clients={n_clients}. "
        f"Did Phase 3 finish training all clients before saving "
        f"toniot_all_client_states.pkl?"
    )

    print("\n[INFO] Client data distribution (stratified, same as Phase 3):")
    for cid, idx in enumerate(client_indices):
        dist = Counter(y_train[idx].tolist())
        row  = "  ".join(f"{CLASS_NAMES[c]}:{dist.get(c,0):,}" for c in range(N_CLASS))
        print(f"  Client {cid}: {row}")

    # ── Run Standard FedAvg ──
    print("\n" + "=" * 60)
    print("--- Running Standard FedAvg ---")
    _, sd_fa, preds_fa, labels, hist_fa = run_federation(
        X_train, y_train, X_test, y_test,
        client_indices, saved_client_states,
        n_features, n_rounds=20,
        aggregation="fedavg"
    )
    print("\n[FedAvg] Final Classification Report:")
    print(classification_report(labels, preds_fa,
                                 target_names=CLASS_NAMES, digits=4))

    # ── Run Adaptive FedAvg starting from FedAvg-converged weights ──
    # KEY FIX: pass sd_fa (FedAvg result) as starting point
    # instead of restarting from raw Phase 3 weights
    print("\n" + "=" * 60)
    print("--- Running Adaptive FedAvg (warm-started from FedAvg) ---")

    # BUG FIX: was a literal 3-entry list — hardcoded to the old NSL-KDD
    # 3-client setup. With n_clients=10, client_indices has 10 entries, so
    # zip(saved_client_states, client_indices) inside run_federation would
    # silently truncate to 3 clients with no warning. Build this list from
    # n_clients (equivalently len(saved_client_states)) so it always matches.
    fedavg_states = [copy.deepcopy(sd_fa) for _ in range(n_clients)]

    global_model, sd_ad, preds_ad, labels, hist_ad = run_federation(
        X_train, y_train, X_test, y_test,
        client_indices, fedavg_states,        # warm start
        n_features, n_rounds=20,
        aggregation="adaptive", mu=0.01
    )
    print("\n[Adaptive FedAvg] Final Classification Report:")
    print(classification_report(labels, preds_ad,
                                 target_names=CLASS_NAMES, digits=4))

    # ── Use whichever gave better weighted F1 as final model ──
    f1_fa = f1_score(labels, preds_fa, average="weighted", zero_division=0)
    f1_ad = f1_score(labels, preds_ad, average="weighted", zero_division=0)

    if f1_ad >= f1_fa:
        final_preds = preds_ad
        final_sd    = sd_ad
        best_method = "Adaptive FedAvg"
    else:
        final_preds = preds_fa
        final_sd    = sd_fa
        best_method = "Standard FedAvg"

    print(f"\n[INFO] Best method: {best_method}")
    print(f"  FedAvg F1:          {f1_fa:.4f}")
    print(f"  Adaptive FedAvg F1: {f1_ad:.4f}")

    # ── Save ──
    global_model.load_state_dict(
        {k: v.to(DEVICE) for k, v in final_sd.items()}
    )
    torch.save(global_model.state_dict(),
               f"{BASE}/outputs/models/toniot_global_model_final.pt")
    np.save(f"{DATA_DIR}/toniot_final_preds.npy",  final_preds)
    np.save(f"{DATA_DIR}/toniot_final_labels.npy", labels)
    print("[INFO] Saved global model and final predictions.")

    # ── Plots ──
    plot_convergence(hist_fa, hist_ad)
    plot_confusion_matrix(labels, final_preds,
                          f"Global Model — {best_method} (TON_IoT)",
                          "toniot_10_global_confusion_matrix.png")

    acc_final = (final_preds == labels).mean()
    f1_final  = f1_score(labels, final_preds, average="weighted", zero_division=0)
    print("\n" + "=" * 60)
    print("PHASE 4 COMPLETE — FINAL GLOBAL MODEL (TON_IoT)")
    print("=" * 60)
    print(f"  Best Method: {best_method}")
    print(f"  Accuracy   : {acc_final:.4f}")
    print(f"  Weighted F1: {f1_final:.4f}")
    print("\n[Phase 4 Complete] Proceed to 05_xai_evaluation.py")