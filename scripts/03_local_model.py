"""
FedFusion-IDS: Phase 3 — Local CNN-BiLSTM-Attention (TON_IoT version)
=======================================================================
Dataset : TON_IoT (mapped to same 5 families as NSL-KDD for comparability:
          Normal, DoS, Probe, R2L, U2R — see Phase 1c TONIOT_ATTACK_MAP)

Changes vs. the NSL-KDD version of this script:
  1. Data loaded from outputs/data_toniot/ (Phase 1c + Phase 2 output dir),
     not outputs/data/ — this was the only functional bug in the original
     TON_IoT run of this file.
  2. Everything else (N_CLASS=5, CLASS_NAMES, R2L/U2R class-weight boosting,
     model architecture, client split, early stopping) is unchanged, since
     Phase 1c maps TON_IoT's 9 attack types down to the same 5 families.

Fixes carried over from the NSL-KDD version:
  1. Proportional stratified split (not equal count)
  2. Dropout increased to 0.45 (reduces overfitting)
  3. Early stopping with patience=10
  4. Google Drive paths throughout
"""
import os, warnings, joblib, time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Only relevant on CPU-only builds; harmless no-op once CUDA is available.
if not torch.cuda.is_available():
    torch.set_num_threads(os.cpu_count())
    print(f"[INFO] No GPU detected — using {torch.get_num_threads()} CPU threads")

BASE = "/content/drive/MyDrive/FedFusion"
DATA_DIR = f"{BASE}/outputs/data_toniot"   # <-- was outputs/data (NSL-KDD dir); TON_IoT lives here
os.makedirs(f"{BASE}/outputs/figures", exist_ok=True)
os.makedirs(f"{BASE}/outputs/models",  exist_ok=True)

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class scheme now loaded from Phase 1c's saved encoding (native TON_IoT
# attack types) instead of hardcoding NSL-KDD's 5-family scheme — the old
# 5-class mapping merged 5 unrelated attacks into one incoherent "R2L"
# label and the model could not learn it (see diagnostic results).
CLASS_NAMES = joblib.load(f"{DATA_DIR}/class_names.pkl")
N_CLASS     = len(CLASS_NAMES)
print(f"[INFO] Loaded {N_CLASS} native TON_IoT classes: {CLASS_NAMES}")


# =============================================================
# SELF-ATTENTION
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
        context = torch.bmm(weights, V)
        return self.out(context), weights


# =============================================================
# CNN-BiLSTM-ATTENTION MODEL
# dropout=0.45 (reduces overfitting)
# =============================================================
class CNNBiLSTMAttention(nn.Module):
    def __init__(self, n_features, n_classes=5,
                 conv_ch1=32, conv_ch2=64,
                 lstm_hidden=128, lstm_layers=2, dropout=0.45):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(1, conv_ch1, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_ch1),
            nn.ReLU(),
            nn.MaxPool1d(2, 2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(conv_ch1, conv_ch2, kernel_size=3, padding=1),
            nn.BatchNorm1d(conv_ch2),
            nn.ReLU(),
            nn.MaxPool1d(2, 2)
        )
        self.bilstm = nn.LSTM(
            conv_ch2, lstm_hidden, lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )
        d_model        = lstm_hidden * 2
        self.attention = SelfAttention(d_model)
        self.dropout   = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        x               = x.unsqueeze(1)
        x               = self.conv2(self.conv1(x))
        x               = x.permute(0, 2, 1)
        lstm_out, _     = self.bilstm(x)
        attn_out, w     = self.attention(lstm_out)
        pooled          = attn_out.mean(dim=1)
        out             = self.fc(self.dropout(pooled))
        return out, w


# =============================================================
# CLIENT SPLIT
# Proportional stratified split — each client gets ~1/n_clients
# of each class, preserving natural class frequency ratio.
# =============================================================
def make_client_splits(X_train, y_train, n_clients=3, random_state=42):
    """
    Proportional stratified split.
    Each client gets ~1/n_clients of each class,
    preserving the natural class frequency ratio.
    This prevents the model from treating rare classes (R2L/U2R) as
    equally likely as Normal, which causes poor calibration on the
    real (imbalanced) test set.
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
# TRAINING UTILITIES
# =============================================================
def compute_class_weights(y):
    """
    Inverse-frequency class weighting, generalized to any class scheme.

    The previous version hardcoded manual boosts for indices 3 and 4
    (R2L x2.5, U2R x3.0) — this assumed NSL-KDD's specific 5-class
    scheme where those indices meant something. With native TON_IoT
    attack-type labels, class indices don't map to those concepts, so
    this now uses plain inverse-frequency weighting for all classes.
    If certain classes still underperform after training, revisit this
    with per-class boosts keyed by CLASS_NAMES (not raw indices) once
    you know which specific attack types need it.
    """
    counts  = np.bincount(y, minlength=N_CLASS).astype(float)
    counts  = np.where(counts == 0, 1, counts)
    weights = 1.0 / counts
    weights = weights / weights.sum() * N_CLASS

    print(f"  [Weights] " + "  ".join(
        f"{name}={w:.3f}" for name, w in zip(CLASS_NAMES, weights)))
    return torch.FloatTensor(weights).to(DEVICE)


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for Xb, yb in loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        out, _ = model(Xb)
        loss   = criterion(out, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(yb)
        correct    += (out.argmax(1) == yb).sum().item()
        total      += len(yb)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_model(model, loader):
    model.eval()
    preds, labels = [], []
    for Xb, yb in loader:
        out, _ = model(Xb.to(DEVICE))
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(yb.numpy())
    return np.array(preds), np.array(labels)


# =============================================================
# PLOTS
# =============================================================
def plot_training_history(history, client_id):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["train_loss"], color="#d73027", linewidth=1.5)
    axes[0].set_title(f"Client {client_id} — Training Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].plot(history["train_acc"], label="Train Acc", color="#4dac26", linewidth=1.5)
    axes[1].plot(history["val_acc"],   label="Val Acc",   color="#2166ac", linewidth=1.5)
    axes[1].set_title(f"Client {client_id} — Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/toniot_07_client{client_id}_training_curve.png", dpi=150)
    plt.close()
    print(f"[Plot] Saved: toniot_07_client{client_id}_training_curve.png")


def plot_confusion_matrix(labels, preds, title, fname):
    cm     = confusion_matrix(labels, preds)
    cm_pct = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm_pct, annot=True, fmt=".2%", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        ax=ax, linewidths=0.5, annot_kws={"size": 10}
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{BASE}/outputs/figures/{fname}", dpi=150)
    plt.close()
    print(f"[Plot] Saved: {fname}")


# =============================================================
# MAIN
# =============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("FedFusion-IDS | Phase 3: Local CNN-BiLSTM-Attention Model (TON_IoT)")
    print("=" * 60)
    print(f"[INFO] Using device: {DEVICE}")

    # ── Load data ──
    # NOTE: reads from outputs/data_toniot/ (Phase 1c + Phase 2 output dir)
    X_train = np.load(f"{DATA_DIR}/X_train_fs.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    X_test  = np.load(f"{DATA_DIR}/X_test_fs.npy")
    y_test  = np.load(f"{DATA_DIR}/y_test.npy")
    print(f"[INFO] Feature-selected shapes: {X_train.shape}, {X_test.shape}")

    # ── Feature count sanity check ──
    if X_train.shape[1] < 10:
        print(f"\n[ERROR] Only {X_train.shape[1]} features found.")
        print("        Delete cached files and rerun Phase 2:")
        print(f"        !rm {DATA_DIR}/X_train_fs.npy")
        print(f"        !rm {DATA_DIR}/X_test_fs.npy")
        exit(1)

    n_features = X_train.shape[1]
    n_clients  = 10   # was 3 — Reviewer 1: "Limited federated scale (3 clients)... Scale experiments with more federated clients"

    # ── Proportional stratified split ──
    print(f"\n[INFO] Creating proportional stratified {n_clients}-client split...")
    client_indices = make_client_splits(X_train, y_train, n_clients)

    print("\n[INFO] Class distribution per client:")
    for cid, idx in enumerate(client_indices):
        dist = Counter(y_train[idx].tolist())
        row  = "  ".join(f"{CLASS_NAMES[c]}:{dist.get(c, 0):,}" for c in range(N_CLASS))
        print(f"  Client {cid}: {row}")

    client_models = []

    # ── Shared initialization for FedAvg ──
    # CRITICAL: FedAvg only works if all clients start from the SAME weights.
    # Without this, each client's model = CNNBiLSTMAttention(...) draws a
    # different random init, trains independently, and Phase 4's parameter
    # averaging destructively collapses (LSTM/attention hidden units have no
    # correspondence across independently-initialized models). Create one
    # canonical init here and load it into every client before training.
    torch.manual_seed(42)
    _init_model = CNNBiLSTMAttention(n_features=n_features, n_classes=N_CLASS).to(DEVICE)
    global_init_state = copy.deepcopy(_init_model.state_dict())
    print(f"\n[INFO] Created shared initial weights (seed=42) for all {n_clients} clients")

    for cid, idx in enumerate(client_indices):
        Xc = X_train[idx]
        yc = y_train[idx]

        print(f"\n{'=' * 50}")
        print(f"Training Client {cid}  |  samples={len(Xc):,}")

        # ── Data loaders ──
        # batch_size raised 256->512: fewer, larger batches reduce Python/
        # dispatch overhead per epoch on CPU (matters more than on GPU).
        train_ds  = TensorDataset(torch.FloatTensor(Xc), torch.LongTensor(yc))
        test_ds   = TensorDataset(torch.FloatTensor(X_test), torch.LongTensor(y_test))
        train_ldr = DataLoader(train_ds, batch_size=512, shuffle=True,  num_workers=0)
        test_ldr  = DataLoader(test_ds,  batch_size=1024, shuffle=False, num_workers=0)

        # ── Model ──
        # Load the SAME shared initial weights for every client (see above)
        # instead of a fresh random init per client.
        model = CNNBiLSTMAttention(n_features=n_features, n_classes=N_CLASS).to(DEVICE)
        model.load_state_dict(copy.deepcopy(global_init_state))
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n[Client {cid}] Model parameters: {n_params:,}")

        # ── Loss / optimiser / scheduler ──
        class_weights = compute_class_weights(yc)
        criterion     = nn.CrossEntropyLoss(weight=class_weights)
        optimizer     = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler     = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

        # ── Training loop with early stopping ──
        # Restored to 30/10 (from the CPU-constrained 18/5) now that GPU
        # training makes the full schedule fast enough to fit your budget.
        history    = {"train_loss": [], "train_acc": [], "val_acc": []}
        best_acc   = 0.0
        patience   = 10
        no_improve = 0
        n_epochs   = 30

        client_start = time.time()
        for epoch in range(1, n_epochs + 1):
            ep_start = time.time()
            tr_loss, tr_acc = train_one_epoch(model, train_ldr, optimizer, criterion)
            preds, labels   = evaluate_model(model, test_ldr)
            val_acc         = (preds == labels).mean()
            scheduler.step()
            ep_time = time.time() - ep_start

            history["train_loss"].append(tr_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(val_acc)

            # Save best checkpoint
            if val_acc > best_acc:
                best_acc   = val_acc
                no_improve = 0
                torch.save(
                    model.state_dict(),
                    f"{BASE}/outputs/models/toniot_client_{cid}_best.pt"
                )
            else:
                no_improve += 1

            print(f"  Epoch {epoch:02d}/{n_epochs} | "
                  f"Loss={tr_loss:.4f} | "
                  f"TrainAcc={tr_acc:.4f} | "
                  f"ValAcc={val_acc:.4f} | "
                  f"{ep_time:.1f}s/epoch", flush=True)

            # Early stopping check
            if no_improve >= patience:
                print(f"  [Early Stop] No improvement for {patience} epochs. "
                      f"Best ValAcc={best_acc:.4f}")
                break

        client_time = time.time() - client_start
        remaining_clients = n_clients - (cid + 1)
        eta_min = (client_time * remaining_clients) / 60
        print(f"  [Client {cid}] Finished in {client_time/60:.1f} min | "
              f"ETA for remaining {remaining_clients} clients: {eta_min:.1f} min", flush=True)

        # ── Load best weights and evaluate ──
        model.load_state_dict(
            torch.load(
                f"{BASE}/outputs/models/toniot_client_{cid}_best.pt",
                map_location=DEVICE
            )
        )
        preds, labels = evaluate_model(model, test_ldr)

        print(f"\n[Client {cid}] Best ValAcc={best_acc:.4f}")
        print(f"\n[Client {cid}] Classification Report:")
        print(classification_report(labels, preds, target_names=CLASS_NAMES, digits=4))

        plot_training_history(history, cid)
        plot_confusion_matrix(
            labels, preds,
            f"Client {cid} Confusion Matrix (TON_IoT)",
            f"toniot_08_client{cid}_confusion.png"
        )

        client_models.append(model)

    # ── Save all client states for Phase 4 ──
    joblib.dump(
        [m.state_dict() for m in client_models],
        f"{BASE}/outputs/models/toniot_all_client_states.pkl"
    )
    joblib.dump(n_features, f"{BASE}/outputs/models/toniot_n_features.pkl")
    print(f"\n[INFO] Saved {len(client_models)} client model states.")
    print("\n[Phase 3 Complete] Proceed to 04_federated_aggregation.py")