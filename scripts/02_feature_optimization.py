"""
FedFusion-IDS: Phase 2 — Multi-Objective Feature Optimization
==============================================================
Method : NSGA-II (Non-dominated Sorting Genetic Algorithm II)
         + SHAP (SHapley Additive exPlanations) filter
Purpose: Select an optimal feature subset that simultaneously maximises
         classification accuracy and minimises feature count (two conflicting
         objectives) — producing a Pareto-optimal front.

GPU NOTE:
  GPU acceleration comes from XGBoost's `tree_method="hist", device="cuda"`.
  XGBoost accepts plain NumPy (host) arrays and moves them to GPU internally
  for training/inference — you do NOT need CuPy arrays for that.
  Using `cupy as np` here breaks sklearn's cross_val_score/StratifiedKFold,
  shap.TreeExplainer, and matplotlib, none of which accept CuPy arrays.
  So we use real NumPy throughout and let XGBoost do the GPU work.

WHY NSGA-II?
  Classical single-objective feature selection (e.g. RFE, mutual info filter)
  optimises only one criterion. In IDS, we need BOTH high detection rate AND
  low computational overhead (for real-time edge deployment in federated nodes).
  NSGA-II is the gold-standard multi-objective EA that maintains population
  diversity via crowding distance, avoids premature convergence, and returns a
  Pareto front letting the researcher choose the best accuracy/size trade-off.

WHY SHAP?
  After NSGA-II selects the subset, SHAP provides game-theoretic attribution
  values that tell the panel EXACTLY which features drive each prediction —
  essential for explainable IDS. SHAP values also act as a secondary filter:
  features with near-zero global SHAP are pruned even if NSGA-II kept them.

References:
  Deb et al. (2002) "A fast and elitist multiobjective genetic algorithm: NSGA-II"
  Lundberg & Lee (2017) "A unified approach to interpreting model predictions"
"""

import os, warnings, joblib, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import shap

warnings.filterwarnings("ignore")
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/data_toniot",    exist_ok=True)

# ─────────────────────────────────────────────
# NSGA-II IMPLEMENTATION
# ─────────────────────────────────────────────

class Individual:
    """Binary chromosome = feature mask."""
    def __init__(self, n_features, mask=None):
        self.n = n_features
        self.mask = mask if mask is not None else (np.random.rand(n_features) > 0.5)
        self.objectives = None   # [−accuracy, feature_count]
        self.rank       = None
        self.crowding   = 0.0

    def clone(self):
        return Individual(self.n, self.mask.copy())


def evaluate(individual, X, y, clf, cv=3):
    """Evaluate two objectives on the selected feature subset."""
    idx = np.where(individual.mask)[0]
    if len(idx) == 0:
        individual.objectives = [0.0, individual.n]   # penalise empty set
        return
    Xs = X[:, idx]

    acc = cross_val_score(clf, Xs, y, cv=cv, scoring="f1_weighted",
                          n_jobs=-1).mean()   # clf has n_jobs=1, so this parallelizes folds without oversubscribing cores
    individual.objectives = [-acc, len(idx)]   # minimise both → maximise acc, minimise size


def fast_non_dominated_sort(population):
    """
    NSGA-II fast non-dominated sort.
    Returns list of fronts (each front is a list of Individual).
    """
    n = len(population)
    domination_count = [0] * n
    dominated_by     = [[] for _ in range(n)]
    fronts = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            oi, oj = population[i].objectives, population[j].objectives
            # i dominates j if i is no worse on all objectives and better on at least one
            if all(a <= b for a, b in zip(oi, oj)) and any(a < b for a, b in zip(oi, oj)):
                dominated_by[i].append(j)
            elif all(a <= b for a, b in zip(oj, oi)) and any(a < b for a, b in zip(oj, oi)):
                domination_count[i] += 1
        if domination_count[i] == 0:
            population[i].rank = 0
            fronts[0].append(i)

    current_front = 0
    while fronts[current_front]:
        next_front = []
        for i in fronts[current_front]:
            for j in dominated_by[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    population[j].rank = current_front + 1
                    next_front.append(j)
        current_front += 1
        fronts.append(next_front)
    return fronts[:-1]   # trim empty last front


def crowding_distance(front, population):
    """Assign crowding distance to individuals in a front."""
    if len(front) <= 2:
        for i in front:
            population[i].crowding = float("inf")
        return
    n_obj = len(population[front[0]].objectives)
    for i in front:
        population[i].crowding = 0.0
    for m in range(n_obj):
        sorted_f = sorted(front, key=lambda i: population[i].objectives[m])
        population[sorted_f[0]].crowding  = float("inf")
        population[sorted_f[-1]].crowding = float("inf")
        obj_range = (population[sorted_f[-1]].objectives[m] -
                     population[sorted_f[0]].objectives[m]) or 1e-9
        for k in range(1, len(sorted_f) - 1):
            population[sorted_f[k]].crowding += (
                population[sorted_f[k+1]].objectives[m] -
                population[sorted_f[k-1]].objectives[m]
            ) / obj_range


def tournament_select(population):
    """Binary tournament selection (rank + crowding)."""
    i, j = np.random.choice(len(population), 2, replace=False)
    a, b  = population[i], population[j]
    if a.rank < b.rank or (a.rank == b.rank and a.crowding > b.crowding):
        return a
    return b


def crossover_mutate(p1, p2, mut_rate=0.05):
    """Single-point crossover + bit-flip mutation."""
    pt   = np.random.randint(1, p1.n)
    mask = np.concatenate([p1.mask[:pt], p2.mask[pt:]])
    flip = np.random.rand(p1.n) < mut_rate
    mask = mask ^ flip
    return Individual(p1.n, mask)


def nsga2_feature_selection(X, y, n_features,
                             pop_size=40, n_generations=20,
                             clf=None, cv=3):
    """
    Run NSGA-II and return (pareto_front_individuals, history).
    pop_size & n_generations are kept small for demo speed;
    use 100 / 50 for production runs.
    """
    if clf is None:
        # NOTE: this classifier is fit thousands of times inside the NSGA-II
        # loop (pop_size * n_generations * cv folds), each on a small
        # subsampled slice of data. It only needs to rank individuals
        # relative to each other, not be the final production model, so we
        # use a much lighter config here (100 trees / depth 6 instead of
        # 300 / depth 8) to keep the search tractable.
        # n_jobs=1 is deliberate: cross_val_score below parallelizes across
        # CV folds with n_jobs=-1, so if the classifier ALSO grabs all cores
        # per fold you get oversubscription (many more threads than cores),
        # which causes severe CPU thrashing and can be several times slower
        # than single-threaded fits running in parallel folds.
        clf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.15,
                             subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", device="cpu", n_jobs=1,
                             eval_metric="mlogloss", random_state=42)

    print(f"[NSGA-II] pop={pop_size}, gens={n_generations}, features={n_features}", flush=True)
    print(f"[NSGA-II] Estimated fits: ~{(pop_size + n_generations*pop_size) * cv} "
          f"(pop_size * (1+n_generations) * cv folds) — this can take a while.", flush=True)

    # Initialise population
    t_start = time.time()
    population = [Individual(n_features) for _ in range(pop_size)]
    for i, ind in enumerate(population):
        evaluate(ind, X, y, clf, cv)
        if (i + 1) % 10 == 0 or (i + 1) == pop_size:
            print(f"  [Init] evaluated {i+1}/{pop_size} individuals "
                  f"({time.time()-t_start:.1f}s elapsed)", flush=True)
    fronts = fast_non_dominated_sort(population)
    for front in fronts:
      crowding_distance(front, population)

    history = []   # track best F1 per generation

    for gen in range(n_generations):
        gen_start = time.time()
        # Offspring via tournament → crossover → mutate
        offspring = []
        while len(offspring) < pop_size:
            p1 = tournament_select(population)
            p2 = tournament_select(population)
            child = crossover_mutate(p1, p2)
            evaluate(child, X, y, clf, cv)
            offspring.append(child)

        # Combine + sort
        combined = population + offspring
        fronts   = fast_non_dominated_sort(combined)
        for front in fronts:
            crowding_distance(front, combined)

        # Select next generation
        new_pop, count = [], 0
        for front in fronts:
            if count + len(front) <= pop_size:
                new_pop += [combined[i] for i in front]
                count += len(front)
            else:
                remaining = pop_size - count
                sorted_front = sorted(front,
                    key=lambda i: combined[i].crowding, reverse=True)
                new_pop += [combined[i] for i in sorted_front[:remaining]]
                break
        population = new_pop

        # Track best F1 (negate back to positive)
        best_f1 = max(-ind.objectives[0] for ind in population)
        history.append(best_f1)
        gen_time = time.time() - gen_start
        remaining = n_generations - (gen + 1)
        eta_min = (gen_time * remaining) / 60
        print(f"  Gen {gen+1:02d}/{n_generations} | best_F1={best_f1:.4f} "
              f"| avg_features={np.mean([ind.objectives[1] for ind in population]):.1f} "
              f"| {gen_time:.1f}s/gen | ETA {eta_min:.1f} min", flush=True)

    # Return Pareto front (rank-0) individuals
    final_fronts = fast_non_dominated_sort(population)
    pareto       = [population[i] for i in final_fronts[0]]
    return pareto, history


def mean_abs_shap_by_feature(shap_values, n_features):
    """
    Compute mean |SHAP| per feature, robust to SHAP output layout.

    Different SHAP/XGBoost version combos return shap_values in different
    shapes for multiclass models:
      - list of length n_classes, each (n_samples, n_features)   [older SHAP]
      - single ndarray (n_samples, n_features, n_classes)        [newer SHAP]
      - single ndarray (n_samples, n_features)                   [binary/no class axis]
    Blindly averaging over fixed axes (e.g. axis=(0,1)) silently collapses
    the WRONG axis if the layout doesn't match assumptions, which quietly
    truncates the result to len(n_classes) instead of len(n_features) —
    exactly the bug that produced only 5 values for 19 selected features.
    This instead finds whichever axis actually has size == n_features and
    averages over all the other axes.
    """
    arr = np.array(shap_values)

    if arr.ndim == 2:
        # (n_samples, n_features) — no class axis
        if arr.shape[1] != n_features:
            raise ValueError(f"shap_values shape {arr.shape} has no axis "
                              f"matching n_features={n_features}")
        return np.mean(np.abs(arr), axis=0)

    # Find the axis matching n_features. Prefer the rightmost match, since
    # in both known 3D layouts the true feature axis is the rightmost axis
    # that matches (last axis for old list-based layout, middle axis for
    # newer (samples, features, classes) layout — either way "rightmost
    # matching size" picks correctly as long as n_classes != n_features).
    candidates = [ax for ax, size in enumerate(arr.shape) if size == n_features]
    if not candidates:
        raise ValueError(f"shap_values shape {arr.shape} has no axis "
                          f"matching n_features={n_features}. Inspect "
                          f"shap_values manually before proceeding.")
    feat_axis = candidates[-1]
    other_axes = tuple(ax for ax in range(arr.ndim) if ax != feat_axis)
    return np.mean(np.abs(arr), axis=other_axes)


# ─────────────────────────────────────────────
# SHAP-BASED SECONDARY FILTER
# ─────────────────────────────────────────────

def shap_filter(X_train, y_train, feature_cols, mask, top_k=20):
    """
    Fit an XGB model on NSGA-II selected features.
    Compute SHAP values, keep top_k by mean |SHAP|.
    Returns refined mask and SHAP values for plotting.
    """
    idx = np.where(mask)[0]
    Xs  = X_train[:, idx]

    # Sub-sample for speed (SHAP can be slow on large N)
    n_sample = min(5000, len(Xs))
    sample_idx = np.random.choice(len(Xs), n_sample, replace=False)
    Xs_s = Xs[sample_idx]
    ys_s = y_train[sample_idx]

    clf = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                         subsample=0.8, colsample_bytree=0.8,
                         tree_method="hist", device="cpu", n_jobs=-1,
                         eval_metric="mlogloss", random_state=42)
    clf.fit(Xs_s, ys_s)

    explainer   = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(Xs_s)   # list[n_classes][n_samples, n_features]

    # Mean absolute SHAP across all classes, robust to output layout
    mean_shap = mean_abs_shap_by_feature(shap_values, n_features=Xs_s.shape[1])

    # Rank and keep top_k
    ranked  = np.argsort(mean_shap)[::-1]
    keep_in_subset = ranked[:top_k]
    keep_global    = idx[keep_in_subset]

    refined_mask = np.zeros(len(feature_cols), dtype=bool)
    refined_mask[keep_global] = True

    selected_names = [feature_cols[i] for i in keep_global]
    shap_importance = dict(zip(selected_names, mean_shap[keep_in_subset]))
    return refined_mask, shap_importance, shap_values, Xs_s


# ─────────────────────────────────────────────
# VISUALISATIONS
# ─────────────────────────────────────────────

def plot_pareto_front(pareto, history):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Pareto front scatter
    ax = axes[0]
    accs  = [-ind.objectives[0] for ind in pareto]
    sizes = [ind.objectives[1]  for ind in pareto]
    sc = ax.scatter(sizes, accs, c=accs, cmap="viridis", s=80, edgecolors="k", linewidths=0.5)
    plt.colorbar(sc, ax=ax, label="Weighted F1")
    ax.set_xlabel("Number of Features Selected")
    ax.set_ylabel("Weighted F1 Score")
    ax.set_title("NSGA-II Pareto Front\n(Accuracy vs. Feature Count)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines[["top","right"]].set_visible(False)

    # Convergence
    ax2 = axes[1]
    ax2.plot(range(1, len(history)+1), history, "o-", color="#2166ac", linewidth=1.5)
    ax2.fill_between(range(1, len(history)+1), history, alpha=0.15, color="#2166ac")
    ax2.set_xlabel("Generation"); ax2.set_ylabel("Best Weighted F1")
    ax2.set_title("NSGA-II Convergence Curve", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.spines[["top","right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig("outputs/figures/toniot_05_pareto_front.png", dpi=150)
    plt.close()
    print("[Plot] Saved: toniot_05_pareto_front.png")


def plot_shap_importance(shap_importance, shap_values=None, Xs_s=None, nsga2_selected=None):
    fig, ax = plt.subplots(figsize=(9, 6))
    names  = list(shap_importance.keys())
    values = list(shap_importance.values())
    order  = np.argsort(values)
    bars = ax.barh([names[i] for i in order], [values[i] for i in order],
                   color="#2166ac", edgecolor="white")
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title("SHAP Feature Importance (Top Features After NSGA-II)",
                 fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("outputs/figures/toniot_06_shap_importance.png", dpi=150)
    plt.close()
    print("[Plot] Saved: toniot_06_shap_importance.png")

    if shap_values is not None and Xs_s is not None and nsga2_selected is not None:
        shap.summary_plot(
            shap_values,
            Xs_s,
            feature_names=nsga2_selected,
            show=False
        )
        plt.savefig("outputs/figures/reviewer_4_shap_importance.png", dpi=150)
        plt.close()
        print("[Plot] Saved: reviewer_4_shap_importance.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("FedFusion-IDS | Phase 2: Feature Optimization (NSGA-II + SHAP)")
    print("=" * 60)

    X_train = np.load("/content/drive/MyDrive/FedFusion/outputs/data_toniot/X_train.npy")
    y_train = np.load("/content/drive/MyDrive/FedFusion/outputs/data_toniot/y_train.npy")
    feature_cols = joblib.load("/content/drive/MyDrive/FedFusion/outputs/data_toniot/feature_cols.pkl")

    # Sub-sample for NSGA-II speed (use full set in final experiments)
    N_SAMPLE = min(25000, len(X_train))
    idx_s = np.random.choice(len(X_train), N_SAMPLE, replace=False)
    Xs, ys = X_train[idx_s], y_train[idx_s]

    n_features = Xs.shape[1]

    # ── NSGA-II ──
    # Start here to confirm the pipeline runs end-to-end and check timing
    # from the printed ETA. Once you've confirmed it works and know how long
    # a generation takes on your machine, scale pop_size/n_generations up
    # (e.g. 60/30, then 100/50) for the final paper results.
    pareto, history = nsga2_feature_selection(
        Xs, ys, n_features,
        pop_size=30,
        n_generations=15,
        cv=3
    )

    # Choose best individual from Pareto front (highest F1)
    best_ind = max(pareto, key=lambda x: -x.objectives[0])
    n_selected = int(best_ind.objectives[1])
    print(f"\n[NSGA-II] Best individual: F1={-best_ind.objectives[0]:.4f}, "
          f"features={n_selected}")

    plot_pareto_front(pareto, history)

    # ── SHAP refinement (ranking only — no further pruning) ──
    print("\n[SHAP] Computing SHAP values on NSGA-II selected subset...")

    # Use NSGA-II mask directly — SHAP is for ranking + visualization only
    nsga2_mask = best_ind.mask.copy()
    nsga2_selected = [feature_cols[i] for i in np.where(nsga2_mask)[0]]
    print(f"[NSGA-II] Selected {len(nsga2_selected)} features — keeping all for model training")

    # ── Fit XGB on NSGA-II subset for SHAP computation ──
    idx = np.where(nsga2_mask)[0]
    n_sample = min(15000, len(X_train))
    sample_idx = np.random.choice(len(X_train), n_sample, replace=False)
    Xs_s = X_train[sample_idx][:, idx]
    ys_s = y_train[sample_idx]

    clf_shap = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8,
                              tree_method="hist", device="cuda",
                              eval_metric="mlogloss", random_state=42)
    clf_shap.fit(Xs_s, ys_s)

    explainer   = shap.TreeExplainer(clf_shap)
    shap_values = explainer.shap_values(Xs_s)
    mean_shap   = mean_abs_shap_by_feature(shap_values, n_features=len(nsga2_selected))
    assert len(mean_shap) == len(nsga2_selected), (
        f"mean_shap length {len(mean_shap)} != number of selected features "
        f"{len(nsga2_selected)} — SHAP output layout wasn't parsed correctly.")

    # Build importance dict using ALL NSGA-II features (no cutoff)
    # mean_shap shape = (n_selected_features,) matching nsga2_selected 1:1
    shap_importance = dict(zip(nsga2_selected, mean_shap))

    print(f"[SHAP] Feature importance ranking (all {len(shap_importance)} NSGA-II features):")
    ranked_items = sorted(shap_importance.items(), key=lambda x: x[1], reverse=True)
    for fname, fval in ranked_items:
      print(f"  • {fname:<35}  SHAP={fval:.4f}")

    print(f"Total features in importance dict: {len(shap_importance)}")

    # Plot
    plot_shap_importance(shap_importance, shap_values, Xs_s, nsga2_selected)

    # Save — use NSGA-II mask (not SHAP-pruned)
    joblib.dump(nsga2_mask,        "/content/drive/MyDrive/FedFusion/outputs/data_toniot/feature_mask.pkl")
    joblib.dump(nsga2_selected,    "/content/drive/MyDrive/FedFusion/outputs/data_toniot/selected_features.pkl")
    np.save("/content/drive/MyDrive/FedFusion/outputs/data_toniot/X_train_fs.npy", X_train[:, nsga2_mask])
    np.save("/content/drive/MyDrive/FedFusion/outputs/data_toniot/X_test_fs.npy",
            np.load("/content/drive/MyDrive/FedFusion/outputs/data_toniot/X_test.npy")[:, nsga2_mask])

    print(f"\n[DONE] Feature-selected data saved.")
    print(f"  X_train_fs: {X_train[:, nsga2_mask].shape}")
    print(f"Features retained: {len(nsga2_selected)} (from {len(feature_cols)} original)")
    print(f"  Dimensionality reduction: {(1 - len(nsga2_selected)/len(feature_cols))*100:.1f}%")
    print("\n[Phase 2 Complete] Proceed to 03_local_model.py")