import os
import tempfile

import numpy as np
import torch
from sklearn.metrics import (
    classification_report, f1_score, accuracy_score,
    confusion_matrix, roc_auc_score, average_precision_score,
    precision_score, recall_score
)
from torch.utils.data import WeightedRandomSampler

def resolve_paths_train(config):
    return config["data"]["processed_data"], config["data"]["checkpoints"]


def compute_class_weights(dataset, num_classes, device):
    labels = dataset.get_labels()
    class_counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    total = len(labels)

    weights = total / (num_classes * class_counts)
    weights_tensor = torch.tensor(weights, dtype=torch.float32).to(device)

    print(f"    Class counts: {dict(enumerate(class_counts.astype(int)))}")
    print(f"    Class weights: {dict(enumerate(weights.round(2)))}")

    return weights_tensor

def print_comprehensive_metrics(y_true, y_pred, y_probs, target_names=None):
    # Handle empty or mismatched arrays
    if len(y_true) == 0 or len(y_pred) == 0 or len(y_probs) == 0:
        print("\nWarning: Empty evaluation set, skipping comprehensive metrics")
        return {
            "sensitivity": 0.0,
            "specificity": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "roc_auc": 0.0,
            "pr_auc": 0.0
        }
    
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(f"                 Predicted")
    print(f"                 Neg    Pos")
    print(f"  Actual  Neg  [{cm[0,0]:6d}  {cm[0,1]:6d}]")
    print(f"          Pos  [{cm[1,0]:6d}  {cm[1,1]:6d}]")

    print("Per class metrics:")
    precision = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_arr = recall_score(y_true, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

    if target_names is None:
        target_names = ["class 0", "class 1"]

    for i, name in enumerate(target_names):
        print(f"  {name:12s}: Precision={precision[i]:.4f}, Recall={recall_arr[i]:.4f}, F1={f1[i]:.4f}")

    roc_auc = 0.0
    pr_auc = 0.0
    try:
        roc_auc = roc_auc_score(y_true, y_probs)
        pr_auc = average_precision_score(y_true, y_probs)
        print("\nArea Under Curve Metrics:")
        print(f"  ROC-AUC:  {roc_auc:.4f}")
        print(f"  PR-AUC:   {pr_auc:.4f}")
    except ValueError as e:
        print(f"\nWarning: Could not compute AUC metrics: {e}")

    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    print("\nAdditional Metrics:")
    print(f"  Specificity (TNR): {specificity:.4f}")
    print(f"  Sensitivity (TPR): {sensitivity:.4f}")
    print(f"  Accuracy:          {accuracy_score(y_true, y_pred):.4f}")
    
    return {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc)
    }

def cost_aware_threshold_search(all_probs, all_labels, fn_cost=10, fp_cost=1.0):
    thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    best_cost = float('inf')
    best_f1 = 0.0

    for thresh in thresholds:
        preds = (all_probs >= thresh).astype(int)

        fp = np.sum((all_labels == 0) & (preds == 1))
        fn = np.sum((all_labels == 1) & (preds == 0))

        total_cost = fn * fn_cost + fp * fp_cost
        f1 = f1_score(all_labels, preds, average='macro', zero_division=0)

        if total_cost < best_cost or (total_cost == best_cost) and f1 > best_f1:
            best_cost = total_cost
            best_f1 = f1
            best_threshold = thresh

    return best_threshold, best_cost, best_f1

@torch.no_grad()
def evaluate_with_threshold_search(model, loader, criterion, device, num_classes=2,
                                   fn_cost=None, fp_cost=None):
    model.eval()
    all_probs, all_labels = [], []
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        loss = criterion(logits, batch.y.squeeze())
        total_loss += loss.item()
        n_batches += 1

        probs = torch.softmax(logits, dim=-1)[:,1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(batch.y.squeeze().cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Handle empty evaluation set
    if len(all_probs) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.array([]), np.array([]), 0.5, np.array([])

    if fn_cost is not None and fp_cost is not None:
        best_threshold, total_cost, best_f1 = cost_aware_threshold_search(
            all_probs, all_labels, fn_cost, fp_cost
        )
    else:
        # F1-macro optimization
        thresholds = np.linspace(0.01, 0.99, 99)
        best_threshold = 0.5
        best_f1 = 0.0

        for thresh in thresholds:
            preds = (all_probs >= thresh).astype(int)
            f1 = f1_score(all_labels, preds, average='macro', zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = thresh

    preds = (all_probs >= best_threshold).astype(int)

    avg_loss = total_loss / max(n_batches, 1)
    # Prevent NaN from zero_division in metrics
    if len(all_labels) == 0:
        acc = np.nan
        f1_macro = np.nan
        f1_weighted = np.nan
    else:
        acc = accuracy_score(all_labels, preds)
        f1_macro = f1_score(all_labels, preds, average="macro", zero_division=0)
        f1_weighted = f1_score(all_labels, preds, average="weighted", zero_division=0)

    return avg_loss, acc, f1_macro, f1_weighted, preds, all_labels, best_threshold, all_probs

@torch.no_grad()
def evaluate_with_fixed_threshold(model, loader, criterion, device, threshold,
                                  temperature=1.0):

    model.eval()
    all_probs, all_labels = [], []
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        loss = criterion(logits, batch.y.squeeze())
        total_loss += loss.item()
        n_batches += 1

        scaled_logits = logits / temperature
        probs = torch.softmax(scaled_logits, dim=-1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(batch.y.squeeze().cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Handle empty evaluation set
    if len(all_probs) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.array([]), np.array([]), np.array([])

    preds = (all_probs >= threshold).astype(int)

    avg_loss = total_loss / max(n_batches, 1)
    acc = accuracy_score(all_labels, preds)
    f1_macro = f1_score(all_labels, preds, average="macro", zero_division=0)
    f1_weighted = f1_score(all_labels, preds, average="weighted", zero_division=0)

    return avg_loss, acc, f1_macro, f1_weighted, preds, all_labels, all_probs

def make_weighted_sampler(dataset):
    """Buduje WeightedRandomSampler — oversampling klasy mniejszościowej."""
    labels = dataset.get_labels()
    class_counts = np.bincount(labels)

    # Waga per-sample = 1 / count klasy danej próbki
    sample_weights = [1.0 / class_counts[l] for l in labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True,
    )
    return sampler


def evaluate(model, loader, criterion, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        batch = batch.to(device)
        logits = model(batch)
        loss = criterion(logits, batch.y.squeeze())
        total_loss += loss.item()
        n_batches += 1
        all_preds.extend(logits.argmax(dim=-1).cpu().numpy())
        all_labels.extend(batch.y.squeeze().cpu().numpy())

    avg_loss = total_loss / max(n_batches, 1)
    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    return avg_loss, acc, f1_macro, f1_weighted, np.array(all_preds), np.array(all_labels)

def build_save_state(epoch, model, optimizer, scheduler, best_val_f1, history):
    """Buduje dict do checkpoint."""
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_f1": best_val_f1,
        "history": history,
    }

def atomic_save(state, filepath):
    dirpath = os.path.dirname(filepath) or "."
    os.makedirs(dirpath, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=dirpath, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(state, f)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

def print_comparison_table(results):
    """Print a side-by-side comparison table of all architectures."""
    print("\n" + "#" * 100)
    print("#  ARCHITECTURE COMPARISON")
    print("#" * 100)

    header = (f"{'Architecture':<14} | {'Params':>10} | {'Test Acc':>8} | {'F1 macro':>8} | "
              f"{'F1 wght':>7} | {'Sensitivity':>11} | {'Specificity':>11} | "
              f"{'TP':>5} | {'FP':>5} | {'FN':>5} | {'TN':>6} | {'Threshold':>9}")
    print(header)
    print("-" * len(header))

    for r in results:
        print(f"{r['arch']:<14} | {r['params']:>10,} | {r['test_acc']:>7.2%} | {r['f1_macro']:>8.4f} | "
              f"{r['f1_weighted']:>7.4f} | {r['sensitivity']:>11.4f} | {r['specificity']:>11.4f} | "
              f"{r['tp']:>5} | {r['fp']:>5} | {r['fn']:>5} | {r['tn']:>6} | {r['threshold']:>9.4f}")

    print()

    # Highlight best
    if results:
        best_f1 = max(results, key=lambda x: x["f1_macro"])
        best_sens = max(results, key=lambda x: x["sensitivity"])
        print(f"  Best F1 macro:    {best_f1['arch']} ({best_f1['f1_macro']:.4f})")
        print(f"  Best Sensitivity: {best_sens['arch']} ({best_sens['sensitivity']:.4f})")

    print("#" * 100 + "\n")


def print_multi_seed_summary(multi_seed_results):
    """Print mean ± std summary across seeds for each architecture."""
    print("\n" + "#" * 100)
    print("#  MULTI-SEED RESULTS (mean ± std)")
    print("#" * 100)

    metrics = ["f1_macro", "test_acc", "roc_auc", "pr_auc", "sensitivity", "specificity", "threshold"]

    header = f"{'Architecture':<14} | {'Seeds':>5}"
    for m in metrics:
        header += f" | {m:>16}"
    print(header)
    print("-" * len(header))

    for arch, runs in multi_seed_results.items():
        n = len(runs)
        row = f"{arch:<14} | {n:>5}"
        for m in metrics:
            vals = [r[m] for r in runs]
            mean_v = np.mean(vals)
            std_v = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
            row += f" | {mean_v:>7.4f}±{std_v:<6.4f}"
        print(row)

    print("#" * 100 + "\n")
