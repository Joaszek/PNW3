import os
import json
import time
import random
import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report


from tqdm import tqdm

from src.train.utils import compute_class_weights, evaluate_with_threshold_search, build_save_state, atomic_save, \
    print_comprehensive_metrics, evaluate_with_fixed_threshold
from src.dataset.Elliptic2Dataset import Elliptic2Dataset
from src.models.model import EllipticGNN
from src.models.calibration import fit_temperature
from src.models.losses import FocalLoss
from src.preprocess.preprocess import load_config

def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


ARCH_NAMES = {
    "gatv2": "GATv2",
    "sage": "SAGE",
    "sage_edge": "SAGE+Edge",
    "gin": "GIN"
}

def train_and_evaluate(conv_type, config, device, train_dataset, train_loader,
                       val_loader, test_loader, node_feat_dim, edge_feat_dim, checkpoint_dir):
    arch_name = ARCH_NAMES.get(conv_type, conv_type)
    train_config = config["training"]
    num_of_classes = config["model"]["num_of_classes"]

    arch_ckpt_dir = os.path.join(checkpoint_dir, conv_type)
    best_ckpt_path = os.path.join(arch_ckpt_dir, "best_model.pt")
    last_ckpt_path = os.path.join(arch_ckpt_dir, "last_checkpoint.pt")

    os.makedirs(arch_ckpt_dir, exist_ok=True)
    print(f"#  ARCHITECTURE: {arch_name} ({conv_type})")
    model = EllipticGNN(
        node_feat_dim=node_feat_dim,
        edge_feat_dim=edge_feat_dim,
        hidden_dim=config["model"]["hidden_dim"],
        num_layers=config["model"]["num_layers"],
        heads=config["model"]["heads"],
        edge_proj_dim=config["model"]["edge_proj_dim"],
        num_classes=config["model"]["num_of_classes"],
        dropout=config["model"]["dropout"],
        conv_type=conv_type,
        expansion_node_weight=config["model"].get("expansion_node_weight", 1.0)
    ).to(device)

    use_class_weights = train_config.get("class_weighting", False)
    label_smoothing = train_config.get("label_smoothing", 0.0)

    if use_class_weights:
        print("\n  Focal Loss with class weighting:")
        class_weights = compute_class_weights(train_dataset, num_of_classes, device)
        criterion = FocalLoss(alpha=class_weights, gamma=2.0, label_smoothing=label_smoothing)
    else:
        criterion = FocalLoss(gamma=2.0, label_smoothing=label_smoothing)

    if label_smoothing > 0:
        print(f"Label smoothing: {label_smoothing}")


    warmup_epochs = int(config["training"]["warmup_epochs"])
    base_lr = config["training"]["learning_rate"]
    lr_schedule = config["training"]["lr_schedule"]
    weight_decay = config["training"]["weight_decay"]
    epochs = int(config["training"]["epochs"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=weight_decay
    )

    if lr_schedule == "cosine":
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=1e-6
        )
        plateau_scheduler = None
        print(f"    LR schedule: cosine annealing (T_max={epochs - warmup_epochs})")
    else:
        cosine_scheduler = None
        plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max",
            patience=config["training"]["lr_patience"],
            factor=config["training"]["lr_factor"]
        )
        print(f"    LR schedule: ReduceLROnPlateau (patience={config['training']['lr_patience']})")

    def apply_warmup_lr(epoch):
        if epoch < warmup_epochs:
            warmup_factor = 0.1 +  0.9 * (epoch / warmup_epochs)
            for pg in optimizer.param_groups:
                pg["lr"] = base_lr * warmup_factor

    def step_scheduler(epoch, val_f1_macro):
        if epoch < warmup_epochs:
            pass
        elif cosine_scheduler is not None:
            cosine_scheduler.step()
        else:
            plateau_scheduler.step(val_f1_macro)


    active_scheduler = cosine_scheduler if cosine_scheduler is not None else plateau_scheduler

    start_epoch = 0
    final_epoch = 0
    best_val_f1 = 0.0
    patience_counter = 0
    history = {
        "train_loss": [], "val_loss": [],
        "val_acc": [], "val_f1_macro": [], "val_f1_weighted": []
    }
    cost_matrix = config["training"]["cost_matrix"]
    if cost_matrix:
        fn_cost = cost_matrix.get("fn_cost", 10.0)
        fp_cost = cost_matrix.get("fp_cost", 1.0)
    else:
        fn_cost, fp_cost = None, None

    early_stop_patience = config["training"]["early_stop_patience"]

    training_start = time.time()

    for epoch in range(start_epoch, epochs):
        apply_warmup_lr(epoch)
        model.train()
        final_epoch = epoch
        train_loss_sum, n_batches = 0.0, 0
        for batch in tqdm(train_loader, desc=f"[{arch_name}] Epoch {epoch+1}/{epochs}", leave=False):
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch.y.squeeze())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += loss.item()
            n_batches += 1

        avg_train_loss = train_loss_sum / max(n_batches, 1)


        if np.isnan(avg_train_loss) or np.isinf(avg_train_loss):
            print(f"\n  FATAL: Train loss is {avg_train_loss} at epoch {epoch + 1} [{arch_name}].")
            print("  Model weights are corrupted. Skipping this architecture.")
            return None

        val_loss, val_acc, val_f1_macro, val_f1_weighted, _, _, _, _ = evaluate_with_threshold_search(
            model, val_loader, criterion, device, num_of_classes, fn_cost, fp_cost
        )
        
        # Skip epoch if validation failed (empty val set, etc.)
        if np.isnan(val_loss) or np.isnan(val_f1_macro):
            print(f"\n  WARNING: Validation metrics are NaN at epoch {epoch + 1} [{arch_name}].")
            print("  Skipping scheduler step and history update (possibly empty validation set).")
            continue
        
        step_scheduler(epoch, val_f1_macro)

        current_lr = optimizer.param_groups[0]["lr"]
        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1_macro"].append(val_f1_macro)
        history["val_f1_weighted"].append(val_f1_weighted)


        print(f"{epoch + 1:>6} | {avg_train_loss:>10.4f} | {val_loss:>9.4f} | "
            f"{val_acc:>7.2%} | {val_f1_macro:>8.4f} | {val_f1_weighted:>7.4f} | {current_lr:>10.6f}")

        if val_f1_macro > best_val_f1:
            best_val_f1 = val_f1_macro
            patience_counter = 0
            torch.save(model.state_dict(), best_ckpt_path)
            print(f"  >> New best F1_macro: {val_f1_macro:.4f} — saved best_model.pt")
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            print(f"\n  Early stopping: no improvement for {early_stop_patience} epochs")
            break

        total_time = time.time() - training_start
        print(f"[{arch_name}] Training done in {total_time/60:.1f} min | epochs: {final_epoch+1}/{epochs}")

        state = build_save_state(final_epoch, model, optimizer, active_scheduler, best_val_f1, history)
        state["patience_counter"] = patience_counter
        atomic_save(state, last_ckpt_path)

    history_path = os.path.join(arch_ckpt_dir, "history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    if not os.path.exists(best_ckpt_path):
        print(f"\n[{arch_name}] No best_model.pt found — skipping test eval")
        return None

    print(f"\n[{arch_name}] Final TEST evaluation (best model):")
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device))

    use_calibration = config["training"]["calibration"]
    learned_temp = 1.0
    if use_calibration:
        print(f"\n  [{arch_name}] Fitting temperature scaling on validation set...")
        learned_temp = fit_temperature(model, val_loader, device)

    print(f"\n  [{arch_name}] Finding optimal threshold on validation set...")
    _, val_acc_final, val_f1_final, _, val_preds, val_labels, val_threshold, val_probs = evaluate_with_threshold_search(
        model, val_loader, criterion, device, num_of_classes, fn_cost, fp_cost
    )

    # Handle NaN threshold (e.g., from empty validation set)
    if np.isnan(val_threshold) or np.isnan(val_f1_final):
        print(f"\n  WARNING: [{arch_name}] Validation failed (NaN threshold or F1). Using default threshold 0.5")
        val_threshold = 0.5
        val_f1_final = 0.0
    else:
        print(f"    Val threshold: {val_threshold:.4f} | Val F1_macro: {val_f1_final:.4f}")

    try:
        if len(val_labels) > 0 and len(np.unique(val_labels)) > 1:
            val_roc_auc = roc_auc_score(val_labels, val_probs)
            val_pr_auc = average_precision_score(val_labels, val_probs)
        else:
            val_roc_auc, val_pr_auc = 0.0, 0.0
    except (ValueError, TypeError):
        val_roc_auc, val_pr_auc = 0.0, 0.0

    val_extra = print_comprehensive_metrics(val_labels, val_preds, val_probs, target_names=["Legitimate", "Illicit"])

    print(f"\n  [{arch_name}] Evaluating test set with fixed threshold={val_threshold:.4f} (from val)")
    test_loss, test_acc, test_f1_macro, test_f1_weighted, test_preds, test_labels, test_probs = evaluate_with_fixed_threshold(
        model, test_loader, criterion, device, threshold=val_threshold, temperature=learned_temp
    )

    target_names = ["Licit", "Suspicious", "Illicit"] if num_of_classes == 3 else ["Legitimate", "Illicit"]

    # Standard classification report
    print(f"STANDARD CLASSIFICATION REPORT — {arch_name}")
    print(classification_report(test_labels, test_preds, target_names=target_names, labels=list(range(num_of_classes))))
    print(f"Threshold (from val): {val_threshold:.4f}")
    print(f"Test Loss: {test_loss:.4f} | Accuracy: {test_acc:.2%} | "
          f"F1_macro: {test_f1_macro:.4f} | F1_weighted: {test_f1_weighted:.4f}")

    extra = print_comprehensive_metrics(test_labels, test_preds, test_probs, target_names=target_names)

    try:
        if len(test_labels) > 0 and len(np.unique(test_labels)) > 1:
            roc_auc = roc_auc_score(test_labels, test_probs)
            pr_auc = average_precision_score(test_labels, test_probs)
        else:
            roc_auc, pr_auc = 0.0, 0.0
    except (ValueError, TypeError):
        roc_auc, pr_auc = 0.0, 0.0

    return {
        "arch": arch_name,
        "conv_type": conv_type,
        "params": model.count_params(),
        # Test metrics (threshold from val — no leakage)
        "test_loss": test_loss,
        "test_acc": test_acc,
        "f1_macro": test_f1_macro,
        "f1_weighted": test_f1_weighted,
        "threshold": val_threshold,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "sensitivity": extra["sensitivity"],
        "specificity": extra["specificity"],
        "tp": extra["tp"],
        "fp": extra["fp"],
        "fn": extra["fn"],
        "tn": extra["tn"],
        "temperature": learned_temp,
        # Validation metrics (for diagnostic)
        "val_f1_macro": val_f1_final,
        "val_acc": val_acc_final,
        "val_roc_auc": val_roc_auc,
        "val_pr_auc": val_pr_auc,
        "val_sensitivity": val_extra["sensitivity"],
        "val_specificity": val_extra["specificity"],
        # Predictions for statistical tests
        "test_probs": test_probs.tolist(),
        "test_preds": test_preds.tolist(),
        "test_labels": test_labels.tolist(),
    }