import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from src.dataset.Elliptic2Dataset import Elliptic2Dataset
from src.preprocess.preprocess import load_config, resolve_paths
from src.train.BalancedBatchSampler import BalancedBatchSampler
from src.train.train import set_all_seeds, train_and_evaluate
from src.train.utils import make_weighted_sampler, print_comparison_table, print_multi_seed_summary

ARCH_NAMES = {
    "gatv2": "GATv2",
    "sage": "SAGE",
    "sage_edge": "SAGE+Edge",
    "gin": "GIN",
}

def main():
    parser = argparse.ArgumentParser(description="Train Elliptic2 GNN")
    parser.add_argument("--arch", type=str, default=None,
                        help="Run single architecture: gatv2, sage, sage_edge, gin (default: run all)")
    parser.add_argument("--seeds", type=str, default=None,
                        help="Comma-separated seeds for multi-seed training (e.g., 42,123,456)")

    args = parser.parse_args()
    config = load_config()
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        print(f"    GPU: {torch.cuda.get_device_name(0)}")
        print(f"    VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    processed_dir, checkpoint_dir = resolve_paths(config, mode="train")

    os.makedirs(checkpoint_dir, exist_ok=True)
    if not os.path.exists(f"{processed_dir}/summary.json"):
        print("\nERROR: Preprocessed data not found!")
        print(f"   Expected: {processed_dir}/summary.json")
        print("   Run: python preprocess.py")
        sys.exit(1)

    with open(f"{processed_dir}/summary.json") as f:
        summary = json.load(f)

    node_feat_dim = summary["node_feature_dims"]
    edge_feat_dim = summary["edge_feature_dims"]
    if args.seeds:
        seeds = [int(s.strip()) for s in args.seeds.split(",")]
    else:
        seeds = config["training"]["seeds"]
    multi_seed = len(seeds) > 1
    print(f"  Seeds: {seeds} ({'multi-seed' if multi_seed else 'single-seed'})")

    val_ratio = config["training"]["val_ratio"]
    test_ratio = config["training"]["test_ratio"]

    train_dataset = Elliptic2Dataset(processed_dir, split="train", val_ratio=val_ratio, test_ratio=test_ratio)
    val_dataset = Elliptic2Dataset(processed_dir, split="val", val_ratio=val_ratio, test_ratio=test_ratio)
    test_dataset = Elliptic2Dataset(processed_dir, split="test", val_ratio=val_ratio, test_ratio=test_ratio)

    batch_size = config["training"]["batch_size"]
    num_workers = int(config["training"].get("num_workers", 0))
    pin_memory = bool(config["training"].get("pin_memory", device.type == "cuda"))

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    print(f"    Train: {len(train_dataset):,} | Val: {len(val_dataset):,} | Test: {len(test_dataset):,}")
    all_archs = ["gatv2", "sage", "sage_edge", "gin"]
    if args.arch:
        if args.arch not in all_archs:
            print(f"\nERROR: Unknown architecture '{args.arch}'. Choose from: {all_archs}")
            sys.exit(1)
        archs_to_run = [args.arch]
    else:
        archs_to_run = all_archs

    print(f"\n  Architectures to train: {[ARCH_NAMES[a] for a in archs_to_run]}")

    multi_seed_results = {ARCH_NAMES[a]: [] for a in archs_to_run}
    all_results = []
    total_start = time.time()

    results_dir = config["data"].get("results", "data/results")
    os.makedirs(results_dir, exist_ok=True)

    for seed_idx, seed in enumerate(seeds):
        print(f"  SEED {seed_idx+1}/{len(seeds)}: {seed}")
        set_all_seeds(seed)

        use_balanced_sampling = config["training"]["balanced_sampling"]
        use_oversampling = config["training"]["oversampling"]

        if use_balanced_sampling:
            batch_sampler = BalancedBatchSampler(
                labels=train_dataset.get_labels(),
                batch_size=batch_size,

            )
            train_loader = DataLoader(
                train_dataset, batch_sampler=batch_sampler,
                num_workers=num_workers, pin_memory=pin_memory
            )
        elif use_oversampling:
            sampler = make_weighted_sampler(train_dataset)
            train_loader = DataLoader(
                train_dataset, batch_sampler=sampler,
                num_workers=num_workers, pin_memory=pin_memory
            )
        else:
            train_loader = DataLoader(
                train_dataset, batch_size=batch_size, shuffle=True,
                num_workers=num_workers, pin_memory=pin_memory
            )

        print(f"    Batch size: {batch_size} | Batches/epoch: {len(train_loader)}")

        seed_ckpt_dir = os.path.join(checkpoint_dir, f"seed_{seed}") if multi_seed else checkpoint_dir

        for conv_type in archs_to_run:
            result = train_and_evaluate(
                conv_type=conv_type,
                config=config,
                device=device,
                train_dataset=train_dataset,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                node_feat_dim=node_feat_dim,
                edge_feat_dim=edge_feat_dim,
                checkpoint_dir=seed_ckpt_dir,
            )

            if result is not None:
                result["seed"] = seed
                all_results.append(result)
                multi_seed_results[result["arch"]].append(result)
            else:
                print(f"Training failer: {ARCH_NAMES[conv_type]}, seed: {seed}")

    total_time = time.time() - total_start
    print(f"Total time: {total_time}")

    if len(all_results) > 1:
        print_comparison_table(all_results)

    if multi_seed:
        print_multi_seed_summary(multi_seed_results)

    # Save all results (without large arrays for JSON)
    if all_results:
        # Save compact results (without test_probs/preds/labels)
        compact_results = []
        for r in all_results:
            compact = {k: v for k, v in r.items() if k not in ("test_probs", "test_preds", "test_labels")}
            compact_results.append(compact)

        comparison_path = os.path.join(results_dir, "comparison.json")
        with open(comparison_path, "w") as f:
            json.dump(compact_results, f, indent=2)
        print(f"Comparison saved to: {comparison_path}")

        # Save full results with predictions (for statistical tests + plotting)
        full_results_path = os.path.join(results_dir, "full_results.json")
        with open(full_results_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Full results (with predictions) saved to: {full_results_path}")

        # Save multi-seed summary
        if multi_seed:
            summary_data = {}
            for arch, runs in multi_seed_results.items():
                if not runs:
                    continue
                metrics_summary = {}
                for m in ["f1_macro", "test_acc", "roc_auc", "pr_auc", "sensitivity", "specificity",
                          "val_f1_macro", "val_acc", "val_roc_auc", "val_pr_auc", "val_sensitivity", "val_specificity"]:
                    vals = [r[m] for r in runs]
                    metrics_summary[m] = {"mean": float(np.mean(vals)),
                                          "std": float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), "values": vals}
                summary_data[arch] = metrics_summary

            summary_path = os.path.join(results_dir, "multi_seed_summary.json")
            with open(summary_path, "w") as f:
                json.dump(summary_data, f, indent=2)
            print(f"Multi-seed summary saved to: {summary_path}")

    print("Done!")


if __name__ == "__main__":
    main()
