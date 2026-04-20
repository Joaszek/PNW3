import os
import json
from collections import defaultdict
import tempfile
import polars as pl
import yaml

def load_config():
    with open("config.yaml") as f:
        return yaml.safe_load(f)

def resolve_paths(config, mode="preprocess"):
    data_cfg = config["data"]

    if mode == "preprocess":
        return data_cfg["raw_data"], data_cfg["processed_data"]
    if mode == "train":
        return data_cfg["processed_data"], data_cfg["checkpoints"]

    raise ValueError(f"Unknown resolve_paths mode: {mode}")

def atomic_write_parquet(df, filepath):
    """Atomic parquet write: .tmp -> rename."""
    dirpath = os.path.dirname(filepath) or "."
    os.makedirs(dirpath, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dirpath, suffix=".tmp")
    os.close(fd)
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def atomic_write_json(data, filepath):
    """Atomic JSON write: .tmp -> rename."""
    dirpath = os.path.dirname(filepath) or "."
    os.makedirs(dirpath, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dirpath, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def k_hop_expand(raw_dir, col_config, node_to_subgraphs, node_id_set, k_hop, processed_dir, chunk_size=500_000):

    source_col = col_config["background_edges"]["source"]
    target_col = col_config["background_edges"]["target"]
    txid_col = col_config["background_edges"]["txId"]

    bg_path = f"{raw_dir}/background_edges.csv"

    tmp_dir = os.path.join(processed_dir, "_khop_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    node_to_subgraph = defaultdict(set)
    for nid, sgs in node_to_subgraphs.items():
        node_to_subgraph[nid] = set(sgs)

    current_node_set = set(node_id_set)

    all_expansion_node_files = []
    all_expansion_edge_files = []

    for hop in range(1, k_hop + 1):
        print(f"\n  --- Hop {hop} ---")
        print(f"  Current node set size: {len(current_node_set):,}")

        current_node_frozen = frozenset(current_node_set)

        hop_tmp_nodes = []
        hop_tmp_edges = []

        new_nodes_this_hop = set()
        pending_updates = defaultdict(set)

        chunk_hop_nodes = []
        chunk_hop_edges = []
        chunk_counter = 0

        def flush_chunk(chunk_hop_nodes, chunk_hop_edges, hop, tmp_dir, chunk_counter):
            node_file = edge_file = None
            if chunk_hop_nodes:
                node_file = os.path.join(tmp_dir, f"hop{hop}_nodes_chunk{chunk_counter}.parquet")
                pl.DataFrame({
                    "node_id": [n[0] for n in chunk_hop_nodes],
                    "subgraph_id": [n[1] for n in chunk_hop_nodes],
                    "hop": [n[2] for n in chunk_hop_nodes],
                }).write_parquet(node_file)
            if chunk_hop_edges:
                edge_file = os.path.join(tmp_dir, f"hop{hop}_edges_chunk{chunk_counter}.parquet")
                pl.DataFrame({
                    "source": [e[0] for e in chunk_hop_edges],
                    "target": [e[1] for e in chunk_hop_edges],
                    "txId": [e[2] for e in chunk_hop_edges],
                    "subgraph_id": [e[3] for e in chunk_hop_edges],
                }).write_parquet(edge_file)
            return node_file, edge_file

        reader = pl.read_csv_batched(
            bg_path,
            batch_size=chunk_size,
        )

        while True:
            batches = reader.next_batches(1)
            if not batches:
                break
            batch = batches[0].select([source_col, target_col, txid_col])

            for row in batch.iter_rows():
                src, dst, txid = row[0], row[1], row[2]

                src_sgs = node_to_subgraph.get(src)
                dst_sgs = node_to_subgraph.get(dst)

                if src_sgs and dst not in current_node_frozen:
                    for sg_id in src_sgs:
                        chunk_hop_edges.append((src, dst, txid, sg_id))
                        chunk_hop_nodes.append((dst, sg_id, hop))
                    new_nodes_this_hop.add(dst)
                    pending_updates[dst].update(src_sgs)

                elif dst_sgs and src not in current_node_frozen:
                    for sg_id in dst_sgs:
                        chunk_hop_edges.append((src, dst, txid, sg_id))
                        chunk_hop_nodes.append((src, sg_id, hop))
                    new_nodes_this_hop.add(src)
                    pending_updates[src].update(dst_sgs)

                elif src_sgs and dst_sgs:
                    shared = src_sgs & dst_sgs
                    for sg_id in shared:
                        chunk_hop_edges.append((src, dst, txid, sg_id))

            node_f, edge_f = flush_chunk(chunk_hop_nodes, chunk_hop_edges, hop, tmp_dir, chunk_counter)
            if node_f:
                hop_tmp_nodes.append(node_f)
            if edge_f:
                hop_tmp_edges.append(edge_f)
            chunk_hop_nodes = []
            chunk_hop_edges = []
            chunk_counter += 1

            if chunk_counter % 10 == 0:
                print(f"    chunks processed: {chunk_counter} | new nodes so far: {len(new_nodes_this_hop):,}",
                      flush=True)

        for nid, sgs in pending_updates.items():
            node_to_subgraph[nid].update(sgs)

        current_node_set.update(new_nodes_this_hop)

        print(f"  New nodes this hop: {len(new_nodes_this_hop):,}")
        print(f"  Temp node files: {len(hop_tmp_nodes)} | edge files: {len(hop_tmp_edges)}")

        all_expansion_node_files.extend(hop_tmp_nodes)
        all_expansion_edge_files.extend(hop_tmp_edges)

    print("\n  Merging temp files...")

    if all_expansion_node_files:
        expansion_nodes_df = pl.concat(
            [pl.read_parquet(f) for f in all_expansion_node_files]
        ).unique(subset=["node_id", "subgraph_id"])
    else:
        expansion_nodes_df = pl.DataFrame({
            "node_id": [], "subgraph_id": [], "hop": []
        })

    if all_expansion_edge_files:
        expansion_edges_df = pl.concat(
            [pl.read_parquet(f) for f in all_expansion_edge_files]
        ).unique()
    else:
        expansion_edges_df = pl.DataFrame({
            "source": [], "target": [], "txId": [], "subgraph_id": []
        })

    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("  Temp files cleaned up")

    expansion_nodes = list(expansion_nodes_df.iter_rows())
    expansion_edges = list(expansion_edges_df.iter_rows())

    return expansion_nodes, expansion_edges, current_node_set

def main():
    config = load_config()
    raw_dir, processed_dir = resolve_paths(config, mode="preprocess")
    col_config = config["data"]["columns"]
    k_hop = config["data"]["k_hop"]

    nodes_df = pl.read_csv(f"{raw_dir}/nodes.csv")
    edges_df = pl.read_csv(f"{raw_dir}/edges.csv")
    components_df = pl.read_csv(f"{raw_dir}/connected_components.csv")

    # Column names (hardcoded from config)
    node_id_col = col_config["nodes"]["node_id"]
    node_subgraph_col = col_config["nodes"]["subgraph_id"]
    edge_src_col = col_config["edges"]["source"]
    edge_dst_col = col_config["edges"]["target"]
    edge_txId_col = col_config["edges"]["txId"]
    comp_id_col = col_config["connected_components"]["subgraph_id"]
    comp_label_col = col_config["connected_components"]["label"]

    sample_ratio = config["data"].get("sample_ratio", 1.0)

    if sample_ratio < 1.0:
        n_sample = max(1, int(len(components_df) * sample_ratio))
        components_df = components_df.sample(n=n_sample, seed=42)
        sampled_subgraphs = components_df[comp_id_col].to_list()
        nodes_df = nodes_df.filter(pl.col(node_subgraph_col).is_in(sampled_subgraphs))
        sampled_node_ids = nodes_df[node_id_col].to_list()
        edges_df = edges_df.filter(pl.col(edge_src_col).is_in(sampled_node_ids))
        print(f"  SAMPLED {sample_ratio*100:.1f}%: {n_sample} subgraphs")

    print(f"  nodes.csv:                {len(nodes_df):>10,} rows")
    print(f"  edges.csv:                {len(edges_df):>10,} rows")
    print(f"  connected_components.csv: {len(components_df):>10,} rows")

    nodes_df = nodes_df.rename({node_id_col: "node_id", node_subgraph_col: "subgraph_id"})
    nodes_df = nodes_df.with_columns(
        pl.lit(True).alias("is_original"),
        pl.lit(0).cast(pl.Int32).alias("hop"),
    )
    edges_df = edges_df.rename({edge_src_col: "source", edge_dst_col: "target", edge_txId_col: "txId"})

    label_counts = components_df[comp_label_col].value_counts().sort("count", descending=True)
    print(f"\n  Label distribution:")
    for row in label_counts.iter_rows():
        print(f"    Label {row[0]}: {row[1]:,} ({row[1] / len(components_df) * 100:.1f}%)")

    original_num_nodes = len(nodes_df)
    original_num_edges = len(edges_df)

    if k_hop > 0:
        node_to_subgraphs = defaultdict(set)
        for row in nodes_df.iter_rows(named=True):
            node_to_subgraphs[row["node_id"]].add(row["subgraph_id"])

        node_id_set = set(nodes_df["node_id"].to_list())

        expansion_nodes, expansion_edges, expanded_node_set = k_hop_expand(
            raw_dir, col_config, node_to_subgraphs, node_id_set, k_hop, processed_dir
        )

        if expansion_nodes:
            exp_nodes_df = pl.DataFrame({
                "node_id": [n[0] for n in expansion_nodes],
                "subgraph_id": [n[1] for n in expansion_nodes],
                "is_original": [False] * len(expansion_nodes),
                "hop": [n[2] for n in expansion_nodes],
            }).unique(subset=["node_id", "subgraph_id"])
            nodes_df = pl.concat([nodes_df, exp_nodes_df])
            print(f"\n  Expanded nodes: {original_num_nodes:,} -> {len(nodes_df):,} (+{len(nodes_df) - original_num_nodes:,})")

        orig_edge_rows = []
        for row in edges_df.iter_rows(named=True):
            src, dst, txid = row["source"], row["target"], row["txId"]
            src_sgs = node_to_subgraphs.get(src, set())
            dst_sgs = node_to_subgraphs.get(dst, set())
            shared = src_sgs & dst_sgs
            if shared:
                for sg_id in shared:
                    orig_edge_rows.append((src, dst, txid, sg_id))
            else:
                # Fallback: use source's subgraph(s) if no overlap
                for sg_id in src_sgs:
                    orig_edge_rows.append((src, dst, txid, sg_id))
        edges_df = pl.DataFrame({
            "source": [r[0] for r in orig_edge_rows],
            "target": [r[1] for r in orig_edge_rows],
            "txId": [r[2] for r in orig_edge_rows],
            "subgraph_id": [r[3] for r in orig_edge_rows],
        })

        # Add expansion edges
        if expansion_edges:
            exp_edges_df = pl.DataFrame({
                "source": [e[0] for e in expansion_edges],
                "target": [e[1] for e in expansion_edges],
                "txId": [e[2] for e in expansion_edges],
                "subgraph_id": [e[3] for e in expansion_edges],
            }).unique()
            edges_df = pl.concat([edges_df, exp_edges_df])
            print(f"  Expanded edges: {original_num_edges:,} -> {len(edges_df):,} (+{len(edges_df) - original_num_edges:,})")

        node_id_set = expanded_node_set
    else:
        print("  k_hop=0 — no expansion")
        node_id_set = set(nodes_df["node_id"].to_list())

        # Add subgraph_id to edges using proper per-subgraph mapping
        node_to_subgraphs = defaultdict(set)
        for row in nodes_df.iter_rows(named=True):
            node_to_subgraphs[row["node_id"]].add(row["subgraph_id"])
        edge_rows = []
        for row in edges_df.iter_rows(named=True):
            src, dst, txid = row["source"], row["target"], row["txId"]
            src_sgs = node_to_subgraphs.get(src, set())
            dst_sgs = node_to_subgraphs.get(dst, set())
            shared = src_sgs & dst_sgs
            if shared:
                for sg_id in shared:
                    edge_rows.append((src, dst, txid, sg_id))
            else:
                for sg_id in src_sgs:
                    edge_rows.append((src, dst, txid, sg_id))
        edges_df = pl.DataFrame({
            "source": [r[0] for r in edge_rows],
            "target": [r[1] for r in edge_rows],
            "txId": [r[2] for r in edge_rows],
            "subgraph_id": [r[3] for r in edge_rows],
        })

    node_id_list = list(node_id_set)
    txid_set = set(edges_df["txId"].to_list())
    txid_list = list(txid_set)

    print(f"\n  Final unique nodes to extract: {len(node_id_set):,}")
    print(f"  Final unique txIds to extract: {len(txid_set):,}")

    print("\n" + "=" * 60)
    print("[3/6] Saving parquet files...")
    print("=" * 60)

    nodes_parquet_path = f"{processed_dir}/nodes.parquet"
    edges_parquet_path = f"{processed_dir}/edges.parquet"
    components_parquet_path = f"{processed_dir}/components.parquet"

    # Check if k_hop changed — force rewrite
    summary_path = f"{processed_dir}/summary.json"
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            old_summary = json.load(f)
        if old_summary.get("k_hop", 0) != k_hop:
            print(f"  k_hop changed ({old_summary.get('k_hop', 0)} -> {k_hop}) — forcing rewrite of all files")
            for p in [nodes_parquet_path, edges_parquet_path,
                       f"{processed_dir}/node_features.parquet", f"{processed_dir}/edge_features.parquet",
                       f"{processed_dir}/all_graphs.pt"]:
                if os.path.exists(p):
                    os.remove(p)
                    print(f"    removed {p}")

    # nodes.parquet
    if not os.path.exists(nodes_parquet_path):
        print("\n  Writing nodes.parquet...")
        atomic_write_parquet(nodes_df, nodes_parquet_path)
    else:
        print("\n  nodes.parquet exists — skipped")

    # edges.parquet
    if os.path.exists(edges_parquet_path):
        _check = pl.read_parquet(edges_parquet_path, n_rows=1)
        if "subgraph_id" not in _check.columns:
            print("  Old edges.parquet without subgraph_id — removing, rewriting...")
            os.remove(edges_parquet_path)

    if not os.path.exists(edges_parquet_path):
        print("  Writing edges.parquet...")
        atomic_write_parquet(edges_df, edges_parquet_path)
    else:
        print("  edges.parquet exists — skipped")

    # components.parquet (with int type check)
    if os.path.exists(components_parquet_path):
        _check = pl.read_parquet(components_parquet_path, n_rows=1)
        if _check["label"].dtype not in [pl.Int32, pl.Int64]:
            print(f"  Old components.parquet with non-int labels ({_check['label'].dtype}) — removing, rewriting...")
            os.remove(components_parquet_path)
        else:
            print("  components.parquet exists — skipped")

    if not os.path.exists(components_parquet_path):
        print("  Writing components.parquet...")
        components_to_save = components_df.rename({comp_id_col: "subgraph_id", comp_label_col: "label"})

        # Map string labels to int according to target class setup.
        num_classes = config.get("model", {}).get("num_of_classes", 2)
        if num_classes == 2:
            label_map = {"licit": 0, "suspicious": 1, "illicit": 1}
        else:
            label_map = {"licit": 0, "suspicious": 1, "illicit": 2}

        components_to_save = components_to_save.with_columns(
            pl.col("label").replace(label_map)
        )
        atomic_write_parquet(components_to_save, components_parquet_path)

    node_features_path = f"{processed_dir}/node_features.parquet"

    print("\n" + "=" * 60)
    print("[4/6] Node features from background_nodes.csv...")
    print("=" * 60)

    if os.path.exists(node_features_path):
        print("  node_features.parquet exists — skipped (resume)")
        filtered_node_features = pl.read_parquet(node_features_path)
        node_feat_dim = len(filtered_node_features.columns) - 1
    else:
        bg_nodes_lazy = pl.scan_csv(f"{raw_dir}/background_nodes.csv")
        bg_node_id_col_name = bg_nodes_lazy.collect_schema().names()[0]
        print(f"  background_nodes: {len(bg_nodes_lazy.collect_schema().names())} columns, ID col='{bg_node_id_col_name}'")

        filtered_node_features = (
            bg_nodes_lazy
            .filter(pl.col(bg_node_id_col_name).is_in(node_id_list))
            .collect(engine="streaming")
        ).rename({bg_node_id_col_name: "node_id"})

        node_feat_dim = len(filtered_node_features.columns) - 1
        print(f"  Extracted: {len(filtered_node_features):,} rows | {node_feat_dim} feature dims")

        atomic_write_parquet(filtered_node_features, node_features_path)
        print(f"  Saved node_features.parquet")

    edge_features_path = f"{processed_dir}/edge_features.parquet"

    print("\n" + "=" * 60)
    print("[5/6] Edge features from background_edges.csv...")
    print("=" * 60)

    if os.path.exists(edge_features_path):
        _check = pl.read_parquet(edge_features_path, n_rows=1)
        if "txId" not in _check.columns:
            print("  Old edge_features.parquet without txId — removing, re-extracting...")
            os.remove(edge_features_path)
        else:
            print("  edge_features.parquet exists — skipped (resume)")
            filtered_edge_features = pl.read_parquet(edge_features_path)
            edge_feat_dim = len(filtered_edge_features.columns) - 3  # minus txId, source, target

    if not os.path.exists(edge_features_path):
        print("  Scanning 77GB file... (2-10 min)")

        bg_edges_lazy = pl.scan_csv(f"{raw_dir}/background_edges.csv")
        bg_txid_col = col_config["background_edges"]["txId"]
        bg_src_col = col_config["background_edges"]["source"]
        bg_dst_col = col_config["background_edges"]["target"]
        print(f"  background_edges: {len(bg_edges_lazy.collect_schema().names())} columns | "
              f"txId='{bg_txid_col}', src='{bg_src_col}', dst='{bg_dst_col}'")

        # Single filter by txId
        filtered_edge_features = (
            bg_edges_lazy
            .filter(pl.col(bg_txid_col).is_in(txid_list))
            .collect(engine="streaming")
        )

        # Rename to standard names
        filtered_edge_features = filtered_edge_features.rename({
            bg_txid_col: "txId",
            bg_src_col: "source",
            bg_dst_col: "target",
        })

        edge_feat_dim = len(filtered_edge_features.columns) - 3  # minus txId, source, target
        print(f"  Extracted: {len(filtered_edge_features):,} edges | {edge_feat_dim} feature dims")

        atomic_write_parquet(filtered_edge_features, edge_features_path)
        print(f"  Saved edge_features.parquet")

    print("\n" + "=" * 60)
    print("[6/6] Validation & Summary...")
    print("=" * 60)

    found_nodes = set(filtered_node_features["node_id"].to_list())
    missing_nodes = node_id_set - found_nodes
    if missing_nodes:
        print(f"  {len(missing_nodes):,} nodes not found in background — will use zero vectors")

    found_txids = set(filtered_edge_features["txId"].to_list())
    missing_edges = txid_set - found_txids
    if missing_edges:
        print(f"  {len(missing_edges):,} edges (txIds) not found in background — will use zero vectors")

    if not missing_nodes and not missing_edges:
        print("  All nodes and edges matched")

    summary = {
        "num_subgraphs": len(components_df),
        "num_nodes": len(nodes_df),
        "num_edges": len(edges_df),
        "original_nodes": original_num_nodes,
        "original_edges": original_num_edges,
        "k_hop": k_hop,
        "node_feature_dims": node_feat_dim,
        "edge_feature_dims": edge_feat_dim,
        "labels": label_counts.to_dicts(),
        "missing_nodes": len(missing_nodes),
        "missing_edges": len(missing_edges),
    }
    atomic_write_json(summary, f"{processed_dir}/summary.json")

    # ================================================================
    # DONE
    # ================================================================
    print("\n" + "=" * 60)
    print(f"PREPROCESSING DONE")
    print("=" * 60)
    print(f"\n  Output: {processed_dir}/")
    print(f"  Files:  {os.listdir(processed_dir)}")
    print(f"  Node features: {node_feat_dim} dims | Edge features: {edge_feat_dim} dims")
    if k_hop > 0:
        print(f"  k-hop expansion: {original_num_nodes:,} -> {len(nodes_df):,} nodes | "
              f"{original_num_edges:,} -> {len(edges_df):,} edges")

if __name__ == "__main__":
    main()