import os
import json
import torch
import numpy as np
from torch_geometric.data import Data
import polars as pl
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

class Elliptic2Dataset(Dataset):

    _cache = {}

    def __init__(self, processed_dir, split="train", val_ratio=0.15, test_ratio=0.10):
        self.processed_dir = processed_dir
        self.split = split
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

        all_data = self.get_all_data()
        self.data_list = self.stratified_split(all_data)


    def get_all_data(self):
        if self.processed_dir in Elliptic2Dataset._cache:
            return Elliptic2Dataset._cache[self.processed_dir]

        cache_path = os.path.join(f"{self.processed_dir}/all_graphs.pt")
        summary_path = os.path.join(f"{self.processed_dir}/summary.json")
        cache_meta_path = os.path.join(f"{self.processed_dir}/cache_meta.json")

        summary_valid = os.path.exists(summary_path)
        cache_valid = os.path.exists(cache_path)

        k_hop_current = None
        k_hop_cached = None

        if summary_valid and cache_valid:
            with open(summary_path) as f:
                k_hop_current = json.load(f).get("k_hop", 0)
            with open(cache_meta_path) as f:
                k_hop_cached = json.load(f).get("k_hop", None)

            if k_hop_cached is not None and k_hop_current != k_hop_cached:
                os.remove(cache_path)
                cache_valid = False

        if cache_valid:
            data_list = torch.load(cache_path, weights_only=False)
        else:
            data_list = self.load_and_build()
            torch.save(data_list, cache_path)

        if summary_valid:
            with open(summary_path) as f:
                summary = json.load(f)
            with open(cache_meta_path, "w") as f:
                json.dump({"k_hop": summary.get("k_hop", 0)},f)

        Elliptic2Dataset._cache[self.processed_dir] = data_list
        return data_list


    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, item):
        return self.data_list[item]

    def get_labels(self):
        return [d.y.item() for d in self.data_list]

    def load_and_build(self):
        # ============================================================
        # FAZA 1 — Wczytanie metadanych
        # ============================================================
        summary_path = os.path.join(f"{self.processed_dir}/summary.json")
        with open(summary_path) as f:
            summary = json.load(f)

        node_feat_dim = summary.get("node_feature_dims")
        edge_feat_dim = summary.get("edge_feature_dims")
        print(f"Node feature dims: {node_feat_dim}")
        print(f"Edge feature dims: {edge_feat_dim}")

        # ============================================================
        # FAZA 2 — Wczytanie plików Parquet
        # ============================================================
        nodes_df = pl.read_parquet(f"{self.processed_dir}/nodes.parquet")
        edges_df = pl.read_parquet(f"{self.processed_dir}/edges.parquet")
        components_df = pl.read_parquet(f"{self.processed_dir}/components.parquet")
        node_features_df = pl.read_parquet(f"{self.processed_dir}/node_features.parquet")
        edge_features_df = pl.read_parquet(f"{self.processed_dir}/edge_features.parquet")
        print(f"Node size: {len(nodes_df)}, Edge size: {len(edges_df)}, Components: {len(components_df)}")

        # ============================================================
        # FAZA 3 — Lookup table: node_id → wektor cech
        # ============================================================
        node_feat_cols = [c for c in node_features_df.columns if c not in ["node_id"]]
        node_id_to_features = {}
        node_features_np = node_features_df.select(node_feat_cols).to_numpy().astype(np.float32)
        node_ids_arr = np.array(node_features_df["node_id"])
        for i, nid in enumerate(node_ids_arr):
            node_id_to_features[nid] = node_features_np[i]


        # ============================================================
        # FAZA 4 — Lookup table: txId → wektor cech krawędzi
        # ============================================================
        edge_feat_cols = [c for c in edge_features_df.columns if c not in ["source", "target", "txId"]]
        edge_to_features = {}

        if len(edge_feat_cols) !=0:
            edge_features_np = edge_features_df.select(edge_feat_cols).to_numpy().astype(np.float32)
            txid_arr = edge_features_df["txId"].to_numpy()
            for i, tid in enumerate(txid_arr):
                edge_to_features[tid] = edge_features_np[i]

        # ============================================================
        # FAZA 5 — Lookup table: subgraph_id → label
        # ============================================================
        subgraph_labels = dict(zip(
            components_df["subgraph_id"].to_list(),
            [int(x) for x in components_df["label"].to_list()]
        ))

        # ============================================================
        # FAZA 6 — Lookup table: subgraph_id → lista węzłów
        # ============================================================
        has_original = "is_original" in nodes_df.columns
        subgraph_to_nodes = {}
        for row in nodes_df.iter_rows(named=True):
            sg_id = row["subgraph_id"]
            is_orig = row["is_original"] if has_original else True
            if sg_id not in subgraph_to_nodes:
                subgraph_to_nodes[sg_id] = []
            subgraph_to_nodes[sg_id].append((row["node_id"], is_orig))

        # ============================================================
        # FAZA 7 — Lookup table: subgraph_id → lista krawędzi
        # ============================================================
        has_sg_col = "subgraph_id" in edges_df.columns
        subgraph_to_edges = {}
        for row in edges_df.iter_rows(named=True):
            if has_sg_col:
                    sg_id = row["subgraph_id"]
            else:
                src = row["source"]
                sg_id = None
                for sg, nodes in subgraph_to_nodes.items():
                    if src in nodes:
                        sg_id = sg
                        break

            if sg_id is not None:
                if sg_id not in subgraph_to_edges:
                    subgraph_to_edges[sg_id] = []
                subgraph_to_edges[sg_id].append((row["source"], row["target"], row["txId"]))

        # ============================================================
        # FAZA 8 — Budowanie obiektów Data
        # ============================================================

        zero_node_feat = np.zeros(node_feat_dim,).astype(np.float32)
        zero_edge_feat = np.zeros(edge_feat_dim,).astype(np.float32)
        data_list = []
        skipped = 0

        for sg_id in components_df["subgraph_id"]:
            if sg_id not in subgraph_to_nodes:
                skipped+=1
                continue
            node_entries = subgraph_to_nodes[sg_id] # [(101, True), (102, False), (103, True)]
            node_ids_in_sg = [entry[0] for entry in node_entries] # [101, 102, 103]
            is_original_flags = [entry[1] for entry in node_entries] # True, False, True
            edges_in_sg = subgraph_to_edges.get(sg_id, []) # [(101, 102, "tx_789"), (102, 103, "tx_790")]
            label = subgraph_labels[sg_id]

            # GNN nie rozumie node_id, dlatego enumerate zwróci (0, 101), (1, 102) itp
            global_to_local = {nid: i for i, nid in enumerate(node_ids_in_sg) }
            x_list = []

            for nid in node_ids_in_sg:
                x_list.append(node_id_to_features.get(nid, zero_node_feat))

            x = torch.tensor(np.stack(x_list), dtype=torch.float32)

            is_original = torch.tensor(
                [1.0 if orig else 0 for orig in is_original_flags]
            )

            edge_index_list = []
            edge_attr_list = []

            for edge in edges_in_sg:
                src, dst, txId = edge
                if src in global_to_local and dst in global_to_local:
                    edge_index_list.append((global_to_local[src], global_to_local[dst]))
                    edge_attr_list.append((edge_to_features.get(txId, zero_edge_feat)))

            if len(edge_index_list) == 0:
                for i in range(len(node_ids_in_sg)):
                    edge_index_list.append([i, i])
                    edge_attr_list.append(zero_edge_feat)

            edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(np.stack(edge_attr_list), dtype=torch.float32)

            y = torch.tensor([label], dtype=torch.long)

            data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr,y=y,is_original=is_original)
            data_list.append(data)

        if skipped > 0:
            print(f"    Skipped {skipped} subgraphs (no nodes found)")

        print(f"    Built {len(data_list)} Data objects")

        sizes = [d.num_nodes for d in data_list]
        labels = [d.y.item() for d in data_list]
        counts = np.bincount(labels, minlength=2)
        print(f"    Avg nodes/subgraph: {np.mean(sizes):.2f} | Max: {max(sizes)} | Min: {min(sizes)}")
        print(f"    Label distribution: class 0={counts[0]:,}, class 1={counts[1]:,} "
              f"(ratio {counts[0] / max(counts[1], 1):.1f}:1)")

        return data_list

    def stratified_split(self, data_list):

        labels = np.array([d.y.item() for d in data_list])
        indices = np.arange(len(data_list))

        train_val_idx, test_idx = train_test_split(
            indices, test_size=self.test_ratio,
            stratify=labels, random_state=42
        )

        val_ratio_adjusted = self.val_ratio / (1.0 - self.test_ratio)
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=val_ratio_adjusted,
            stratify=labels[train_val_idx], random_state=42
        )

        if self.split == "train":
            selected = train_idx
        elif self.split == "val":
            selected = val_idx
        elif self.split == "test":
            selected = test_idx
        else:
            raise ValueError(f"Unknown split: {self.split}")

        return [data_list[i] for i in selected]