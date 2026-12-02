from dataclasses import dataclass, replace
from pathlib import Path
import gc
import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import to_undirected
from ..splits import split_edges

SOURCES = {
    "epinions": "epinions/pyg_data.pth",
    "ppi": "ppi/PPI/ppi.pth",
    "reddit": "reddit/reddit/reddit.pth",
    "mag": "mag/MAG/mag.pth",
}
NID_FEATURES = [
    "PROTOCOL",
    "PROTOCOL.1",
    "L7_PROTO",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "FLOW_DURATION_MILLISECONDS",
]


def load_raw(config):
    root = Path(config["data_root"])
    name = config["dataset"]
    if name == "intrusion":
        source = root / "intrusion.csv"
        frame = pd.read_csv(source)
        vocabulary = sorted(frame.Attack.unique().tolist())
        labels = torch.tensor(
            pd.Categorical(frame.Attack, categories=vocabulary).codes.astype(np.int64)
        )
        endpoints = frame[["src_id", "dest_id"]].to_numpy(dtype=np.int64).T
        _, remapped = np.unique(endpoints, return_inverse=True)
        edges = torch.from_numpy(remapped.reshape(endpoints.shape)).long()
        attrs = torch.from_numpy(frame[NID_FEATURES].to_numpy(dtype=np.float32, copy=True))
        nodes = int(edges.max()) + 1
        feature_names = NID_FEATURES
        del frame
    else:
        source = root / SOURCES[name]
        raw = torch.load(source, map_location="cpu", weights_only=False)
        edges = raw.edge_index.long().contiguous()
        attrs = raw.edge_attr.float().contiguous()
        labels = raw.y.flatten().long().clone()
        nodes = int(raw.num_nodes)
        if name == "epinions":
            labels = (labels == -1).long()
        vocabulary = list(range(config["num_classes"]))
        feature_names = "provided raw edge_attr columns"
        del raw
    assert attrs.ndim == 2 and attrs.shape[0] == len(labels) == edges.shape[1]
    assert len(vocabulary) == config["num_classes"]
    assert labels.min() >= 0 and labels.max() < config["num_classes"]
    assert edges.min() >= 0 and edges.max() < nodes
    assert torch.isfinite(attrs).all(), "Nonfinite input features; refuse silent imputation"
    metadata = dict(
        dataset=name,
        source=str(source.resolve()),
        nodes=nodes,
        edges=len(labels),
        attribute_dim=attrs.shape[1],
        class_vocabulary=vocabulary,
        feature_columns=feature_names,
        excluded_target_fields=["Attack", "Label"] if name == "intrusion" else ["y"],
        supplied_embedding_training_provenance=(
            "not fully documented" if name != "intrusion" else "raw numeric traffic attributes"
        ),
    )
    return (edges, attrs, labels, nodes, metadata)


def check_target_copies(attrs, labels, splits):
    ids = torch.cat([splits["labeled"], splits["meta"]])
    x = attrs[ids]
    y = labels[ids]
    bad = []
    for col in range(x.shape[1]):
        values = x[:, col]
        if (
            torch.equal(values, y.float())
            or torch.equal(values, -y.float())
            or torch.equal(values, 1 - y.float())
        ):
            bad.append(col)
    if bad:
        raise ValueError(
            f"Input feature columns copy a target code on charged learning rows: {bad}"
        )
    return dict(
        target_copy_scan_labels=len(ids),
        direct_target_copy_columns=bad,
        scan_uses_labels_outside_learning_budget=False,
    )


def line_statistics(edges, nodes):
    src, dst = edges.numpy()
    ordinary = src != dst
    node_degree = np.bincount(src, minlength=nodes) + np.bincount(dst[ordinary], minlength=nodes)
    degree = node_degree[src] + node_degree[dst] * ordinary - (1 + ordinary.astype(np.int64))
    inv = np.divide(1.0, degree, out=np.zeros(len(src), dtype=np.float64), where=degree > 0)
    node_inv = np.bincount(src, weights=inv, minlength=nodes) + np.bincount(
        dst[ordinary], weights=inv[ordinary], minlength=nodes
    )
    keys = np.minimum(src, dst) * nodes + np.maximum(src, dst)
    _, groups = np.unique(keys, return_inverse=True)
    group_inv = np.bincount(groups, weights=inv)
    total = node_inv[src] + node_inv[dst] * ordinary - (1 + ordinary.astype(np.int64)) * inv
    total += 2 * ordinary * (group_inv[groups] - inv)
    returns = np.divide(total, degree, out=np.zeros_like(total), where=degree > 0).clip(0, 1)
    return (
        torch.tensor(degree, dtype=torch.float32),
        torch.tensor(returns, dtype=torch.float32),
        torch.tensor(node_degree, dtype=torch.float32),
    )


class FeatureStore:
    def __init__(self, values, mean, scale, device="cpu"):
        self.raw = values
        self.mean = mean
        self.scale = scale
        self.device = torch.device(device)
        self.shape = values.shape

    def cpu_values(self, ids):
        ids = ids.detach().cpu() if torch.is_tensor(ids) else ids
        return (self.raw[ids] - self.mean) / self.scale

    def __getitem__(self, ids):
        return self.cpu_values(ids).to(self.device)


class WalkContext:
    def __init__(self, attrs, edges, node_features, degree, returns):
        self.attrs = attrs
        self.edges = edges
        self.nodes = node_features
        self.degree = degree.clamp_min(1)
        self.returns = returns
        self.shape = (edges.shape[1], 2 * (attrs.shape[1] + 2 * node_features.shape[1]))
        width = self.shape[1] // 2
        nodes = len(node_features)
        self.node_base = torch.zeros(nodes, width)
        self.node_first = torch.zeros_like(self.node_base)
        with torch.no_grad():
            for start in range(0, edges.shape[1], 4096):
                ids = torch.arange(start, min(start + 4096, edges.shape[1]))
                u, v = edges[:, ids]
                ordinary = u != v
                base = self.base(ids)
                self.node_base.index_add_(0, u, base)
                self.node_base.index_add_(0, v[ordinary], base[ordinary])
            for start in range(0, edges.shape[1], 4096):
                ids = torch.arange(start, min(start + 4096, edges.shape[1]))
                u, v = edges[:, ids]
                ordinary = u != v
                first = self.first(ids)
                self.node_first.index_add_(0, u, first)
                self.node_first.index_add_(0, v[ordinary], first[ordinary])

    def base(self, ids):
        u, v = self.edges[:, ids]
        return torch.cat([self.attrs.cpu_values(ids), self.nodes[u], self.nodes[v]], dim=1)

    def first(self, ids):
        u, v = self.edges[:, ids]
        ordinary = (u != v).float()[:, None]
        return (
            self.node_base[u] + ordinary * self.node_base[v] - (1 + ordinary) * self.base(ids)
        ) / self.degree[ids, None]

    def __getitem__(self, ids):
        ids = ids.detach().cpu()
        u, v = self.edges[:, ids]
        ordinary = (u != v).float()[:, None]
        first = self.first(ids)
        second = (
            self.node_first[u] + ordinary * self.node_first[v] - (1 + ordinary) * first
        ) / self.degree[ids, None]
        second = (second - self.returns[ids, None] * self.base(ids)) / (
            1 - self.returns[ids, None]
        ).clamp_min(1e-06)
        return torch.cat([first, second], dim=1).to(self.attrs.device)


@dataclass
class Graph:
    edges: torch.Tensor
    propagation: torch.Tensor
    full_propagation: torch.Tensor
    attrs: FeatureStore
    node_features: torch.Tensor
    labels: torch.Tensor
    context: WalkContext
    neighborhood_size: torch.Tensor
    degree: torch.Tensor
    return_probability: torch.Tensor
    num_classes: int
    initial_splits: dict
    metadata: dict

    @property
    def num_edges(self):
        return self.edges.shape[1]

    @property
    def num_nodes(self):
        return self.node_features.shape[0]

    def to(self, device):
        self.attrs.device = torch.device(device)
        return replace(
            self, **{k: v.to(device) for k, v in vars(self).items() if torch.is_tensor(v)}
        )

    def one_hop(self, values):
        src, dst = self.edges
        ordinary = src != dst
        sums = values.new_zeros((self.num_nodes, values.shape[1]))
        sums.index_add_(0, src, values)
        sums.index_add_(0, dst[ordinary], values[ordinary])
        return (
            sums[src] + ordinary[:, None] * sums[dst] - (1 + ordinary.long()[:, None]) * values
        ) / self.degree.clamp_min(1)[:, None]

    def aggregate(self, values, decay=0.5):
        first = self.one_hop(values)
        return first + decay * (self.one_hop(first) - self.return_probability[:, None] * values)


def sampled_propagation(full, nodes, fanout, seed):
    source = full[0].numpy()
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(source)), source))
    sorted_src = source[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_src)) + 1]
    rank = np.arange(len(order)) - np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    return full[:, torch.from_numpy(order[rank < fanout])].contiguous()


def load_benchmark(config):
    edges, raw_attrs, labels, nodes, metadata = load_raw(config)
    splits, protocol = split_edges(edges, labels, config)
    metadata.update(protocol)
    metadata.update(check_target_copies(raw_attrs, labels, splits))
    pool = torch.cat([splits["labeled"], splits["meta"], splits["unlabeled"]])
    total = torch.zeros(raw_attrs.shape[1], dtype=torch.float64)
    squares = total.clone()
    for ids in pool.split(4096):
        x = raw_attrs[ids].double()
        total += x.sum(0)
        squares += (x * x).sum(0)
    mean = (total / len(pool)).float()
    scale = (
        (squares / len(pool) - (total / len(pool)).square())
        .clamp_min(0)
        .sqrt()
        .float()
        .clamp_min(0.0001)
    )
    attrs = FeatureStore(raw_attrs, mean, scale)
    degree, returns, node_degree = line_statistics(edges, nodes)
    node_features = torch.log1p(node_degree)[:, None]
    node_features /= node_features.max().clamp_min(1)
    context = WalkContext(attrs, edges, node_features, degree, returns)
    full = to_undirected(edges, num_nodes=nodes)
    propagation = sampled_propagation(full, nodes, config["neighbor_samples"], config["seed"])
    metadata.update(
        full_propagation_edges=full.shape[1],
        sampled_propagation_edges=propagation.shape[1],
        propagation_fanout=config["neighbor_samples"],
        context="lazy two-hop line walk with target-return exclusion",
        feature_scaler_fit="train-pool feature rows only; no target values",
        neighborhood_count="graph-only two-hop walk-size estimate",
    )
    neighborhood = (degree * (1 + degree.mean())).clamp(max=max(len(labels) - 1, 1))
    graph = Graph(
        edges,
        propagation,
        full,
        attrs,
        node_features,
        labels,
        context,
        neighborhood,
        degree,
        returns,
        config["num_classes"],
        splits,
        metadata,
    )
    del raw_attrs
    gc.collect()
    return graph
