from dataclasses import dataclass, field, replace
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch_geometric.utils import to_undirected
from ..splits import split_edges


@dataclass
class Graph:
    edges: torch.Tensor
    propagation: torch.Tensor
    attrs: torch.Tensor
    node_features: torch.Tensor
    labels: torch.Tensor
    context: torch.Tensor
    neighborhood_size: torch.Tensor
    degree: torch.Tensor
    return_probability: torch.Tensor
    metadata: dict = field(default_factory=dict)
    initial_splits: dict = field(default_factory=dict)

    @property
    def num_classes(self):
        return 2

    @property
    def full_propagation(self):
        return self.propagation

    @property
    def num_edges(self):
        return self.edges.shape[1]

    @property
    def num_nodes(self):
        return self.node_features.shape[0]

    def to(self, device):
        return replace(
            self,
            **{
                key: value.to(device) for key, value in vars(self).items() if torch.is_tensor(value)
            },
        )

    def one_hop(self, values):
        src, dst = self.edges
        node_sum = values.new_zeros((self.num_nodes, values.shape[1]))
        if (src == dst).any():
            ordinary = src != dst
            node_sum.index_add_(0, src, values)
            node_sum.index_add_(0, dst[ordinary], values[ordinary])
            result = node_sum[src] + node_sum[dst] * ordinary[:, None]
            result -= (1 + ordinary[:, None]) * values
            return result / self.degree.clamp_min(1).unsqueeze(1)
        node_sum.index_add_(0, src, values)
        node_sum.index_add_(0, dst, values)
        result = node_sum[src] + node_sum[dst] - 2 * values
        return result / self.degree.clamp_min(1).unsqueeze(1)

    def aggregate(self, values, decay=0.5):
        first = self.one_hop(values)
        second = self.one_hop(first)
        return first + decay * (second - self.return_probability[:, None] * values)


def neighborhood_statistics(edges, n_nodes):
    src, dst = edges.numpy()
    n_edges = len(src)
    assert np.all(src != dst), "This incidence implementation assumes no self edges"
    incidence = sp.csr_matrix(
        (
            np.ones(2 * n_edges, dtype=np.float32),
            (np.r_[src, dst], np.r_[np.arange(n_edges), np.arange(n_edges)]),
        ),
        shape=(n_nodes, n_edges),
    )
    line = (incidence.T @ incidence).tocsr()
    line.setdiag(0)
    line.eliminate_zeros()
    degree = np.asarray(line.sum(axis=1)).ravel()
    walk = sp.diags(1 / np.maximum(degree, 1)) @ line
    returns = np.asarray(walk.multiply(walk.T).sum(axis=1)).ravel()
    words = (n_edges + 63) // 64
    bitsets = np.zeros((n_nodes, words), dtype=np.uint64)
    for e, (u, v) in enumerate(zip(src, dst)):
        bit = np.uint64(1) << np.uint64(e % 64)
        bitsets[u, e // 64] |= bit
        bitsets[v, e // 64] |= bit
    node_adj = (incidence @ incidence.T).tocsr()
    expanded = np.zeros_like(bitsets)
    for u in range(n_nodes):
        neighbors = node_adj.indices[node_adj.indptr[u] : node_adj.indptr[u + 1]]
        expanded[u] = np.bitwise_or.reduce(bitsets[neighbors], axis=0)
    popcount = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    sizes = np.empty(n_edges, dtype=np.float32)
    for e, (u, v) in enumerate(zip(src, dst)):
        mask = expanded[u] | expanded[v]
        mask[e // 64] &= ~(np.uint64(1) << np.uint64(e % 64))
        sizes[e] = popcount[mask.view(np.uint8)].sum()
    return (torch.from_numpy(degree), torch.from_numpy(returns), torch.from_numpy(sizes))


def load_bitcoin(config):
    cache = Path(config["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    csv_path = Path(config["data_root"]) / "bitcoin_alpha.csv"
    frame = pd.read_csv(csv_path)
    ids = sorted(set(frame.source) | set(frame.target))
    mapping = {v: i for i, v in enumerate(ids)}
    edges = torch.tensor(
        [[mapping[v] for v in frame.source], [mapping[v] for v in frame.target]], dtype=torch.long
    )
    labels = torch.from_numpy((frame.rating.to_numpy() <= 0).astype(np.int64))
    feature_path = cache / "bitcoin_alpha_minilm.pt"
    if feature_path.exists():
        saved = torch.load(feature_path, map_location="cpu", weights_only=True)
        assert saved["comments"] == frame.comment.fillna("").tolist()
        attrs = saved["features"]
    else:
        from sentence_transformers import SentenceTransformer

        comments = frame.comment.fillna("").tolist()
        unique, inverse = np.unique(comments, return_inverse=True)
        print(f"Encoding {len(unique)} unique comments with all-MiniLM-L6-v2", flush=True)
        encoder = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2", device=config["device"], token=False
        )
        emb = (
            encoder.encode(
                unique.tolist(), batch_size=128, show_progress_bar=True, convert_to_tensor=True
            )
            .cpu()
            .float()
        )
        attrs = emb[torch.from_numpy(inverse)]
        torch.save({"comments": comments, "features": attrs}, feature_path)
        del encoder
        torch.cuda.empty_cache()
    stats_path = cache / "bitcoin_alpha_neighborhood.pt"
    if stats_path.exists():
        stats = torch.load(stats_path, weights_only=True)
        assert torch.equal(stats["edges"], edges)
        degree, returns, sizes = (stats[k] for k in ["degree", "returns", "sizes"])
    else:
        print("Building exact two-hop neighborhood counts and line-walk weights", flush=True)
        degree, returns, sizes = neighborhood_statistics(edges, len(ids))
        torch.save(
            {"edges": edges, "degree": degree, "returns": returns, "sizes": sizes}, stats_path
        )
    node_degree = torch.bincount(edges.flatten(), minlength=len(ids)).float()
    node_features = torch.log1p(node_degree).unsqueeze(1)
    node_features /= node_features.max().clamp_min(1)
    graph = Graph(
        edges,
        to_undirected(edges, num_nodes=len(ids)),
        attrs,
        node_features,
        labels,
        torch.empty(0),
        sizes,
        degree,
        returns,
    )
    u, v = edges
    base = torch.cat([attrs, node_features[u], node_features[v]], dim=1)
    first = graph.one_hop(base)
    second = graph.one_hop(first) - returns[:, None] * base
    second /= (1 - returns).clamp_min(1e-06)[:, None]
    graph.context = torch.cat([first, second], dim=1)
    if config.get("context_mode", "walk") == "distance":
        target_path = cache / "bitcoin_alpha_context_distance.pt"
        if target_path.exists():
            saved = torch.load(target_path, weights_only=True)
            assert torch.equal(saved["edges"], edges)
            graph.context = saved["context"]
        else:
            graph.context = distance_context(edges, len(ids), base, config["device"])
            torch.save({"edges": edges, "context": graph.context}, target_path)
    metadata = {
        "source": str(csv_path),
        "num_edges": graph.num_edges,
        "num_nodes": graph.num_nodes,
        "class_counts": torch.bincount(labels).tolist(),
        "attribute_dim": attrs.shape[1],
        "context_dim": graph.context.shape[1],
        "text_encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "propagation": "all observed edges, no validation/test labels",
        "neighborhood": "two-hop line graph; P + decay*P^2 relevance, target excluded",
    }
    graph.metadata = metadata
    graph.initial_splits, split_metadata = split_edges(graph.edges, graph.labels, config)
    graph.metadata.update(split_metadata)
    return graph


@torch.no_grad()
def distance_context(edges, n_nodes, base, device="cpu"):
    src, dst = edges.numpy()
    n_edges = len(src)
    words = (n_edges + 63) // 64
    bitsets = np.zeros((n_nodes, words), dtype=np.uint64)
    neighbors = [set([u]) for u in range(n_nodes)]
    for e, (u, v) in enumerate(zip(src, dst)):
        bit = np.uint64(1) << np.uint64(e % 64)
        bitsets[u, e // 64] |= bit
        bitsets[v, e // 64] |= bit
        neighbors[u].add(v)
        neighbors[v].add(u)
    expanded = np.stack([np.bitwise_or.reduce(bitsets[sorted(ns)], axis=0) for ns in neighbors])
    features = base.to(device)
    outputs = []
    print("Computing exact shortest-distance contextual descriptors", flush=True)
    for start in range(0, n_edges, 128):
        stop = min(start + 128, n_edges)
        row_ids = np.arange(start, stop)
        first = bitsets[src[start:stop]] | bitsets[dst[start:stop]]
        total = expanded[src[start:stop]] | expanded[dst[start:stop]]
        self_bits = np.uint64(1) << (row_ids % 64).astype(np.uint64)
        first[np.arange(stop - start), row_ids // 64] &= ~self_bits
        total[np.arange(stop - start), row_ids // 64] &= ~self_bits
        second = total & ~first
        means = []
        for mask in [first, second]:
            dense = np.unpackbits(mask.view(np.uint8), axis=1, bitorder="little")[
                :, :n_edges
            ].copy()
            weight = torch.from_numpy(dense).to(device=device, dtype=torch.float32)
            means.append(weight @ features / weight.sum(-1, keepdim=True).clamp_min(1))
        outputs.append(torch.cat(means, dim=1).cpu())
    return torch.cat(outputs)
