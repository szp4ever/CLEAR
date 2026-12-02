import json
from pathlib import Path

import pytest
import torch
from torch_geometric.utils import to_undirected

from clear.data.benchmarks import FeatureStore, Graph, WalkContext, line_statistics
from clear.splits import split_edges
from clear.utils import set_seed


@pytest.fixture
def make_graph():
    def create(backbone="GAT", num_classes=2, device="cpu"):
        set_seed(1028)
        torch.set_num_threads(2)
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/bitcoin_gat.json").read_text())
        config.update(
            backbone=backbone,
            num_classes=num_classes,
            device=device,
            hidden_dim=8,
            mc_samples=2,
            batch_size=8,
            eval_batch_size=256,
            max_steps=2,
            patience=2,
            eval_interval=1,
            dropout=0.0,
        )
        edges = torch.triu_indices(50, 50, offset=1)[:, :1000]
        attributes = torch.randn(1000, 6)
        labels = torch.arange(1000) % 2
        split, metadata = split_edges(edges, labels, config)
        degree, returns, node_degree = line_statistics(edges, 50)
        node_features = torch.log1p(node_degree)[:, None]
        node_features /= node_features.max()
        store = FeatureStore(attributes, torch.zeros(6), torch.ones(6))
        context = WalkContext(store, edges, node_features, degree, returns)
        propagation = to_undirected(edges)
        graph = Graph(
            edges,
            propagation,
            propagation,
            store,
            node_features,
            labels,
            context,
            degree,
            degree,
            returns,
            num_classes,
            split,
            metadata,
        )
        return graph.to(device), config

    return create
