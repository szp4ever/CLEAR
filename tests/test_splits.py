import json
from pathlib import Path

import pytest
import torch

from clear.splits import split_edges


@pytest.mark.parametrize(
    "dataset,num_classes", [("bitcoin_alpha", 2), ("intrusion", 9), ("mag", 10)]
)
def test_grouped_budget_ignores_held_out_labels(dataset, num_classes):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/bitcoin_gat.json").read_text())
    config.update(dataset=dataset, num_classes=num_classes)
    edges = torch.triu_indices(50, 50, offset=1)[:, :1000]
    edges = torch.cat([edges, edges.flip(0)], dim=1)
    labels = torch.arange(edges.shape[1]) % 2
    split, metadata = split_edges(edges, labels, config)
    budget = torch.cat([split["labeled"], split["meta"]])
    assert len(budget) <= int(edges.shape[1] * 0.01)
    poisoned = torch.full_like(labels, -999)
    poisoned[budget] = labels[budget]
    other, _ = split_edges(edges, poisoned, config)
    assert all(torch.equal(split[role], other[role]) for role in split)
    assert metadata["cross_role_pair_overlap"] == 0
    pairs = {}
    for role, ids in split.items():
        pairs[role] = {tuple(sorted(pair)) for pair in edges[:, ids].T.tolist()}
    for first in pairs:
        for second in pairs:
            if first != second:
                assert pairs[first].isdisjoint(pairs[second])
