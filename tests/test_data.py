import torch

from clear.data.benchmarks import FeatureStore, WalkContext, line_statistics
from clear.data.bitcoin import distance_context


def test_context_matches_explicit_graph():
    edges = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 2, 3, 4]])
    attributes = torch.arange(18).reshape(6, 3).float()
    degree, returns, node_degree = line_statistics(edges, 5)
    nodes = torch.log1p(node_degree)[:, None]
    store = FeatureStore(attributes, torch.zeros(3), torch.ones(3))
    context = WalkContext(store, edges, nodes, degree, returns)
    incidence = torch.zeros(5, 6)
    for index, pair in enumerate(edges.T):
        incidence[pair, index] = 1
    line = incidence.T @ incidence
    line.fill_diagonal_(0)
    walk = line / line.sum(1, keepdim=True).clamp_min(1)
    base = torch.cat([attributes, nodes[edges[0]], nodes[edges[1]]], dim=1)
    first = walk @ base
    second = (walk @ first - returns[:, None] * base) / (1 - returns[:, None]).clamp_min(1e-6)
    torch.testing.assert_close(context[torch.arange(6)], torch.cat([first, second], dim=1))
    distance_one = line > 0
    distance_two = ((line @ line) > 0) & ~distance_one
    distance_two.fill_diagonal_(False)
    expected = torch.cat(
        [
            bucket.float() @ base / bucket.sum(1, keepdim=True).clamp_min(1)
            for bucket in [distance_one, distance_two]
        ],
        dim=1,
    )
    torch.testing.assert_close(distance_context(edges, 5, base, device="cpu"), expected)
