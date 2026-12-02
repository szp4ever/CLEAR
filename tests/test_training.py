import copy

import pytest
import torch

from clear.models import DualEncoder, MetaTeacher
from clear.splits import isolate
from clear.training import build_batch, predict, student_loss, update_teacher
from clear.utils import set_seed


@pytest.mark.parametrize("backbone", ["GAT", "GCN", "CHEB"])
@pytest.mark.parametrize("num_classes", [2, 9, 10])
def test_meta_step_and_label_isolation(make_graph, backbone, num_classes):
    raw, config = make_graph(backbone, num_classes)
    split = raw.initial_splits
    graph, targets = isolate(raw, split)
    students = DualEncoder(graph, config)
    teacher = MetaTeacher(graph.num_edges, num_classes)
    set_seed(1030)
    batch = build_batch(students, graph, split, targets["labeled"], config)
    changed = copy.copy(raw)
    changed.labels = raw.labels.clone()
    for role in ["meta", "val", "test"]:
        changed.labels[split[role]] = (changed.labels[split[role]] + 1) % num_classes
    other, other_targets = isolate(changed, split)
    set_seed(1030)
    other_batch = build_batch(students, other, split, other_targets["labeled"], config)
    for branch in ["structural", "contextual"]:
        for field in ["q", "prior", "mi", "gate"]:
            torch.testing.assert_close(
                batch["predictions"][branch][field], other_batch["predictions"][branch][field]
            )
    loss, _ = student_loss(students, teacher, graph, batch, targets["labeled"], config)
    gradients = torch.autograd.grad(loss, tuple(students.parameters()))
    other_loss, _ = student_loss(
        students, teacher, other, other_batch, other_targets["labeled"], config
    )
    other_gradients = torch.autograd.grad(other_loss, tuple(students.parameters()))
    for first, second in zip(gradients, other_gradients):
        torch.testing.assert_close(first, second)
    before = [parameter.detach().clone() for parameter in students.parameters()]
    optimizer = torch.optim.Adam(teacher.parameters(), lr=config["meta_learning_rate"])
    meta_loss, gradient_norm = update_teacher(
        students,
        teacher,
        graph,
        batch,
        targets["labeled"],
        split["meta"],
        targets["meta"],
        config,
        optimizer,
    )
    assert gradient_norm > 0
    assert meta_loss > 0
    assert all(torch.equal(first, second) for first, second in zip(before, students.parameters()))
    assert all(parameter.grad is None for parameter in students.parameters())


def test_prediction_preserves_rng(make_graph):
    graph, config = make_graph()
    graph, targets = isolate(graph, graph.initial_splits)
    students = DualEncoder(graph, config)
    before = torch.random.get_rng_state().clone()
    probabilities = predict(
        students, graph, graph.initial_splits, targets["labeled"], config, "val", 1030
    )
    assert torch.equal(before, torch.random.get_rng_state())
    torch.testing.assert_close(probabilities.sum(-1), torch.ones(len(probabilities)))
