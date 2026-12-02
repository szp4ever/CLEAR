from dataclasses import replace
import numpy as np
import torch


def _take_groups(ordered, counts, target):
    chosen, remaining = ([], [])
    used = 0
    for g in ordered:
        size = int(counts[g])
        if used + size <= target:
            chosen.append(int(g))
            used += size
        else:
            remaining.append(int(g))
    if used != target:
        raise ValueError(
            f"Cannot allocate exactly {target} rows without splitting node-pair groups"
        )
    return (chosen, remaining)


def _split_bitcoin(edges, labels, config):
    src, dst = edges.cpu().numpy()
    n = len(src)
    base = int(edges.max()) + 1
    keys = np.minimum(src, dst) * base + np.maximum(src, dst)
    unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(config["seed"])
    order = rng.permutation(len(unique)).tolist()
    train_groups, remaining = _take_groups(order, counts, int(n * config["train_ratio"]))
    val_groups, test_groups = _take_groups(remaining, counts, int(n * config["val_ratio"]))
    budget_count = int(n * config["learning_label_ratio"])
    budget_groups, unlabeled_groups = _take_groups(train_groups, counts, budget_count)
    budget_rows = np.flatnonzero(np.isin(inverse, budget_groups))
    sampled_targets = labels[torch.from_numpy(budget_rows).to(labels.device)].detach().cpu().numpy()
    assert np.all((sampled_targets == 0) | (sampled_targets == 1))
    negative = np.bincount(
        inverse[budget_rows], weights=sampled_targets, minlength=len(unique)
    ).astype(int)
    meta_count = int(budget_count * config["meta_fraction_of_learning_labels"])
    desired_negative = int(round(sampled_targets.sum() * meta_count / max(budget_count, 1)))
    states = {(0, 0): ()}
    for g in budget_groups:
        for (size, neg), path in list(states.items()):
            new_size = size + int(counts[g])
            if new_size <= meta_count:
                states.setdefault((new_size, neg + int(negative[g])), path + (g,))
    options = [k for k in states if k[0] == meta_count]
    if not options:
        raise ValueError("Cannot split sampled labels into exact group-disjoint meta budget")

    def class_split_score(k):
        meta_negative = k[1]
        student_negative = int(sampled_targets.sum()) - meta_negative
        student_count = budget_count - meta_count
        both = 0 < meta_negative < meta_count and 0 < student_negative < student_count
        return (not both, abs(meta_negative - desired_negative), meta_negative)

    chosen = min(options, key=class_split_score)
    meta_groups = set(states[chosen])
    student_groups = [g for g in budget_groups if g not in meta_groups]
    group_roles = {
        "labeled": student_groups,
        "meta": list(meta_groups),
        "unlabeled": unlabeled_groups,
        "val": val_groups,
        "test": test_groups,
    }
    splits = {
        name: torch.from_numpy(np.flatnonzero(np.isin(inverse, groups))).long()
        for name, groups in group_roles.items()
    }
    assert torch.unique(torch.cat(list(splits.values()))).numel() == n
    names = list(splits)
    role_keys = {name: set(keys[ids.numpy()].tolist()) for name, ids in splits.items()}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert role_keys[a].isdisjoint(role_keys[b]), (a, b)
    assert len(splits["labeled"]) + len(splits["meta"]) == budget_count
    metadata = {
        "rows": n,
        "unordered_pairs": len(unique),
        "seed": config["seed"],
        "role_sizes": {k: len(v) for k, v in splits.items()},
        "parameter_learning_label_count": budget_count,
        "parameter_learning_label_ratio": budget_count / n,
        "selection_validation_labels_additional": len(splits["val"]),
        "cross_role_pair_overlap": 0,
        "partition_uses_labels_outside_learning_budget": False,
    }
    return (splits, metadata)


def bounded_groups(ordered, counts, target):
    selected = []
    left = []
    used = 0
    for group in ordered:
        if used + int(counts[group]) <= target:
            selected.append(int(group))
            used += int(counts[group])
        else:
            left.append(int(group))
    return (selected, left)


def _split_benchmark(edges, labels, config):
    endpoints = edges.detach().cpu().numpy()
    n = endpoints.shape[1]
    base = int(endpoints.max()) + 1
    keys = np.minimum(*endpoints) * base + np.maximum(*endpoints)
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(config["seed"])
    order = rng.permutation(len(counts))
    train, remaining = bounded_groups(order, counts, int(n * config["train_ratio"]))
    val, test = bounded_groups(remaining, counts, int(n * config["val_ratio"]))
    budget, unlabeled = bounded_groups(train, counts, int(n * config["learning_label_ratio"]))
    budget_rows = np.flatnonzero(np.isin(inverse, budget))
    charged = labels.detach().cpu().numpy()[budget_rows]
    classes = config["num_classes"]
    assert np.all((charged >= 0) & (charged < classes))
    group_position = {g: i for i, g in enumerate(budget)}
    hist = np.zeros((len(budget), classes), dtype=np.int64)
    positions = np.array([group_position[int(g)] for g in inverse[budget_rows]])
    np.add.at(hist, (positions, charged), 1)
    total = hist.sum(0)
    target_size = int(len(budget_rows) * config["meta_fraction_of_learning_labels"])
    desired = total * config["meta_fraction_of_learning_labels"]
    meta = []
    student = []
    used = np.zeros(classes, dtype=np.int64)
    for pos in sorted(range(len(budget)), key=lambda i: -int(counts[budget[i]])):
        h = hist[pos]
        g = budget[pos]
        fits = used.sum() + h.sum() <= target_size
        keeps_student = np.all((total - used - h > 0) | (total == 0))
        before = np.square((used - desired) / np.maximum(desired, 1)).sum()
        after = np.square((used + h - desired) / np.maximum(desired, 1)).sum()
        if fits and keeps_student and (after < before):
            meta.append(g)
            used += h
        else:
            student.append(g)
    if not meta or not student:
        raise ValueError("Pair groups cannot yield nonempty student and meta within1% budget")
    roles = dict(labeled=student, meta=meta, unlabeled=unlabeled, val=val, test=test)
    splits = {
        k: torch.from_numpy(np.flatnonzero(np.isin(inverse, v))).long() for k, v in roles.items()
    }
    assert sum(map(len, splits.values())) == n
    assert len(np.unique(np.concatenate([x.numpy() for x in splits.values()]))) == n
    assigned = np.full(len(counts), -1)
    for role, groups in enumerate(roles.values()):
        assert np.all(assigned[groups] == -1)
        assigned[groups] = role
    size = len(splits["labeled"]) + len(splits["meta"])
    assert size <= int(n * config["learning_label_ratio"])
    metadata = dict(
        rows=n,
        unordered_pairs=len(counts),
        seed=config["seed"],
        role_sizes={k: len(v) for k, v in splits.items()},
        parameter_learning_label_count=size,
        parameter_learning_label_ratio=size / n,
        cross_role_pair_overlap=0,
        partition_uses_labels_outside_learning_budget=False,
        selection_validation_labels_additional=len(splits["val"]),
        grouped_split_ratios_are_approximate=True,
    )
    return (splits, metadata)


def isolate(graph, splits):
    targets = {k: graph.labels[splits[k]].detach().clone() for k in ["labeled", "meta", "val"]}
    return (replace(graph, labels=torch.full_like(graph.labels, -999)), targets)


def split_edges(edges, labels, config):
    if config["dataset"] == "bitcoin_alpha":
        return _split_bitcoin(edges, labels, config)
    return _split_benchmark(edges, labels, config)
