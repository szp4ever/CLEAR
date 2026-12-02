import math
import torch
from torch.func import functional_call
from torch.nn import functional as F
from torch_geometric.utils import negative_sampling


def entropy(p):
    return -(p * p.clamp_min(1e-08).log()).sum(-1)


def calibrate(graph, mean, gate, labeled_ids, labeled_targets, unlabeled_ids, config):
    classes = config["num_classes"]
    counts = torch.bincount(labeled_targets, minlength=classes).float()
    beta = (counts + 1) / (counts.sum() + classes)
    evidence = torch.zeros_like(mean)
    mass = mean.new_zeros(graph.num_edges)
    evidence[labeled_ids] = F.one_hot(labeled_targets, classes).float()
    mass[labeled_ids] = 1
    evidence[unlabeled_ids] = mean[unlabeled_ids] * gate[unlabeled_ids, None]
    mass[unlabeled_ids] = gate[unlabeled_ids]
    total = graph.aggregate(torch.cat([evidence, mass[:, None]], dim=1), config["hop_decay"])
    prior = (config["prior_strength"] * beta + total[:, :classes]) / (
        config["prior_strength"] + total[:, classes:]
    ).clamp_min(1e-08)
    prior = prior.clamp_min(1e-08)
    prior = prior / prior.sum(-1, keepdim=True)
    logit = mean.clamp_min(1e-08).log() / config["likelihood_temperature"]
    logit = logit + config.get("prior_power", 1.0) * prior.log()
    logit = logit - config.get("class_balance_power", 0.0) * beta.log()
    q = logit.softmax(-1)
    return (prior, q)


@torch.no_grad()
def estimate_posteriors(students, graph, splits, labeled_targets, config):
    previous = students.training
    students.train()
    all_ids = torch.arange(graph.num_edges, device=graph.edges.device)
    samples = {"structural": [], "contextual": []}
    for _ in range(config["mc_samples"]):
        for key, branch in [
            ("structural", students.structural),
            ("contextual", students.contextual),
        ]:
            z = branch.encode(graph)
            probs = []
            for ids in all_ids.split(config["eval_batch_size"]):
                probs.append(
                    branch.logits(graph, branch.edge_hidden(graph, z, ids), ids).softmax(-1)
                )
            samples[key].append(torch.cat(probs))
    result = {}
    for key in samples:
        p = torch.stack(samples[key])
        mean = p.mean(0)
        mi = (entropy(mean) - entropy(p).mean(0)).clamp_min(0)
        gate = torch.sigmoid(
            (config["mi_threshold"] - mi / math.log(config["num_classes"]))
            / config["gate_temperature"]
        )
        prior, q = calibrate(
            graph, mean, gate, splits["labeled"], labeled_targets, splits["unlabeled"], config
        )
        result[key] = {"mean": mean, "mi": mi, "gate": gate, "prior": prior, "q": q}
    students.train(previous)
    return result


def teacher_features(predictions, graph, ids):
    structural, contextual = (predictions["structural"], predictions["contextual"])
    structural_probs, contextual_probs = (structural["q"][ids], contextual["q"][ids])
    disagreement = (
        entropy((structural_probs + contextual_probs) / 2)
        - (entropy(structural_probs) + entropy(contextual_probs)) / 2
    )
    return torch.stack(
        [
            structural["mi"][ids],
            contextual["mi"][ids],
            entropy(structural_probs),
            entropy(contextual_probs),
            disagreement,
            structural["prior"][ids].max(-1).values,
            contextual["prior"][ids].max(-1).values,
            graph.neighborhood_size[ids],
        ],
        dim=1,
    ).detach()


def build_batch(students, graph, splits, labeled_targets, config):
    predictions = estimate_posteriors(students, graph, splits, labeled_targets, config)
    unlabeled = splits["unlabeled"]
    unlabeled = unlabeled[
        torch.randperm(len(unlabeled), device=unlabeled.device)[: config["batch_size"]]
    ]
    ids = torch.cat([splits["labeled"], unlabeled])
    pool = torch.cat([splits["labeled"], splits["unlabeled"]])
    positive = pool[torch.randperm(len(pool), device=ids.device)[: config["batch_size"]]]
    negative = negative_sampling(
        graph.full_propagation, num_nodes=graph.num_nodes, num_neg_samples=len(positive)
    )
    mask = torch.rand(len(ids), device=ids.device) < config["mask_ratio"]
    if not mask.any():
        mask[0] = True
    return {
        "ids": ids,
        "unlabeled": unlabeled,
        "aux": (positive, negative, mask),
        "predictions": predictions,
        "features": teacher_features(predictions, graph, unlabeled),
        "labeled_count": len(splits["labeled"]),
    }


def student_loss(students, teacher, graph, batch, labeled_targets, config, teacher_gradient=False):
    students.train()
    outputs = students(graph, batch["ids"], batch["aux"])
    n = batch["labeled_count"]
    ids = batch["unlabeled"]
    prediction = batch["predictions"]
    supervised = sum(
        (F.cross_entropy(outputs[key][:n], labeled_targets) for key in ["structural", "contextual"])
    )
    if teacher_gradient:
        trust, strength = teacher(batch["features"])
    else:
        with torch.no_grad():
            trust, strength = teacher(batch["features"])
    structural_targets = prediction["structural"]["q"][ids].detach()
    contextual_targets = prediction["contextual"]["q"][ids].detach()
    structural_cross_entropy = -(
        contextual_targets * outputs["structural"][n:].log_softmax(-1)
    ).sum(-1)
    contextual_cross_entropy = -(
        structural_targets * outputs["contextual"][n:].log_softmax(-1)
    ).sum(-1)
    consistency = (
        strength
        * (
            prediction["contextual"]["gate"][ids].detach() * trust[:, 1] * structural_cross_entropy
            + prediction["structural"]["gate"][ids].detach()
            * trust[:, 0]
            * contextual_cross_entropy
        )
    ).mean()
    reconstruction = outputs["topology"] + config["attribute_loss_weight"] * outputs["attribute"]
    loss = (
        supervised
        + config["reconstruction_weight"] * reconstruction
        + config["context_weight"] * outputs["context"]
        + config["consistency_weight"] * consistency
    )
    return (
        loss,
        {
            "supervised": supervised,
            "topology": outputs["topology"],
            "attribute": outputs["attribute"],
            "context": outputs["context"],
            "cross": consistency,
        },
    )


def update_teacher(
    students, teacher, graph, batch, labeled_targets, meta_ids, meta_targets, config, meta_optimizer
):
    inner, _ = student_loss(students, teacher, graph, batch, labeled_targets, config, True)
    parameters = dict(students.named_parameters())
    gradients = torch.autograd.grad(inner, tuple(parameters.values()), create_graph=True)
    virtual = {
        name: p - config["inner_learning_rate"] * g
        for (name, p), g in zip(parameters.items(), gradients)
    }
    positions = torch.randperm(len(meta_ids), device=meta_ids.device)[: config["batch_size"]]
    students.eval()
    outputs = functional_call(students, virtual, (graph, meta_ids[positions]), strict=True)
    meta_loss = sum(
        (
            F.cross_entropy(outputs[key], meta_targets[positions])
            for key in ["structural", "contextual"]
        )
    )
    grads = torch.autograd.grad(meta_loss, tuple(teacher.parameters()))
    gradient_norm = math.sqrt(sum((float(g.detach().square().sum()) for g in grads)))
    meta_optimizer.zero_grad(set_to_none=True)
    for p, g in zip(teacher.parameters(), grads):
        p.grad = g
    meta_optimizer.step()
    meta_optimizer.zero_grad(set_to_none=True)
    return (float(meta_loss.detach()), gradient_norm)


def train_step(
    students,
    teacher,
    graph,
    splits,
    labeled_targets,
    meta_targets,
    config,
    optimizer,
    meta_optimizer,
):
    students.train()
    teacher.train()
    optimizer.zero_grad(set_to_none=True)
    batch = build_batch(students, graph, splits, labeled_targets, config)
    meta_loss, gradient_norm = update_teacher(
        students,
        teacher,
        graph,
        batch,
        labeled_targets,
        splits["meta"],
        meta_targets,
        config,
        meta_optimizer,
    )
    loss, parts = student_loss(students, teacher, graph, batch, labeled_targets, config)
    loss.backward()
    optimizer.step()
    metrics = {name: float(value.detach()) for name, value in parts.items()}
    metrics.update(loss=float(loss.detach()), meta_loss=meta_loss, teacher_grad_norm=gradient_norm)
    assert all((math.isfinite(x) for x in metrics.values())), metrics
    return metrics


@torch.no_grad()
def predict(students, graph, splits, labeled_targets, config, role, seed):
    assert role in ["val", "test"]
    students.eval()
    devices = [graph.edges.device.index or 0] if graph.edges.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if graph.edges.is_cuda:
            with torch.cuda.device(graph.edges.device):
                torch.cuda.manual_seed(seed)
        values = estimate_posteriors(students, graph, splits, labeled_targets, config)
    return (
        (values["structural"]["q"][splits[role]] + values["contextual"]["q"][splits[role]]) / 2
    ).cpu()
