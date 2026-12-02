import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .data import load_graph
from .models import DualEncoder, MetaTeacher
from .splits import isolate
from .training import predict, train_step
from .utils import classification_metrics, set_seed, write_json

logger = logging.getLogger(__name__)


def save_predictions(path, edge_ids, probabilities, targets):
    np.savez_compressed(
        path,
        edge_ids=edge_ids.cpu().numpy(),
        probabilities=probabilities.numpy(),
        labels=targets.cpu().numpy(),
        predicted_labels=probabilities.argmax(-1).numpy(),
    )


def evaluate(run_directory, data_root=None, device=None):
    directory = Path(run_directory)
    result_path = directory / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf8"))
    if (directory / "smoke.json").exists():
        raise ValueError("Smoke runs do not have a test evaluation")
    if (directory / "test_predictions.npz").exists():
        raise ValueError("Test predictions already exist; inspect them before evaluating again")
    config = json.loads((directory / "config.json").read_text(encoding="utf8"))
    if data_root is not None:
        config["data_root"] = str(Path(data_root).resolve())
    if device is not None:
        config["device"] = device
    torch.set_num_threads(config.get("num_threads", 4))
    set_seed(config["seed"])
    raw_graph = load_graph(config).to(config["device"])
    saved_splits = torch.load(directory / "splits.pt", map_location="cpu", weights_only=True)
    if not all(
        torch.equal(saved_splits[key], raw_graph.initial_splits[key]) for key in saved_splits
    ):
        raise ValueError("The dataset split differs from the saved training split")
    if (directory / "feature_scaler.pt").exists():
        scaler = torch.load(directory / "feature_scaler.pt", map_location="cpu", weights_only=True)
        if not torch.equal(scaler["mean"], raw_graph.attrs.mean) or not torch.equal(
            scaler["scale"], raw_graph.attrs.scale
        ):
            raise ValueError("Feature scaling differs from the saved training run")
    checkpoint = torch.load(
        directory / "best.pt", map_location=raw_graph.edges.device, weights_only=True
    )
    students = DualEncoder(raw_graph, config).to(raw_graph.edges.device)
    students.load_state_dict(checkpoint["students"])
    split = {key: value.to(raw_graph.edges.device) for key, value in saved_splits.items()}
    graph, targets = isolate(raw_graph, split)
    probabilities = predict(
        students, graph, split, targets["labeled"], config, "test", config["seed"] + 600_000
    )
    test_targets = raw_graph.labels[split["test"]].detach().cpu()
    result = json.loads((directory / "validation.json").read_text(encoding="utf8"))
    result.update(
        test=classification_metrics(probabilities, test_targets, config["num_classes"]),
        test_evaluations=1,
    )
    save_predictions(
        directory / "test_predictions.npz", saved_splits["test"], probabilities, test_targets
    )
    write_json(result_path, result)
    logger.info("test bacc=%.4f macro_f1=%.4f", result["test"]["bacc"], result["test"]["macro_f1"])
    return result


def train(raw_graph, config, directory, smoke=False, validation_only=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    set_seed(config["seed"])
    saved_splits = raw_graph.initial_splits
    split = {key: value.to(raw_graph.edges.device) for key, value in saved_splits.items()}
    graph, targets = isolate(raw_graph, split)
    num_classes = config["num_classes"]
    protocol = dict(raw_graph.metadata)
    protocol.update(
        student_class_counts=torch.bincount(targets["labeled"], minlength=num_classes).tolist(),
        meta_class_counts=torch.bincount(targets["meta"], minlength=num_classes).tolist(),
        validation_used_for=["checkpoint_selection", "early_stopping"],
        inference="equal_posterior_mean_argmax",
        training_units="optimizer_steps",
    )
    torch.save(saved_splits, directory / "splits.pt")
    write_json(directory / "config.json", config)
    write_json(directory / "protocol.json", protocol)
    write_json(
        directory / "runtime.json",
        {
            "python": sys.version,
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": config["device"],
            "cuda_scatter_may_be_nondeterministic": True,
        },
    )
    source = Path(__file__).resolve().parent
    write_json(
        directory / "source.json",
        {
            str(path.relative_to(source)): path.read_text(encoding="utf8")
            for path in sorted(source.rglob("*.py"))
        },
    )
    if hasattr(graph.attrs, "mean") and not torch.is_tensor(graph.attrs):
        torch.save(
            {"mean": graph.attrs.mean, "scale": graph.attrs.scale}, directory / "feature_scaler.pt"
        )
    students = DualEncoder(graph, config).to(graph.edges.device)
    teacher = MetaTeacher(graph.num_edges, num_classes).to(graph.edges.device)
    optimizer = torch.optim.Adam(
        students.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    meta_optimizer = torch.optim.Adam(teacher.parameters(), lr=config["meta_learning_rate"])
    best_score = (-1.0, -1.0)
    best_step = -1
    best_validation = None
    started = time.monotonic()
    with (directory / "history.jsonl").open("w", encoding="utf8") as history:
        for step in range(config["max_steps"]):
            training = train_step(
                students,
                teacher,
                graph,
                split,
                targets["labeled"],
                targets["meta"],
                config,
                optimizer,
                meta_optimizer,
            )
            validation = None
            if step % config["eval_interval"] == 0 or step == config["max_steps"] - 1:
                probabilities = predict(
                    students,
                    graph,
                    split,
                    targets["labeled"],
                    config,
                    "val",
                    config["seed"] + 500_000,
                )
                validation = classification_metrics(probabilities, targets["val"], num_classes)
                score = (validation["macro_f1"], validation["bacc"])
                if score > best_score:
                    best_score, best_step, best_validation = score, step, validation
                    torch.save(
                        {
                            "students": students.state_dict(),
                            "teacher": teacher.state_dict(),
                            "step": step,
                            "validation": validation,
                            "config": config,
                        },
                        directory / "best.pt",
                    )
                logger.info(
                    "step=%d loss=%.4f val_bacc=%.4f val_f1=%.4f best=%d",
                    step,
                    training["loss"],
                    validation["bacc"],
                    validation["macro_f1"],
                    best_step,
                )
            history.write(
                json.dumps({"step": step, "training": training, "validation": validation}) + "\n"
            )
            history.flush()
            if step - best_step >= config["patience"]:
                break
    torch.save(
        {
            "students": students.state_dict(),
            "teacher": teacher.state_dict(),
            "step": step,
            "config": config,
        },
        directory / "last.pt",
    )
    result = {
        "dataset": config["dataset"],
        "backbone": config["backbone"],
        "seed": config["seed"],
        "best_step": best_step,
        "last_step": step,
        "validation": best_validation,
        "student_labels": len(split["labeled"]),
        "meta_labels": len(split["meta"]),
        "learning_labels": len(split["labeled"]) + len(split["meta"]),
        "learning_label_ratio": (len(split["labeled"]) + len(split["meta"])) / graph.num_edges,
        "selection_validation_labels": len(split["val"]),
        "test_evaluations": 0,
        "context_mode": config["context_mode"],
        "seconds": time.monotonic() - started,
        "smoke_only": smoke,
    }
    if smoke:
        write_json(directory / "smoke.json", result)
        return result
    write_json(directory / "validation.json", result)
    if validation_only:
        return result
    checkpoint = torch.load(
        directory / "best.pt", map_location=graph.edges.device, weights_only=True
    )
    students.load_state_dict(checkpoint["students"])
    probabilities = predict(
        students, graph, split, targets["labeled"], config, "test", config["seed"] + 600_000
    )
    test_targets = raw_graph.labels[split["test"]].detach().cpu()
    result.update(
        test=classification_metrics(probabilities, test_targets, num_classes), test_evaluations=1
    )
    save_predictions(
        directory / "test_predictions.npz", saved_splits["test"], probabilities, test_targets
    )
    write_json(directory / "result.json", result)
    logger.info("test bacc=%.4f macro_f1=%.4f", result["test"]["bacc"], result["test"]["macro_f1"])
    return result
