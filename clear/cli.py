import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import torch

from .data import load_graph
from .experiment import evaluate, train
from .utils import set_seed

DATASETS = {"bitcoin_alpha": 2, "epinions": 2, "reddit": 2, "ppi": 2, "intrusion": 9, "mag": 10}


def load_config(path, data_root=None, device=None, backbone=None):
    config = json.loads(Path(path).read_text(encoding="utf8"))
    if data_root is not None:
        config["data_root"] = str(data_root)
    if device is not None:
        config["device"] = device
    if backbone is not None:
        config["backbone"] = backbone.upper()
    if config["dataset"] not in DATASETS:
        raise ValueError(f"Unknown dataset: {config['dataset']}")
    if config["backbone"] not in {"GAT", "GCN", "CHEB"}:
        raise ValueError(f"Unknown backbone: {config['backbone']}")
    if config["num_classes"] != DATASETS[config["dataset"]]:
        raise ValueError("Class count does not match the dataset")
    if not 0 < config["learning_label_ratio"] <= 0.01:
        raise ValueError("The joint student and meta label budget must be at most 1%")
    if not 0 < config["meta_fraction_of_learning_labels"] < 1:
        raise ValueError("The meta fraction must be between zero and one")
    if config["max_steps"] < 1 or config["eval_interval"] < 1:
        raise ValueError("Training steps and evaluation interval must be positive")
    if config["context_hops"] != 2:
        raise ValueError("These configurations use two-hop context")
    expected_context = "distance" if config["dataset"] == "bitcoin_alpha" else "lazy_line_walk"
    if config["context_mode"] != expected_context:
        raise ValueError(f"The {config['dataset']} loader uses {expected_context} context")
    if str(config["device"]).startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    config["data_root"] = str(Path(config["data_root"]).expanduser().resolve())
    config["cache_dir"] = str(Path(config["cache_dir"]).expanduser().resolve())
    return config


def main():
    parser = argparse.ArgumentParser(prog="clear")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--data-root", type=Path)
    training.add_argument("--output", type=Path)
    training.add_argument("--device")
    training.add_argument("--backbone", choices=["gat", "gcn", "cheb"])
    training.add_argument("--smoke", action="store_true")
    training.add_argument("--validation-only", action="store_true")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--data-root", type=Path)
    evaluation.add_argument("--device")
    queued = commands.add_parser("queue")
    queued.add_argument("--configs", type=Path, nargs="+", required=True)
    queued.add_argument("--output", type=Path, required=True)
    queued.add_argument("--data-root", type=Path)
    queued.add_argument("--device")
    queued.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "evaluate":
        result = evaluate(args.run, args.data_root, args.device)
    elif args.command == "queue":
        from .queue import run_queue

        run_queue(args.configs, args.output, args.data_root, args.device, args.smoke)
        return
    else:
        config = load_config(args.config, args.data_root, args.device, args.backbone)
        if args.smoke:
            config.update(
                hidden_dim=32, mc_samples=2, max_steps=2, patience=2, batch_size=32, eval_interval=1
            )
        torch.set_num_threads(config.get("num_threads", 4))
        set_seed(config["seed"])
        graph = load_graph(config).to(config["device"])
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = (
            args.output
            or Path("runs") / f"{config['dataset']}_{config['backbone'].lower()}_{suffix}"
        )
        result = train(graph, config, output, args.smoke, args.validation_only)
    print(json.dumps(result, indent=2, ensure_ascii=False))
