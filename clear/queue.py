import csv
import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .cli import load_config
from .utils import write_json

logger = logging.getLogger(__name__)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save_state(directory, state):
    state["updated_at"] = timestamp()
    write_json(directory / "state.json", state)
    with (directory / "summary.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["dataset", "backbone", "status", "bacc", "macro_f1", "result"]
        )
        writer.writeheader()
        for job in state["jobs"]:
            writer.writerow({key: job.get(key, "") for key in writer.fieldnames})


def run_queue(config_paths, output, data_root=None, device=None, smoke=False):
    configs = [load_config(path, data_root, device) for path in config_paths]
    directory = Path(output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    package = Path(__file__).resolve().parent
    source = directory / "source" / "clear"
    for path in sorted(package.rglob("*.py")):
        destination = source / path.relative_to(package)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    for name in ["configs", "runs", "logs"]:
        (directory / name).mkdir()
    jobs = []
    for index, config in enumerate(configs, start=1):
        name = f"{index:02d}_{config['dataset']}_{config['backbone'].lower()}"
        config_path = directory / "configs" / f"{name}.json"
        write_json(config_path, config)
        jobs.append(
            {
                "dataset": config["dataset"],
                "backbone": config["backbone"],
                "seed": config["seed"],
                "status": "queued",
                "config": str(config_path),
                "output": str(directory / "runs" / name),
                "stdout": str(directory / "logs" / f"{name}.log"),
                "stderr": str(directory / "logs" / f"{name}.err"),
            }
        )
    state = {
        "pid": os.getpid(),
        "status": "running",
        "started_at": timestamp(),
        "smoke_only": smoke,
        "jobs": jobs,
    }
    save_state(directory, state)
    for job in jobs:
        command = [
            sys.executable,
            "-u",
            "-m",
            "clear",
            "train",
            "--config",
            job["config"],
            "--output",
            job["output"],
        ]
        if smoke:
            command.append("--smoke")
        job.update(status="running", started_at=timestamp())
        with (
            open(job["stdout"], "w", encoding="utf8") as stdout,
            open(job["stderr"], "w", encoding="utf8") as stderr,
        ):
            try:
                process = subprocess.Popen(
                    command,
                    cwd=source.parent,
                    stdout=stdout,
                    stderr=stderr,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                job["pid"] = process.pid
                save_state(directory, state)
                logger.info("started %s %s pid=%d", job["dataset"], job["backbone"], process.pid)
                exit_code = process.wait()
                result_path = Path(job["output"]) / ("smoke.json" if smoke else "result.json")
                job.update(exit_code=exit_code, ended_at=timestamp())
                if exit_code != 0 or not result_path.exists():
                    job.update(status="failed", error="See the job stderr log")
                else:
                    result = json.loads(result_path.read_text(encoding="utf8"))
                    if result["test_evaluations"] != (0 if smoke else 1):
                        raise ValueError("Unexpected test evaluation count")
                    job.update(
                        status="smoke_passed" if smoke else "completed", result=str(result_path)
                    )
                    if not smoke:
                        job.update(bacc=result["test"]["bacc"], macro_f1=result["test"]["macro_f1"])
            except Exception as error:
                job.update(status="failed", error=str(error), ended_at=timestamp())
                logger.exception("job failed: %s %s", job["dataset"], job["backbone"])
        save_state(directory, state)
    state.update(
        status=(
            "finished_with_failures"
            if any(job["status"] == "failed" for job in jobs)
            else "completed"
        ),
        ended_at=timestamp(),
    )
    save_state(directory, state)
