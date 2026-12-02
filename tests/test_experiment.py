import json
from unittest.mock import patch

import torch

from clear import experiment


def test_smoke_does_not_evaluate_test(make_graph, tmp_path):
    graph, config = make_graph()
    graph.labels[graph.initial_splits["test"]] = -999
    original = experiment.predict

    def validation_only(*args, **kwargs):
        assert args[5] == "val"
        return original(*args, **kwargs)

    with patch.object(experiment, "predict", side_effect=validation_only):
        result = experiment.train(graph, config, tmp_path / "smoke", smoke=True)
    assert result["test_evaluations"] == 0
    assert not (tmp_path / "smoke/test_predictions.npz").exists()


def test_train_selects_checkpoint_before_test(make_graph, tmp_path):
    graph, config = make_graph()
    output = tmp_path / "run"
    result = experiment.train(graph, config, output)
    assert result["test_evaluations"] == 1
    checkpoint = torch.load(output / "best.pt", weights_only=True)
    assert result["best_step"] == checkpoint["step"]
    assert json.loads((output / "result.json").read_text())["test"] == result["test"]
    with patch.object(experiment, "load_graph", side_effect=AssertionError("Repeated inference")):
        assert experiment.evaluate(output) == result
