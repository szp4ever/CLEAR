from .bitcoin import load_bitcoin
from .benchmarks import load_benchmark


def load_graph(config):
    if config["dataset"] == "bitcoin_alpha":
        return load_bitcoin(config)
    return load_benchmark(config)
