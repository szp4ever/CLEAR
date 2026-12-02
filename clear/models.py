import math
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATConv, GCNConv, ChebConv


class EdgeEncoder(nn.Module):
    def __init__(self, graph, config, topological):
        super().__init__()
        width = config["hidden_dim"]
        self.topological = topological
        self.dropout = config["dropout"]
        self.node_embedding = nn.Embedding(graph.num_nodes, width)
        self.node_projection = nn.Linear(graph.node_features.shape[1], width)
        if topological:
            backbone = config["backbone"].upper()
            layer = {"GAT": GATConv, "GCN": GCNConv, "CHEB": ChebConv}[backbone]
            options = (
                {
                    "K": config.get("chebyshev_order", 2),
                    "normalization": config.get("laplacian_normalization", "sym"),
                }
                if backbone == "CHEB"
                else {}
            )
            self.layer1 = layer(width, width, **options)
            self.layer2 = layer(width, width, **options)
        else:
            self.layer1 = nn.Linear(width, width)
            self.layer2 = nn.Linear(width, width)
        self.attribute_projection = nn.Linear(graph.attrs.shape[1], width)
        self.edge_projection = nn.Linear(3 * width, width)
        self.classifier = nn.Linear(width, config["num_classes"])
        self.normalize_features = config.get("normalize_features", False)
        self.attribute_skip = config.get("attribute_skip", False)
        if self.attribute_skip:
            self.attribute_classifier = nn.Linear(
                graph.attrs.shape[1], config["num_classes"], bias=False
            )

    def encode(self, graph):
        h = self.node_embedding.weight + self.node_projection(graph.node_features)
        h = self.layer1(h, graph.propagation) if self.topological else self.layer1(h)
        h = F.dropout(F.relu(h), p=self.dropout, training=self.training)
        return self.layer2(h, graph.propagation) if self.topological else self.layer2(h)

    def edge_hidden(self, graph, z, ids, attrs=None):
        u, v = graph.edges[:, ids]
        attr = graph.attrs[ids] if attrs is None else attrs
        parts = [z[u], z[v], F.relu(self.attribute_projection(attr))]
        if self.normalize_features:
            parts = [F.layer_norm(x, (x.shape[-1],)) for x in parts]
        h = torch.cat(parts, dim=1)
        return F.dropout(F.relu(self.edge_projection(h)), p=self.dropout, training=self.training)

    def logits(self, graph, h, ids):
        result = self.classifier(h)
        if self.attribute_skip:
            result = result + self.attribute_classifier(graph.attrs[ids])
        return result


class DualEncoder(nn.Module):
    def __init__(self, graph, config):
        super().__init__()
        self.structural = EdgeEncoder(graph, config, True)
        self.contextual = EdgeEncoder(graph, config, False)
        self.attribute_decoder = nn.Linear(config["hidden_dim"], graph.attrs.shape[1])
        self.context_decoder = nn.Linear(config["hidden_dim"], graph.context.shape[1])

    def forward(self, graph, ids, auxiliary=None):
        structural_nodes = self.structural.encode(graph)
        contextual_nodes = self.contextual.encode(graph)
        structural_edges = self.structural.edge_hidden(graph, structural_nodes, ids)
        contextual_edges = self.contextual.edge_hidden(graph, contextual_nodes, ids)
        result = {
            "structural": self.structural.logits(graph, structural_edges, ids),
            "contextual": self.contextual.logits(graph, contextual_edges, ids),
        }
        if auxiliary is not None:
            positive, negative, mask = auxiliary
            pos = graph.edges[:, positive]
            scores = torch.cat(
                [
                    (structural_nodes[pos[0]] * structural_nodes[pos[1]]).sum(-1),
                    (structural_nodes[negative[0]] * structural_nodes[negative[1]]).sum(-1),
                ]
            ) / math.sqrt(structural_nodes.shape[1])
            truth = torch.cat(
                [
                    torch.ones(len(positive), device=ids.device),
                    torch.zeros(negative.shape[1], device=ids.device),
                ]
            )
            result["topology"] = F.binary_cross_entropy_with_logits(scores, truth)
            hidden = self.structural.edge_hidden(
                graph, structural_nodes, ids[mask], torch.zeros_like(graph.attrs[ids[mask]])
            )
            result["attribute"] = F.mse_loss(self.attribute_decoder(hidden), graph.attrs[ids[mask]])
            result["context"] = F.mse_loss(
                self.context_decoder(contextual_edges), graph.context[ids]
            )
        return result


class MetaTeacher(nn.Module):
    def __init__(self, num_edges, num_classes=2):
        super().__init__()
        self.count_scale = math.log1p(num_edges)
        self.entropy_scale = math.log(num_classes)
        self.layers = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 3))

    def forward(self, raw_features):
        x = torch.cat(
            [
                raw_features[:, :5] / self.entropy_scale,
                raw_features[:, 5:7],
                torch.log1p(raw_features[:, 7:8]) / self.count_scale,
            ],
            dim=1,
        )
        outputs = self.layers(x)
        return (outputs[:, :2].softmax(-1), outputs[:, 2].sigmoid())
