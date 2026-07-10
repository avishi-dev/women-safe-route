import torch
import torch.nn as nn
from torch_geometric.nn import GATConv


class SafetyGAT(nn.Module):

    def __init__(self):

        super().__init__()

        self.gat1 = GATConv(
            7,
            32,
            heads=4
        )

        self.gat2 = GATConv(
            32*4,
            32
        )

        self.output = nn.Linear(
            32,
            1
        )

    def forward(self, data):

        x = self.gat1(
            data.x,
            data.edge_index
        )

        x = torch.relu(x)

        x = self.gat2(
            x,
            data.edge_index
        )

        x = torch.relu(x)

        return self.output(x)