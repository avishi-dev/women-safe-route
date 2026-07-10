import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv


class GATEncoder(nn.Module):

    def __init__(
        self,
        input_dim=7,
        hidden_dim=32,
        embedding_dim=64,
        heads=4,
        dropout=0.2
    ):

        super().__init__()

        self.gat1 = GATConv(
            input_dim,
            hidden_dim,
            heads=heads,
            dropout=dropout
        )

        self.gat2 = GATConv(
            hidden_dim * heads,
            embedding_dim,
            heads=1,
            concat=False,
            dropout=dropout
        )

    def forward(
        self,
        x,
        edge_index
    ):

        x = self.gat1(
            x,
            edge_index
        )

        x = F.elu(x)

        x = self.gat2(
            x,
            edge_index
        )

        return x


class FeatureDecoder(nn.Module):

    def __init__(
        self,
        embedding_dim=64,
        output_dim=7
    ):

        super().__init__()

        self.decoder = nn.Sequential(

            nn.Linear(
                embedding_dim,
                64
            ),

            nn.ReLU(),

            nn.Linear(
                64,
                output_dim
            )

        )

    def forward(
        self,
        embeddings
    ):

        return self.decoder(
            embeddings
        )


class GraphAutoEncoder(nn.Module):

    def __init__(self):

        super().__init__()

        self.encoder = GATEncoder()

        self.decoder = FeatureDecoder()

    def forward(
        self,
        data
    ):

        embeddings = self.encoder(
            data.x,
            data.edge_index
        )

        reconstruction = self.decoder(
            embeddings
        )

        return reconstruction, embeddings