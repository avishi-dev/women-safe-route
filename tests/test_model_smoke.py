import torch
from torch_geometric.data import Data

from src.models.gat import GraphAutoEncoder
from src.training.loss import reconstruction_loss
from src.training.mask_features import mask_nodes


def make_fixture_graph() -> Data:
    return Data(
        x=torch.tensor(
            [
                [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
                [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
    )


@torch.inference_mode()
def test_autoencoder_smoke_shapes_and_finite_loss():
    data = make_fixture_graph()
    assert isinstance(data.x, torch.Tensor)
    # Mask every node so this smoke test cannot become flaky due to an empty mask.
    masked_x, node_mask = mask_nodes(data.x, mask_ratio=1.0)
    model = GraphAutoEncoder().cpu().eval()
    prediction, embeddings = model(Data(x=masked_x, edge_index=data.edge_index))

    assert prediction.device.type == embeddings.device.type == "cpu"
    assert prediction.shape == data.x.shape
    assert embeddings.shape == (data.num_nodes, 64)
    assert torch.isfinite(reconstruction_loss(prediction, data.x, node_mask)).item()


def test_mask_nodes_preserves_input_and_shape():
    data = make_fixture_graph()
    assert isinstance(data.x, torch.Tensor)
    original = data.x.clone()
    masked_x, node_mask = mask_nodes(data.x, mask_ratio=1.0)

    assert torch.equal(data.x, original)
    assert masked_x.shape == data.x.shape
    assert node_mask.shape == (data.num_nodes,)
    assert node_mask.all()
    assert torch.count_nonzero(masked_x) == 0
