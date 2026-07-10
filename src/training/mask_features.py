import torch


def mask_nodes(x, mask_ratio=0.20):
    """
    Randomly masks COMPLETE NODE feature vectors.

    Parameters
    ----------
    x : Tensor
        Node feature matrix [num_nodes, num_features]

    Returns
    -------
    masked_x
    node_mask
    """

    num_nodes = x.size(0)

    node_mask = (
        torch.rand(num_nodes) < mask_ratio
    )

    masked_x = x.clone()

    masked_x[node_mask] = 0

    return masked_x, node_mask