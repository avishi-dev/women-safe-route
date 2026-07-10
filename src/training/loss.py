import torch.nn.functional as F


def reconstruction_loss(
    prediction,
    target,
    node_mask
):
    """
    Computes reconstruction loss ONLY
    on masked nodes.
    """

    prediction = prediction[node_mask]

    target = target[node_mask]

    return F.mse_loss(
        prediction,
        target
    )