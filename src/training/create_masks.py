import torch

from src.cli import PROCESSED, destination, run
from src.training.inputs import graph_parser, load_graph, ratio


def create(args):
    data = load_graph(args.graph)
    assert isinstance(data.x, torch.Tensor)
    generator = torch.Generator().manual_seed(args.seed)
    mask = torch.rand(data.x.shape, generator=generator) < args.mask_ratio
    torch.save(mask, destination(args.output))


def main(argv=None):
    cli = graph_parser("Save a feature-level random mask", PROCESSED / "masks.pt")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--mask-ratio", type=ratio, default=0.20)
    run(cli, create, argv)


if __name__ == "__main__":
    main()
