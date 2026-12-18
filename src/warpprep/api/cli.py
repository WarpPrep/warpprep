import argparse
from . import register


def main():
    parser = argparse.ArgumentParser(prog="warpprep")
    sub = parser.add_subparsers(required=True)
    hmc = sub.add_parser("motion", help="Estimate native-grid rigid motion")
    hmc.add_argument("path")
    hmc.add_argument("output")
    group = hmc.add_mutually_exclusive_group()
    group.add_argument("--reference-index", type=int, help="Zero-based, defaults to 8")
    group.add_argument("--reference", help="External 3D reference on the same grid")
    hmc.add_argument("--batch", type=int, default=24)
    hmc.add_argument("--device", default="cuda")
    hmc.add_argument("--sampling", choices=["anatomical", "stored"], default="anatomical")
    hmc.add_argument("--mode", choices=["base", "gate"], default="base")
    hmc.add_argument("--write-corrected", action="store_true")
    register(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
