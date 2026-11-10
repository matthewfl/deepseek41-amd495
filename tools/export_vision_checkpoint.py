#!/usr/bin/env python3
"""Export the optional official V4.1 vision component into server-owned state."""
import argparse
from pathlib import Path
from prepare_checkpoint import prepare_vision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    print(prepare_vision(args.checkpoint, args.state))


if __name__ == "__main__":
    main()
