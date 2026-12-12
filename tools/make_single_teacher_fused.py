#!/usr/bin/env python3
"""Build a corrected-Gaussian target from one full-outer distribution teacher."""
import argparse
from pathlib import Path

from ablation.build_targets import BudgetProtocol, build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--budget', required=True, type=int, choices=(250, 500, 1000))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--fold', required=True, type=int)
    args = parser.parse_args()
    protocol = BudgetProtocol(args.budget, args.seed, args.fold, root=args.assets)
    build(protocol, args.source, args.out, 'corrected_gaussian', single=True)


if __name__ == '__main__':
    main()
