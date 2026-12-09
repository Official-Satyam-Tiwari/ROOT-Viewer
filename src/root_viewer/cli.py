"""Command-line entry point: ``root-viewer [FILE]``."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="root-viewer",
        description="Open a ROOT file in a desktop viewer for quick histograms and scatter plots.",
    )
    p.add_argument("file", nargs="?", help="ROOT file to open on start-up")
    p.add_argument("--list", action="store_true",
                   help="print the trees and numeric branches of FILE and exit (no GUI)")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list:
        if not args.file:
            print("root-viewer: --list needs a FILE", file=sys.stderr)
            return 2
        from .core import list_branches, list_trees

        try:
            trees = list_trees(args.file)
        except Exception as exc:
            print(f"root-viewer: cannot read {args.file}: {exc}", file=sys.stderr)
            return 1
        for tree in trees:
            print(tree)
            for branch in list_branches(args.file, tree):
                print(f"  {branch}")
        return 0

    try:
        from .gui import run
    except ImportError as exc:  # e.g. Python built without Tk
        print(f"root-viewer: the GUI could not start ({exc}). "
              "Make sure your Python has Tkinter (on Linux: install python3-tk).", file=sys.stderr)
        return 1
    run(args.file)
    return 0
