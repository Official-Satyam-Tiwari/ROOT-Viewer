"""GUI-independent data access and histogram helpers.

Everything here works without a display, so it can be used from scripts and
tested headlessly. The GUI in :mod:`root_viewer.gui` is a thin layer on top.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from typing import Optional, Sequence

import awkward as ak
import numpy as np
import uproot

__all__ = [
    "BranchError",
    "list_trees",
    "list_branches",
    "read_branch",
    "read_branches",
    "histogram_errors",
    "common_bins",
    "HistResult",
]

class BranchError(ValueError):
    """Raised when a branch cannot be turned into plottable numbers."""


def _is_tree_class(classname: str) -> bool:
    return classname in ("TTree", "ROOT::RNTuple", "ROOT::Experimental::RNTuple") or classname.startswith("TNtuple")


def list_trees(path: str | PathLike[str]) -> list[str]:
    """Return the names of all TTrees and RNTuples in a ROOT file, including
    those in sub-directories (as ``dir/tree``). Duplicate cycles are collapsed."""
    seen: dict[str, None] = {}
    with uproot.open(path) as f:
        for key, classname in f.classnames(recursive=True).items():
            if _is_tree_class(classname):
                seen.setdefault(key.split(";")[0], None)
    return list(seen)


def _branch_is_numeric(tree, name: str) -> bool:
    # TTree branches: decide from the interpretation without reading data.
    interp = getattr(tree[name], "interpretation", None)
    if interp is not None:
        dtype = getattr(interp, "to_dtype", None)
        if dtype is None:
            dtype = getattr(getattr(interp, "content", None), "to_dtype", None)
        if dtype is not None:
            return np.issubdtype(np.dtype(dtype), np.number) or np.dtype(dtype) == np.bool_
    # RNTuple fields and object branches: read one entry and look at it.
    try:
        sample = ak.flatten(tree[name].array(library="ak", entry_stop=1), axis=None)
        dtype = ak.to_numpy(sample).dtype
    except Exception:
        return False
    return np.issubdtype(dtype, np.number) or dtype == np.bool_


def list_branches(path: str | PathLike[str], tree: str, numeric_only: bool = True) -> list[str]:
    """Return the branch names of ``tree``.

    With ``numeric_only`` (default) only branches holding numbers (scalars or
    variable-length arrays of numbers) are returned; strings and objects that
    cannot be histogrammed are left out.
    """
    with uproot.open(path) as f:
        t = f[tree]
        names = list(t.keys())
        if not numeric_only:
            return names
        return [n for n in names if _branch_is_numeric(t, n)]


def _to_flat_float(arr, name: str) -> np.ndarray:
    try:
        flat = ak.to_numpy(ak.flatten(arr, axis=None))
    except Exception as exc:  # strings, records, ...
        raise BranchError(f"Branch '{name}' does not contain numeric data") from exc
    if not np.issubdtype(flat.dtype, np.number) and flat.dtype != np.bool_:
        raise BranchError(f"Branch '{name}' does not contain numeric data")
    return flat.astype(np.float64, copy=False)


def read_branch(
    path: str | PathLike[str],
    tree: str,
    branch: str,
    max_entries: Optional[int] = None,
) -> np.ndarray:
    """Read one branch as a flat float64 array.

    Variable-length (jagged) branches are flattened, so every element of every
    entry is included. Non-finite values are dropped.
    """
    stop = max_entries if max_entries and max_entries > 0 else None
    with uproot.open(path) as f:
        arr = f[tree][branch].array(library="ak", entry_stop=stop)
    flat = _to_flat_float(arr, branch)
    return flat[np.isfinite(flat)]


def read_branches(
    path: str | PathLike[str],
    tree: str,
    branch_x: str,
    branch_y: str,
    max_entries: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read two branches as paired flat arrays (for 2D histograms/scatter).

    Both branches must have the same structure per entry (e.g. both scalars,
    or jagged with equal lengths). Pairs with a non-finite member are dropped.
    """
    stop = max_entries if max_entries and max_entries > 0 else None
    with uproot.open(path) as f:
        t = f[tree]
        ax_ = t[branch_x].array(library="ak", entry_stop=stop)
        ay_ = t[branch_y].array(library="ak", entry_stop=stop)
    try:
        ax_, ay_ = ak.broadcast_arrays(ax_, ay_)
    except Exception as exc:
        raise BranchError(
            f"Branches '{branch_x}' and '{branch_y}' have incompatible shapes and cannot be paired"
        ) from exc
    x = _to_flat_float(ax_, branch_x)
    y = _to_flat_float(ay_, branch_y)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def common_bins(arrays: Sequence[np.ndarray], bins: int, log: bool = False) -> np.ndarray:
    """Bin edges covering all ``arrays`` together.

    With ``log`` the edges are logarithmically spaced over the positive values
    (non-positive values cannot be shown on a log axis).
    """
    data = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays]) if arrays else np.array([])
    if log:
        data = data[data > 0]
    if data.size == 0:
        raise BranchError("No values to histogram" + (" (log scale needs positive values)" if log else ""))
    lo, hi = float(data.min()), float(data.max())
    if lo == hi:
        pad = abs(lo) * 0.05 or 0.5
        lo, hi = (lo - pad, hi + pad) if not log else (lo / 1.1, hi * 1.1)
    if log:
        return np.logspace(np.log10(lo), np.log10(hi), bins + 1)
    return np.linspace(lo, hi, bins + 1)


@dataclass
class HistResult:
    counts: np.ndarray
    errors: np.ndarray
    edges: np.ndarray

    @property
    def centers(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])


def histogram_errors(data: np.ndarray, edges: np.ndarray, density: bool = False) -> HistResult:
    """Histogram with Poisson (sqrt N) uncertainties.

    With ``density`` the counts and errors are both scaled so that the
    histogram integrates to one; the relative error per bin stays 1/sqrt(N).
    """
    raw, edges = np.histogram(data, bins=edges)
    raw = raw.astype(float)
    err = np.sqrt(raw)
    if density:
        total = raw.sum()
        if total > 0:
            scale = 1.0 / (total * np.diff(edges))
            raw = raw * scale
            err = err * scale
    return HistResult(raw, err, edges)
