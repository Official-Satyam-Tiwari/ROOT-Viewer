"""GUI-independent data access and histogram helpers.

Everything here works without a display, so it can be used from scripts and
tested headlessly. The GUI in :mod:`root_viewer.gui` is a thin layer on top.
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from typing import Optional, Sequence

import re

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
    "list_histograms",
    "read_histogram",
    "hist_stats",
    "write_csv",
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


def _read(t, names: Sequence[str], cut: Optional[str], stop: Optional[int]):
    """Read ``names`` from tree ``t`` and apply an optional cut.

    The cut is a Python expression on branch names, e.g.
    ``(energy > 200) & (nhits == 2)``; numpy is available as ``np``.
    """
    cut = (cut or "").strip()
    cut_names: list[str] = []
    if cut:
        cut_names = [k for k in t.keys() if re.search(rf"(?<![\w.]){re.escape(k)}(?![\w])", cut)]
        if not cut_names:
            raise BranchError(f"The cut does not use any branch of this tree: {cut}")
    arrs = t.arrays(list(dict.fromkeys(list(names) + cut_names)), library="ak", entry_stop=stop)
    if cut:
        env = {k: arrs[k] for k in cut_names}
        env.update(np=np, abs=abs, sqrt=np.sqrt, log=np.log, exp=np.exp)
        try:
            # The user's own expression, evaluated locally on their own data.
            mask = eval(cut, {"__builtins__": {}}, env)
            arrs = arrs[mask]
        except Exception as exc:
            raise BranchError(f"Invalid cut '{cut}': {exc}") from exc
    return [arrs[n] for n in names]


def read_branch(
    path: str | PathLike[str],
    tree: str,
    branch: str,
    max_entries: Optional[int] = None,
    cut: Optional[str] = None,
) -> np.ndarray:
    """Read one branch as a flat float64 array.

    Variable-length (jagged) branches are flattened, so every element of every
    entry is included. Non-finite values are dropped.
    """
    stop = max_entries if max_entries and max_entries > 0 else None
    with uproot.open(path) as f:
        (arr,) = _read(f[tree], [branch], cut, stop)
    flat = _to_flat_float(arr, branch)
    return flat[np.isfinite(flat)]


def read_branches(
    path: str | PathLike[str],
    tree: str,
    branch_x: str,
    branch_y: str,
    max_entries: Optional[int] = None,
    cut: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read two branches as paired flat arrays (for 2D histograms/scatter).

    Both branches must have the same structure per entry (e.g. both scalars,
    or jagged with equal lengths). Pairs with a non-finite member are dropped.
    """
    stop = max_entries if max_entries and max_entries > 0 else None
    with uproot.open(path) as f:
        ax_, ay_ = _read(f[tree], [branch_x, branch_y], cut, stop)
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


def common_bins(arrays: Sequence[np.ndarray], bins: int, log: bool = False,
                lo: Optional[float] = None, hi: Optional[float] = None) -> np.ndarray:
    """Bin edges covering all ``arrays`` together.

    With ``log`` the edges are logarithmically spaced over the positive values
    (non-positive values cannot be shown on a log axis). ``lo``/``hi`` fix the
    range instead of taking it from the data.
    """
    if lo is not None and hi is not None:
        if hi <= lo or (log and lo <= 0):
            raise BranchError("Range must have min < max" + (" and min > 0 on a log axis" if log else ""))
        return np.logspace(np.log10(lo), np.log10(hi), bins + 1) if log else np.linspace(lo, hi, bins + 1)
    data = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays]) if arrays else np.array([])
    if log:
        data = data[data > 0]
    if data.size == 0:
        raise BranchError("No values to histogram" + (" (log scale needs positive values)" if log else ""))
    if lo is not None:
        data = data[data >= lo]
    if hi is not None:
        data = data[data <= hi]
    if data.size == 0:
        raise BranchError("No values inside the chosen range")
    lo = float(data.min()) if lo is None else lo
    hi = float(data.max()) if hi is None else hi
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


# ---------------------------------------------------------------- histograms
def list_histograms(path: str | PathLike[str]) -> list[tuple[str, int]]:
    """Return ``(name, dimension)`` for every stored TH1/TH2 (and profiles), including sub-directories."""
    seen: dict[str, int] = {}
    with uproot.open(path) as f:
        for key, cls in f.classnames(recursive=True).items():
            dim = 2 if cls.startswith("TH2") or cls == "TProfile2D" else 1 if cls.startswith("TH1") or cls == "TProfile" else 0
            if dim:
                seen.setdefault(key.split(";")[0], dim)
    return list(seen.items())


def read_histogram(path: str | PathLike[str], name: str):
    """Read a stored histogram.

    Returns ``(counts, edges)`` for 1D, ``(counts[x, y], xedges, yedges)`` for 2D,
    plus a dict of ROOT-style statistics.
    """
    with uproot.open(path) as f:
        h = f[name]
        arrays = h.to_numpy(flow=False)
        stats = {"Entries": int(h.member("fEntries"))}
        if len(arrays) == 2:
            flow = h.values(flow=True)
            stats.update(_weighted_stats(*arrays))
            stats["Underflow"], stats["Overflow"] = float(flow[0]), float(flow[-1])
    return arrays, stats


def _weighted_stats(counts, edges) -> dict:
    c = 0.5 * (edges[:-1] + edges[1:])
    w = float(np.sum(counts))
    if w <= 0:
        return {}
    mean = float(np.sum(counts * c) / w)
    return {"Mean": mean, "Std Dev": float(np.sqrt(max(np.sum(counts * (c - mean) ** 2) / w, 0.0)))}


def hist_stats(data: np.ndarray, edges: np.ndarray) -> dict:
    """ROOT-style statistics of ``data`` for a histogram with ``edges``:
    entries, mean and std dev of values inside the range, under- and overflow."""
    inside = data[(data >= edges[0]) & (data <= edges[-1])]
    return {
        "Entries": int(data.size),
        "Mean": float(inside.mean()) if inside.size else float("nan"),
        "Std Dev": float(inside.std()) if inside.size else float("nan"),
        "Underflow": int(np.sum(data < edges[0])),
        "Overflow": int(np.sum(data > edges[-1])),
    }


def write_csv(path: str | PathLike[str], counts: np.ndarray, *edges: np.ndarray) -> None:
    """Write a 1D (``counts, edges``) or 2D (``counts, xedges, yedges``) histogram as CSV."""
    if len(edges) == 1:
        e = edges[0]
        rows, header = np.column_stack([e[:-1], e[1:], counts]), "low,high,count"
    else:
        xe, ye = edges
        xl, yl = np.meshgrid(xe[:-1], ye[:-1], indexing="ij")
        xh, yh = np.meshgrid(xe[1:], ye[1:], indexing="ij")
        rows = np.column_stack([xl.ravel(), xh.ravel(), yl.ravel(), yh.ravel(), np.ravel(counts)])
        header = "x_low,x_high,y_low,y_high,count"
    np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt="%.10g")
