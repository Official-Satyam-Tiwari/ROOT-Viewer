# ROOT Viewer

[![CI](https://github.com/Official-Satyam-Tiwari/ROOT-Viewer/actions/workflows/ci.yml/badge.svg)](https://github.com/Official-Satyam-Tiwari/ROOT-Viewer/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/root-viewer.svg)](https://pypi.org/project/root-viewer/)
[![Python](https://img.shields.io/pypi/pyversions/root-viewer.svg)](https://pypi.org/project/root-viewer/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19886724.svg)](https://doi.org/10.5281/zenodo.19886724)

A small desktop app for taking a quick look at [ROOT](https://root.cern) files: pick a tree and a branch and get a histogram or scatter plot in a few clicks. It reads files with [uproot](https://github.com/scikit-hep/uproot5), so it does not need a ROOT installation.

![ROOT Viewer desktop app showing a 1D energy histogram with a ROOT-style stat box](https://raw.githubusercontent.com/Official-Satyam-Tiwari/ROOT-Viewer/main/docs/screenshot.png)

**Try it in your browser:** [official-satyam-tiwari.github.io/root-viewer](https://official-satyam-tiwari.github.io/root-viewer/) (runs locally with Pyodide; your file is not uploaded).

## Installation

```bash
pip install root-viewer
```

Python 3.10 or later is needed. The GUI uses Tkinter, which comes with Python on Windows and macOS; on Linux you may need to install it separately (for example `sudo apt install python3-tk`).

To install from source:

```bash
git clone https://github.com/Official-Satyam-Tiwari/ROOT-Viewer.git
cd ROOT-Viewer
pip install .
```

## Usage

```bash
root-viewer                   # open the window and load a file from there
root-viewer data.root         # open a file directly
root-viewer --list data.root  # print trees and numeric branches, no GUI
python -m root_viewer         # same as root-viewer
```

In the window:

1. **Load ROOT File** and choose a tree or a stored histogram (items in sub-directories are listed as `dir/name`; histograms are marked `[TH1]` / `[TH2]` and are drawn as soon as you pick them).
2. Choose a plot type and the branch(es), and optionally type a **cut** such as `(energy > 200) & (nhits == 2)`.
3. Optionally open **Show Parameters** to set bins, axis ranges, colors, opacity, log axes, error bars, normalization and the stat box.
4. **Generate Plot**. The Matplotlib toolbar below the plot can zoom, pan and save the figure; **Export histogram as CSV** saves the bin contents.

### Plot types

| Type | Branches | Options |
|---|---|---|
| 1D Hist | X | bins, line width, Poisson error bars, normalization to unit area, log X/Y |
| 2D Hist | X, Y | X and Y bins, color map, log X/Y/Z |
| Scatter | X, Y | marker style and size, color, log X/Y |
| Overlaid Hist | two branches | common binning, error bars, normalization, log X/Y |

### Notes on the data

- Only numeric branches are offered. Variable-length (jagged) branches are flattened, so every element of every entry is plotted; for 2D plots the two branches must have the same length per entry.
- NaN and infinite values are skipped. With a log axis, bins are spaced logarithmically over the positive values.
- Cuts are Python expressions on branch names, combined with `&`, `|` and `~`; `np`, `abs`, `sqrt`, `log` and `exp` can be used. The cut is applied per entry (or per element for variable-length branches).
- The stat box shows entries, mean and standard deviation (inside the plotted range), and under/overflow, like ROOT.
- The **Entry limit** (default 100 000) reads only the first N entries for speed. Leave it empty or set it to 0 to read the whole tree.
- Error bars are √N per bin; with normalization they are scaled the same way as the counts.

## Using the reader from Python

The data-access functions work without the GUI:

```python
from root_viewer.core import list_trees, list_branches, read_branch

trees = list_trees("data.root")
energy = read_branch("data.root", "Singles", "energy", max_entries=100_000)
```

## Development

```bash
pip install -e ".[test]"
pytest
```

To make a release, push a tag such as `v1.1.0` (`git tag v1.1.0 && git push origin v1.1.0`) or create a GitHub release with that tag. The version is taken from the tag, and the `Publish to PyPI` workflow uploads the package.

## Citation

If you use ROOT Viewer in your work, please cite it via its Zenodo DOI: [10.5281/zenodo.19886724](https://doi.org/10.5281/zenodo.19886724).

## License

MIT. See [LICENSE](LICENSE).

*Developed by Satyam Tiwari.*
