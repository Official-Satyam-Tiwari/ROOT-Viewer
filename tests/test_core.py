import awkward as ak
import numpy as np
import pytest
import uproot

from root_viewer.cli import main
from root_viewer.core import (
    BranchError,
    common_bins,
    histogram_errors,
    list_branches,
    list_trees,
    read_branch,
    read_branches,
)


@pytest.fixture
def root_file(tmp_path):
    path = tmp_path / "sample.root"
    rng = np.random.default_rng(1)
    energy = rng.exponential(100.0, 1000)
    energy[5] = np.nan
    with uproot.recreate(path) as f:
        # Classic TTree
        f.mktree("Singles", {"energy": np.float64, "time": np.float64, "nhits": np.int32})
        f["Singles"].extend({
            "energy": energy,
            "time": rng.normal(0, 1, 1000),
            "nhits": rng.integers(0, 5, 1000).astype(np.int32),
        })
        # Jagged TTree in a sub-directory
        f.mktree("sub/Hits", {"edep": "var * float64", "x": "var * float64"})
        f["sub/Hits"].extend({"edep": ak.Array([[1.0, 2.0], [], [3.0]]),
                              "x": ak.Array([[0.1, 0.2], [], [0.3]])})
        # RNTuple (uproot's default for dict assignment)
        f["ntuple"] = {"e": np.arange(4.0), "v": ak.Array([[1.0], [], [2.0, 3.0], []])}
    return path


def test_list_trees_includes_subdirectories_and_rntuples(root_file):
    assert list_trees(root_file) == ["Singles", "sub/Hits", "ntuple"]


def test_list_branches(root_file):
    assert set(list_branches(root_file, "Singles")) == {"energy", "time", "nhits"}
    assert {"edep", "x"} <= set(list_branches(root_file, "sub/Hits"))
    assert set(list_branches(root_file, "ntuple")) == {"e", "v"}


def test_rntuple_reading(root_file):
    np.testing.assert_array_equal(read_branch(root_file, "ntuple", "v"), [1, 2, 3])
    assert read_branch(root_file, "ntuple", "e", max_entries=2).size == 2


def test_read_branch_drops_nonfinite_and_limits_entries(root_file):
    assert read_branch(root_file, "Singles", "energy").size == 999
    assert read_branch(root_file, "Singles", "time", max_entries=10).size == 10
    assert read_branch(root_file, "Singles", "time", max_entries=0).size == 1000


def test_jagged_branches_are_flattened_and_paired(root_file):
    np.testing.assert_array_equal(read_branch(root_file, "sub/Hits", "edep"), [1, 2, 3])
    x, y = read_branches(root_file, "sub/Hits", "x", "edep")
    np.testing.assert_allclose(x, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(y, [1, 2, 3])


def test_pairing_scalars_with_nan(root_file):
    x, y = read_branches(root_file, "Singles", "energy", "time")
    assert x.size == y.size == 999


def test_common_bins_cover_all_arrays():
    edges = common_bins([np.array([0.0, 1.0]), np.array([5.0])], 10)
    assert edges[0] == 0 and edges[-1] == 5 and edges.size == 11


def test_common_bins_log_ignores_nonpositive():
    edges = common_bins([np.array([-1.0, 0.0, 1.0, 100.0])], 2, log=True)
    np.testing.assert_allclose(edges, [1, 10, 100])


def test_common_bins_constant_and_empty():
    assert common_bins([np.array([3.0, 3.0])], 4).size == 5
    with pytest.raises(BranchError):
        common_bins([np.array([-1.0])], 4, log=True)


def test_histogram_errors_density_integrates_to_one():
    data = np.random.default_rng(0).normal(size=5000)
    edges = np.linspace(-5, 5, 41)
    h = histogram_errors(data, edges, density=True)
    assert np.sum(h.counts * np.diff(edges)) == pytest.approx(1.0)
    raw = histogram_errors(data, edges)
    nz = raw.counts > 0
    np.testing.assert_allclose(h.errors[nz] / h.counts[nz], 1 / np.sqrt(raw.counts[nz]))


def test_cli_list(root_file, capsys):
    assert main(["--list", str(root_file)]) == 0
    out = capsys.readouterr().out
    assert "Singles" in out and "  energy" in out and "sub/Hits" in out


def test_cli_list_bad_file(tmp_path, capsys):
    assert main(["--list", str(tmp_path / "missing.root")]) == 1


# ---- cuts, ranges, stored histograms, stats, CSV
from root_viewer.core import hist_stats, list_histograms, read_histogram, write_csv  # noqa: E402


@pytest.fixture
def hist_file(tmp_path):
    path = tmp_path / "hists.root"
    rng = np.random.default_rng(2)
    with uproot.recreate(path) as f:
        f["h1"] = np.histogram(rng.normal(0, 1, 500), bins=20, range=(-5, 5))
        f["dir/h2"] = np.histogram2d(rng.normal(0, 1, 300), rng.normal(0, 1, 300), bins=10)
    return path


def test_cut_on_other_branch(root_file):
    t = read_branch(root_file, "Singles", "time", cut="(nhits == 2) & (energy > 50)")
    assert 0 < t.size < 1000
    x, e = read_branches(root_file, "sub/Hits", "x", "edep", cut="edep > 1.5")
    np.testing.assert_array_equal(e, [2.0, 3.0])
    np.testing.assert_array_equal(x, [0.2, 0.3])


def test_bad_cut_gives_clear_error(root_file):
    with pytest.raises(BranchError):
        read_branch(root_file, "Singles", "time", cut="nosuchbranch > 1")
    with pytest.raises(BranchError):
        read_branch(root_file, "Singles", "time", cut="energy >")


def test_fixed_range_bins():
    e = common_bins([np.array([1.0, 5.0])], 4, lo=0, hi=8)
    np.testing.assert_allclose(e, [0, 2, 4, 6, 8])
    e = common_bins([np.array([1.0, 50.0])], 2, log=True, lo=1)
    assert e[0] == pytest.approx(1) and e[-1] == pytest.approx(50)


def test_stored_histograms(hist_file):
    assert list_histograms(hist_file) == [("h1", 1), ("dir/h2", 2)]
    (counts, edges), stats = read_histogram(hist_file, "h1")
    assert counts.sum() == pytest.approx(500) and stats["Entries"] == 500
    (c2, xe, ye), _ = read_histogram(hist_file, "dir/h2")
    assert c2.shape == (10, 10)


def test_hist_stats_and_csv(tmp_path):
    s = hist_stats(np.array([-1.0, 0.5, 1.5, 9.0]), np.array([0.0, 1.0, 2.0]))
    assert (s["Underflow"], s["Overflow"], s["Mean"]) == (1, 1, pytest.approx(1.0))
    out = tmp_path / "h.csv"
    write_csv(out, np.array([1, 2]), np.array([0.0, 1.0, 2.0]))
    assert out.read_text().splitlines() == ["low,high,count", "0,1,1", "1,2,2"]
