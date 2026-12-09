"""ROOT Viewer: a minimal desktop tool for quick plots of ROOT TTree branches."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("root-viewer")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
