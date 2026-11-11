"""opsinfenster: carotenoid-antenna binding potential of PR-XR-clade rhodopsins."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("opsinfenster")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"
