"""Vera (Reality-Check Wearable): the shared AI code used by the notebooks and the app server."""
from .config import DEFAULT_SETTINGS, Settings
from .pipeline import RealityChecker

__all__ = ["RealityChecker", "Settings", "DEFAULT_SETTINGS"]
__version__ = "0.2.0"
