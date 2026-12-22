import os
import sys
from pathlib import Path


def resource_path(relative_path):
    if getattr(sys, "frozen", False):
        root = Path(sys._MEIPASS)
    else:
        root = Path(__file__).resolve().parents[1]
    return root / relative_path


def app_resource_dir():
    # Packaged builds put the profile, camera model and icon in a subdirectory.
    return resource_path("mimicmap" if getattr(sys, "frozen", False) else ".")


def user_data_dir():
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        base = str(Path.home() / "AppData" / "Local")
    return Path(base) / "MimicMap"
