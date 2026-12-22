import json
import os
import tempfile
from pathlib import Path

SETTINGS_PATH = (
    Path(os.environ.get("APPDATA", str(Path.home() / ".config")))
    / "MimicMap"
    / "gui_settings.json"
)


def load_settings(path=SETTINGS_PATH):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            settings = json.load(stream)
    except FileNotFoundError:
        return {}
    if not isinstance(settings, dict):
        raise ValueError("GUI settings must be a JSON object")
    return settings


def save_settings(settings, path=SETTINGS_PATH):
    if not isinstance(settings, dict):
        raise TypeError("GUI settings must be a dictionary")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name,
            suffix=".tmp",
            delete=False,
        ) as stream:
            json.dump(settings, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            temporary_path = Path(stream.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
