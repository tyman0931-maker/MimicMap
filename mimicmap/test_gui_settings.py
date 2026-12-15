import json

import pytest

from mimicmap.gui_settings import load_settings, save_settings


def test_gui_settings_round_trip(tmp_path):
    path = tmp_path / "MimicMap" / "gui_settings.json"
    settings = {
        "source": "hybrid",
        "openseeface_dir": "D:/OpenSeeFace",
        "sensitivities": {"mouth_open": 65},
    }

    save_settings(settings, path)

    assert load_settings(path) == settings


def test_missing_gui_settings_use_defaults(tmp_path):
    assert load_settings(tmp_path / "missing.json") == {}


def test_invalid_gui_settings_root_is_reported(tmp_path):
    path = tmp_path / "gui_settings.json"
    path.write_text(json.dumps(["not", "an", "object"]), encoding="utf-8")

    with pytest.raises(ValueError, match="JSON object"):
        load_settings(path)
