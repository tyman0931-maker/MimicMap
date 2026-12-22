from mimicmap.camera_devices import camera_choice_labels


def test_camera_choices_use_device_names_and_keep_saved_index():
    choices = camera_choice_labels(
        [(0, "Integrated Camera"), (2, "USB Video Device")],
        selected_index=2,
    )

    assert choices == {
        "Integrated Camera [0]": 0,
        "USB Video Device [2]": 2,
    }


def test_camera_choices_keep_missing_saved_camera_visible():
    choices = camera_choice_labels([(1, "USB Camera")], selected_index=0)

    assert choices["Камера 0 (не найдена)"] == 0
    assert choices["USB Camera [1]"] == 1


def test_camera_choices_show_empty_state():
    assert camera_choice_labels([], selected_index=None) == {
        "Камеры не найдены": None
    }
