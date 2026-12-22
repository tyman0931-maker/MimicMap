import os


def enumerate_camera_devices():
    """Return available cameras as (OpenCV index, display name) pairs."""
    if os.name == "nt":
        from pygrabber.dshow_graph import FilterGraph

        return list(enumerate(FilterGraph().get_input_devices()))

    import cv2

    devices = []
    for index in range(10):
        capture = cv2.VideoCapture(index)
        try:
            if capture.isOpened():
                devices.append((index, f"Camera {index}"))
        finally:
            capture.release()
    return devices


def camera_choice_labels(devices, selected_index):
    labels = {
        f"{name} [{index}]": index
        for index, name in devices
    }
    if selected_index is not None and selected_index not in labels.values():
        labels[f"Камера {selected_index} (не найдена)"] = selected_index
    if not labels:
        labels["Камеры не найдены"] = None
    return labels
