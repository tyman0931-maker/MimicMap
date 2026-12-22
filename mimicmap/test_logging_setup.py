import json
import logging

from mimicmap import logging_setup


def test_tracking_log_writes_json_lines(monkeypatch, tmp_path):
    logger = logging.getLogger("mimicmap.tracking")
    original_handlers = list(logger.handlers)
    original_propagate = logger.propagate
    for handler in original_handlers:
        logger.removeHandler(handler)
        handler.close()

    try:
        monkeypatch.setattr(logging_setup, "user_data_dir", lambda: tmp_path)
        logger = logging_setup.configure_tracking_logging()
        record = {
            "frame": 7,
            "face_found": True,
            "signals": {"osf_brow_left_raw": -0.3, "osf_brow_right_raw": 0.2},
            "outputs": {"BrowRightY": 0.7},
        }

        logging_setup.log_tracking_frame(logger, record)
        for handler in logger.handlers:
            handler.flush()

        log_path = tmp_path / "logs" / "tracking.jsonl"
        assert json.loads(log_path.read_text(encoding="utf-8").strip()) == record
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()
        for handler in original_handlers:
            logger.addHandler(handler)
        logger.propagate = original_propagate
