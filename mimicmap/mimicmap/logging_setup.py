import logging
import logging.handlers
import sys
import threading

from .runtime_paths import user_data_dir


class _LogStream:
    def __init__(self, logger, level):
        self.logger = logger
        self.level = level
        self.buffer = ""

    def write(self, text):
        if not text:
            return 0
        self.buffer += str(text)
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if line.strip():
                self.logger.log(self.level, line.rstrip())
        return len(text)

    def flush(self):
        if self.buffer.strip():
            self.logger.log(self.level, self.buffer.rstrip())
        self.buffer = ""

    def isatty(self):
        return False


def configure_logging():
    log_path = user_data_dir() / "logs" / "mimicmap.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    if not any(getattr(handler, "_mimicmap_handler", False) for handler in root_logger.handlers):
        handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler._mimicmap_handler = True
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s] %(message)s"
        ))
        root_logger.addHandler(handler)

    sys.stdout = _LogStream(logging.getLogger("stdout"), logging.INFO)
    sys.stderr = _LogStream(logging.getLogger("stderr"), logging.ERROR)

    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            return sys.__excepthook__(exc_type, exc_value, exc_traceback)
        logging.getLogger("mimicmap").critical(
            "Необработанная ошибка",
            exc_info=(exc_type, exc_value, exc_traceback),
        )

    sys.excepthook = handle_exception

    if hasattr(threading, "excepthook"):
        def handle_thread_exception(args):
            logging.getLogger("mimicmap").critical(
                "Необработанная ошибка в потоке %s",
                args.thread.name if args.thread else "unknown",
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )

        threading.excepthook = handle_thread_exception

    logging.getLogger("mimicmap").info("Логирование запущено: %s", log_path)
    return log_path


def log_callback_exception(exc_type, exc_value, exc_traceback):
    logging.getLogger("mimicmap.gui").error(
        "Ошибка обработчика интерфейса",
        exc_info=(exc_type, exc_value, exc_traceback),
    )
