"""Rich-formatted application logger."""

from __future__ import annotations

import logging

from rich.logging import RichHandler

LOGGER_NAME = "qml_app"


def get_logger() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        logger.addHandler(RichHandler(show_path=False, log_time_format="[%X]"))
        logger.propagate = False
    return logger
