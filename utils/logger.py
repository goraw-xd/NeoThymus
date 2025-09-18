# Logging utilities
"""Simple logging utility wrapping Python's logging.
"""
import logging


def get_logger(name: str = "neothymus", level=logging.INFO):
    logger = logging.getLogger(name)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(ch)
    logger.setLevel(level)
    return logger


if __name__ == "__main__":
    log = get_logger()
    log.info("logger working")