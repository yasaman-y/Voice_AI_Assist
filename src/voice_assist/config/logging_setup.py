import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from voice_assist.config.settings import PROJECT_ROOT

LOG_DIR = PROJECT_ROOT / "logs"
_APP_LOG = LOG_DIR / "voice_assist.log"
_ERROR_LOG = LOG_DIR / "errors.log"

_CONFIGURED = False


def setup_logging(level: str = "INFO") -> Path:
    """Console + rotating files: all INFO+ in voice_assist.log, ERROR+ in errors.log."""
    global _CONFIGURED
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    numeric = getattr(logging, level.upper(), logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    err_fmt = logging.Formatter(
        "%(asctime)s %(levelname)s [%(name)s]\n%(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not _CONFIGURED:
        root = logging.getLogger()
        root.setLevel(numeric)

        app_handler = RotatingFileHandler(
            _APP_LOG, maxBytes=2_000_000, backupCount=5, encoding="utf-8"
        )
        app_handler.setLevel(logging.INFO)
        app_handler.setFormatter(fmt)

        err_handler = RotatingFileHandler(
            _ERROR_LOG, maxBytes=2_000_000, backupCount=5, encoding="utf-8"
        )
        err_handler.setLevel(logging.ERROR)
        err_handler.setFormatter(err_fmt)

        console = logging.StreamHandler()
        console.setLevel(numeric)
        console.setFormatter(fmt)

        root.addHandler(app_handler)
        root.addHandler(err_handler)
        root.addHandler(console)
        _CONFIGURED = True

    logging.getLogger("voice_assist").info(
        "Logging to %s and %s", _APP_LOG, _ERROR_LOG
    )
    return LOG_DIR