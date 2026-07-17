"""
logger.py - Centralized Structured Logging Utility

Provides a consistent logging interface across all modules.
Uses Python's standard logging with structured formatting.
"""

import logging
import sys
from typing import Optional


def get_logger(name: str, level: Optional[int] = None) -> logging.Logger:
    """
    Returns a configured logger instance for the given module name.
    
    Args:
        name: Logger name (typically __name__ of the calling module)
        level: Optional log level override (defaults to INFO)
    
    Returns:
        Configured Logger instance
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if logger already configured
    if logger.handlers:
        return logger

    log_level = level or logging.INFO
    logger.setLevel(log_level)

    # Console handler with structured format
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(log_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # Prevent log propagation to root logger to avoid duplicate entries
    logger.propagate = False

    return logger
