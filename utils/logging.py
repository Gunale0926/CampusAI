"""
Centralized logging configuration for CampusAI.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

from config import get_settings


def setup_logging(
    name: Optional[str] = None,
    level: Optional[str] = None,
    log_file: Optional[str] = None,
) -> logging.Logger:
    """
    Set up logging with consistent formatting across the application.

    Args:
        name: Logger name (defaults to root logger)
        level: Logging level (defaults to settings.log_level)
        log_file: Log file path (defaults to settings.log_file)

    Returns:
        Configured logger instance
    """
    settings = get_settings()

    # Get or create logger
    logger = logging.getLogger(name or "campusai")

    # Set level
    log_level = level or settings.log_level
    logger.setLevel(getattr(logging, log_level.upper()))

    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()

    # Create formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (if enabled)
    if settings.log_to_file:
        file_path = Path(log_file or settings.log_file)
        file_handler = logging.FileHandler(file_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # Prevent propagation to root logger
    logger.propagate = False

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with the specified name.

    Args:
        name: Logger name

    Returns:
        Logger instance
    """
    return logging.getLogger(f"campusai.{name}")
