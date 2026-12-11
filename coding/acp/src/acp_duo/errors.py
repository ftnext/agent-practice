from __future__ import annotations


class DuoError(Exception):
    """Base error with a process exit code."""

    exit_code = 2


class ConfigError(DuoError):
    exit_code = 2


class StartupError(DuoError):
    exit_code = 2


class AuthRequiredError(DuoError):
    exit_code = 3


class ModelSelectionError(DuoError):
    exit_code = 2


class StageTimeoutError(DuoError):
    exit_code = 2


class PipelineCancelled(DuoError):
    exit_code = 130
