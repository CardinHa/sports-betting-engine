from __future__ import annotations


class SbxError(Exception):
    """Base error for sbx."""


class ConfigError(SbxError):
    pass


class ProviderError(SbxError):
    pass


class DataError(SbxError):
    pass


class ModelError(SbxError):
    pass


class RiskError(SbxError):
    pass
