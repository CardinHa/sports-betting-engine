from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from sbx.core.errors import ModelError


@runtime_checkable
class BettingModel(Protocol):
    name: str
    market: str

    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...
    def feature_names(self) -> list[str]: ...


class _ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, BettingModel] = {}

    def register(self, model: BettingModel) -> None:
        self._models[model.name] = model

    def get(self, name: str) -> BettingModel:
        if name not in self._models:
            raise ModelError(f"model not found: {name}")
        return self._models[name]

    def all_for_market(self, market: str) -> list[BettingModel]:
        return [m for m in self._models.values() if m.market == market]

    def clear(self) -> None:
        self._models.clear()


model_registry = _ModelRegistry()
