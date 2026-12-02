"""A minimal name -> object registry used for every configurable choice."""

from collections.abc import Callable
from typing import Any


class Registry:
    """Maps a config name to a class or function.

    Example
    -------
    >>> SCHEDULES = Registry("beta schedule")
    >>> @SCHEDULES.register("linear")
    ... def linear(cfg): ...
    >>> SCHEDULES.get("linear")
    """

    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Any] = {}

    def register(self, name: str) -> Callable[[Any], Any]:
        def decorator(obj):
            if name in self._items:
                raise KeyError(f"{self.kind} '{name}' is already registered")
            self._items[name] = obj
            return obj

        return decorator

    def get(self, name: str) -> Any:
        if name not in self._items:
            raise ValueError(f"Unknown {self.kind} '{name}', expected one of {sorted(self._items)}")
        return self._items[name]

    def build(self, name: str, *args, **kwargs) -> Any:
        return self.get(name)(*args, **kwargs)

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def names(self) -> list[str]:
        return sorted(self._items)
