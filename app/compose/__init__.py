"""
Crate a dynamic registry of composable pipeline objects
"""

import importlib
import inspect
import pkgutil
from pathlib import Path
from typing import cast

from app.compose.sampler.interface import ISampler
from app.compose.sink.interface import ISink
from app.compose.source.interface import ISource
from app.compose.transform.interface import ITransformer

_REGISTRY = None


def _create_registry() -> dict[str, type[ISource | ISink | ITransformer | ISampler]]:
    """Builds and returns a list of registry of all available objects."""

    registry = {}

    # Walk through all modules in the parent package
    for _, module_name, _ in pkgutil.walk_packages([str(Path(__file__).parent)], prefix="app.compose."):
        module = importlib.import_module(module_name)
        for _name, obj in inspect.getmembers(module):
            if (
                True
                and inspect.isclass(obj)
                and any(issubclass(obj, interface) for interface in [ISink, ISource, ITransformer, ISampler])
                and obj is not ISink
                and obj is not ISource
                and obj is not ITransformer
                and obj is not ISampler
                and hasattr(obj, "name")
            ):
                name = cast(ISink | ISource | ITransformer | ISampler, obj).name
                registry[name] = obj

    return registry


def get_registry() -> dict:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _create_registry()  # your walk
    return _REGISTRY
