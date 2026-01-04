"""
Roundtripper abstractions for serialization backend benchmarking.

This module provides a clean hierarchy of classes for testing serialization backends:
- BaseRoundTripper: Abstract base with timing support
- BasePicklingRoundTripper: For pickle-style serializers (pickle, dill, cloudpickle, pyfory)
- BaseCacheRoundTripper: For cache-style backends (diskcache direct)
- BaseCacheDecoratorRoundTripper: For decorator-style caching (diskcache memoize, joblib)

Each roundtripper's `round_trip` method returns:
    (result_obj, serialize_time_ms, deserialize_time_ms, size_bytes)
"""

from __future__ import annotations

import gc
import pickle
import time
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Any

import cloudpickle
import dill
import pyfory
from diskcache import Cache, Disk
from joblib import Memory

DEFAULT_PROTOCOL = pickle.HIGHEST_PROTOCOL


# ============================================================================
# Backend Type Classification
# ============================================================================


class BackendType(Enum):
    """Classification of backend types for proper comparison."""

    SERIALIZER = "serializer"  # Pure in-memory serializers (no disk I/O)
    DISK_CACHE = "disk_cache"  # Disk-based caches (includes I/O overhead)
    DECORATOR_CACHE = "decorator_cache"  # Memoize/cache decorators


# ============================================================================
# Base Classes
# ============================================================================


class BaseRoundTripper(ABC):
    """Abstract base class for all roundtrippers with timing support."""

    name: str = "Base"
    backend_type: BackendType = BackendType.SERIALIZER

    @abstractmethod
    def round_trip(self, key: str, obj: object) -> tuple[object, float, float, int | None]:
        """
        Perform a roundtrip serialization/deserialization.

        Args:
            key: Unique key for this roundtrip (used by cache backends)
            obj: Object to serialize and deserialize

        Returns
        -------
            Tuple of (result_obj, serialize_time_ms, deserialize_time_ms, size_bytes)
        """
        raise NotImplementedError

    def clear(self) -> None:
        """Clear any cached data. Override in cache backends."""


# ============================================================================
# Pickle-Style Serializers
# ============================================================================


class BasePicklingRoundTripper(BaseRoundTripper):
    """Base class for pickle-style serializers (in-memory only)."""

    backend_type = BackendType.SERIALIZER

    @abstractmethod
    def serialize(self, obj: object) -> bytes:
        """Serialize object to bytes."""
        raise NotImplementedError

    @abstractmethod
    def deserialize(self, data: bytes) -> object:
        """Deserialize bytes to object."""
        raise NotImplementedError

    def round_trip(self, key: str, obj: object) -> tuple[object, float, float, int]:
        """Perform timed roundtrip with size measurement."""
        gc.collect()
        start = time.perf_counter()
        data = self.serialize(obj)
        ser_time = (time.perf_counter() - start) * 1000

        size = len(data)

        gc.collect()
        start = time.perf_counter()
        result = self.deserialize(data)
        deser_time = (time.perf_counter() - start) * 1000

        return result, ser_time, deser_time, size


class PickleRoundTripper(BasePicklingRoundTripper):
    """Standard library pickle serializer."""

    name = "Pickle (stdlib)"

    def __init__(self, protocol: int = DEFAULT_PROTOCOL) -> None:
        self.protocol = protocol

    def serialize(self, obj: object) -> bytes:
        return pickle.dumps(obj, protocol=self.protocol)

    def deserialize(self, data: bytes) -> object:
        return pickle.loads(data)


class DillRoundTripper(BasePicklingRoundTripper):
    """Dill serializer - handles closures, lambdas, and more."""

    name = "Dill"

    def __init__(self, protocol: int = DEFAULT_PROTOCOL) -> None:
        self.protocol = protocol

    def serialize(self, obj: object) -> bytes:
        # Note: dill.dumps doesn't have an 'ignore' parameter
        return dill.dumps(obj, protocol=self.protocol)

    def deserialize(self, data: bytes) -> object:
        return dill.loads(data)


class CloudpickleRoundTripper(BasePicklingRoundTripper):
    """Cloudpickle serializer - handles closures and lambdas."""

    name = "Cloudpickle"

    def __init__(self, protocol: int = DEFAULT_PROTOCOL) -> None:
        self.protocol = protocol

    def serialize(self, obj: object) -> bytes:
        return cloudpickle.dumps(obj, protocol=self.protocol)

    def deserialize(self, data: bytes) -> object:
        return cloudpickle.loads(data)


class PyForyRoundTripper(BasePicklingRoundTripper):
    """PyFory high-performance serializer."""

    name = "PyFory"

    def __init__(self, max_depth: int = 600, strict: bool = False) -> None:
        # strict=False enables numpy, pandas, functions, closures, etc.
        self.fory = pyfory.Fory(ref=True, strict=strict, max_depth=max_depth)

    def serialize(self, obj: object) -> bytes:
        return self.fory.dumps(obj)

    def deserialize(self, data: bytes) -> object:
        return self.fory.loads(data)


# ============================================================================
# Cache-Style Backends
# ============================================================================


class BaseCacheRoundTripper(BaseRoundTripper):
    """Base class for cache-style backends (includes disk I/O)."""

    backend_type = BackendType.DISK_CACHE

    @abstractmethod
    def set(self, key: str, obj: object) -> None:
        """Store object in cache."""
        raise NotImplementedError

    @abstractmethod
    def get(self, key: str) -> object:
        """Retrieve object from cache."""
        raise NotImplementedError

    def estimate_size(self, obj: object) -> int:
        """Estimate serialized size (default uses pickle)."""
        try:
            return len(pickle.dumps(obj, protocol=DEFAULT_PROTOCOL))
        except Exception:
            import sys

            return sys.getsizeof(obj)

    def round_trip(self, key: str, obj: object) -> tuple[object, float, float, int]:
        """Perform timed cache roundtrip with size estimation."""
        gc.collect()
        start = time.perf_counter()
        self.set(key, obj)
        ser_time = (time.perf_counter() - start) * 1000

        gc.collect()
        start = time.perf_counter()
        result = self.get(key)
        deser_time = (time.perf_counter() - start) * 1000

        size = self.estimate_size(obj)
        return result, ser_time, deser_time, size


class DiskCacheRoundTripper(BaseCacheRoundTripper):
    """DiskCache direct set/get backend."""

    name = "DiskCache (direct)"

    def __init__(self, path: Path, protocol: int = DEFAULT_PROTOCOL) -> None:
        self.cache = Cache(
            path.resolve().as_posix(),
            disk=Disk,
            disk_pickle_protocol=protocol,
        )

    def set(self, key: str, obj: object) -> None:
        self.cache.set(key, obj)

    def get(self, key: str) -> object:
        return self.cache.get(key)

    def clear(self) -> None:
        self.cache.clear()


# ============================================================================
# Decorator-Style Caching
# ============================================================================


class BaseCacheDecoratorRoundTripper(BaseRoundTripper):
    """Base class for decorator-style caching (memoize patterns)."""

    backend_type = BackendType.DECORATOR_CACHE

    def __init__(self) -> None:
        self._cached_fn: Any = None

    @abstractmethod
    def _create_cached_function(self) -> Any:
        """Create and return the cached identity function."""
        raise NotImplementedError

    def estimate_size(self, obj: object) -> int:
        """Estimate serialized size (default uses pickle)."""
        try:
            return len(pickle.dumps(obj, protocol=DEFAULT_PROTOCOL))
        except Exception:
            import sys

            return sys.getsizeof(obj)

    def round_trip(self, key: str, obj: object) -> tuple[object, float, float, int]:
        """
        Perform timed decorator roundtrip.

        First call: cache miss (serialize + store)
        Second call: cache hit (retrieve + deserialize)
        """
        # Create a fresh cached function for each roundtrip to ensure cache miss
        cached_fn = self._create_cached_function()

        gc.collect()
        # First call - cache miss (includes serialization)
        start = time.perf_counter()
        _ = cached_fn(obj)
        ser_time = (time.perf_counter() - start) * 1000

        gc.collect()
        # Second call - cache hit (includes deserialization)
        start = time.perf_counter()
        result = cached_fn(obj)
        deser_time = (time.perf_counter() - start) * 1000

        size = self.estimate_size(obj)
        return result, ser_time, deser_time, size


class DiskCacheDecoratorRoundTripper(BaseCacheDecoratorRoundTripper):
    """DiskCache memoize decorator backend."""

    name = "DiskCache (memoize)"

    def __init__(self, path: Path, protocol: int = DEFAULT_PROTOCOL) -> None:
        super().__init__()
        self.cache = Cache(
            path.resolve().as_posix(),
            disk=Disk,
            disk_pickle_protocol=protocol,
        )

    def _create_cached_function(self) -> Any:
        @self.cache.memoize()
        def identity(x: object) -> object:
            return x

        return identity

    def clear(self) -> None:
        self.cache.clear()


class JoblibMemoryRoundTripper(BaseCacheDecoratorRoundTripper):
    """Joblib Memory caching backend."""

    name = "Joblib Memory"

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.memory = Memory(location=path.resolve().as_posix(), verbose=0)

    def _create_cached_function(self) -> Any:
        @self.memory.cache
        def identity(x: object) -> object:
            return x

        return identity

    def clear(self) -> None:
        self.memory.clear()


# ============================================================================
# Factory Functions
# ============================================================================


def create_all_roundtrippers(
    cache_path: Path,
    protocol: int = DEFAULT_PROTOCOL,
) -> dict[str, BaseRoundTripper]:
    """
    Create all available roundtrippers.

    Args:
        cache_path: Base path for cache storage
        protocol: Pickle protocol version

    Returns
    -------
        Dictionary of {name: roundtripper} for all backends
    """
    cache_path.mkdir(parents=True, exist_ok=True)

    return {
        "Pickle (stdlib)": PickleRoundTripper(protocol),
        "Dill": DillRoundTripper(protocol),
        "Cloudpickle": CloudpickleRoundTripper(protocol),
        "PyFory": PyForyRoundTripper(max_depth=600, strict=False),
        "DiskCache (direct)": DiskCacheRoundTripper(cache_path / "diskcache_direct", protocol),
        "DiskCache (memoize)": DiskCacheDecoratorRoundTripper(
            cache_path / "diskcache_memoize", protocol
        ),
        "Joblib Memory": JoblibMemoryRoundTripper(cache_path / "joblib"),
    }


def create_serializer_roundtrippers(
    protocol: int = DEFAULT_PROTOCOL,
) -> dict[str, BasePicklingRoundTripper]:
    """Create only pure serializer roundtrippers (no disk I/O)."""
    return {
        "Pickle (stdlib)": PickleRoundTripper(protocol),
        "Dill": DillRoundTripper(protocol),
        "Cloudpickle": CloudpickleRoundTripper(protocol),
        "PyFory": PyForyRoundTripper(max_depth=600, strict=False),
    }


def create_cache_roundtrippers(
    cache_path: Path,
    protocol: int = DEFAULT_PROTOCOL,
) -> dict[str, BaseRoundTripper]:
    """Create only cache roundtrippers (includes disk I/O)."""
    cache_path.mkdir(parents=True, exist_ok=True)

    return {
        "DiskCache (direct)": DiskCacheRoundTripper(cache_path / "diskcache_direct", protocol),
        "DiskCache (memoize)": DiskCacheDecoratorRoundTripper(
            cache_path / "diskcache_memoize", protocol
        ),
        "Joblib Memory": JoblibMemoryRoundTripper(cache_path / "joblib"),
    }


def clear_all_caches(roundtrippers: dict[str, BaseRoundTripper]) -> None:
    """Clear all cache backends."""
    for rt in roundtrippers.values():
        rt.clear()
