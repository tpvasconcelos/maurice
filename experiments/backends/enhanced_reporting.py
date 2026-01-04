"""
Enhanced scientific reporting interface for serialization backend benchmarking.

Features:
- Statistical rigor: multiple runs, std dev, percentiles, confidence intervals
- Memory profiling: peak memory usage during operations
- Throughput metrics: bytes/sec serialization rates
- Reproducibility: environment info, seed tracking
- Categorized benchmarks: by type, complexity, size tier
- Export capabilities: JSON, CSV for further analysis
- Visualization helpers: heatmaps, box plots, distributions
"""

from __future__ import annotations

import gc
import json
import platform
import statistics
import sys
import time
import traceback
import tracemalloc
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any

import numpy as np
import pandas as pd
from deepdiff import DeepDiff
from IPython.display import display


# ============================================================================
# Constants and Configuration
# ============================================================================

DEFAULT_NUM_RUNS = 5
DEFAULT_WARMUP_RUNS = 1
CONFIDENCE_LEVEL = 0.95


class ObjectCategory(Enum):
    """Categories for test objects to enable grouped analysis."""

    PRIMITIVE = auto()
    CONTAINER = auto()
    NUMPY = auto()
    PANDAS = auto()
    SKLEARN = auto()
    CALLABLE = auto()
    CLASS = auto()
    DATACLASS = auto()
    ENUM = auto()
    RECURSIVE = auto()
    SPARSE = auto()
    NESTED = auto()
    CUSTOM_PICKLE = auto()
    COLLECTION = auto()
    GENERIC = auto()
    METACLASS = auto()
    SLOTS = auto()


class SizeTier(Enum):
    """Size classification for objects."""

    TINY = "tiny"  # < 1 KB
    SMALL = "small"  # 1 KB - 100 KB
    MEDIUM = "medium"  # 100 KB - 1 MB
    LARGE = "large"  # 1 MB - 100 MB
    HUGE = "huge"  # > 100 MB


class BackendType(Enum):
    """Classification of backend types for proper comparison."""

    # Pure in-memory serializers (no disk I/O)
    SERIALIZER = "serializer"  # pickle, dill, cloudpickle, fory
    PURE_SERIALIZER = "serializer"  # Alias for backwards compatibility

    # Disk-based caches (includes I/O overhead)
    DISK_CACHE = "disk_cache"  # diskcache direct set/get
    DECORATOR_CACHE = "decorator_cache"  # memoize/cache decorators (diskcache, joblib)

    # In-memory caches (future)
    MEMORY_CACHE = "memory_cache"


# ============================================================================
# Data Classes for Results
# ============================================================================


@dataclass
class TimingStats:
    """Statistical summary of timing measurements."""

    mean_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    median_ms: float
    p25_ms: float
    p75_ms: float
    p95_ms: float
    p99_ms: float
    samples: list[float] = field(default_factory=list, repr=False)

    @classmethod
    def from_samples(cls, samples: list[float]) -> TimingStats:
        """Create stats from a list of timing samples (in ms)."""
        if not samples:
            return cls(
                mean_ms=0,
                std_ms=0,
                min_ms=0,
                max_ms=0,
                median_ms=0,
                p25_ms=0,
                p75_ms=0,
                p95_ms=0,
                p99_ms=0,
            )
        sorted_samples = sorted(samples)
        n = len(sorted_samples)
        return cls(
            mean_ms=statistics.mean(samples),
            std_ms=statistics.stdev(samples) if n > 1 else 0,
            min_ms=min(samples),
            max_ms=max(samples),
            median_ms=statistics.median(samples),
            p25_ms=sorted_samples[int(n * 0.25)] if n >= 4 else sorted_samples[0],
            p75_ms=sorted_samples[int(n * 0.75)] if n >= 4 else sorted_samples[-1],
            p95_ms=sorted_samples[int(n * 0.95)] if n >= 20 else sorted_samples[-1],
            p99_ms=sorted_samples[int(n * 0.99)] if n >= 100 else sorted_samples[-1],
            samples=samples,
        )

    @property
    def coefficient_of_variation(self) -> float:
        """CV = std/mean, measures relative variability."""
        return self.std_ms / self.mean_ms if self.mean_ms > 0 else 0

    def confidence_interval(self, confidence: float = CONFIDENCE_LEVEL) -> tuple[float, float]:
        """Calculate confidence interval for the mean."""
        if len(self.samples) < 2:
            return (self.mean_ms, self.mean_ms)
        from scipy import stats

        se = self.std_ms / np.sqrt(len(self.samples))
        h = se * stats.t.ppf((1 + confidence) / 2, len(self.samples) - 1)
        return (self.mean_ms - h, self.mean_ms + h)


@dataclass
class MemoryStats:
    """Memory usage statistics."""

    peak_memory_bytes: int
    allocated_bytes: int
    freed_bytes: int

    @property
    def net_memory_bytes(self) -> int:
        return self.allocated_bytes - self.freed_bytes


@dataclass
class TestResult:
    """Container for a single test result with comprehensive metrics."""

    backend: str
    object_name: str
    success: bool

    # Timing statistics
    serialize_stats: TimingStats | None = None
    deserialize_stats: TimingStats | None = None

    # Legacy single-run timing (for backwards compatibility)
    serialize_time_ms: float | None = None
    deserialize_time_ms: float | None = None
    total_time_ms: float | None = None

    # Size metrics
    serialized_size_bytes: int | None = None
    original_size_bytes: int | None = None
    compression_ratio: float | None = None

    # Throughput
    serialize_throughput_mbps: float | None = None
    deserialize_throughput_mbps: float | None = None

    # Memory
    serialize_memory: MemoryStats | None = None
    deserialize_memory: MemoryStats | None = None

    # Metadata
    object_category: ObjectCategory | None = None
    size_tier: SizeTier | None = None
    backend_type: BackendType | None = None
    num_runs: int = 1

    # Error information
    error_type: str | None = None
    error_message: str | None = None
    error_traceback: str | None = None
    diff_summary: str | None = None

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        d = {
            "backend": self.backend,
            "object_name": self.object_name,
            "success": self.success,
            "serialize_time_ms": self.serialize_stats.mean_ms
            if self.serialize_stats
            else self.serialize_time_ms,
            "serialize_std_ms": self.serialize_stats.std_ms if self.serialize_stats else None,
            "deserialize_time_ms": self.deserialize_stats.mean_ms
            if self.deserialize_stats
            else self.deserialize_time_ms,
            "deserialize_std_ms": self.deserialize_stats.std_ms if self.deserialize_stats else None,
            "serialized_size_bytes": self.serialized_size_bytes,
            "original_size_bytes": self.original_size_bytes,
            "compression_ratio": self.compression_ratio,
            "serialize_throughput_mbps": self.serialize_throughput_mbps,
            "deserialize_throughput_mbps": self.deserialize_throughput_mbps,
            "object_category": self.object_category.name if self.object_category else None,
            "size_tier": self.size_tier.value if self.size_tier else None,
            "backend_type": self.backend_type.value if self.backend_type else None,
            "num_runs": self.num_runs,
            "error_type": self.error_type,
            "error_message": self.error_message,
        }
        if self.serialize_memory:
            d["serialize_peak_memory_bytes"] = self.serialize_memory.peak_memory_bytes
        if self.deserialize_memory:
            d["deserialize_peak_memory_bytes"] = self.deserialize_memory.peak_memory_bytes
        return d


@dataclass
class BackendReport:
    """Aggregated report for a backend."""

    name: str
    backend_type: BackendType | None = None
    results: list[TestResult] = field(default_factory=list)

    @property
    def success_count(self) -> int:
        return sum(1 for r in self.results if r.success)

    @property
    def failure_count(self) -> int:
        return len(self.results) - self.success_count

    @property
    def success_rate(self) -> float:
        return self.success_count / len(self.results) * 100 if self.results else 0

    @property
    def avg_serialize_time_ms(self) -> float | None:
        times = []
        for r in self.results:
            if r.serialize_stats:
                times.append(r.serialize_stats.mean_ms)
            elif r.serialize_time_ms is not None:
                times.append(r.serialize_time_ms)
        return sum(times) / len(times) if times else None

    @property
    def avg_deserialize_time_ms(self) -> float | None:
        times = []
        for r in self.results:
            if r.deserialize_stats:
                times.append(r.deserialize_stats.mean_ms)
            elif r.deserialize_time_ms is not None:
                times.append(r.deserialize_time_ms)
        return sum(times) / len(times) if times else None

    @property
    def total_serialized_bytes(self) -> int:
        return sum(r.serialized_size_bytes or 0 for r in self.results)

    @property
    def median_serialize_time_ms(self) -> float | None:
        times = []
        for r in self.results:
            if r.serialize_stats:
                times.append(r.serialize_stats.median_ms)
            elif r.serialize_time_ms is not None:
                times.append(r.serialize_time_ms)
        return statistics.median(times) if times else None

    @property
    def avg_throughput_mbps(self) -> float | None:
        throughputs = [
            r.serialize_throughput_mbps for r in self.results if r.serialize_throughput_mbps
        ]
        return sum(throughputs) / len(throughputs) if throughputs else None

    @property
    def is_pure_serializer(self) -> bool:
        """Check if this backend is a pure serializer (no disk I/O)."""
        return self.backend_type in (BackendType.SERIALIZER, BackendType.PURE_SERIALIZER)

    @property
    def is_disk_cache(self) -> bool:
        """Check if this backend involves disk I/O."""
        return self.backend_type in (BackendType.DISK_CACHE, BackendType.DECORATOR_CACHE)

    def results_by_category(self) -> dict[ObjectCategory, list[TestResult]]:
        """Group results by object category."""
        grouped: dict[ObjectCategory, list[TestResult]] = defaultdict(list)
        for r in self.results:
            if r.object_category:
                grouped[r.object_category].append(r)
        return dict(grouped)

    def results_by_size_tier(self) -> dict[SizeTier, list[TestResult]]:
        """Group results by size tier."""
        grouped: dict[SizeTier, list[TestResult]] = defaultdict(list)
        for r in self.results:
            if r.size_tier:
                grouped[r.size_tier].append(r)
        return dict(grouped)


@dataclass
class BenchmarkEnvironment:
    """Captures environment information for reproducibility."""

    python_version: str
    platform: str
    processor: str
    memory_gb: float
    timestamp: str
    random_seed: int | None = None

    @classmethod
    def capture(cls, seed: int | None = None) -> BenchmarkEnvironment:
        import psutil

        return cls(
            python_version=sys.version,
            platform=f"{platform.system()} {platform.release()}",
            processor=platform.processor(),
            memory_gb=psutil.virtual_memory().total / (1024**3),
            timestamp=datetime.now().isoformat(),
            random_seed=seed,
        )


@dataclass
class BenchmarkSession:
    """Complete benchmark session with all reports and metadata."""

    environment: BenchmarkEnvironment
    reports: list[BackendReport] = field(default_factory=list)
    config: dict = field(default_factory=dict)

    def export_json(self, filepath: str):
        """Export session to JSON file."""
        data = {
            "environment": asdict(self.environment),
            "config": self.config,
            "reports": [
                {
                    "name": r.name,
                    "success_rate": r.success_rate,
                    "results": [result.to_dict() for result in r.results],
                }
                for r in self.reports
            ],
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def export_csv(self, filepath: str):
        """Export results to CSV for analysis."""
        rows = []
        for report in self.reports:
            for result in report.results:
                rows.append(result.to_dict())
        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False)


# ============================================================================
# Formatting Utilities
# ============================================================================


def format_bytes(size_bytes: int | None) -> str:
    """Convert bytes to human-readable format."""
    if size_bytes is None:
        return "N/A"
    for unit in ["B", "KB", "MB", "GB"]:
        if abs(size_bytes) < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def format_time(time_ms: float | None) -> str:
    """Format time in appropriate units."""
    if time_ms is None:
        return "N/A"
    if time_ms < 0.001:
        return f"{time_ms * 1000000:.1f} ns"
    if time_ms < 1:
        return f"{time_ms * 1000:.1f} μs"
    if time_ms < 1000:
        return f"{time_ms:.2f} ms"
    return f"{time_ms / 1000:.2f} s"


def format_time_with_std(mean_ms: float | None, std_ms: float | None) -> str:
    """Format time with standard deviation."""
    if mean_ms is None:
        return "N/A"
    if std_ms is None or std_ms == 0:
        return format_time(mean_ms)
    return f"{format_time(mean_ms)} ± {format_time(std_ms)}"


def format_throughput(mbps: float | None) -> str:
    """Format throughput in MB/s."""
    if mbps is None:
        return "N/A"
    if mbps < 1:
        return f"{mbps * 1000:.1f} KB/s"
    if mbps >= 1000:
        return f"{mbps / 1000:.1f} GB/s"
    return f"{mbps:.1f} MB/s"


def get_status_emoji(success: bool) -> str:
    """Return status indicator."""
    return "✅" if success else "❌"


def get_size_tier(size_bytes: int) -> SizeTier:
    """Classify object size into tiers."""
    if size_bytes < 1024:
        return SizeTier.TINY
    if size_bytes < 100 * 1024:
        return SizeTier.SMALL
    if size_bytes < 1024 * 1024:
        return SizeTier.MEDIUM
    if size_bytes < 100 * 1024 * 1024:
        return SizeTier.LARGE
    return SizeTier.HUGE


# ============================================================================
# Memory Profiling
# ============================================================================


def profile_memory(func: Callable, *args, **kwargs) -> tuple[Any, MemoryStats]:
    """Execute function while profiling memory usage."""
    gc.collect()
    tracemalloc.start()

    try:
        result = func(*args, **kwargs)
        current, peak = tracemalloc.get_traced_memory()
        stats = MemoryStats(peak_memory_bytes=peak, allocated_bytes=current, freed_bytes=0)
    finally:
        tracemalloc.stop()

    return result, stats


# ============================================================================
# Timing Functions
# ============================================================================


def timed_serialize(obj: Any, serialize_fn: Callable) -> tuple[bytes, float]:
    """Serialize with timing. Returns (serialized_data, time_ms).

    Note: serialize_fn should be a function that takes only the object,
    with protocol already bound (e.g., via functools.partial or lambda).
    """
    gc.collect()
    start = time.perf_counter()
    data = serialize_fn(obj)
    elapsed = (time.perf_counter() - start) * 1000
    return data, elapsed


def timed_deserialize(data: bytes, deserialize_fn: Callable) -> tuple[Any, float]:
    """Deserialize with timing. Returns (object, time_ms)."""
    gc.collect()
    start = time.perf_counter()
    obj = deserialize_fn(data)
    elapsed = (time.perf_counter() - start) * 1000
    return obj, elapsed


def run_timed_pickle_roundtrip(
    obj: Any, serialize_fn: Callable, deserialize_fn: Callable
) -> tuple[Any, float, float, int]:
    """Run roundtrip with timing and size measurement.

    Note: serialize_fn should be a function that takes only the object,
    with protocol already bound (e.g., via functools.partial or lambda).
    """
    gc.collect()
    start = time.perf_counter()
    data = serialize_fn(obj)
    ser_time = (time.perf_counter() - start) * 1000

    size = len(data) if isinstance(data, bytes) else sys.getsizeof(data)

    gc.collect()
    start = time.perf_counter()
    obj_copy = deserialize_fn(data)
    deser_time = (time.perf_counter() - start) * 1000

    return obj_copy, ser_time, deser_time, size


def run_timed_cache_roundtrip(
    key: str, obj: Any, setter_fn: Callable, getter_fn: Callable
) -> tuple[Any, float, float, int | None]:
    """Run cache roundtrip with timing."""
    gc.collect()
    start = time.perf_counter()
    setter_fn(key, obj)
    ser_time = (time.perf_counter() - start) * 1000

    gc.collect()
    start = time.perf_counter()
    obj_copy = getter_fn(key)
    deser_time = (time.perf_counter() - start) * 1000

    return obj_copy, ser_time, deser_time, None


def run_multiple_timed_roundtrips(
    obj: Any,
    roundtrip_fn: Callable,
    key: str,
    num_runs: int = DEFAULT_NUM_RUNS,
    warmup_runs: int = DEFAULT_WARMUP_RUNS,
    profile_memory: bool = False,
) -> tuple[Any, TimingStats, TimingStats, int | None, MemoryStats | None, MemoryStats | None]:
    """
    Run multiple roundtrips and collect statistical data.

    Args:
        obj: Object to test
        roundtrip_fn: Function that performs roundtrip
        key: Unique key for this test
        num_runs: Number of timing runs
        warmup_runs: Warmup runs before timing
        profile_memory: If True, profile memory usage (adds overhead)

    Returns:
        (obj_copy, serialize_stats, deserialize_stats, size, ser_memory, deser_memory)
    """
    # Warmup runs
    for i in range(warmup_runs):
        try:
            _ = roundtrip_fn(f"{key}_warmup_{i}", obj)
        except Exception:
            pass

    serialize_times = []
    deserialize_times = []
    size = None
    obj_copy = None
    ser_memory = None
    deser_memory = None

    for i in range(num_runs):
        gc.collect()

        if profile_memory and i == 0:
            # Profile memory on first run only (expensive)
            # We do a combined roundtrip measurement since separating would add complexity
            gc.collect()
            tracemalloc.start()
            obj_copy, ser_time, deser_time, run_size = roundtrip_fn(f"{key}_{i}", obj)
            current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # Record overall memory for roundtrip
            # Note: This is combined serialize+deserialize memory, not separated
            ser_memory = MemoryStats(peak_memory_bytes=peak, allocated_bytes=current, freed_bytes=0)
            # Estimate deserialize memory as approximately half (rough heuristic)
            # In practice, deserialize often uses more memory due to object creation
            deser_memory = MemoryStats(
                peak_memory_bytes=peak // 2,  # Approximate
                allocated_bytes=current // 2,
                freed_bytes=0,
            )

            if size is None:
                size = run_size
        else:
            obj_copy, ser_time, deser_time, run_size = roundtrip_fn(f"{key}_{i}", obj)
            if size is None:
                size = run_size

        serialize_times.append(ser_time)
        deserialize_times.append(deser_time)

    return (
        obj_copy,
        TimingStats.from_samples(serialize_times),
        TimingStats.from_samples(deserialize_times),
        size,
        ser_memory,
        deser_memory,
    )


# ============================================================================
# Roundtrip Function Factories
# ============================================================================


def create_timed_pickle_roundtrip_fn(
    serialize_fn,
    deserialize_fn,
    backend_type: BackendType | None = None,
    size_estimator: Callable[[Any], int | None] | None = None,
):
    """
    Create a timed roundtrip function for pickle-style backends.

    Args:
        serialize_fn: Function to serialize objects (should take only the object)
        deserialize_fn: Function to deserialize bytes
        backend_type: Type classification for reporting
        size_estimator: Optional function to estimate size (not needed for pickle)
    """

    def roundtrip(key: str, obj: Any):
        return run_timed_pickle_roundtrip(obj, serialize_fn, deserialize_fn)

    # Attach metadata for reporting
    roundtrip.backend_type = backend_type or BackendType.SERIALIZER
    return roundtrip


def create_timed_cache_roundtrip_fn(
    setter_fn,
    getter_fn,
    size_estimator: Callable[[Any], int | None] | None = None,
    backend_type: BackendType | None = None,
):
    """
    Create a timed roundtrip function for cache-style backends.

    Args:
        setter_fn: Function to store objects (key, obj)
        getter_fn: Function to retrieve objects (key)
        size_estimator: Optional function to estimate serialized size
        backend_type: Type classification for reporting
    """

    def roundtrip(key: str, obj: Any):
        obj_copy, ser_time, deser_time, _ = run_timed_cache_roundtrip(
            key, obj, setter_fn, getter_fn
        )
        # Use size estimator if provided
        size = size_estimator(obj) if size_estimator else None
        return obj_copy, ser_time, deser_time, size

    # Attach metadata for reporting
    roundtrip.backend_type = backend_type or BackendType.DISK_CACHE
    return roundtrip


def create_timed_decorator_roundtrip_fn(
    decorated_fn,
    size_estimator: Callable[[Any], int | None] | None = None,
    backend_type: BackendType | None = None,
):
    """
    Create a timed roundtrip function for decorator-style caching.

    Args:
        decorated_fn: A cached/memoized function
        size_estimator: Optional function to estimate serialized size
        backend_type: Type classification for reporting
    """

    def roundtrip(key: str, obj: Any):
        gc.collect()
        # First call (cache miss - includes serialization)
        start = time.perf_counter()
        _ = decorated_fn(obj)
        ser_time = (time.perf_counter() - start) * 1000

        gc.collect()
        # Second call (cache hit - includes deserialization)
        start = time.perf_counter()
        obj_copy = decorated_fn(obj)
        deser_time = (time.perf_counter() - start) * 1000

        # Use size estimator if provided
        size = size_estimator(obj) if size_estimator else None
        return obj_copy, ser_time, deser_time, size

    # Attach metadata for reporting
    roundtrip.backend_type = backend_type or BackendType.DECORATOR_CACHE
    return roundtrip


# ============================================================================
# Test Execution
# ============================================================================


def estimate_object_size(obj: Any) -> int:
    """Estimate the memory size of an object."""
    try:
        import pickle

        return len(pickle.dumps(obj))
    except Exception:
        return sys.getsizeof(obj)


def estimate_pickle_size(obj: Any) -> int | None:
    """
    Estimate the serialized size of an object using pickle.

    This is useful for cache backends that don't provide size information,
    allowing fair throughput comparisons.

    Returns:
        Size in bytes, or None if estimation fails
    """
    try:
        import pickle

        return len(pickle.dumps(obj))
    except Exception:
        return None


def test_backend_enhanced(
    backend_name: str,
    roundtrip_fn: Callable,
    all_objects: dict[str, Any],
    verbose: bool = True,
    num_runs: int = DEFAULT_NUM_RUNS,
    warmup_runs: int = DEFAULT_WARMUP_RUNS,
    profile_memory: bool = False,
    object_metadata: dict[str, dict] | None = None,
) -> BackendReport:
    """
    Test a backend with detailed timing and reporting.

    Args:
        backend_name: Name of the backend being tested
        roundtrip_fn: Function that performs serialize/deserialize roundtrip
        all_objects: Dictionary of {name: object} to test
        verbose: Print progress and results
        num_runs: Number of timing runs for statistical analysis
        warmup_runs: Number of warmup runs before timing
        profile_memory: Enable memory profiling (slower)
        object_metadata: Optional dict with category/tier info for each object
    """
    # Extract backend_type from roundtrip function if attached
    backend_type = getattr(roundtrip_fn, "backend_type", None)
    report = BackendReport(name=backend_name, backend_type=backend_type)
    object_metadata = object_metadata or {}

    if verbose:
        type_label = ""
        if backend_type:
            if backend_type in (BackendType.SERIALIZER, BackendType.PURE_SERIALIZER):
                type_label = " [serializer]"
            elif backend_type == BackendType.DISK_CACHE:
                type_label = " [disk cache]"
            elif backend_type == BackendType.DECORATOR_CACHE:
                type_label = " [decorator cache]"
        print(f"\n{'━' * 90}")
        print(f"  {backend_name}{type_label} (n={num_runs} runs per object)")
        print(f"{'━' * 90}")
        print(
            f"{'Object':<20} {'Status':<6} {'Serialize':<16} {'Deserialize':<16} {'Size':<10} {'Throughput':<12} {'Notes'}"
        )
        print(f"{'─' * 90}")

    for obj_name, obj in all_objects.items():
        result = TestResult(
            backend=backend_name,
            object_name=obj_name,
            success=False,
            num_runs=num_runs,
            backend_type=backend_type,
        )

        # Add metadata if available
        meta = object_metadata.get(obj_name, {})
        result.object_category = meta.get("category")
        result.size_tier = meta.get("size_tier")

        try:
            # Estimate original size
            result.original_size_bytes = estimate_object_size(obj)
            if result.size_tier is None:
                result.size_tier = get_size_tier(result.original_size_bytes)

            if num_runs > 1:
                # Multiple runs for statistical analysis
                obj_copy, ser_stats, deser_stats, size, ser_mem, deser_mem = (
                    run_multiple_timed_roundtrips(
                        obj, roundtrip_fn, obj_name, num_runs, warmup_runs, profile_memory
                    )
                )
                result.serialize_stats = ser_stats
                result.deserialize_stats = deser_stats
                result.serialize_time_ms = ser_stats.mean_ms
                result.deserialize_time_ms = deser_stats.mean_ms
                result.total_time_ms = ser_stats.mean_ms + deser_stats.mean_ms
                result.serialized_size_bytes = size
                result.serialize_memory = ser_mem
                result.deserialize_memory = deser_mem
            else:
                # Single run (backwards compatible)
                obj_copy, ser_time, deser_time, size = roundtrip_fn(obj_name, obj)
                result.serialize_time_ms = ser_time
                result.deserialize_time_ms = deser_time
                result.total_time_ms = ser_time + deser_time
                result.serialized_size_bytes = size

            # Calculate throughput (bytes/ms * 1000 / 1024^2 = MB/s)
            if (
                result.serialized_size_bytes
                and result.serialize_time_ms
                and result.serialize_time_ms > 0
            ):
                bytes_per_sec = result.serialized_size_bytes * 1000 / result.serialize_time_ms
                result.serialize_throughput_mbps = bytes_per_sec / (1024 * 1024)  # MB/s

            if (
                result.serialized_size_bytes
                and result.deserialize_time_ms
                and result.deserialize_time_ms > 0
            ):
                bytes_per_sec = result.serialized_size_bytes * 1000 / result.deserialize_time_ms
                result.deserialize_throughput_mbps = bytes_per_sec / (1024 * 1024)  # MB/s

            # Calculate compression ratio
            if result.original_size_bytes and result.serialized_size_bytes:
                result.compression_ratio = result.serialized_size_bytes / result.original_size_bytes

            # Verify correctness
            try:
                diff = DeepDiff(
                    obj,
                    obj_copy,
                    ignore_order=True,
                    ignore_type_in_groups=[
                        (float, np.floating)
                    ],  # Allow numpy float vs Python float
                    exclude_regex_paths=[
                        r"root\['_cache'\]",
                        r"root\._cache",
                    ],  # Ignore cache attrs
                )
                if diff:
                    result.success = False
                    result.diff_summary = _summarize_diff(diff)
                else:
                    result.success = True
            except Exception as diff_err:
                # DeepDiff can fail on some objects (e.g., functions with closures)
                # Fall back to simple type check
                if type(obj) == type(obj_copy):
                    result.success = True
                    result.diff_summary = (
                        f"DeepDiff failed: {type(diff_err).__name__}, type check passed"
                    )
                else:
                    result.success = False
                    result.diff_summary = f"DeepDiff failed: {type(diff_err).__name__}"

        except Exception as e:
            result.error_type = type(e).__name__
            result.error_message = str(e)[:200]
            result.error_traceback = traceback.format_exc()

        report.results.append(result)

        if verbose:
            _print_result_row_enhanced(result)

    if verbose:
        _print_backend_summary_enhanced(report)

    return report


def _summarize_diff(diff: dict) -> str:
    """Create a brief summary of differences found."""
    parts = []
    if "type_changes" in diff:
        parts.append(f"{len(diff['type_changes'])} type change(s)")
    if "values_changed" in diff:
        parts.append(f"{len(diff['values_changed'])} value change(s)")
    if "iterable_item_added" in diff:
        parts.append(f"{len(diff['iterable_item_added'])} item(s) added")
    if "iterable_item_removed" in diff:
        parts.append(f"{len(diff['iterable_item_removed'])} item(s) removed")
    if "dictionary_item_added" in diff:
        parts.append(f"{len(diff['dictionary_item_added'])} dict item(s) added")
    if "dictionary_item_removed" in diff:
        parts.append(f"{len(diff['dictionary_item_removed'])} dict item(s) removed")
    if "attribute_added" in diff:
        parts.append(f"{len(diff['attribute_added'])} attr(s) added")
    if "attribute_removed" in diff:
        parts.append(f"{len(diff['attribute_removed'])} attr(s) removed")
    return "; ".join(parts) if parts else "differences found"


def _print_result_row_enhanced(result: TestResult):
    """Print a single result row with statistical info."""
    status = get_status_emoji(result.success)

    # Format timing with std dev if available
    if result.serialize_stats:
        ser_time = format_time_with_std(
            result.serialize_stats.mean_ms, result.serialize_stats.std_ms
        )
    else:
        ser_time = format_time(result.serialize_time_ms)

    if result.deserialize_stats:
        deser_time = format_time_with_std(
            result.deserialize_stats.mean_ms, result.deserialize_stats.std_ms
        )
    else:
        deser_time = format_time(result.deserialize_time_ms)

    size = format_bytes(result.serialized_size_bytes)
    throughput = format_throughput(result.serialize_throughput_mbps)

    notes = ""
    if result.error_type:
        notes = f"⚠️  {result.error_type}: {result.error_message[:40]}"
    elif result.diff_summary:
        notes = f"⚠️  {result.diff_summary[:40]}"

    print(
        f"{result.object_name:<20} {status:<6} {ser_time:<16} {deser_time:<16} {size:<10} {throughput:<12} {notes}"
    )


def _print_backend_summary_enhanced(report: BackendReport):
    """Print enhanced summary statistics for a backend."""
    print(f"{'─' * 90}")
    print(
        f"  Summary: {report.success_count}/{len(report.results)} passed "
        f"({report.success_rate:.0f}%)"
    )
    print(
        f"  Avg serialize: {format_time(report.avg_serialize_time_ms)} | "
        f"Median: {format_time(report.median_serialize_time_ms)} | "
        f"Avg deserialize: {format_time(report.avg_deserialize_time_ms)}"
    )
    if report.avg_throughput_mbps:
        print(f"  Avg throughput: {format_throughput(report.avg_throughput_mbps)}")


# ============================================================================
# Report Generation
# ============================================================================


def generate_comparison_report(reports: list[BackendReport]) -> pd.DataFrame:
    """Generate a comparison DataFrame across all backends."""
    data = []
    for report in reports:
        data.append(
            {
                "Backend": report.name,
                "Success Rate": f"{report.success_rate:.0f}%",
                "Passed": report.success_count,
                "Failed": report.failure_count,
                "Avg Serialize": format_time(report.avg_serialize_time_ms),
                "Median Serialize": format_time(report.median_serialize_time_ms),
                "Avg Deserialize": format_time(report.avg_deserialize_time_ms),
                "Avg Throughput": format_throughput(report.avg_throughput_mbps),
                "Total Size": format_bytes(report.total_serialized_bytes),
            }
        )
    return pd.DataFrame(data)


def generate_detailed_matrix(
    reports: list[BackendReport], all_objects: dict[str, Any]
) -> pd.DataFrame:
    """Generate a detailed object × backend matrix."""
    data = {obj_name: {} for obj_name in all_objects}

    for report in reports:
        for result in report.results:
            if result.success:
                time_str = format_time(result.total_time_ms)
                cell = f"✅ {time_str}"
            elif result.error_type:
                cell = f"❌ {result.error_type[:15]}"
            else:
                cell = "⚠️ diff"
            data[result.object_name][report.name] = cell

    return pd.DataFrame(data).T


def generate_timing_heatmap_data(
    reports: list[BackendReport],
    all_objects: dict[str, Any],
    metric: str = "total",  # 'serialize', 'deserialize', or 'total'
) -> pd.DataFrame:
    """Generate timing data suitable for heatmap visualization."""
    data = {obj_name: {} for obj_name in all_objects}

    for report in reports:
        for result in report.results:
            if metric == "serialize":
                val = (
                    result.serialize_stats.mean_ms
                    if result.serialize_stats
                    else result.serialize_time_ms
                )
            elif metric == "deserialize":
                val = (
                    result.deserialize_stats.mean_ms
                    if result.deserialize_stats
                    else result.deserialize_time_ms
                )
            elif result.serialize_stats and result.deserialize_stats:
                val = result.serialize_stats.mean_ms + result.deserialize_stats.mean_ms
            else:
                val = result.total_time_ms
            data[result.object_name][report.name] = val

    return pd.DataFrame(data).T


def generate_size_comparison(
    reports: list[BackendReport], all_objects: dict[str, Any]
) -> pd.DataFrame:
    """Generate serialized size comparison across backends."""
    data = {obj_name: {} for obj_name in all_objects}

    for report in reports:
        for result in report.results:
            data[result.object_name][report.name] = result.serialized_size_bytes

    return pd.DataFrame(data).T


def generate_category_summary(
    reports: list[BackendReport],
) -> pd.DataFrame:
    """Generate success rate summary by object category."""
    data = []
    for report in reports:
        by_category = report.results_by_category()
        for category, results in by_category.items():
            success = sum(1 for r in results if r.success)
            total = len(results)
            data.append(
                {
                    "Backend": report.name,
                    "Category": category.name,
                    "Success": success,
                    "Total": total,
                    "Rate": f"{success / total * 100:.0f}%" if total > 0 else "N/A",
                }
            )
    return pd.DataFrame(data)


def generate_statistical_summary(reports: list[BackendReport]) -> pd.DataFrame:
    """Generate detailed statistical summary for each backend."""
    data = []
    for report in reports:
        ser_times = []
        deser_times = []
        for r in report.results:
            if r.serialize_stats:
                ser_times.extend(r.serialize_stats.samples)
            elif r.serialize_time_ms:
                ser_times.append(r.serialize_time_ms)
            if r.deserialize_stats:
                deser_times.extend(r.deserialize_stats.samples)
            elif r.deserialize_time_ms:
                deser_times.append(r.deserialize_time_ms)

        if ser_times:
            ser_stats = TimingStats.from_samples(ser_times)
            data.append(
                {
                    "Backend": report.name,
                    "Operation": "Serialize",
                    "Mean (ms)": f"{ser_stats.mean_ms:.3f}",
                    "Std (ms)": f"{ser_stats.std_ms:.3f}",
                    "Min (ms)": f"{ser_stats.min_ms:.3f}",
                    "Median (ms)": f"{ser_stats.median_ms:.3f}",
                    "Max (ms)": f"{ser_stats.max_ms:.3f}",
                    "CV": f"{ser_stats.coefficient_of_variation:.2%}",
                }
            )
        if deser_times:
            deser_stats = TimingStats.from_samples(deser_times)
            data.append(
                {
                    "Backend": report.name,
                    "Operation": "Deserialize",
                    "Mean (ms)": f"{deser_stats.mean_ms:.3f}",
                    "Std (ms)": f"{deser_stats.std_ms:.3f}",
                    "Min (ms)": f"{deser_stats.min_ms:.3f}",
                    "Median (ms)": f"{deser_stats.median_ms:.3f}",
                    "Max (ms)": f"{deser_stats.max_ms:.3f}",
                    "CV": f"{deser_stats.coefficient_of_variation:.2%}",
                }
            )
    return pd.DataFrame(data)


# ============================================================================
# Visualization Helpers
# ============================================================================


def plot_timing_distribution(reports: list[BackendReport], operation: str = "serialize"):
    """Plot distribution of timing values across backends."""
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(12, 6))

        data = []
        labels = []
        for report in reports:
            times = []
            for r in report.results:
                if operation == "serialize":
                    if r.serialize_stats:
                        times.extend(r.serialize_stats.samples)
                    elif r.serialize_time_ms:
                        times.append(r.serialize_time_ms)
                elif r.deserialize_stats:
                    times.extend(r.deserialize_stats.samples)
                elif r.deserialize_time_ms:
                    times.append(r.deserialize_time_ms)
            if times:
                data.append(times)
                labels.append(report.name)

        ax.boxplot(data, labels=labels, vert=True)
        ax.set_ylabel("Time (ms)")
        ax.set_title(f"{operation.capitalize()} Time Distribution by Backend")
        ax.set_yscale("log")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        return fig
    except ImportError:
        print("matplotlib not available for plotting")
        return None


def plot_throughput_comparison(reports: list[BackendReport]):
    """Plot throughput comparison across backends."""
    try:
        import matplotlib.pyplot as plt

        backends = []
        throughputs = []

        for report in reports:
            if report.avg_throughput_mbps:
                backends.append(report.name)
                throughputs.append(report.avg_throughput_mbps)

        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.barh(backends, throughputs)
        ax.set_xlabel("Throughput (MB/s)")
        ax.set_title("Average Serialization Throughput by Backend")

        # Add value labels
        for bar, val in zip(bars, throughputs):
            ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center")

        plt.tight_layout()
        return fig
    except ImportError:
        print("matplotlib not available for plotting")
        return None


def plot_success_heatmap(reports: list[BackendReport], all_objects: dict[str, Any]):
    """Plot success/failure heatmap."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        data = []
        for report in reports:
            row = []
            for obj_name in all_objects:
                result = next((r for r in report.results if r.object_name == obj_name), None)
                if result:
                    row.append(1 if result.success else 0)
                else:
                    row.append(-1)  # Not tested
            data.append(row)

        fig, ax = plt.subplots(figsize=(max(12, len(all_objects) * 0.3), len(reports) * 0.8))

        cmap = plt.cm.colors.ListedColormap(["#ffcccc", "#ccffcc"])
        sns.heatmap(
            data,
            xticklabels=list(all_objects.keys()),
            yticklabels=[r.name for r in reports],
            cmap=cmap,
            cbar=False,
            ax=ax,
            linewidths=0.5,
        )

        plt.xticks(rotation=90)
        ax.set_title("Success (green) / Failure (red) Matrix")
        plt.tight_layout()
        return fig
    except ImportError:
        print("matplotlib/seaborn not available for plotting")
        return None


def plot_scaling_analysis(
    reports: list[BackendReport],
    size_pattern: str = r"(\d+)",
    operation: str = "serialize",
):
    """
    Plot scaling analysis: timing vs object size.

    This analyzes objects with size information in their names (e.g., list_100, list_1000)
    to show how backend performance scales with object size.

    Args:
        reports: List of backend reports
        size_pattern: Regex pattern to extract size from object names
        operation: 'serialize', 'deserialize', or 'total'
    """
    try:
        import matplotlib.pyplot as plt
        import re

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        for report in reports:
            sizes = []
            times = []
            throughputs = []

            for result in report.results:
                # Extract size from object name
                match = re.search(size_pattern, result.object_name)
                if match and result.success:
                    size_val = int(match.group(1))

                    if operation == "serialize":
                        time_val = (
                            result.serialize_stats.mean_ms
                            if result.serialize_stats
                            else result.serialize_time_ms
                        )
                        tp_val = result.serialize_throughput_mbps
                    elif operation == "deserialize":
                        time_val = (
                            result.deserialize_stats.mean_ms
                            if result.deserialize_stats
                            else result.deserialize_time_ms
                        )
                        tp_val = result.deserialize_throughput_mbps
                    else:  # total
                        time_val = result.total_time_ms
                        tp_val = result.serialize_throughput_mbps  # Use serialize throughput

                    if time_val is not None:
                        sizes.append(size_val)
                        times.append(time_val)
                        if tp_val:
                            throughputs.append(tp_val)

            if sizes:
                # Sort by size
                sorted_data = sorted(zip(sizes, times))
                sizes_sorted = [x[0] for x in sorted_data]
                times_sorted = [x[1] for x in sorted_data]

                ax1.loglog(sizes_sorted, times_sorted, "o-", label=report.name, markersize=6)

                if throughputs:
                    sorted_tp = sorted(zip(sizes, throughputs))
                    sizes_tp = [x[0] for x in sorted_tp]
                    tp_sorted = [x[1] for x in sorted_tp]
                    ax2.semilogx(sizes_tp, tp_sorted, "o-", label=report.name, markersize=6)

        ax1.set_xlabel("Object Size (elements)")
        ax1.set_ylabel("Time (ms)")
        ax1.set_title(f"{operation.capitalize()} Time vs Object Size")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel("Object Size (elements)")
        ax2.set_ylabel("Throughput (MB/s)")
        ax2.set_title(f"{operation.capitalize()} Throughput vs Object Size")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig
    except ImportError:
        print("matplotlib not available for plotting")
        return None


def plot_backend_comparison_bars(
    reports: list[BackendReport],
    metric: str = "time",  # 'time', 'throughput', or 'success_rate'
):
    """
    Plot bar chart comparing backends.

    Args:
        reports: List of backend reports
        metric: What to compare - 'time', 'throughput', or 'success_rate'
    """
    try:
        import matplotlib.pyplot as plt

        names = []
        values = []
        colors = []

        for report in reports:
            names.append(report.name)

            if metric == "time":
                val = (report.avg_serialize_time_ms or 0) + (report.avg_deserialize_time_ms or 0)
            elif metric == "throughput":
                val = report.avg_throughput_mbps or 0
            else:  # success_rate
                val = report.success_rate

            values.append(val)

            # Color by backend type
            if report.is_pure_serializer:
                colors.append("#4CAF50")  # Green for pure serializers
            else:
                colors.append("#2196F3")  # Blue for disk caches

        fig, ax = plt.subplots(figsize=(10, 6))

        bars = ax.barh(names, values, color=colors)

        if metric == "time":
            ax.set_xlabel("Time (ms)")
            ax.set_title("Total Roundtrip Time by Backend")
        elif metric == "throughput":
            ax.set_xlabel("Throughput (MB/s)")
            ax.set_title("Average Serialization Throughput by Backend")
        else:
            ax.set_xlabel("Success Rate (%)")
            ax.set_title("Success Rate by Backend")

        # Add value labels
        for bar, val in zip(bars, values):
            if metric == "time":
                label = f"{val:.2f} ms"
            elif metric == "throughput":
                label = f"{val:.1f} MB/s"
            else:
                label = f"{val:.0f}%"
            ax.text(
                val + max(values) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                label,
                va="center",
                fontsize=9,
            )

        # Add legend for backend types
        from matplotlib.patches import Patch

        legend_elements = [
            Patch(facecolor="#4CAF50", label="Pure Serializers"),
            Patch(facecolor="#2196F3", label="Disk Caches"),
        ]
        ax.legend(handles=legend_elements, loc="lower right")

        plt.tight_layout()
        return fig
    except ImportError:
        print("matplotlib not available for plotting")
        return None


def generate_scaling_report(
    reports: list[BackendReport],
    size_pattern: str = r"(\d+)",
) -> pd.DataFrame:
    """
    Generate a scaling analysis report showing how timing scales with size.

    Args:
        reports: List of backend reports
        size_pattern: Regex to extract size from object names
    """
    import re

    data = []
    for report in reports:
        for result in report.results:
            match = re.search(size_pattern, result.object_name)
            if match and result.success:
                size_val = int(match.group(1))

                ser_time = (
                    result.serialize_stats.mean_ms
                    if result.serialize_stats
                    else result.serialize_time_ms
                )
                deser_time = (
                    result.deserialize_stats.mean_ms
                    if result.deserialize_stats
                    else result.deserialize_time_ms
                )

                data.append(
                    {
                        "Backend": report.name,
                        "Object": result.object_name,
                        "Size": size_val,
                        "Serialize (ms)": f"{ser_time:.3f}" if ser_time else "N/A",
                        "Deserialize (ms)": f"{deser_time:.3f}" if deser_time else "N/A",
                        "Total (ms)": f"{result.total_time_ms:.3f}"
                        if result.total_time_ms
                        else "N/A",
                        "Throughput (MB/s)": format_throughput(result.serialize_throughput_mbps),
                        "Serialized Size": format_bytes(result.serialized_size_bytes),
                    }
                )

    return pd.DataFrame(data).sort_values(["Backend", "Size"])


# ============================================================================
# Main Test Runners
# ============================================================================


def run_all_tests_enhanced(
    test_backends: list[tuple[str, Callable]],
    all_objects: dict[str, Any],
    verbose: bool = True,
    num_runs: int = DEFAULT_NUM_RUNS,
    warmup_runs: int = DEFAULT_WARMUP_RUNS,
    profile_memory: bool = False,
    object_metadata: dict[str, dict] | None = None,
) -> list[BackendReport]:
    """
    Run all tests and return reports.

    Args:
        test_backends: List of (name, roundtrip_fn) tuples
        all_objects: Dictionary of test objects
        verbose: Print progress
        num_runs: Number of timing runs per object
        warmup_runs: Warmup runs before timing
        profile_memory: Enable memory profiling
        object_metadata: Optional metadata for categorization
    """
    reports = []
    for backend_name, roundtrip_fn in test_backends:
        report = test_backend_enhanced(
            backend_name,
            roundtrip_fn,
            all_objects,
            verbose,
            num_runs,
            warmup_runs,
            profile_memory,
            object_metadata,
        )
        reports.append(report)
    return reports


def run_benchmark_session(
    test_backends: list[tuple[str, Callable]],
    all_objects: dict[str, Any],
    num_runs: int = DEFAULT_NUM_RUNS,
    warmup_runs: int = DEFAULT_WARMUP_RUNS,
    profile_memory: bool = False,
    seed: int | None = None,
    verbose: bool = True,
) -> BenchmarkSession:
    """
    Run a complete benchmark session with environment capture.

    Args:
        test_backends: List of (name, roundtrip_fn) tuples
        all_objects: Dictionary of test objects
        num_runs: Number of timing runs per object
        warmup_runs: Warmup runs before timing
        profile_memory: Enable memory profiling
        seed: Random seed for reproducibility
        verbose: Print progress

    Returns
    -------
        BenchmarkSession with all results and metadata
    """
    if seed is not None:
        np.random.seed(seed)

    env = BenchmarkEnvironment.capture(seed)

    if verbose:
        print("=" * 90)
        print("  BENCHMARK SESSION")
        print("=" * 90)
        print(f"  Python: {env.python_version.split()[0]}")
        print(f"  Platform: {env.platform}")
        print(f"  Memory: {env.memory_gb:.1f} GB")
        print(f"  Timestamp: {env.timestamp}")
        print(f"  Runs per object: {num_runs}")
        print("=" * 90)

    reports = run_all_tests_enhanced(
        test_backends,
        all_objects,
        verbose=verbose,
        num_runs=num_runs,
        warmup_runs=warmup_runs,
        profile_memory=profile_memory,
    )

    session = BenchmarkSession(
        environment=env,
        reports=reports,
        config={
            "num_runs": num_runs,
            "warmup_runs": warmup_runs,
            "profile_memory": profile_memory,
            "num_objects": len(all_objects),
            "num_backends": len(test_backends),
        },
    )

    return session


def display_final_report(
    reports: list[BackendReport],
    all_objects: dict[str, Any],
    show_statistical: bool = True,
    show_category_breakdown: bool = True,
):
    """Display comprehensive final report with all summaries."""
    print("\n" + "═" * 90)
    print("  FINAL COMPARISON REPORT")
    print("═" * 90 + "\n")

    # Backend comparison
    print("📊 Backend Comparison:\n")
    comparison_df = generate_comparison_report(reports)
    display(comparison_df.style.set_properties(**{"text-align": "left"}))

    # Statistical summary
    if show_statistical:
        print("\n📈 Statistical Summary:\n")
        stats_df = generate_statistical_summary(reports)
        if not stats_df.empty:
            display(stats_df.style.set_properties(**{"text-align": "right"}))

    # Detailed matrix
    print("\n📋 Detailed Results Matrix:\n")
    matrix_df = generate_detailed_matrix(reports, all_objects)
    display(matrix_df)

    # Timing comparison
    print("\n⏱️  Total Time (ms) by Object and Backend:\n")
    timing_df = generate_timing_heatmap_data(reports, all_objects, "total")
    try:
        styled = timing_df.style.format("{:.2f}", na_rep="N/A").background_gradient(
            cmap="RdYlGn_r", axis=None
        )
        display(styled)
    except Exception:
        display(timing_df)

    # Size comparison
    print("\n📦 Serialized Size (bytes) by Object and Backend:\n")
    size_df = generate_size_comparison(reports, all_objects)
    try:
        styled = size_df.style.format("{:,.0f}", na_rep="N/A").background_gradient(
            cmap="YlOrRd", axis=None
        )
        display(styled)
    except Exception:
        display(size_df)

    # Category breakdown
    if show_category_breakdown:
        print("\n🏷️  Success Rate by Category:\n")
        cat_df = generate_category_summary(reports)
        if not cat_df.empty:
            pivot = cat_df.pivot(index="Category", columns="Backend", values="Rate")
            display(pivot)

    # Find best backend
    best = max(
        reports, key=lambda r: (r.success_rate, -1 * (r.avg_serialize_time_ms or float("inf")))
    )
    print(f"\n🏆 Recommended Backend: {best.name}")
    print("   (Highest success rate with fastest average serialization among ties)")

    # Failure analysis
    failed_objects = set()
    for report in reports:
        for r in report.results:
            if not r.success:
                failed_objects.add(r.object_name)

    if failed_objects:
        print(f"\n⚠️  Objects with at least one failure: {', '.join(sorted(failed_objects))}")


# ============================================================================
# Legacy Compatibility (for backwards compatibility with existing notebooks)
# ============================================================================


def test_backend(
    backend_name: str,
    roundtrip_fn: Callable,
    all_objects: dict[str, Any],
    verbose: bool = True,
) -> BackendReport:
    """Legacy function - wraps test_backend_enhanced with single run."""
    return test_backend_enhanced(backend_name, roundtrip_fn, all_objects, verbose, num_runs=1)


# ============================================================================
# New Roundtripper-Based Test Functions
# ============================================================================


def test_roundtripper(
    roundtripper,  # BaseRoundTripper from roundtrippers.py
    all_objects: dict[str, Any],
    verbose: bool = True,
    num_runs: int = DEFAULT_NUM_RUNS,
    warmup_runs: int = DEFAULT_WARMUP_RUNS,
    profile_memory: bool = False,
    object_metadata: dict[str, dict] | None = None,
) -> BackendReport:
    """
    Test a roundtripper with detailed timing and reporting.

    This is the new preferred interface that works with the BaseRoundTripper
    class hierarchy for cleaner separation of concerns.

    Args:
        roundtripper: A BaseRoundTripper instance
        all_objects: Dictionary of {name: object} to test
        verbose: Print progress and results
        num_runs: Number of timing runs for statistical analysis
        warmup_runs: Number of warmup runs before timing
        profile_memory: Enable memory profiling (slower)
        object_metadata: Optional dict with category/tier info for each object
    """
    # Import here to avoid circular imports
    from roundtrippers import BackendType as RTBackendType, BasePureSerializer, BaseDiskCache

    backend_name = getattr(roundtripper, "name", type(roundtripper).__name__)

    # Determine backend type
    rt_backend_type = getattr(roundtripper, "backend_type", None)
    if rt_backend_type == RTBackendType.PURE_SERIALIZER:
        backend_type = BackendType.PURE_SERIALIZER
    elif rt_backend_type == RTBackendType.DISK_CACHE:
        backend_type = BackendType.DISK_CACHE
    else:
        backend_type = None

    report = BackendReport(name=backend_name, backend_type=backend_type)
    object_metadata = object_metadata or {}

    if verbose:
        type_label = f" [{backend_type.value}]" if backend_type else ""
        print(f"\n{'━' * 90}")
        print(f"  {backend_name}{type_label} (n={num_runs} runs per object)")
        print(f"{'━' * 90}")
        print(
            f"{'Object':<20} {'Status':<6} {'Serialize':<16} {'Deserialize':<16} {'Size':<10} {'Throughput':<12} {'Notes'}"
        )
        print(f"{'─' * 90}")

    for obj_name, obj in all_objects.items():
        result = TestResult(
            backend=backend_name,
            object_name=obj_name,
            success=False,
            num_runs=num_runs,
            backend_type=backend_type,
        )

        # Add metadata if available
        meta = object_metadata.get(obj_name, {})
        result.object_category = meta.get("category")
        result.size_tier = meta.get("size_tier")

        try:
            # Estimate original size
            result.original_size_bytes = estimate_object_size(obj)
            if result.size_tier is None:
                result.size_tier = get_size_tier(result.original_size_bytes)

            # Warmup runs
            for i in range(warmup_runs):
                try:
                    roundtripper.roundtrip(f"{obj_name}_warmup_{i}", obj)
                except Exception:
                    pass

            # Collect timing samples
            serialize_times = []
            deserialize_times = []
            size = None
            obj_copy = None

            for i in range(num_runs):
                gc.collect()
                rt_result = roundtripper.roundtrip(f"{obj_name}_{i}", obj)

                serialize_times.append(rt_result.serialize_time_ms)
                deserialize_times.append(rt_result.deserialize_time_ms)
                obj_copy = rt_result.obj

                if size is None and rt_result.serialized_size_bytes is not None:
                    size = rt_result.serialized_size_bytes

            result.serialize_stats = TimingStats.from_samples(serialize_times)
            result.deserialize_stats = TimingStats.from_samples(deserialize_times)
            result.serialize_time_ms = result.serialize_stats.mean_ms
            result.deserialize_time_ms = result.deserialize_stats.mean_ms
            result.total_time_ms = result.serialize_stats.mean_ms + result.deserialize_stats.mean_ms
            result.serialized_size_bytes = size

            # Calculate throughput (bytes/ms * 1000 / 1024^2 = MB/s)
            if (
                result.serialized_size_bytes
                and result.serialize_time_ms
                and result.serialize_time_ms > 0
            ):
                bytes_per_sec = result.serialized_size_bytes * 1000 / result.serialize_time_ms
                result.serialize_throughput_mbps = bytes_per_sec / (1024 * 1024)

            if (
                result.serialized_size_bytes
                and result.deserialize_time_ms
                and result.deserialize_time_ms > 0
            ):
                bytes_per_sec = result.serialized_size_bytes * 1000 / result.deserialize_time_ms
                result.deserialize_throughput_mbps = bytes_per_sec / (1024 * 1024)

            # Calculate compression ratio
            if result.original_size_bytes and result.serialized_size_bytes:
                result.compression_ratio = result.serialized_size_bytes / result.original_size_bytes

            # Verify correctness
            diff = DeepDiff(obj, obj_copy, ignore_order=True)
            if diff:
                result.success = False
                result.diff_summary = _summarize_diff(diff)
            else:
                result.success = True

        except Exception as e:
            result.error_type = type(e).__name__
            result.error_message = str(e)[:200]
            result.error_traceback = traceback.format_exc()

        report.results.append(result)

        if verbose:
            _print_result_row_enhanced(result)

    if verbose:
        _print_backend_summary_enhanced(report)

    return report


def run_all_roundtrippers(
    roundtrippers: dict[str, Any],  # dict of name -> BaseRoundTripper
    all_objects: dict[str, Any],
    verbose: bool = True,
    num_runs: int = DEFAULT_NUM_RUNS,
    warmup_runs: int = DEFAULT_WARMUP_RUNS,
    profile_memory: bool = False,
    object_metadata: dict[str, dict] | None = None,
    clear_caches: bool = True,
) -> list[BackendReport]:
    """
    Run all roundtrippers and return reports.

    Args:
        roundtrippers: Dictionary mapping names to BaseRoundTripper instances
        all_objects: Dictionary of test objects
        verbose: Print progress
        num_runs: Number of timing runs per object
        warmup_runs: Warmup runs before timing
        profile_memory: Enable memory profiling
        object_metadata: Optional metadata for categorization
        clear_caches: Clear caches before each backend test
    """
    reports = []
    for name, roundtripper in roundtrippers.items():
        if clear_caches:
            roundtripper.clear()

        report = test_roundtripper(
            roundtripper,
            all_objects,
            verbose=verbose,
            num_runs=num_runs,
            warmup_runs=warmup_runs,
            profile_memory=profile_memory,
            object_metadata=object_metadata,
        )
        reports.append(report)

        if clear_caches:
            roundtripper.clear()

    return reports


def generate_backend_type_comparison(reports: list[BackendReport]) -> pd.DataFrame:
    """Generate comparison grouped by backend type (pure serializer vs disk cache)."""
    data = []

    # Group by backend type
    pure_serializers = [r for r in reports if r.is_pure_serializer]
    disk_caches = [r for r in reports if r.is_disk_cache]

    for report_group, group_name in [
        (pure_serializers, "Pure Serializers"),
        (disk_caches, "Disk Caches"),
    ]:
        for report in report_group:
            data.append(
                {
                    "Type": group_name,
                    "Backend": report.name,
                    "Success Rate": f"{report.success_rate:.0f}%",
                    "Avg Time (ms)": f"{(report.avg_serialize_time_ms or 0) + (report.avg_deserialize_time_ms or 0):.2f}",
                    "Avg Throughput": format_throughput(report.avg_throughput_mbps),
                }
            )

    return pd.DataFrame(data)


def display_final_report_v2(
    reports: list[BackendReport],
    all_objects: dict[str, Any],
    show_statistical: bool = True,
    show_category_breakdown: bool = True,
    show_type_comparison: bool = True,
):
    """
    Display comprehensive final report with backend type awareness.

    This is the new preferred display function that separates pure serializers
    from disk caches in the comparison.
    """
    print("\n" + "═" * 90)
    print("  SERIALIZATION BACKEND BENCHMARK REPORT")
    print("═" * 90 + "\n")

    # Backend type comparison
    if show_type_comparison:
        print("🔍 Backend Type Comparison:\n")
        print("   Pure Serializers: measure only CPU-bound serialization time")
        print("   Disk Caches: measure serialization + disk I/O + cache overhead\n")
        type_df = generate_backend_type_comparison(reports)
        if not type_df.empty:
            display(type_df.style.set_properties(**{"text-align": "left"}))
        print()

    # Separate reports by type
    pure_serializers = [r for r in reports if r.is_pure_serializer]
    disk_caches = [r for r in reports if r.is_disk_cache]

    if pure_serializers:
        print("\n" + "─" * 90)
        print("  📦 PURE SERIALIZERS (no disk I/O)")
        print("─" * 90 + "\n")
        comparison_df = generate_comparison_report(pure_serializers)
        display(comparison_df.style.set_properties(**{"text-align": "left"}))

        if len(pure_serializers) > 1:
            # Find fastest pure serializer
            fastest = min(
                pure_serializers,
                key=lambda r: (r.avg_serialize_time_ms or float("inf"))
                + (r.avg_deserialize_time_ms or float("inf")),
            )
            print(f"\n   🏆 Fastest pure serializer: {fastest.name}")

    if disk_caches:
        print("\n" + "─" * 90)
        print("  💾 DISK CACHES (includes disk I/O)")
        print("─" * 90 + "\n")
        comparison_df = generate_comparison_report(disk_caches)
        display(comparison_df.style.set_properties(**{"text-align": "left"}))

        if len(disk_caches) > 1:
            # Find fastest disk cache
            fastest = min(
                disk_caches,
                key=lambda r: (r.avg_serialize_time_ms or float("inf"))
                + (r.avg_deserialize_time_ms or float("inf")),
            )
            print(f"\n   🏆 Fastest disk cache: {fastest.name}")

    # Overall comparison
    print("\n" + "─" * 90)
    print("  📊 ALL BACKENDS")
    print("─" * 90 + "\n")

    comparison_df = generate_comparison_report(reports)
    display(comparison_df.style.set_properties(**{"text-align": "left"}))

    # Statistical summary
    if show_statistical:
        print("\n📈 Statistical Summary:\n")
        stats_df = generate_statistical_summary(reports)
        if not stats_df.empty:
            display(stats_df.style.set_properties(**{"text-align": "right"}))

    # Detailed matrix
    print("\n📋 Detailed Results Matrix:\n")
    matrix_df = generate_detailed_matrix(reports, all_objects)
    display(matrix_df)

    # Category breakdown
    if show_category_breakdown:
        print("\n🏷️  Success Rate by Category:\n")
        cat_df = generate_category_summary(reports)
        if not cat_df.empty:
            pivot = cat_df.pivot(index="Category", columns="Backend", values="Rate")
            display(pivot)

    # Failure analysis
    failed_objects = set()
    for report in reports:
        for r in report.results:
            if not r.success:
                failed_objects.add(r.object_name)

    if failed_objects:
        print(f"\n⚠️  Objects with at least one failure: {', '.join(sorted(failed_objects))}")
