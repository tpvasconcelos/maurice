"""
Comprehensive test cases for serialization backend benchmarking.

Includes:
- Basic types (primitives, containers)
- NumPy, Pandas, scikit-learn objects
- Edge cases (closures, lambdas, recursive structures, etc.)
- Stress tests (scaling, memory, deep nesting, wide objects)
- Type complexity tests
- Parametric test generators for custom scaling

Object metadata is provided for categorized analysis.
"""

from __future__ import annotations

import asyncio
import datetime
import decimal
import fractions
import itertools
import re
import uuid
from abc import ABC, abstractmethod
from collections import ChainMap, Counter, OrderedDict, defaultdict, deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum, Flag, IntEnum, IntFlag, auto
from functools import cache, lru_cache, partial, wraps
from pathlib import Path, PurePath
from typing import Any, Generic, NamedTuple, TypeVar

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from experiments.backends.enhanced_reporting import ObjectCategory

# ============================================================================
# Configuration
# ============================================================================

# Base size for parametric tests
N = 100
N_SMALL = 10
N_LARGE = 1000
N_XLARGE = 10000

# Random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ============================================================================
# 1. Python Primitive Types
# ============================================================================

# Basic types
int_val = 42
float_val = 3.14159265359
complex_val = 3 + 4j
bool_val = True
none_val = None
str_val = "Hello, World! 🌍"

# Edge numeric values
int_large = 10**100  # Very large integer
int_negative = -(10**50)
float_inf = float("inf")
float_neg_inf = float("-inf")
float_nan = float("nan")
float_tiny = sys.float_info.min if "sys" in dir() else 2.2250738585072014e-308
float_huge = sys.float_info.max if "sys" in dir() else 1.7976931348623157e308

import sys

float_tiny = sys.float_info.min
float_huge = sys.float_info.max
float_epsilon = sys.float_info.epsilon

# Special numeric types
decimal_val = decimal.Decimal("3.14159265358979323846")
fraction_val = fractions.Fraction(22, 7)

# String edge cases
empty_str = ""
unicode_str = "Unicode: αβγδ εζηθ 日本語 العربية 🎉🚀💻"
long_str = "x" * 10000
binary_str = bytes(range(256))
multiline_str = """Line 1
Line 2
Line 3
Tab:\there
"""

# Bytes and bytearray
bytes_val = b"binary data \x00\x01\x02"
bytearray_val = bytearray(b"mutable binary")
memoryview_val = memoryview(bytearray(b"viewable"))

# UUID
uuid_val = uuid.uuid4()
uuid_fixed = uuid.UUID("12345678-1234-5678-1234-567812345678")

# Datetime objects
datetime_now = datetime.datetime.now()
datetime_utc = datetime.datetime.utcnow()
date_val = datetime.date.today()
time_val = datetime.time(12, 30, 45, 123456)
timedelta_val = datetime.timedelta(days=5, hours=3, minutes=30)

# Path objects
path_val = Path("/tmp/test/path.txt")
pure_path = PurePath("/pure/path")

# Regex patterns
regex_pattern = re.compile(r"\d+\.\d+", re.IGNORECASE | re.MULTILINE)


# ============================================================================
# 2. Container Types - Basic
# ============================================================================

# Python built-in types with various sizes
lst = list(range(N))
tup = tuple(range(N))
dct = {i: i * 2 for i in range(N)}
cet = set(range(N))
frozenset_val = frozenset(range(N))

# Empty containers
empty_list = []
empty_tuple = ()
empty_dict = {}
empty_set = set()
empty_frozenset = frozenset()

# Single element containers
single_list = [42]
single_tuple = (42,)
single_dict = {"key": "value"}
single_set = {42}

# Nested containers
nested_list = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
nested_dict = {"a": {"b": {"c": {"d": 1}}}}
nested_tuple = ((1, 2), (3, 4), (5, 6))
mixed_nested = {"list": [1, 2, {"inner": [3, 4]}], "tuple": (5, 6, (7, 8))}

# Containers with mixed types
mixed_list = [1, "two", 3.0, None, True, [4, 5], {"six": 6}]
mixed_dict = {"int": 1, "str": "two", "float": 3.0, "list": [1, 2], "nested": {"a": 1}}


# ============================================================================
# 3. NumPy Arrays - Various Types and Shapes
# ============================================================================

# Basic arrays
arr_1d = np.arange(N)
arr_2d = np.random.rand(N, 10)
arr_3d = np.random.rand(10, 10, 10)

# Various dtypes
arr_int32 = np.array(range(N), dtype=np.int32)
arr_int64 = np.array(range(N), dtype=np.int64)
arr_float32 = np.random.rand(N).astype(np.float32)
arr_float64 = np.random.rand(N)
arr_complex64 = np.random.rand(N).astype(np.complex64) + 1j * np.random.rand(N).astype(np.complex64)
arr_complex128 = np.random.rand(N) + 1j * np.random.rand(N)
arr_bool = np.random.rand(N) > 0.5
arr_str = np.array(["item_" + str(i) for i in range(N)])
arr_object = np.array([{"idx": i} for i in range(N)], dtype=object)

# Special arrays
arr_zeros = np.zeros((100, 100))
arr_ones = np.ones((100, 100))
arr_eye = np.eye(100)
arr_empty = np.array([])
arr_nan = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
arr_inf = np.array([1.0, np.inf, -np.inf, 0.0])

# Structured array
structured_dtype = np.dtype([("name", "U10"), ("age", "i4"), ("weight", "f8")])
arr_structured = np.array(
    [("Alice", 25, 55.0), ("Bob", 30, 70.5), ("Charlie", 35, 80.0)],
    dtype=structured_dtype,
)

# Masked array
arr_masked = np.ma.array([1, 2, 3, 4, 5], mask=[0, 0, 1, 0, 1])

# Non-contiguous array (view with stride)
arr_noncontiguous = np.arange(100).reshape(10, 10)[::2, ::2]

# Fortran order array
arr_fortran = np.asfortranarray(np.random.rand(10, 10))


# ============================================================================
# 4. Pandas DataFrames and Series
# ============================================================================

# Basic DataFrame
df = pd.DataFrame(
    {
        "A": np.random.randint(0, 100, size=N),
        "B": np.random.rand(N),
        "C": np.random.choice(["X", "Y", "Z"], size=N),
    }
)

# DataFrame with various dtypes
df_mixed = pd.DataFrame(
    {
        "int_col": np.random.randint(0, 100, size=N),
        "float_col": np.random.rand(N),
        "str_col": [f"item_{i}" for i in range(N)],
        "bool_col": np.random.rand(N) > 0.5,
        "datetime_col": pd.date_range("2020-01-01", periods=N, freq="D"),
        "category_col": pd.Categorical(np.random.choice(["A", "B", "C"], size=N)),
    }
)

# Empty DataFrame
df_empty = pd.DataFrame()

# Single column/row
df_single_col = pd.DataFrame({"col": [1, 2, 3]})
df_single_row = pd.DataFrame({"a": [1], "b": [2], "c": [3]})

# DataFrame with MultiIndex
df_multiindex = pd.DataFrame(
    {"value": range(9)},
    index=pd.MultiIndex.from_product([["A", "B", "C"], [1, 2, 3]], names=["letter", "number"]),
)

# DataFrame with nullable dtypes
df_nullable = pd.DataFrame(
    {
        "int_nullable": pd.array([1, 2, None, 4], dtype=pd.Int64Dtype()),
        "str_nullable": pd.array(["a", None, "c", "d"], dtype=pd.StringDtype()),
        "bool_nullable": pd.array([True, False, None, True], dtype=pd.BooleanDtype()),
    }
)

# Series objects
series_int = pd.Series(range(N), name="integers")
series_str = pd.Series([f"item_{i}" for i in range(N)], name="strings")
series_datetime = pd.Series(pd.date_range("2020-01-01", periods=N, freq="h"))

# DataFrame with datetime index
df_datetime_idx = pd.DataFrame(
    {"value": np.random.rand(N)}, index=pd.date_range("2020-01-01", periods=N, freq="D")
)


# ============================================================================
# 5. scikit-learn Models
# ============================================================================

# Prepare sample data
X_train = np.random.rand(N, 10)
y_classification = np.random.choice([0, 1], size=N)
y_regression = np.random.rand(N)

# Various classifiers
sk_rf = RandomForestClassifier(n_estimators=10, random_state=RANDOM_SEED)
sk_rf.fit(deepcopy(X_train), deepcopy(y_classification))

sk_gb = GradientBoostingClassifier(n_estimators=10, random_state=RANDOM_SEED)
sk_gb.fit(deepcopy(X_train), deepcopy(y_classification))

sk_lr = LogisticRegression(random_state=RANDOM_SEED, max_iter=200)
sk_lr.fit(deepcopy(X_train), deepcopy(y_classification))

# Regressors
sk_linreg = LinearRegression()
sk_linreg.fit(deepcopy(X_train), deepcopy(y_regression))

# Transformers
sk_scaler = StandardScaler()
sk_scaler.fit(deepcopy(X_train))

# Pipeline
sk_pipeline = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=RANDOM_SEED, max_iter=200)),
    ]
)
sk_pipeline.fit(deepcopy(X_train), deepcopy(y_classification))

# Unfitted model
sk_unfitted = RandomForestClassifier(n_estimators=5)


# ============================================================================
# 6. Complex Nested Structures
# ============================================================================

nested_xl = {
    "lst": deepcopy(lst),
    "tup": deepcopy(tup),
    "dct": deepcopy(dct),
    "set": deepcopy(cet),
    "df": deepcopy(df),
    "arr": deepcopy(arr_2d),
    "sk_model": deepcopy(sk_rf),
}


class Klass:
    KLASS_VAR = deepcopy(nested_xl)

    def __init__(self):
        self.data = deepcopy(nested_xl)


instance = Klass()


def func(x):
    func._data["x"] = deepcopy(x)
    return func._data["x"]


func._data = deepcopy(nested_xl)


# ============================================================================
# 7. Closures and Lambdas
# ============================================================================


def make_closure(captured_value):
    """Creates a closure that captures a variable."""

    def inner(x):
        return x + captured_value

    return inner


closure_fn = make_closure(42)
closure_with_mutable = make_closure(deepcopy(nested_xl))

lambda_simple = lambda x: x * 2
lambda_with_default = lambda x, y=10: x + y


# Closure with multiple captured variables
def make_multi_closure(a, b, c):
    def inner(x):
        return a * x**2 + b * x + c

    return inner


multi_closure = make_multi_closure(1, 2, 3)


# ============================================================================
# 8. Recursive/Cyclic Data Structures
# ============================================================================

recursive_list = [1, 2, 3]
recursive_list.append(recursive_list)  # Self-reference

recursive_dict = {"a": 1, "b": 2}
recursive_dict["self"] = recursive_dict


class RecursiveNode:
    def __init__(self, value):
        self.value = value
        self.parent = None
        self.children = []

    def add_child(self, child):
        child.parent = self
        self.children.append(child)


root_node = RecursiveNode("root")
child1 = RecursiveNode("child1")
child2 = RecursiveNode("child2")
root_node.add_child(child1)
root_node.add_child(child2)
child1.add_child(RecursiveNode("grandchild"))


# Doubly linked list
class DoublyLinkedNode:
    def __init__(self, value):
        self.value = value
        self.prev = None
        self.next = None


dll_head = DoublyLinkedNode(1)
dll_second = DoublyLinkedNode(2)
dll_third = DoublyLinkedNode(3)
dll_head.next = dll_second
dll_second.prev = dll_head
dll_second.next = dll_third
dll_third.prev = dll_second


# ============================================================================
# 9. Dataclasses and NamedTuples
# ============================================================================


@dataclass
class SimpleDataclass:
    name: str
    value: int
    data: list = field(default_factory=list)


@dataclass(frozen=True)
class FrozenDataclass:
    x: int
    y: int


@dataclass
class NestedDataclass:
    simple: SimpleDataclass
    array: np.ndarray
    model: RandomForestClassifier = None


@dataclass
class DataclassWithDefaults:
    required: str
    optional: int = 10
    computed: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class PointNamedTuple(NamedTuple):
    x: float
    y: float
    label: str = "origin"


class ComplexNamedTuple(NamedTuple):
    data: np.ndarray
    model: Any
    config: dict


simple_dc = SimpleDataclass("test", 42, [1, 2, 3])
frozen_dc = FrozenDataclass(10, 20)
nested_dc = NestedDataclass(simple=simple_dc, array=deepcopy(arr_2d), model=deepcopy(sk_rf))
dc_with_defaults = DataclassWithDefaults("required_value")
point_nt = PointNamedTuple(1.5, 2.5, "A")
complex_nt = ComplexNamedTuple(
    data=np.array([1, 2, 3]), model=deepcopy(sk_linreg), config={"key": "value"}
)


# ============================================================================
# 10. Enums
# ============================================================================


class Color(Enum):
    RED = 1
    GREEN = 2
    BLUE = 3


class Priority(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3


class Permission(Flag):
    READ = auto()
    WRITE = auto()
    EXECUTE = auto()


class ExtendedPermission(IntFlag):
    READ = 1
    WRITE = 2
    EXECUTE = 4
    DELETE = 8
    ADMIN = READ | WRITE | EXECUTE | DELETE


class ComplexEnum(Enum):
    OPTION_A = ("dict", {"key": "value", "nested": [1, 2, 3]})
    OPTION_B = ("tuple", (1, 2, 3))
    OPTION_C = ("list", [1, 2, 3])


class StringEnum(str, Enum):
    VALUE_A = "value_a"
    VALUE_B = "value_b"


enum_instance = Color.RED
int_enum_instance = Priority.HIGH
flag_combined = Permission.READ | Permission.WRITE
intflag_combined = ExtendedPermission.ADMIN
complex_enum_instance = ComplexEnum.OPTION_A
string_enum_instance = StringEnum.VALUE_A


# ============================================================================
# 11. Partial Functions and Decorators
# ============================================================================


def base_func(a, b, c, d=10):
    return a + b + c + d


partial_func = partial(base_func, 1, 2)
partial_with_kwargs = partial(base_func, 1, d=100)
partial_nested = partial(partial_func, 3)  # Nested partial


def custom_decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        wrapper.call_count += 1
        return func(*args, **kwargs)

    wrapper.call_count = 0
    return wrapper


@custom_decorator
def decorated_func(x):
    return x * 2


decorated_func(5)  # Increment call_count
decorated_func(10)


# Decorator with state
def stateful_decorator(initial_state):
    def decorator(func):
        func._state = initial_state

        @wraps(func)
        def wrapper(*args, **kwargs):
            func._state["calls"] = func._state.get("calls", 0) + 1
            return func(*args, **kwargs)

        wrapper._state = func._state
        return wrapper

    return decorator


@stateful_decorator({"calls": 0, "data": []})
def stateful_func(x):
    return x + 1


stateful_func(1)
stateful_func(2)


# ============================================================================
# 12. Objects with __slots__
# ============================================================================


class SlottedClass:
    __slots__ = ["data", "x", "y"]

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.data = [x, y, x + y]


class MixedSlotsDict:
    """Class with both __slots__ and __dict__"""

    __slots__ = ["__dict__", "x", "y"]

    def __init__(self):
        self.x = 1
        self.y = 2
        self.dynamic_attr = "I'm in __dict__"


class InheritedSlots(SlottedClass):
    __slots__ = ["z"]

    def __init__(self, x, y, z):
        super().__init__(x, y)
        self.z = z


slotted_instance = SlottedClass(10, 20)
mixed_slots_instance = MixedSlotsDict()
inherited_slots = InheritedSlots(1, 2, 3)


# ============================================================================
# 13. Custom Pickle Protocol Objects
# ============================================================================


class CustomReduceClass:
    def __init__(self, value, computed=None):
        self.value = value
        self.computed = computed or value * 2

    def __reduce__(self):
        return (self.__class__, (self.value,))


class CustomReduceExClass:
    def __init__(self, value):
        self.value = value
        self.cache = {}

    def __reduce_ex__(self, protocol):
        return (self.__class__, (self.value,), {"value": self.value})

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.cache = {}


class CustomGetStateClass:
    def __init__(self, public, private):
        self.public = public
        self._private = private
        self._cache = {}  # Should not be serialized

    def __getstate__(self):
        return {"public": self.public, "_private": self._private}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._cache = {}


class CustomGetnewargs:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __getnewargs__(self):
        return (self.x, self.y)


class CustomGetnewargsEx:
    def __init__(self, x, y, z=10):
        self.x = x
        self.y = y
        self.z = z

    def __getnewargs_ex__(self):
        return ((self.x, self.y), {"z": self.z})


custom_reduce_obj = CustomReduceClass(42)
custom_reduce_ex_obj = CustomReduceExClass(42)
custom_getstate_obj = CustomGetStateClass("visible", "hidden")
custom_getstate_obj._cache["key"] = "should_not_persist"
custom_getnewargs_obj = CustomGetnewargs(1, 2)
custom_getnewargs_ex_obj = CustomGetnewargsEx(1, 2, z=100)


# ============================================================================
# 14. Collections Module Types
# ============================================================================

default_dict_int = defaultdict(int, {"a": 1, "b": 2})
default_dict_list = defaultdict(list, {"x": [1, 2], "y": [3, 4]})
default_dict_lambda = defaultdict(lambda: "default_value")  # Often problematic!

ordered_dict = OrderedDict([("first", 1), ("second", 2), ("third", 3)])
counter_obj = Counter(["a", "b", "a", "c", "a", "b"])
deque_obj = deque([1, 2, 3, 4, 5], maxlen=10)
deque_unlimited = deque([1, 2, 3, 4, 5])

# ChainMap
chainmap_obj = ChainMap({"a": 1, "b": 2}, {"b": 3, "c": 4}, {"d": 5})


# ============================================================================
# 15. Weak References
# ============================================================================


class WeakRefTarget:
    def __init__(self, name):
        self.name = name


weak_ref_target = WeakRefTarget("target")
# Note: weak references themselves typically can't be pickled meaningfully


# ============================================================================
# 16. Abstract Base Classes and Inheritance
# ============================================================================


class AbstractProcessor(ABC):
    @abstractmethod
    def process(self, data):
        pass


class ConcreteProcessor(AbstractProcessor):
    def __init__(self, multiplier):
        self.multiplier = multiplier

    def process(self, data):
        return data * self.multiplier


class MultiInheritance(ConcreteProcessor):
    def __init__(self, multiplier, offset):
        super().__init__(multiplier)
        self.offset = offset

    def process(self, data):
        return super().process(data) + self.offset


concrete_processor = ConcreteProcessor(3)
multi_inheritance_obj = MultiInheritance(2, 10)


# ============================================================================
# 17. Generic Types
# ============================================================================

T = TypeVar("T")
K = TypeVar("K")
V = TypeVar("V")


class GenericContainer(Generic[T]):
    def __init__(self, item: T):
        self.item = item

    def get(self) -> T:
        return self.item


class GenericDict(Generic[K, V]):
    def __init__(self):
        self._data: dict[K, V] = {}

    def set(self, key: K, value: V):
        self._data[key] = value

    def get(self, key: K) -> V | None:
        return self._data.get(key)


generic_int = GenericContainer[int](42)
generic_list = GenericContainer[list]([1, 2, 3])
generic_nested = GenericContainer[GenericContainer[int]](GenericContainer[int](42))
generic_dict = GenericDict[str, int]()
generic_dict.set("key", 42)


# ============================================================================
# 18. Metaclasses
# ============================================================================


class SingletonMeta(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


class SingletonClass(metaclass=SingletonMeta):
    def __init__(self, value=0):
        self.value = value


class RegistryMeta(type):
    _registry = {}

    def __new__(mcs, name, bases, namespace):
        cls = super().__new__(mcs, name, bases, namespace)
        mcs._registry[name] = cls
        return cls


class RegisteredClass(metaclass=RegistryMeta):
    pass


singleton_instance = SingletonClass(42)
registered_instance = RegisteredClass()


# ============================================================================
# 19. Property Descriptors
# ============================================================================


class PropertyClass:
    def __init__(self, value):
        self._value = value
        self._access_count = 0

    @property
    def value(self):
        self._access_count += 1
        return self._value

    @value.setter
    def value(self, new_val):
        self._value = new_val


class ComputedPropertyClass:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    @property
    def magnitude(self):
        return (self.x**2 + self.y**2) ** 0.5

    @property
    def normalized(self):
        mag = self.magnitude
        return (self.x / mag, self.y / mag) if mag > 0 else (0, 0)


property_instance = PropertyClass(100)
_ = property_instance.value  # Access once
computed_property_instance = ComputedPropertyClass(3, 4)


# ============================================================================
# 20. Async/Coroutine Objects
# ============================================================================


async def async_function(x):
    await asyncio.sleep(0)
    return x * 2


# Note: Coroutine objects themselves cannot be pickled
# but async function references might work with some backends


# ============================================================================
# 21. LRU Cache Decorated Functions
# ============================================================================


@lru_cache(maxsize=128)
def cached_fibonacci(n):
    if n < 2:
        return n
    return cached_fibonacci(n - 1) + cached_fibonacci(n - 2)


@cache
def cached_factorial(n):
    if n <= 1:
        return 1
    return n * cached_factorial(n - 1)


# Populate the caches
_ = cached_fibonacci(20)
_ = cached_factorial(10)


# ============================================================================
# 22. Sparse Matrices
# ============================================================================

sparse_csr = sparse.csr_matrix(np.eye(100))
sparse_csc = sparse.csc_matrix(np.eye(100))
sparse_coo = sparse.coo_matrix(np.random.rand(50, 50) > 0.9)
sparse_lil = sparse.lil_matrix((100, 100))
sparse_lil[0, 0] = 1
sparse_lil[1, 2] = 3
sparse_dok = sparse.dok_matrix((100, 100))
sparse_dok[0, 0] = 1
sparse_dia = sparse.dia_matrix(np.eye(100))
sparse_bsr = sparse.bsr_matrix(np.eye(100))


# ============================================================================
# 23. Itertools Objects
# ============================================================================

# Note: Many itertools objects can't be pickled or have limitations
itertools_cycle_small = list(itertools.islice(itertools.cycle([1, 2, 3]), 10))
itertools_chain = list(itertools.chain([1, 2], [3, 4], [5, 6]))
itertools_combinations = list(itertools.combinations([1, 2, 3, 4], 2))
itertools_permutations = list(itertools.permutations([1, 2, 3], 2))


# ============================================================================
# 24. Context Managers
# ============================================================================


@contextmanager
def simple_context():
    yield "context_value"


class ClassContextManager:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


context_manager_instance = ClassContextManager(42)


# ============================================================================
# 25. Exception Objects
# ============================================================================

exception_instance = ValueError("test error message")
exception_with_args = TypeError("type error", 42, [1, 2, 3])

try:
    raise RuntimeError("captured error")
except RuntimeError as e:
    captured_exception = e


# ============================================================================
# STRESS TESTS - Scaling and Edge Cases
# ============================================================================


def generate_deep_nested_dict(depth: int, breadth: int = 2) -> dict:
    """Generate a deeply nested dictionary."""
    if depth == 0:
        return {"value": np.random.rand()}
    return {f"level_{i}": generate_deep_nested_dict(depth - 1, breadth) for i in range(breadth)}


def generate_wide_object(num_attrs: int) -> object:
    """Generate an object with many attributes."""

    class WideObject:
        pass

    obj = WideObject()
    for i in range(num_attrs):
        setattr(obj, f"attr_{i}", np.random.rand())
    return obj


def generate_many_element_list(n: int) -> list:
    """Generate a list with many elements."""
    return list(range(n))


def generate_many_key_dict(n: int) -> dict:
    """Generate a dict with many keys."""
    return {f"key_{i}": i for i in range(n)}


def generate_large_string(n: int) -> str:
    """Generate a large string."""
    return "x" * n


def generate_large_bytes(n: int) -> bytes:
    """Generate large bytes object."""
    return bytes(i % 256 for i in range(n))


def generate_large_array(shape: tuple) -> np.ndarray:
    """Generate a large numpy array."""
    return np.random.rand(*shape)


def generate_large_dataframe(rows: int, cols: int) -> pd.DataFrame:
    """Generate a large DataFrame."""
    return pd.DataFrame({f"col_{i}": np.random.rand(rows) for i in range(cols)})


# Pre-generated stress test objects
stress_deep_nested_5 = generate_deep_nested_dict(5, breadth=3)
stress_deep_nested_10 = generate_deep_nested_dict(10, breadth=2)
stress_wide_100 = generate_wide_object(100)
stress_wide_1000 = generate_wide_object(1000)
stress_list_10k = generate_many_element_list(10000)
stress_list_100k = generate_many_element_list(100000)
stress_dict_10k = generate_many_key_dict(10000)
stress_string_1mb = generate_large_string(1024 * 1024)
stress_bytes_1mb = generate_large_bytes(1024 * 1024)
stress_array_1m = generate_large_array((1000, 1000))
stress_df_10k = generate_large_dataframe(10000, 20)


# Class with many methods
class ManyMethodsClass:
    def __init__(self, value):
        self.value = value


# Dynamically add methods
for i in range(100):
    setattr(ManyMethodsClass, f"method_{i}", lambda self, x, i=i: self.value + x + i)

many_methods_instance = ManyMethodsClass(42)


# Deeply inherited class
class Level0:
    def __init__(self):
        self.level0_attr = "level0"


class Level1(Level0):
    def __init__(self):
        super().__init__()
        self.level1_attr = "level1"


class Level2(Level1):
    def __init__(self):
        super().__init__()
        self.level2_attr = "level2"


class Level3(Level2):
    def __init__(self):
        super().__init__()
        self.level3_attr = "level3"


class Level4(Level3):
    def __init__(self):
        super().__init__()
        self.level4_attr = "level4"


class Level5(Level4):
    def __init__(self):
        super().__init__()
        self.level5_attr = "level5"


deep_inheritance = Level5()


# Multiple inheritance diamond
class DiamondBase:
    def __init__(self):
        self.base_attr = "base"


class DiamondLeft(DiamondBase):
    def __init__(self):
        super().__init__()
        self.left_attr = "left"


class DiamondRight(DiamondBase):
    def __init__(self):
        super().__init__()
        self.right_attr = "right"


class DiamondChild(DiamondLeft, DiamondRight):
    def __init__(self):
        super().__init__()
        self.child_attr = "child"


diamond_inheritance = DiamondChild()


# ============================================================================
# Complex Ultra-Nested Structure
# ============================================================================

ultra_nested = {
    "dataclasses": {
        "simple": simple_dc,
        "frozen": frozen_dc,
        "nested": nested_dc,
    },
    "enums": {
        "color": Color.BLUE,
        "priority": Priority.MEDIUM,
        "flags": Permission.READ | Permission.EXECUTE,
    },
    "collections": {
        "ordered": ordered_dict,
        "counter": counter_obj,
        "deque": deque_obj,
    },
    "callables": {
        "partial": partial_func,
        "closure": closure_fn,
        "decorated": decorated_func,
    },
    "numpy_pandas": {
        "array": deepcopy(arr_2d),
        "dataframe": deepcopy(df),
        "model": deepcopy(sk_rf),
    },
    "special": {
        "slotted": slotted_instance,
        "generic": generic_int,
        "property_obj": property_instance,
    },
}


# ============================================================================
# ALL OBJECTS DICTIONARY
# ============================================================================

# Basic objects
BASIC_OBJECTS = {
    "list": lst,
    "tuple": tup,
    "dict": dct,
    "set": cet,
    "dataframe": df,
    "array": arr_2d,
    "sk_model": sk_rf,
    "nested_xl": nested_xl,
    "Klass": Klass,
    "instance": instance,
    "func": func,
}

# Primitive type objects
PRIMITIVE_OBJECTS = {
    "int": int_val,
    "float": float_val,
    "complex": complex_val,
    "bool": bool_val,
    "none": none_val,
    "str": str_val,
    "int_large": int_large,
    "float_inf": float_inf,
    "float_nan": float_nan,
    "decimal": decimal_val,
    "fraction": fraction_val,
    "uuid": uuid_fixed,
    "datetime": datetime_now,
    "date": date_val,
    "time": time_val,
    "timedelta": timedelta_val,
    "path": path_val,
    "regex": regex_pattern,
    "bytes": bytes_val,
    "bytearray": bytearray_val,
}

# Container edge cases
CONTAINER_OBJECTS = {
    "empty_list": empty_list,
    "empty_dict": empty_dict,
    "empty_set": empty_set,
    "single_list": single_list,
    "single_dict": single_dict,
    "nested_list": nested_list,
    "nested_dict": nested_dict,
    "mixed_list": mixed_list,
    "mixed_dict": mixed_dict,
    "frozenset": frozenset_val,
    "chainmap": chainmap_obj,
}

# NumPy array variants
NUMPY_OBJECTS = {
    "arr_1d": arr_1d,
    "arr_2d": arr_2d,
    "arr_3d": arr_3d,
    "arr_int32": arr_int32,
    "arr_float32": arr_float32,
    "arr_complex128": arr_complex128,
    "arr_bool": arr_bool,
    "arr_str": arr_str,
    "arr_object": arr_object,
    "arr_zeros": arr_zeros,
    "arr_empty": arr_empty,
    "arr_nan": arr_nan,
    "arr_inf": arr_inf,
    "arr_structured": arr_structured,
    "arr_masked": arr_masked,
    "arr_noncontiguous": arr_noncontiguous,
    "arr_fortran": arr_fortran,
}

# Pandas objects
PANDAS_OBJECTS = {
    "df": df,
    "df_mixed": df_mixed,
    "df_empty": df_empty,
    "df_single_col": df_single_col,
    "df_multiindex": df_multiindex,
    "df_nullable": df_nullable,
    "series_int": series_int,
    "series_str": series_str,
    "series_datetime": series_datetime,
    "df_datetime_idx": df_datetime_idx,
}

# sklearn objects
SKLEARN_OBJECTS = {
    "sk_rf": sk_rf,
    "sk_gb": sk_gb,
    "sk_lr": sk_lr,
    "sk_linreg": sk_linreg,
    "sk_scaler": sk_scaler,
    "sk_pipeline": sk_pipeline,
    "sk_unfitted": sk_unfitted,
}

# Edge case objects
EDGE_CASE_OBJECTS = {
    # Closures and lambdas
    "closure_fn": closure_fn,
    "closure_with_mutable": closure_with_mutable,
    "lambda_simple": lambda_simple,
    "multi_closure": multi_closure,
    # Recursive structures
    "recursive_list": recursive_list,
    "recursive_dict": recursive_dict,
    "recursive_nodes": root_node,
    "doubly_linked": dll_head,
    # Dataclasses and NamedTuples
    "simple_dataclass": simple_dc,
    "frozen_dataclass": frozen_dc,
    "nested_dataclass": nested_dc,
    "dc_with_defaults": dc_with_defaults,
    "named_tuple": point_nt,
    "complex_named_tuple": complex_nt,
    # Enums
    "enum_instance": enum_instance,
    "int_enum": int_enum_instance,
    "flag_combined": flag_combined,
    "intflag_combined": intflag_combined,
    "complex_enum": complex_enum_instance,
    "string_enum": string_enum_instance,
    # Partial and decorated functions
    "partial_func": partial_func,
    "partial_with_kwargs": partial_with_kwargs,
    "partial_nested": partial_nested,
    "decorated_func": decorated_func,
    "stateful_func": stateful_func,
    # Slots
    "slotted_instance": slotted_instance,
    "mixed_slots": mixed_slots_instance,
    "inherited_slots": inherited_slots,
    # Custom pickle protocol
    "custom_reduce": custom_reduce_obj,
    "custom_reduce_ex": custom_reduce_ex_obj,
    "custom_getstate": custom_getstate_obj,
    "custom_getnewargs": custom_getnewargs_obj,
    "custom_getnewargs_ex": custom_getnewargs_ex_obj,
    # Collections
    "defaultdict_int": default_dict_int,
    "defaultdict_list": default_dict_list,
    # "defaultdict_lambda": default_dict_lambda,  # Usually fails!
    "ordered_dict": ordered_dict,
    "counter": counter_obj,
    "deque": deque_obj,
    "deque_unlimited": deque_unlimited,
    # Inheritance and generics
    "concrete_processor": concrete_processor,
    "multi_inheritance": multi_inheritance_obj,
    "generic_int": generic_int,
    "generic_list": generic_list,
    "generic_nested": generic_nested,
    "generic_dict": generic_dict,
    # Metaclass instances
    "singleton": singleton_instance,
    "registered": registered_instance,
    # Property descriptors
    "property_instance": property_instance,
    "computed_property": computed_property_instance,
    # LRU cached function
    "lru_cached_fn": cached_fibonacci,
    "lru_cached_factorial": cached_factorial,
    # Async
    "async_function": async_function,
    # Context manager
    "context_manager": context_manager_instance,
    # Exceptions
    "exception": exception_instance,
    "exception_with_args": exception_with_args,
    "captured_exception": captured_exception,
    # Ultra nested
    "ultra_nested": ultra_nested,
}

# Sparse matrices
SPARSE_OBJECTS = {
    "sparse_csr": sparse_csr,
    "sparse_csc": sparse_csc,
    "sparse_coo": sparse_coo,
    "sparse_lil": sparse_lil,
    "sparse_dok": sparse_dok,
    "sparse_dia": sparse_dia,
    "sparse_bsr": sparse_bsr,
}

# Stress test objects
STRESS_OBJECTS = {
    "stress_deep_5": stress_deep_nested_5,
    "stress_deep_10": stress_deep_nested_10,
    "stress_wide_100": stress_wide_100,
    "stress_wide_1000": stress_wide_1000,
    "stress_list_10k": stress_list_10k,
    "stress_list_100k": stress_list_100k,
    "stress_dict_10k": stress_dict_10k,
    "stress_string_1mb": stress_string_1mb,
    "stress_bytes_1mb": stress_bytes_1mb,
    "stress_array_1m": stress_array_1m,
    "stress_df_10k": stress_df_10k,
    "many_methods": many_methods_instance,
    "deep_inheritance": deep_inheritance,
    "diamond_inheritance": diamond_inheritance,
}

# Unicode and encoding edge cases
UNICODE_OBJECTS = {
    "unicode_str": unicode_str,
    "empty_str": empty_str,
    "long_str": long_str,
    "multiline_str": multiline_str,
    "binary_str": binary_str,
}


# ============================================================================
# OBJECT METADATA for categorized analysis
# ============================================================================


def _build_metadata() -> dict[str, dict]:
    """Build metadata dictionary for all objects."""
    metadata = {}

    # Add category metadata
    for name in BASIC_OBJECTS:
        metadata[name] = {"category": ObjectCategory.CONTAINER}
    metadata["sk_model"] = {"category": ObjectCategory.SKLEARN}
    metadata["array"] = {"category": ObjectCategory.NUMPY}
    metadata["dataframe"] = {"category": ObjectCategory.PANDAS}
    metadata["Klass"] = {"category": ObjectCategory.CLASS}
    metadata["instance"] = {"category": ObjectCategory.CLASS}
    metadata["func"] = {"category": ObjectCategory.CALLABLE}
    metadata["nested_xl"] = {"category": ObjectCategory.NESTED}

    for name in PRIMITIVE_OBJECTS:
        metadata[name] = {"category": ObjectCategory.PRIMITIVE}

    for name in CONTAINER_OBJECTS:
        metadata[name] = {"category": ObjectCategory.CONTAINER}

    for name in NUMPY_OBJECTS:
        metadata[name] = {"category": ObjectCategory.NUMPY}

    for name in PANDAS_OBJECTS:
        metadata[name] = {"category": ObjectCategory.PANDAS}

    for name in SKLEARN_OBJECTS:
        metadata[name] = {"category": ObjectCategory.SKLEARN}

    for name in SPARSE_OBJECTS:
        metadata[name] = {"category": ObjectCategory.SPARSE}

    # Edge cases have mixed categories
    for name in ["closure_fn", "closure_with_mutable", "lambda_simple", "multi_closure"]:
        metadata[name] = {"category": ObjectCategory.CALLABLE}
    for name in ["recursive_list", "recursive_dict", "recursive_nodes", "doubly_linked"]:
        metadata[name] = {"category": ObjectCategory.RECURSIVE}
    for name in [
        "simple_dataclass",
        "frozen_dataclass",
        "nested_dataclass",
        "dc_with_defaults",
        "named_tuple",
        "complex_named_tuple",
    ]:
        metadata[name] = {"category": ObjectCategory.DATACLASS}
    for name in [
        "enum_instance",
        "int_enum",
        "flag_combined",
        "intflag_combined",
        "complex_enum",
        "string_enum",
    ]:
        metadata[name] = {"category": ObjectCategory.ENUM}
    for name in [
        "partial_func",
        "partial_with_kwargs",
        "partial_nested",
        "decorated_func",
        "stateful_func",
    ]:
        metadata[name] = {"category": ObjectCategory.CALLABLE}
    for name in ["slotted_instance", "mixed_slots", "inherited_slots"]:
        metadata[name] = {"category": ObjectCategory.SLOTS}
    for name in [
        "custom_reduce",
        "custom_reduce_ex",
        "custom_getstate",
        "custom_getnewargs",
        "custom_getnewargs_ex",
    ]:
        metadata[name] = {"category": ObjectCategory.CUSTOM_PICKLE}
    for name in [
        "defaultdict_int",
        "defaultdict_list",
        "ordered_dict",
        "counter",
        "deque",
        "deque_unlimited",
    ]:
        metadata[name] = {"category": ObjectCategory.COLLECTION}
    for name in ["concrete_processor", "multi_inheritance"]:
        metadata[name] = {"category": ObjectCategory.CLASS}
    for name in ["generic_int", "generic_list", "generic_nested", "generic_dict"]:
        metadata[name] = {"category": ObjectCategory.GENERIC}
    for name in ["singleton", "registered"]:
        metadata[name] = {"category": ObjectCategory.METACLASS}

    for name in STRESS_OBJECTS:
        if name not in metadata:
            metadata[name] = {"category": ObjectCategory.NESTED}

    for name in UNICODE_OBJECTS:
        if name not in metadata:
            metadata[name] = {"category": ObjectCategory.PRIMITIVE}

    return metadata


OBJECT_METADATA = _build_metadata()


# ============================================================================
# Merge all objects into ALL_OBJECTS
# ============================================================================

ALL_OBJECTS = {}
ALL_OBJECTS.update(BASIC_OBJECTS)
ALL_OBJECTS.update(EDGE_CASE_OBJECTS)
ALL_OBJECTS.update(SPARSE_OBJECTS)

# Extended test sets
ALL_OBJECTS_EXTENDED = {}
ALL_OBJECTS_EXTENDED.update(ALL_OBJECTS)
ALL_OBJECTS_EXTENDED.update(PRIMITIVE_OBJECTS)
ALL_OBJECTS_EXTENDED.update(CONTAINER_OBJECTS)
ALL_OBJECTS_EXTENDED.update(NUMPY_OBJECTS)
ALL_OBJECTS_EXTENDED.update(PANDAS_OBJECTS)
ALL_OBJECTS_EXTENDED.update(SKLEARN_OBJECTS)
ALL_OBJECTS_EXTENDED.update(UNICODE_OBJECTS)

# Full test set with stress tests (can be slow)
ALL_OBJECTS_FULL = {}
ALL_OBJECTS_FULL.update(ALL_OBJECTS_EXTENDED)
ALL_OBJECTS_FULL.update(STRESS_OBJECTS)


# ============================================================================
# Test Set Generators for Custom Benchmarks
# ============================================================================


def get_objects_by_category(category: ObjectCategory) -> dict[str, Any]:
    """Get all objects of a specific category."""
    result = {}
    for name, obj in ALL_OBJECTS_FULL.items():
        meta = OBJECT_METADATA.get(name, {})
        if meta.get("category") == category:
            result[name] = obj
    return result


def get_scaling_test_objects(
    sizes: list[int] = [10, 100, 1000, 10000],
    include_arrays: bool = True,
    include_dataframes: bool = True,
    include_dicts: bool = True,
    include_lists: bool = True,
) -> dict[str, Any]:
    """
    Generate test objects at various scales for performance scaling analysis.

    Args:
        sizes: List of sizes to generate
        include_arrays: Include numpy arrays
        include_dataframes: Include pandas DataFrames
        include_dicts: Include dictionaries
        include_lists: Include lists
    """
    objects = {}

    for size in sizes:
        if include_lists:
            objects[f"list_{size}"] = list(range(size))

        if include_dicts:
            objects[f"dict_{size}"] = {f"key_{i}": i for i in range(size)}

        if include_arrays:
            sqrt_size = int(size**0.5)
            objects[f"array_1d_{size}"] = np.random.rand(size)
            if sqrt_size > 0:
                objects[f"array_2d_{sqrt_size}x{sqrt_size}"] = np.random.rand(sqrt_size, sqrt_size)

        if include_dataframes:
            cols = min(20, size // 10 or 1)
            rows = size // cols if cols > 0 else size
            objects[f"df_{rows}x{cols}"] = generate_large_dataframe(rows, cols)

    return objects


def get_nesting_test_objects(
    depths: list[int] = [1, 2, 5, 10, 20],
    breadths: list[int] = [2, 3, 5],
) -> dict[str, Any]:
    """Generate test objects with varying nesting depths and breadths."""
    objects = {}

    for depth in depths:
        for breadth in breadths:
            if depth * breadth <= 100:  # Avoid exponential explosion
                objects[f"nested_d{depth}_b{breadth}"] = generate_deep_nested_dict(depth, breadth)

    return objects


def get_attribute_scaling_objects(
    attr_counts: list[int] = [10, 50, 100, 500, 1000],
) -> dict[str, Any]:
    """Generate objects with varying numbers of attributes."""
    objects = {}

    for count in attr_counts:
        objects[f"attrs_{count}"] = generate_wide_object(count)

    return objects


def get_memory_stress_objects(
    sizes_mb: list[float] = [0.1, 1, 10, 100],
) -> dict[str, Any]:
    """Generate objects of specific memory sizes for memory stress testing."""
    objects = {}

    for size_mb in sizes_mb:
        # Approximately size_mb in memory
        num_floats = int(size_mb * 1024 * 1024 / 8)
        sqrt_n = int(num_floats**0.5)

        if sqrt_n > 0:
            objects[f"array_{size_mb}mb"] = np.random.rand(sqrt_n, sqrt_n)

    return objects


# ============================================================================
# Quick test subsets for development
# ============================================================================

QUICK_TEST_OBJECTS = {
    "list": lst,
    "dict": dct,
    "array": arr_2d,
    "dataframe": df,
    "sk_model": sk_rf,
    "closure": closure_fn,
    "dataclass": simple_dc,
    "enum": enum_instance,
}

MINIMAL_TEST_OBJECTS = {
    "list": [1, 2, 3],
    "dict": {"a": 1, "b": 2},
    "array": np.array([1, 2, 3]),
}
