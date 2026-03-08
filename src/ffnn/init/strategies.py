"""
neuron weight initialization module
usage : 
init = get_initializer("he")
W = init((128, 128))

terus nanti bakal dipake buat inisialisasi parameter di layer
"""

from abc import ABC, abstractmethod
import numpy as np
from ..types import InitializerName


def _fan_in_out(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) < 2:
        raise ValueError("Shape invalid")
    return shape[0], shape[1]


class BaseInitializer(ABC):
    @abstractmethod
    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        pass


class ZeroInitializer(BaseInitializer):
    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32)


class UniformInitializer(BaseInitializer):
    def __init__(
        self,
        lower: float = -0.1,
        upper: float = 0.1,
        seed: int | None = None,
    ):
        if lower >= upper:
            raise ValueError("lower must be < upper")
        self.lower = lower
        self.upper = upper
        self.rng = np.random.default_rng(seed)

    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        return self.rng.uniform(self.lower, self.upper, shape).astype(np.float32)


class NormalInitializer(BaseInitializer):
    def __init__(
        self,
        mean: float = 0.0,
        std: float | None = None,
        *,
        variance: float | None = None,
        seed: int | None = None,
    ):
        if variance is not None and variance < 0:
            raise ValueError("variance must be >= 0")
        if std is None:
            std = 1.0 if variance is None else float(np.sqrt(variance))
        if std < 0:
            raise ValueError("std must be >= 0")
        self.mean = mean
        self.std = std
        self.rng = np.random.default_rng(seed)

    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        return self.rng.normal(self.mean, self.std, shape).astype(np.float32)


class XavierInitializer(BaseInitializer):
    def __init__(self, scale: float = 1.0, seed: int | None = None):
        if scale <= 0:
            raise ValueError("scale must be > 0")
        self.scale = scale
        self.rng = np.random.default_rng(seed)

    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        fan_in, fan_out = _fan_in_out(shape)
        std = self.scale * np.sqrt(2.0 / (fan_in + fan_out))
        return self.rng.normal(0.0, std, shape).astype(np.float32)


class HeInitializer(BaseInitializer):
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        fan_in, _ = _fan_in_out(shape)
        std = np.sqrt(2.0 / fan_in)
        return self.rng.normal(0.0, std, shape).astype(np.float32)


LIST_OF_INITIALIZERS: dict[str, type[BaseInitializer]] = {
    "zero": ZeroInitializer,
    "uniform": UniformInitializer,
    "normal": NormalInitializer,
    "xavier": XavierInitializer,
    "he": HeInitializer,
}


def get_initializer(name: InitializerName | str, **kwargs) -> BaseInitializer:
    if name not in LIST_OF_INITIALIZERS:
        raise ValueError(f"Unknown initializer: {name}")
    return LIST_OF_INITIALIZERS[name](**kwargs)
