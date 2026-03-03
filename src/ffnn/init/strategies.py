"""
neuron weight initialization module
usage : 
init = get_initializer("he")
W = init((128, 64))

terus nanti bakal dipake buat inisialisasi parameter di layer
"""

from abc import ABC, abstractmethod
import numpy as np


def _fan_in_out(shape: tuple[int, ...]) -> tuple[int, int]:
    if len(shape) < 2:
        raise ValueError("Shape invalid")
    return shape[0], shape[1]


class Initializer(ABC):
    @abstractmethod
    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        pass


class ZeroInitializer(Initializer):
    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=np.float32)


class UniformInitializer(Initializer):
    def __init__(self, low: float = -1, high: float = 1, seed: int | None = None):
        if low >= high:
            raise ValueError("low must be < high")
        self.low = low
        self.high = high
        self.rng = np.random.default_rng(seed)

    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        return self.rng.uniform(self.low, self.high, shape).astype(np.float32)


class NormalInitializer(Initializer):
    def __init__(self, mean: float = 0.0, std: float = 1.0, seed: int | None = None):
        if std < 0:
            raise ValueError("std must be >= 0")
        self.mean = mean
        self.std = std
        self.rng = np.random.default_rng(seed)

    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        return self.rng.normal(self.mean, self.std, shape).astype(np.float32)


class XavierInitializer(Initializer):
    def __init__(self, scale: float = 1.0, seed: int | None = None):
        if scale <= 0:
            raise ValueError("scale must be > 0")
        self.scale = scale
        self.rng = np.random.default_rng(seed)

    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        fan_in, fan_out = _fan_in_out(shape)
        std = self.scale * np.sqrt(2.0 / (fan_in + fan_out))
        return self.rng.normal(0.0, std, shape).astype(np.float32)


class HeInitializer(Initializer):
    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def __call__(self, shape: tuple[int, ...]) -> np.ndarray:
        fan_in, _ = _fan_in_out(shape)
        std = np.sqrt(2.0 / fan_in)
        return self.rng.normal(0.0, std, shape).astype(np.float32)


INITIALIZERS: dict[str, type[Initializer]] = {
    "zero": ZeroInitializer,
    "uniform": UniformInitializer,
    "normal": NormalInitializer,
    "xavier": XavierInitializer,
    "he": HeInitializer,
}


def get_initializer(name: str, **kwargs) -> Initializer:
    if name not in INITIALIZERS:
        raise ValueError(f"Unknown initializer: {name}")
    return INITIALIZERS[name](**kwargs)