from __future__ import annotations
from typing import Literal
import numpy as np

ActivationName = Literal[
    "linear",
    "relu",
    "sigmoid",
    "tanh",
    "softmax",
    "leaky_relu",
    "elu",
]

LossName = Literal[
    "mse",
    "binary_cross_entropy",
    "categorical_cross_entropy",
    "softmax_cross_entropy",
]

InitializerName = Literal[
    "zero",
    "uniform",
    "normal",
    # Bonus initializers
    "xavier",
    "he",
]

OptimizerName = Literal[
    "gradient_descent",
    "adam",
]

RegularizationName = Literal["none", "l1", "l2"]
