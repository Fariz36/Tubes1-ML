"""
Loss placeholders and registry.
how to use this module :
<var> = get_loss(<loss_name>)

for example :
loss_calculator = get_loss("mse")
loss_value = loss_calculator.forward(y_true, y_pred)

List of losses:
- "mse"
- "binary_cross_entropy"
- "categorical_cross_entropy"
- "softmax_cross_entropy"


kurang lebih usage nya bakal kayak gini
y_pred = model.forward(x_batch)
loss_value = loss.forward(y_true, y_pred)
grad_output = loss.backward(y_true, y_pred)  --> di loss.backward, cuma ngitung dL/dy_pred
model.backward(grad_output)                  --> terus di sini lanjut chain rule sampai dW, db
optimizer.step()

"""

from __future__ import annotations
from abc import ABC, abstractmethod
from ..types import LossName
import numpy as np


class BaseLoss(ABC):
    name: str

    @abstractmethod
    def forward(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        alhamdulillah udah ada di spek
        return scalar loss value
        """
        raise NotImplementedError

    @abstractmethod
    def backward(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        # agak beda sama yang di spek, soalnya spek ngitung dL/dW, tapi kita ngitung dL/dy_pred dulu, baru nanti di trainer kita chain rule in dengan dy_pred/dW
        # di fungsi model.backward(grad_output)
        # return grad yang shapenya sama kayak y_pred
        raise NotImplementedError


class MSELoss(BaseLoss):
    name = "mse"

    def _check_inputs(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"y_true and y_pred must have identical shape, got {y_true.shape} and {y_pred.shape}"
            )
        if y_true.size == 0:
            raise ValueError("y_true and y_pred must be non-empty")

    def forward(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # MSE = 1/n * sum((y_true - y_pred)^2)

        self._check_inputs(y_true, y_pred)
        diff = y_true - y_pred
        return np.mean(diff * diff)

    def backward(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        # dMSE/dy_pred = -2/n * (y_true - y_pred)

        self._check_inputs(y_true, y_pred)
        diff = y_true - y_pred
        return -2 * diff / diff.size
        


class BinaryCrossEntropyLoss(BaseLoss):
    name = "binary_cross_entropy"
    _EPS = 1e-12

    def _check_inputs(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"y_true and y_pred must have identical shape, got {y_true.shape} and {y_pred.shape}"
            )
        if y_true.size == 0:
            raise ValueError("y_true and y_pred must be non-empty")

    def forward(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # BCE = -mean(y_true*log(y_pred) + (1-y_true)*log(1-y_pred))
        
        self._check_inputs(y_true, y_pred)
        y_pred_clipped = np.clip(y_pred, self._EPS, 1.0 - self._EPS)
        loss = y_true * np.log(y_pred_clipped)
        loss += (1.0 - y_true) * np.log1p(-y_pred_clipped)
        return -np.mean(loss)

    def backward(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        # dL/dy_pred = (y_pred - y_true) / (y_pred * (1 - y_pred)) / n

        self._check_inputs(y_true, y_pred)
        y_pred_clipped = np.clip(y_pred, self._EPS, 1.0 - self._EPS)

        grad =  y_pred_clipped - y_true
        grad /= y_pred_clipped * (1.0 - y_pred_clipped)
        grad /= y_true.size
        return grad


class CategoricalCrossEntropyLoss(BaseLoss):
    name = "categorical_cross_entropy"
    _EPS = 1e-12

    def _check_inputs(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"y_true and y_pred must have identical shape, got {y_true.shape} and {y_pred.shape}"
            )
        if y_true.size == 0:
            raise ValueError("y_true and y_pred must be non-empty")
        for i in range(y_true.shape[0]):
            if not np.isclose(np.sum(y_true[i]), 1.0):
                raise ValueError(f"Each row of y_true must sum to 1, got {y_true[i]}")
            

    def forward(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # CCE = -mean(sum_over_classes(y_true * log(y_pred)))

        self._check_inputs(y_true, y_pred)
        y_pred_clipped = np.clip(y_pred, self._EPS, 1.0 - self._EPS)
        return -np.mean(np.sum(y_true * np.log(y_pred_clipped), axis=1))

    def backward(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        # dL/dy_pred = -1/n * (sum_over_classes(y_true / y_pred))

        self._check_inputs(y_true, y_pred)
        y_pred_clipped = np.clip(y_pred, self._EPS, 1.0 - self._EPS)
        return -y_true / y_pred_clipped / y_true.shape[0]

class SoftmaxCrossEntropyLoss(BaseLoss):
    name = "softmax_cross_entropy"
    _EPS = 1e-12

    def _check_inputs(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"y_true and y_pred must have identical shape, got {y_true.shape} and {y_pred.shape}"
            )
        if y_true.size == 0:
            raise ValueError("y_true and y_pred must be non-empty")
            

    def forward(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # SoftmaxCrossEntropy = -mean(sum_over_classes(y_true * log(softmax(y_pred))))

        self._check_inputs(y_true, y_pred)
        
        shifted = y_pred - np.max(y_pred, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        log_probs = shifted - log_sum_exp
        return -np.mean(np.sum(y_true * log_probs, axis=1))

    def backward(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        # dL/dy_pred = (softmax(y_pred) - y_true) / n

        self._check_inputs(y_true, y_pred)
        exp_preds = np.exp(y_pred - np.max(y_pred, axis=1, keepdims=True))
        softmax_preds = exp_preds / np.sum(exp_preds, axis=1, keepdims=True)
        return (softmax_preds - y_true) / y_true.shape[0]


LIST_OF_LOSS: dict[str, type[BaseLoss]] = {
    "mse": MSELoss,
    "binary_cross_entropy": BinaryCrossEntropyLoss,
    "categorical_cross_entropy": CategoricalCrossEntropyLoss,
    "softmax_cross_entropy": SoftmaxCrossEntropyLoss,
}


def get_loss(name: LossName) -> BaseLoss:
    if name not in LIST_OF_LOSS:
        raise ValueError(f"Unknown loss: {name}")
    return LIST_OF_LOSS[name]()
