"""
tft_losses.py — Loss customizada do TFT.

Fica em módulo próprio (e não dentro do script de treino) para que o
checkpoint registre a classe como `tft_losses.WeightedBCELoss`. Assim ele
carrega em qualquer script (análise de threshold, microsserviço) sem
depender de quem era o `__main__` no momento do treino.
"""

import torch
import torch.nn as nn
from pytorch_forecasting.metrics import CrossEntropy


class WeightedBCELoss(CrossEntropy):
    """
    CrossEntropy do pytorch-forecasting não aceita `weight` no construtor.
    Esta subclasse sobrescreve o loss_fn para usar BCEWithLogitsLoss com
    pos_weight, penalizando mais os falsos negativos (fraude não detectada).
    """

    def __init__(self, pos_weight: float = 5.0, **kwargs):
        super().__init__(**kwargs)
        self.pos_weight_val = pos_weight

    def loss(self, y_pred: torch.Tensor, y_actual: torch.Tensor) -> torch.Tensor:
        # y_pred: logits shape (batch, 1) ou (batch,)
        # y_actual: labels 0/1 shape (batch,)
        y_pred = y_pred.squeeze(-1)
        y_actual = y_actual.float()
        pw = torch.tensor([self.pos_weight_val], device=y_pred.device, dtype=y_pred.dtype)
        return nn.functional.binary_cross_entropy_with_logits(
            y_pred, y_actual, pos_weight=pw
        )

    def to_quantiles(self, y_pred: torch.Tensor, quantiles=None):
        """Retorna o logit diretamente (output_size=1, classificação binária)."""
        return y_pred