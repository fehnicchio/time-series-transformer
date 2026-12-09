"""
tft_predictor.py — Núcleo de inferência do TFT Run 3 (sem HTTP).

Recebe UMA transação atual + o histórico recente do MESMO canal e devolve o score
de fraude. O microsserviço FastAPI vai apenas embrulhar esta classe.

Coloque em src/models/ (junto de tft_features.py e tft_losses.py).

Uso:
    from tft_predictor import TFTPredictor
    predictor = TFTPredictor("results/run3/service")
    result = predictor.predict(
        channel="pix",
        history=[{"amount": 120.5, "hour": 14, "day_of_week": 2}, ...],   # 24 a 48 itens, do mais antigo ao mais recente
        current={"amount": 3500.0, "hour": 3, "day_of_week": 2},
    )

Observações importantes:
  - O histórico NÃO precisa de rótulo de fraude: o modelo usa só valor, hora e dia da semana.
  - O "score" é a saída do modelo passada por sigmoide. Com pos_weight=8 na loss ele NÃO é uma
    probabilidade calibrada: serve para ranquear e comparar com o threshold.
"""

import json
import math
import pickle
import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from tft_features import compute_features, load_stats

TRANSACTION_FIELDS = ("amount", "hour", "day_of_week")


class PredictionInputError(ValueError):
    """Entrada inválida (a API deve responder 422/400)."""


class TFTPredictor:
    def __init__(self, service_dir):
        # Imports pesados aqui dentro: o módulo pode ser importado sem torch (testes, docs).
        import torch
        from pytorch_forecasting import TemporalFusionTransformer
        from tft_losses import WeightedBCELoss  # noqa: F401  (a loss do checkpoint vive em tft_losses)

        self._torch = torch
        service_dir = Path(service_dir)

        with open(service_dir / "service_config.json", "r", encoding="utf-8") as f:
            self.config = json.load(f)
        self.stats = load_stats(service_dir / "feature_stats.json")
        with open(service_dir / "dataset_params.pkl", "rb") as f:
            self.dataset_params = pickle.load(f)

        self.threshold = float(self.config["threshold"])
        self.max_history = int(self.config["max_encoder_length"])
        self.min_history = int(self.config["min_encoder_length"])
        self.channels = list(self.config["channels"])

        self.model = TemporalFusionTransformer.load_from_checkpoint(
            str(service_dir / "tft_v3.ckpt"), map_location="cpu"
        )
        self.model.eval()

    # ── validação ───────────────────────────────────────────────────────────
    @staticmethod
    def _check_transaction(tx: dict, where: str) -> dict:
        if not isinstance(tx, dict):
            raise PredictionInputError(f"{where}: esperado um objeto com {TRANSACTION_FIELDS}")
        missing = [k for k in TRANSACTION_FIELDS if k not in tx]
        if missing:
            raise PredictionInputError(f"{where}: campos ausentes {missing}")
        try:
            amount = float(tx["amount"])
            hour = int(tx["hour"])
            dow = int(tx["day_of_week"])
        except (TypeError, ValueError):
            raise PredictionInputError(f"{where}: amount deve ser número; hour e day_of_week, inteiros")
        if not math.isfinite(amount) or amount < 0:
            raise PredictionInputError(f"{where}: amount deve ser finito e >= 0")
        if not 0 <= hour <= 23:
            raise PredictionInputError(f"{where}: hour deve estar entre 0 e 23")
        if not 0 <= dow <= 6:
            raise PredictionInputError(f"{where}: day_of_week deve estar entre 0 (segunda) e 6 (domingo)")
        return {"amount": amount, "hour": hour, "day_of_week": dow}

    # ── montagem do DataFrame de uma janela ────────────────────────────────
    def build_frame(self, channel: str, history: list, current: dict) -> pd.DataFrame:
        if channel not in self.channels:
            raise PredictionInputError(f"channel inválido: '{channel}'. Aceitos: {self.channels}")
        if not isinstance(history, (list, tuple)):
            raise PredictionInputError("history deve ser uma lista")
        if len(history) < self.min_history:
            raise PredictionInputError(
                f"history com {len(history)} itens; o mínimo é {self.min_history} "
                f"(o ideal é {self.max_history})"
            )

        history = list(history)[-self.max_history:]  # só as mais recentes
        rows = [self._check_transaction(tx, f"history[{i}]") for i, tx in enumerate(history)]
        rows.append(self._check_transaction(current, "current"))

        df = pd.DataFrame(rows)
        df["channel"] = str(channel)
        feats = compute_features(df, self.stats)
        df = pd.concat([df[["channel"]], feats], axis=1)
        df["time_idx"] = np.arange(len(df))
        df["is_fraud"] = 0.0  # alvo fictício: o rótulo da transação atual é desconhecido e não entra como entrada
        return df

    # ── inferência ──────────────────────────────────────────────────────────
    def predict(self, channel: str, history: list, current: dict) -> dict:
        from pytorch_forecasting import TimeSeriesDataSet

        df = self.build_frame(channel, history, current)

        # predict=True: uma única janela por grupo, terminando na última linha (a transação atual)
        ds = TimeSeriesDataSet.from_parameters(
            self.dataset_params, df, predict=True, stop_randomization=True
        )
        loader = ds.to_dataloader(train=False, batch_size=1, num_workers=0)
        x, _ = next(iter(loader))

        with self._torch.no_grad():
            out = self.model(x)

        pred = out["prediction"] if not hasattr(out, "prediction") else out.prediction
        logit = float(pred.reshape(-1)[0])
        score = 1.0 / (1.0 + math.exp(-logit))

        return {
            "channel": channel,
            "score": round(score, 6),
            "logit": round(logit, 6),
            "threshold": self.threshold,
            "alert": bool(score >= self.threshold),
            "history_used": len(df) - 1,
            "model": self.config.get("model", "TFT-v3"),
        }
