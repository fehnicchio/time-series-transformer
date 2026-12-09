"""
tft_model_v3.py — TFT Run 3 para detecção de fraude

Mudanças em relação ao Run 2 (tft_model.py):
  1. amount_log, amount_zscore, amount_bin -> time_varying_KNOWN_reals
     (assim o decoder enxerga o valor da própria transação pontuada)
  2. time_idx removido das features (continua só como índice do dataset)
  3. WeightedBCELoss movida para tft_losses.py
Todo o resto (hiperparâmetros, pos_weight=8.0, janela de 48) é igual ao Run 2.

Uso (a partir da RAIZ do projeto, como no tft_model.py):
    python src/models/tft_model_v3.py
    python src/models/tft_model_v3.py --max-epochs 1
    python src/models/tft_model_v3.py --eval-only "<nome do .ckpt em results/tft_checkpoints_v3>"

Saídas:
    results/tft_checkpoints_v3/            checkpoint do Run 3
    results/run3/tft_v3_metrics.json       métricas + threshold + features
    results/run3/{val,test}_{proba,true}.npy   probabilidades para análises futuras
"""

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data.encoders import TorchNormalizer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Importar a classe registra `tft_losses.WeightedBCELoss`, necessária
# para salvar e carregar o checkpoint.
from tft_losses import WeightedBCELoss

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Configurações
# ─────────────────────────────────────────────
DATA_PATH    = Path("data/processed/unified/")
RESULTS_PATH = Path("results/run3/")
CKPT_PATH    = Path("results/tft_checkpoints_v3/")
RESULTS_PATH.mkdir(parents=True, exist_ok=True)
CKPT_PATH.mkdir(parents=True, exist_ok=True)

# Hiperparâmetros (iguais ao Run 2)
MAX_ENCODER_LENGTH = 48
MAX_PRED_LENGTH    = 1
MIN_OBS            = 5
BATCH_SIZE         = 256
MAX_EPOCHS         = 50
PATIENCE           = 8
HIDDEN_SIZE        = 128
ATTENTION_HEADS    = 4
DROPOUT            = 0.2
LEARNING_RATE      = 1e-3
POS_WEIGHT         = 8.0
SEED               = 42

# Features conhecidas no passo de predição (decoder) — inclui o valor da transação
KNOWN_REALS = [
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "is_weekend",
    "amount_log", "amount_zscore", "amount_bin",
]

# Referência do Run 2 (teste) para comparação no final
RUN2_REF = {"roc_auc": 0.8031, "pr_auc": 0.3445, "f1": 0.3721,
            "precision": 0.2649, "recall": 0.6252}


# ─────────────────────────────────────────────
# 1. Dados
# ─────────────────────────────────────────────
def prepare_data(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """Mesma preparação do Run 2: tipos, ordenação e remoção de grupos curtos."""
    df = df.copy()

    df["channel"] = df["channel"].astype(str)
    df["source"]  = df["source"].astype(str)

    num_cols = [
        "amount_log", "amount_zscore",
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
        "is_weekend",
    ]
    for col in num_cols:
        if col not in df.columns:
            logger.warning(f"  Coluna ausente: {col} — preenchida com 0")
            df[col] = 0.0
        df[col] = df[col].astype(float).fillna(0.0)

    for col in ["channel_encoded", "source_encoded", "amount_bin"]:
        if col in df.columns:
            df[col] = df[col].astype(float).fillna(0.0)
        else:
            df[col] = 0.0

    df["is_fraud"] = df["is_fraud"].astype(float)

    df = df.sort_values(["channel", "timestamp"]).reset_index(drop=True)
    df["time_idx"] = df.groupby("channel").cumcount()

    min_needed = MIN_OBS + MAX_ENCODER_LENGTH + MAX_PRED_LENGTH
    counts = df.groupby("channel")["time_idx"].count()
    valid  = counts[counts >= min_needed].index.tolist()
    removed = [c for c in counts.index if c not in valid]
    if removed:
        logger.warning(f"  Grupos removidos (poucas obs): {removed}")
    df = df[df["channel"].isin(valid)].reset_index(drop=True)

    logger.info(f"  {label}: {len(df):,} registros | "
                f"Grupos: {df['channel'].unique().tolist()} | "
                f"Fraudes: {df['is_fraud'].mean()*100:.2f}%")
    return df


def load_splits() -> tuple:
    """Carrega train/val/test e monta o time_idx global contínuo por canal."""
    if not (DATA_PATH / "train_unified.csv").exists():
        raise SystemExit("Dataset não encontrado. Rode a partir da RAIZ do projeto "
                         "(onde existe a pasta data/).")

    train_df = pd.read_csv(DATA_PATH / "train_unified.csv")
    val_df   = pd.read_csv(DATA_PATH / "val_unified.csv")
    test_df  = pd.read_csv(DATA_PATH / "test_unified.csv")

    train_df = prepare_data(train_df, "Treino")
    val_df   = prepare_data(val_df,   "Val")
    test_df  = prepare_data(test_df,  "Teste")

    train_df["_split"] = "train"
    val_df["_split"]   = "val"
    test_df["_split"]  = "test"

    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    all_df = all_df.sort_values(["channel", "timestamp"]).reset_index(drop=True)
    all_df["time_idx"] = all_df.groupby("channel").cumcount()

    train_df = all_df[all_df["_split"] == "train"].drop(columns=["_split"]).reset_index(drop=True)
    val_df   = all_df[all_df["_split"] == "val"].drop(columns=["_split"]).reset_index(drop=True)
    test_df  = all_df[all_df["_split"] == "test"].drop(columns=["_split"]).reset_index(drop=True)
    return train_df, val_df, test_df


def make_dataset(train_df: pd.DataFrame, val_df: pd.DataFrame) -> tuple:
    """TimeSeriesDataSet do Run 3: valores da transação como 'known', sem time_idx."""
    training = TimeSeriesDataSet(
        train_df,
        time_idx            = "time_idx",       # só índice; NÃO é feature
        target              = "is_fraud",
        group_ids           = ["channel"],

        min_encoder_length    = MAX_ENCODER_LENGTH // 2,
        max_encoder_length    = MAX_ENCODER_LENGTH,
        min_prediction_length = MAX_PRED_LENGTH,
        max_prediction_length = MAX_PRED_LENGTH,

        static_categoricals = ["channel"],
        static_reals        = [],

        time_varying_known_categoricals   = [],
        time_varying_known_reals          = KNOWN_REALS,
        time_varying_unknown_categoricals = [],
        time_varying_unknown_reals        = [],

        target_normalizer   = TorchNormalizer(method="identity", center=False),

        allow_missing_timesteps = True,
        add_relative_time_idx   = True,
        add_target_scales       = False,
        add_encoder_length      = True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        val_df,
        predict                 = False,
        stop_randomization      = True,
        allow_missing_timesteps = True,
    )

    logger.info(f"  Dataset treino:    {len(training):,} sequências")
    logger.info(f"  Dataset validação: {len(validation):,} sequências")
    return training, validation


# ─────────────────────────────────────────────
# 2. Treino
# ─────────────────────────────────────────────
def train_tft(training, validation, max_epochs: int) -> str:
    """Treina o TFT e retorna o caminho do melhor checkpoint."""
    train_loader = training.to_dataloader(train=True,  batch_size=BATCH_SIZE,     num_workers=0)
    val_loader   = validation.to_dataloader(train=False, batch_size=BATCH_SIZE * 2, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate              = LEARNING_RATE,
        hidden_size                = HIDDEN_SIZE,
        attention_head_size        = ATTENTION_HEADS,
        dropout                    = DROPOUT,
        hidden_continuous_size     = 32,
        output_size                = 1,
        loss                       = WeightedBCELoss(pos_weight=POS_WEIGHT),
        log_interval               = 10,
        reduce_on_plateau_patience = 4,
    )
    n_params = sum(p.numel() for p in tft.parameters() if p.requires_grad)
    logger.info(f"  Parâmetros treináveis: {n_params:,}")

    early_stop = EarlyStopping(monitor="val_loss", patience=PATIENCE, mode="min", verbose=True)
    checkpoint = ModelCheckpoint(
        dirpath    = str(CKPT_PATH),
        filename   = "tft-v3-{epoch:02d}-{val_loss:.6f}",
        monitor    = "val_loss",
        mode       = "min",
        save_top_k = 1,
    )

    trainer = pl.Trainer(
        max_epochs           = max_epochs,
        accelerator          = "gpu" if torch.cuda.is_available() else "cpu",
        devices              = 1,
        gradient_clip_val    = 0.1,
        callbacks            = [early_stop, checkpoint],
        enable_progress_bar  = True,
        logger               = False,
        enable_model_summary = False,
    )

    logger.info(f"\n⏳ Treinando TFT Run 3: max {max_epochs} épocas | "
                f"patience={PATIENCE} | hidden={HIDDEN_SIZE}")
    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    best_path = checkpoint.best_model_path
    if not best_path:
        raise RuntimeError("Nenhum checkpoint foi salvo durante o treino.")
    logger.info(f"  Melhor checkpoint: {best_path}")
    return best_path


# ─────────────────────────────────────────────
# 3. Avaliação
# ─────────────────────────────────────────────
def get_probas(model, df: pd.DataFrame, training) -> tuple:
    """Retorna (y_proba, y_true) alinhados para um DataFrame."""
    ds = TimeSeriesDataSet.from_dataset(
        training, df,
        predict                 = False,
        stop_randomization      = True,
        allow_missing_timesteps = True,
    )
    loader = ds.to_dataloader(train=False, batch_size=BATCH_SIZE * 2, num_workers=0)

    out = model.predict(loader, return_y=True, mode="raw")
    if isinstance(out, (tuple, list)):
        raw_pred   = out[0]
        raw_actual = out[1] if len(out) >= 2 else None
    else:
        raw_pred, raw_actual = out, None

    if hasattr(raw_pred, "prediction"):
        pred_tensor = raw_pred.prediction
    elif isinstance(raw_pred, dict):
        pred_tensor = raw_pred.get("prediction", raw_pred)
    else:
        pred_tensor = raw_pred

    logits = pred_tensor.squeeze(-1).cpu().numpy().flatten()
    logger.info(f"  get_probas: logits shape={tuple(pred_tensor.shape)} "
                f"min={logits.min():.3f} max={logits.max():.3f} mean={logits.mean():.3f}")
    y_proba = 1.0 / (1.0 + np.exp(-logits))

    if raw_actual is not None:
        act    = raw_actual[0] if isinstance(raw_actual, (tuple, list)) else raw_actual
        y_true = act.cpu().numpy().flatten().astype(int)
    else:
        parts = []
        for _, yb in loader:
            t = yb[0] if isinstance(yb, (tuple, list)) else yb
            parts.append(t.cpu().numpy().flatten())
        y_true = np.concatenate(parts).astype(int)

    if len(y_proba) != len(y_true):
        raise ValueError(f"Desalinhamento: y_proba={len(y_proba)}, y_true={len(y_true)}")
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError(f"y_true contém valores inesperados: {np.unique(y_true)}")

    logger.info(f"  get_probas: {len(y_proba):,} amostras | "
                f"Fraudes: {y_true.sum():,} ({y_true.mean()*100:.2f}%) | "
                f"Prob range: [{y_proba.min():.3f}, {y_proba.max():.3f}]")
    return y_proba, y_true


def best_f1_threshold(y_proba: np.ndarray, y_true: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    precisions, recalls = precisions[:-1], recalls[:-1]
    f1s = np.where((precisions + recalls) > 0,
                   2 * precisions * recalls / (precisions + recalls), 0.0)
    return float(thresholds[int(np.argmax(f1s))])


def evaluate(model, val_df, test_df, training, ckpt_name: str) -> dict:
    logger.info("\n  Predições no val...")
    val_proba, val_true = get_probas(model, val_df, training)
    logger.info("\n  Predições no teste...")
    test_proba, test_true = get_probas(model, test_df, training)

    # Threshold max-F1 escolhido no val, aplicado no teste
    thr = best_f1_threshold(val_proba, val_true)
    y_pred = (test_proba >= thr).astype(int)

    roc = roc_auc_score(test_true, test_proba)
    pr  = average_precision_score(test_true, test_proba)
    prec = precision_score(test_true, y_pred, zero_division=0)
    rec  = recall_score(test_true, y_pred, zero_division=0)
    f1   = f1_score(test_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(test_true, y_pred, labels=[0, 1]).ravel()

    np.save(RESULTS_PATH / "val_proba.npy",  val_proba)
    np.save(RESULTS_PATH / "val_true.npy",   val_true)
    np.save(RESULTS_PATH / "test_proba.npy", test_proba)
    np.save(RESULTS_PATH / "test_true.npy",  test_true)

    metrics = {
        "model": "TFT-v3",
        "checkpoint": ckpt_name,
        "threshold_max_f1_val": round(thr, 4),
        "test": {
            "roc_auc":   round(float(roc), 4),
            "pr_auc":    round(float(pr), 4),
            "f1_fraud":  round(float(f1), 4),
            "precision": round(float(prec), 4),
            "recall":    round(float(rec), 4),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        },
        "val": {
            "roc_auc": round(float(roc_auc_score(val_true, val_proba)), 4),
            "pr_auc":  round(float(average_precision_score(val_true, val_proba)), 4),
        },
        "config": {
            "max_encoder_length": MAX_ENCODER_LENGTH,
            "hidden_size":        HIDDEN_SIZE,
            "attention_heads":    ATTENTION_HEADS,
            "dropout":            DROPOUT,
            "pos_weight":         POS_WEIGHT,
            "known_reals":        KNOWN_REALS,
            "static_categoricals": ["channel"],
        },
    }

    t = metrics["test"]
    logger.info(f"\n{'='*62}")
    logger.info("  TFT Run 3 vs Run 2 (TESTE)")
    logger.info(f"{'='*62}")
    logger.info(f"  Threshold (max-F1 no val): {thr:.4f}")
    logger.info(f"  {'Métrica':<12} {'Run 3':>10} {'Run 2':>10}")
    logger.info(f"  {'ROC-AUC':<12} {t['roc_auc']:>10.4f} {RUN2_REF['roc_auc']:>10.4f}")
    logger.info(f"  {'PR-AUC':<12} {t['pr_auc']:>10.4f} {RUN2_REF['pr_auc']:>10.4f}")
    logger.info(f"  {'F1 Fraude':<12} {t['f1_fraud']:>10.4f} {RUN2_REF['f1']:>10.4f}")
    logger.info(f"  {'Precisão':<12} {t['precision']:>10.4f} {RUN2_REF['precision']:>10.4f}")
    logger.info(f"  {'Recall':<12} {t['recall']:>10.4f} {RUN2_REF['recall']:>10.4f}")
    logger.info(f"  Matriz: TP={tp} FP={fp} FN={fn} TN={tn}")
    logger.info(f"{'='*62}")
    return metrics


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="TFT Run 3")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS,
                        help="Máximo de épocas (use 1 para um teste rápido)")
    parser.add_argument("--eval-only", type=str, default=None,
                        help="Nome de um .ckpt em results/tft_checkpoints_v3 "
                             "para só avaliar, sem treinar")
    args = parser.parse_args()

    pl.seed_everything(SEED, workers=True)

    logger.info("=" * 55)
    logger.info("  TFT Run 3 — Detecção de Fraude")
    logger.info("=" * 55)
    logger.info(f"  Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")

    logger.info("\n[1/4] Carregando e preparando dados...")
    train_df, val_df, test_df = load_splits()
    logger.info(f"  time_idx global: treino 0–{train_df['time_idx'].max():,} | "
                f"val {val_df['time_idx'].min():,}–{val_df['time_idx'].max():,} | "
                f"teste {test_df['time_idx'].min():,}–{test_df['time_idx'].max():,}")

    logger.info("\n[2/4] Criando TimeSeriesDataSet...")
    training, validation = make_dataset(train_df, val_df)

    if args.eval_only:
        ckpt_path = CKPT_PATH / args.eval_only
        if not ckpt_path.exists():
            disponiveis = "\n".join(f"   - {p.name}" for p in sorted(CKPT_PATH.glob("*.ckpt")))
            raise SystemExit(f"Checkpoint não encontrado: {ckpt_path}\nDisponíveis:\n{disponiveis}")
        best_path = str(ckpt_path)
        logger.info("\n[3/4] Treino pulado (--eval-only).")
    else:
        logger.info("\n[3/4] Treinando...")
        best_path = train_tft(training, validation, args.max_epochs)

    logger.info("\n[4/4] Avaliando...")
    model = TemporalFusionTransformer.load_from_checkpoint(best_path)
    metrics = evaluate(model, val_df, test_df, training, Path(best_path).name)

    out_json = RESULTS_PATH / "tft_v3_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"\n✅ Métricas salvas: {out_json}")


if __name__ == "__main__":
    main()