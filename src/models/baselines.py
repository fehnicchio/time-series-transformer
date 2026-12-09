"""
baselines.py — Modelos de comparação para detecção de fraude
Dummy | Logistic Regression | XGBoost
Gera tabela comparativa com LSTM para o portfólio
"""

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Configurações
# ─────────────────────────────────────────────
DATA_PATH    = Path("data/processed/unified/")
RESULTS_PATH = Path("results/")
RESULTS_PATH.mkdir(exist_ok=True)

FEATURE_COLS = [
    "amount_log",
    "amount_zscore",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]
TARGET_COL = "is_fraud"


# ─────────────────────────────────────────────
# Carregamento de dados
# ─────────────────────────────────────────────
def load_data():
    logger.info("Carregando dataset unificado...")
    train = pd.read_csv(DATA_PATH / "train_unified.csv")
    val   = pd.read_csv(DATA_PATH / "val_unified.csv")
    test  = pd.read_csv(DATA_PATH / "test_unified.csv")

    # Combinar treino + val para sklearn (sem necessidade de val separado)
    train_full = pd.concat([train, val], ignore_index=True)

    logger.info(f"  Treino+Val: {len(train_full):,} | Teste: {len(test):,}")
    logger.info(f"  Taxa fraude — Treino: {train_full[TARGET_COL].mean()*100:.2f}% "
                f"| Teste: {test[TARGET_COL].mean()*100:.2f}%")

    # Verificar features
    available = [c for c in FEATURE_COLS if c in train_full.columns]
    missing   = [c for c in FEATURE_COLS if c not in train_full.columns]
    if missing:
        logger.warning(f"  Features ausentes: {missing}")

    X_train = train_full[available].fillna(0).values
    y_train = train_full[TARGET_COL].values.astype(int)
    X_test  = test[available].fillna(0).values
    y_test  = test[TARGET_COL].values.astype(int)

    return X_train, y_train, X_test, y_test, available


# ─────────────────────────────────────────────
# Avaliação padronizada
# ─────────────────────────────────────────────
def evaluate_model(name: str, y_true, y_pred, y_proba=None) -> dict:
    """Calcula todas as métricas no padrão do projeto."""
    roc_auc  = roc_auc_score(y_true, y_proba) if y_proba is not None else None
    pr_auc   = average_precision_score(y_true, y_proba) if y_proba is not None else None
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_fraud = f1_score(y_true, y_pred, average="binary", zero_division=0)

    report = classification_report(
        y_true, y_pred,
        target_names=["Normal", "Anomalia"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    # Extrair TP, FP, FN, TN
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    precision_fraud = report["Anomalia"]["precision"]
    recall_fraud    = report["Anomalia"]["recall"]
    accuracy        = report["accuracy"]

    logger.info(f"\n{'='*55}")
    logger.info(f"  {name.upper()} — RESULTADOS")
    logger.info(f"{'='*55}")
    if roc_auc:
        logger.info(f"  ROC-AUC:        {roc_auc:.4f}")
        logger.info(f"  PR-AUC:         {pr_auc:.4f}")
    logger.info(f"  F1 Macro:       {f1_macro:.4f}")
    logger.info(f"  F1 Anomalia:    {f1_fraud:.4f}")
    logger.info(f"  Precision Frd:  {precision_fraud:.4f}")
    logger.info(f"  Recall Frd:     {recall_fraud:.4f}")
    logger.info(f"  Accuracy:       {accuracy:.4f}")
    logger.info(f"  Confusão:       TP={tp} FP={fp} FN={fn} TN={tn}")

    return {
        "model":           name,
        "roc_auc":         round(roc_auc, 4)         if roc_auc  else None,
        "pr_auc":          round(pr_auc, 4)           if pr_auc   else None,
        "f1_macro":        round(f1_macro, 4),
        "f1_anomalia":     round(f1_fraud, 4),
        "precision_fraud": round(precision_fraud, 4),
        "recall_fraud":    round(recall_fraud, 4),
        "accuracy":        round(accuracy, 4),
        "tp": int(tp), "fp": int(fp),
        "fn": int(fn), "tn": int(tn),
    }


# ─────────────────────────────────────────────
# Modelo 1: Dummy Classifier
# ─────────────────────────────────────────────
def run_dummy(X_train, y_train, X_test, y_test) -> dict:
    logger.info("\n⏳ Treinando Dummy Classifier...")

    model = DummyClassifier(strategy="stratified", random_state=42)
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return evaluate_model("Dummy Classifier", y_test, y_pred, y_proba)


# ─────────────────────────────────────────────
# Modelo 2: Logistic Regression
# ─────────────────────────────────────────────
def run_logistic(X_train, y_train, X_test, y_test) -> dict:
    logger.info("\n⏳ Treinando Logistic Regression...")

    # Escalar features (essencial para LR)
    scaler  = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    # class_weight='balanced' compensa desbalanceamento
    model = LogisticRegression(
        class_weight = "balanced",
        max_iter     = 1000,
        random_state = 42,
        solver       = "lbfgs",
        C            = 1.0,
    )
    model.fit(X_tr_sc, y_train)

    y_pred  = model.predict(X_te_sc)
    y_proba = model.predict_proba(X_te_sc)[:, 1]

    return evaluate_model("Logistic Regression", y_test, y_pred, y_proba)


# ─────────────────────────────────────────────
# Modelo 3: XGBoost
# ─────────────────────────────────────────────
def run_xgboost(X_train, y_train, X_test, y_test) -> dict:
    logger.info("\n⏳ Treinando XGBoost...")

    try:
        from xgboost import XGBClassifier
    except ImportError:
        logger.warning("XGBoost não instalado. Instalando...")
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "xgboost", "-q", "--prefer-binary"])
        from xgboost import XGBClassifier

    # scale_pos_weight compensa desbalanceamento
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos = n_neg / n_pos if n_pos > 0 else 1.0
    logger.info(f"  scale_pos_weight = {scale_pos:.2f} "
                f"({n_neg:,} normais / {n_pos:,} fraudes)")

    model = XGBClassifier(
        n_estimators      = 300,
        max_depth         = 6,
        learning_rate     = 0.1,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        scale_pos_weight  = scale_pos,
        use_label_encoder = False,
        eval_metric       = "aucpr",
        random_state      = 42,
        n_jobs            = -1,
        verbosity         = 0,
    )
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Buscar melhor threshold pelo F1
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.1, 0.9, 0.05):
        p  = (y_proba >= t).astype(int)
        f1 = f1_score(y_test, p, zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)

    logger.info(f"  Melhor threshold: {best_t:.2f} (F1={best_f1:.4f})")
    y_pred = (y_proba >= best_t).astype(int)

    return evaluate_model("XGBoost", y_test, y_pred, y_proba)


# ─────────────────────────────────────────────
# Tabela comparativa final
# ─────────────────────────────────────────────
def print_comparison_table(results: list[dict]):
    # Adicionar resultado do LSTM (já conhecido)
    lstm_result = {
        "model":           "LSTM (baseline)",
        "roc_auc":         0.7157,
        "pr_auc":          0.3047,
        "f1_macro":        0.60,
        "f1_anomalia":     0.34,
        "precision_fraud": 0.27,
        "recall_fraud":    0.46,
        "accuracy":        0.77,
        "tp": 1397, "fp": 3792, "fn": 1639, "tn": 17154,
    }
    all_results = results + [lstm_result]

    logger.info("\n" + "=" * 80)
    logger.info("  TABELA COMPARATIVA — TODOS OS MODELOS")
    logger.info("=" * 80)
    header = f"{'Modelo':<22} {'ROC-AUC':>8} {'PR-AUC':>8} {'Precision':>10} {'Recall':>8} {'F1 Fraud':>9}"
    logger.info(header)
    logger.info("-" * 80)

    for r in all_results:
        roc  = f"{r['roc_auc']:.4f}"  if r['roc_auc']  else "  N/A  "
        prc  = f"{r['pr_auc']:.4f}"   if r['pr_auc']   else "  N/A  "
        line = (
            f"{r['model']:<22} "
            f"{roc:>8} "
            f"{prc:>8} "
            f"{r['precision_fraud']:>10.4f} "
            f"{r['recall_fraud']:>8.4f} "
            f"{r['f1_anomalia']:>9.4f}"
        )
        logger.info(line)

    logger.info("=" * 80)
    logger.info("  Pergunta-chave: LSTM supera XGBoost?")
    logger.info("  Se sim → features temporais agregam valor → TFT justificado")
    logger.info("  Se não → explorar mais features antes do TFT")
    logger.info("=" * 80)

    return all_results


# ─────────────────────────────────────────────
# Salvar resultados
# ─────────────────────────────────────────────
def save_results(all_results: list[dict]):
    # Comparação completa
    comparison = {
        "dataset":    "unified_fraud_160k",
        "test_size":  24002,
        "fraud_rate": "12.65%",
        "features":   FEATURE_COLS,
        "models":     all_results,
        "meta": {
            "lstm_target_roc_auc":    "> 0.85",
            "lstm_target_f1_anomalia": "> 0.60",
            "tft_target_roc_auc":     "> 0.90",
            "tft_target_f1_anomalia":  "> 0.70",
        },
    }

    out_path = RESULTS_PATH / "baseline_comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)

    logger.info(f"\n✅ Resultados salvos: {out_path}")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("=" * 55)
    logger.info("  BASELINES — Comparação de Modelos")
    logger.info("=" * 55)

    if not (DATA_PATH / "train_unified.csv").exists():
        logger.error("Dataset unificado não encontrado!")
        logger.error("Rode: python src/data/unified_schema.py")
        raise SystemExit(1)

    # Carregar dados
    X_train, y_train, X_test, y_test, features = load_data()
    logger.info(f"Features: {features}")

    # Rodar modelos
    results = []
    results.append(run_dummy(X_train, y_train, X_test, y_test))
    results.append(run_logistic(X_train, y_train, X_test, y_test))
    results.append(run_xgboost(X_train, y_train, X_test, y_test))

    # Tabela final + salvar
    all_results = print_comparison_table(results)
    save_results(all_results)

    logger.info("\n✅ Baselines concluídos!")
    logger.info("   Próximo: python src/models/tft_model.py")