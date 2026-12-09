"""
verify_predictor.py — Confere que o caminho do SERVIÇO (tft_predictor.py) dá o mesmo score
que o pipeline de AVALIAÇÃO do Run 3.

Para cada linha sorteada do conjunto de teste, monta a janela como o serviço receberia
(as 48 transações anteriores do canal + a atual), pede o score ao TFTPredictor e compara com a
probabilidade salva em results/run3/test_proba.npy (gerada no treino/avaliação do Run 3).

Coloque em src/models/ e rode a partir da RAIZ do projeto:
    python src/models/verify_predictor.py
    python src/models/verify_predictor.py --n 40        # linhas por canal (default 20)

Passa se a maior diferença de score for menor que 1e-4 e nenhum alerta mudar de lado.
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

warnings.filterwarnings("ignore")

import numpy as np

TOLERANCE = 1e-4
FIELDS = ["amount", "hour", "day_of_week"]


def main():
    parser = argparse.ArgumentParser(description="Compara serviço x avaliação do Run 3")
    parser.add_argument("--n", type=int, default=20, help="linhas sorteadas por canal (default: 20)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from pytorch_forecasting import TimeSeriesDataSet
    from tft_model_v3 import MAX_ENCODER_LENGTH, RESULTS_PATH, load_splits, make_dataset
    from tft_predictor import TFTPredictor

    proba_path = RESULTS_PATH / "test_proba.npy"
    if not proba_path.exists():
        raise SystemExit(f"Não achei {proba_path}. Ele é gerado pelo tft_model_v3.py ao fim do treino.")

    print("\n[1/3] Carregando dados e predictor...")
    train_df, val_df, test_df = load_splits()
    training, _ = make_dataset(train_df, val_df)
    predictor = TFTPredictor(RESULTS_PATH / "service")
    ref_proba = np.load(proba_path)

    # Mapeia cada probabilidade salva para a linha (canal, time_idx) que ela prevê
    ds = TimeSeriesDataSet.from_dataset(
        training, test_df, predict=False, stop_randomization=True, allow_missing_timesteps=True)
    decoded = ds.decoded_index.reset_index(drop=True)
    if len(decoded) != len(ref_proba):
        raise SystemExit(
            f"test_proba.npy tem {len(ref_proba):,} valores e o dataset de teste tem {len(decoded):,} janelas. "
            "O arquivo é de outra rodada; rode o tft_model_v3.py de novo ou me avise.")
    # Só as amostras com janela completa (48 + 1). O dataset de avaliação também inclui amostras
    # com janela curta (início de cada canal e cópias truncadas da última linha de cada canal);
    # essas não correspondem ao que o serviço recebe com 48 de histórico.
    full = (decoded["time_idx_last"] - decoded["time_idx_first"] + 1) == MAX_ENCODER_LENGTH + 1
    position = {
        (c, int(t)): i
        for i, (c, t, ok) in enumerate(zip(decoded["channel"], decoded["time_idx_first_prediction"], full))
        if ok
    }

    print(f"\n[2/3] Comparando {args.n} linhas por canal (janela de {MAX_ENCODER_LENGTH} + atual)...")
    rng = np.random.default_rng(args.seed)
    diffs, flips, times = [], 0, []
    thr = predictor.threshold

    for channel, grp in test_df.groupby("channel"):
        grp = grp.reset_index(drop=True)
        n = min(args.n, len(grp) - MAX_ENCODER_LENGTH)
        for k in rng.choice(np.arange(MAX_ENCODER_LENGTH, len(grp)), n, replace=False):
            history = grp.iloc[k - MAX_ENCODER_LENGTH:k][FIELDS].to_dict("records")
            current = grp.iloc[k][FIELDS].to_dict()

            t0 = time.perf_counter()
            result = predictor.predict(channel, history, current)
            times.append(time.perf_counter() - t0)

            ref = float(ref_proba[position[(channel, int(grp.loc[k, "time_idx"]))]])
            diffs.append(abs(result["score"] - ref))
            flips += int((result["score"] >= thr) != (ref >= thr))

    diffs = np.array(diffs)
    print("\n[3/3] Resultado")
    print(f"    Comparações:            {len(diffs)}")
    print(f"    Maior diferença:        {diffs.max():.3e}")
    print(f"    Diferença média:        {diffs.mean():.3e}")
    print(f"    Alertas que mudaram:    {flips}")
    print(f"    Tempo por predição:     {np.mean(times) * 1000:.0f} ms (média) | {np.max(times) * 1000:.0f} ms (máx)")

    if diffs.max() < TOLERANCE and flips == 0:
        print("\n✅ O serviço reproduz a avaliação do Run 3.")
    else:
        print("\n❌ Há divergência entre o serviço e a avaliação. Não siga para a API; cole esta saída aqui.")


if __name__ == "__main__":
    main()
