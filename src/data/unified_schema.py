# src/data/unified_schema.py
"""
Schema temporal unificado para múltiplos datasets de fraude.

Cada dataset tem estrutura diferente. Este módulo:
1. Carrega cada dataset
2. Normaliza para o schema unificado
3. Combina em um único DataFrame temporal
4. Salva o dataset unificado

Schema Unificado:
┌─────────────────────────────────────────────────────┐
│ Campo          │ Tipo    │ Descrição                │
├────────────────┼─────────┼──────────────────────────┤
│ timestamp      │ float   │ Unix timestamp           │
│ amount         │ float   │ Valor da transação       │
│ amount_log     │ float   │ log1p(amount)            │
│ hour           │ int     │ Hora do dia (0-23)       │
│ day_of_week    │ int     │ Dia da semana (0-6)      │
│ is_weekend     │ int     │ 1 se fim de semana       │
│ channel        │ str     │ credit_card/pix/ecommerce│
│ source         │ str     │ Nome do dataset origem   │
│ is_fraud       │ int     │ 0=normal, 1=fraude       │
│ amount_zscore  │ float   │ Z-score do valor         │
│ hour_sin       │ float   │ Encoding cíclico hora    │
│ hour_cos       │ float   │ Encoding cíclico hora    │
│ dow_sin        │ float   │ Encoding cíclico dia     │
│ dow_cos        │ float   │ Encoding cíclico dia     │
└─────────────────────────────────────────────────────┘
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import logging

logger = logging.getLogger(__name__)

UNIFIED_COLUMNS = [
    'timestamp', 'amount', 'amount_log',
    'hour', 'day_of_week', 'is_weekend',
    'channel', 'source', 'is_fraud',
    'amount_zscore', 'hour_sin', 'hour_cos',
    'dow_sin', 'dow_cos',
]


# ─── Loaders por dataset ──────────────────────────────────────────────────────

class DatasetLoader:
    """Carrega e normaliza cada dataset para o schema unificado."""

    @staticmethod
    def load_credit_card(path: str = "data/raw/creditcard.csv") -> pd.DataFrame:
        """Credit Card Kaggle — base do dataset."""
        if not Path(path).exists():
            logger.warning(f"Credit Card não encontrado: {path}")
            return pd.DataFrame()

        df = pd.read_csv(path)
        logger.info(f"Credit Card: {len(df):,} transações")

        # Time está em segundos desde a primeira transação
        # Vamos usar um timestamp base (2013-09-01 00:00:00 UTC)
        BASE_TS = 1378000000

        result = pd.DataFrame({
            'timestamp':   BASE_TS + df['Time'],
            'amount':      df['Amount'],
            'amount_log':  np.log1p(df['Amount']),
            'hour':        ((df['Time'] / 3600) % 24).astype(int),
            'day_of_week': ((df['Time'] / 86400) % 7).astype(int),
            'channel':     'credit_card',
            'source':      'creditcard_kaggle',
            'is_fraud':    df['Class'].astype(int),
        })

        logger.info(f"  Fraudes: {result['is_fraud'].sum():,} ({result['is_fraud'].mean()*100:.3f}%)")
        return result

    @staticmethod
    def load_ieee_cis(
        tx_path:  str = "data/raw/ieee-cis/train_transaction.csv",
        id_path:  str = "data/raw/ieee-cis/train_identity.csv",
    ) -> pd.DataFrame:
        """IEEE-CIS Fraud Detection."""
        if not Path(tx_path).exists():
            logger.warning(f"IEEE-CIS não encontrado: {tx_path}")
            return pd.DataFrame()

        logger.info("Carregando IEEE-CIS...")
        df = pd.read_csv(tx_path, usecols=[
            'TransactionID', 'isFraud', 'TransactionDT',
            'TransactionAmt', 'ProductCD',
        ])

        # TransactionDT está em segundos desde 2017-12-01
        BASE_TS = 1512086400

        result = pd.DataFrame({
            'timestamp':   BASE_TS + df['TransactionDT'],
            'amount':      df['TransactionAmt'],
            'amount_log':  np.log1p(df['TransactionAmt']),
            'hour':        ((df['TransactionDT'] / 3600) % 24).astype(int),
            'day_of_week': ((df['TransactionDT'] / 86400) % 7).astype(int),
            'channel':     'ecommerce',
            'source':      'ieee_cis',
            'is_fraud':    df['isFraud'].astype(int),
        })

        logger.info(f"  IEEE-CIS: {len(result):,} transações | "
                    f"Fraudes: {result['is_fraud'].sum():,} ({result['is_fraud'].mean()*100:.2f}%)")
        return result

    @staticmethod
    def load_fraud_train_test(
        train_path: str = "data/raw/fraud-train-test/fraudTrain.csv",
        test_path:  str = "data/raw/fraud-train-test/fraudTest.csv",
    ) -> pd.DataFrame:
        """FraudTrain/FraudTest dataset."""
        dfs = []

        for path, label in [(train_path, 'train'), (test_path, 'test')]:
            if not Path(path).exists():
                logger.warning(f"FraudTrain/Test não encontrado: {path}")
                continue

            logger.info(f"Carregando FraudTrain/Test ({label})...")
            df = pd.read_csv(path, usecols=[
                'trans_date_trans_time', 'amt',
                'category', 'unix_time', 'is_fraud',
            ])

            result = pd.DataFrame({
                'timestamp':   df['unix_time'],
                'amount':      df['amt'],
                'amount_log':  np.log1p(df['amt']),
                'hour':        pd.to_datetime(df['trans_date_trans_time']).dt.hour,
                'day_of_week': pd.to_datetime(df['trans_date_trans_time']).dt.dayofweek,
                'channel':     'credit_card',
                'source':      f'fraud_train_test_{label}',
                'is_fraud':    df['is_fraud'].astype(int),
            })

            dfs.append(result)
            logger.info(f"  {label}: {len(result):,} transações | "
                        f"Fraudes: {result['is_fraud'].sum():,}")

        return pd.concat(dfs).reset_index(drop=True) if dfs else pd.DataFrame()

    @staticmethod
    def load_pix_fraud(
        path: str = "data/raw/pix-fraud/comprovantes_pix_10000_anomalias.csv",
    ) -> pd.DataFrame:
        """PIX Fraud BR dataset — com detecção automática de separador."""
        if not Path(path).exists():
            logger.warning(f"PIX Fraud não encontrado: {path}")
            return pd.DataFrame()

        logger.info("Carregando PIX Fraud BR...")

        # Detectar separador automaticamente
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            first_line = f.readline()

        sep = ';' if first_line.count(';') > first_line.count(',') else ','
        logger.info(f"  Separador detectado: '{sep}'")

        df = pd.read_csv(path, sep=sep, encoding='utf-8', encoding_errors='replace')
        logger.info(f"  Colunas: {list(df.columns)}")
        logger.info(f"  Shape: {df.shape}")

        # Mapeamento flexível de colunas
        def find_col(df, keywords):
            for col in df.columns:
                if any(kw in col.lower() for kw in keywords):
                    return col
            return None

        amount_col    = find_col(df, ['valor', 'amount', 'amt', 'value'])
        timestamp_col = find_col(df, ['datahora', 'data', 'date', 'time', 'timestamp'])
        fraud_col     = find_col(df, ['anomalia', 'fraud', 'fraude', 'is_fraud', 'label'])

        logger.info(f"  Mapeamento: amount={amount_col} | "
                    f"timestamp={timestamp_col} | fraud={fraud_col}")

        if not all([amount_col, timestamp_col, fraud_col]):
            logger.error("Não foi possível mapear colunas do PIX Fraud")
            logger.info(f"  Colunas disponíveis: {list(df.columns)}")
            return pd.DataFrame()

        # Processar valores
        amount_vals = pd.to_numeric(
            df[amount_col].astype(str).str.replace(',', '.', regex=False),
            errors='coerce'
        ).fillna(0)

        # Processar timestamp
        ts_raw = df[timestamp_col]
        try:
            ts = pd.to_datetime(ts_raw, format='mixed', errors='coerce')
            hours = ts.dt.hour.fillna(0).astype(int)
            dows  = ts.dt.dayofweek.fillna(0).astype(int)
            # Garantir timestamp positivo e válido
            ts_unix = ts.astype(np.int64) // 1_000_000_000
            # Corrigir timestamps inválidos (negativos ou muito antigos)
            median_ts = ts_unix[ts_unix > 0].median()
            ts_unix = ts_unix.where(ts_unix > 0, median_ts)
        except Exception as e:
            logger.warning(f"  Erro ao converter timestamp PIX: {e}")
            ts_unix = pd.Series([1_700_000_000] * len(ts_raw))
            hours   = pd.Series([0] * len(ts_raw))
            dows    = pd.Series([0] * len(ts_raw))

        # Processar fraud label
        fraud_raw = df[fraud_col].astype(str).str.lower().str.strip()
        fraud_vals = fraud_raw.map({
            '1': 1, 'true': 1, 'sim': 1, 'yes': 1, 'fraud': 1,
            'fraude': 1, 'anomalia': 1, '1.0': 1,
            '0': 0, 'false': 0, 'nao': 0, 'não': 0, 'no': 0,
            'normal': 0, '0.0': 0,
        }).fillna(0).astype(int)

        result = pd.DataFrame({
            'timestamp':   ts_unix.astype(float),
            'amount':      amount_vals,
            'amount_log':  np.log1p(amount_vals.abs()),
            'hour':        hours,
            'day_of_week': dows,
            'channel':     'pix',
            'source':      'pix_fraud_br',
            'is_fraud':    fraud_vals,
        })

        # Remover linhas inválidas
        result = result.dropna(subset=['timestamp', 'amount'])
        result = result[result['amount'] >= 0]

        logger.info(f"  PIX: {len(result):,} transações | "
                    f"Fraudes: {result['is_fraud'].sum():,} "
                    f"({result['is_fraud'].mean()*100:.2f}%)")

        return result


# ─── Builder do Schema Unificado ─────────────────────────────────────────────

class UnifiedDatasetBuilder:
    """Constrói o dataset unificado a partir de múltiplas fontes."""

    def __init__(self):
        self.loader  = DatasetLoader()
        self.scaler  = StandardScaler()
        self.sources = {}

    def _add_cyclic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features cíclicas para hora e dia da semana."""
        df = df.copy()
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin']  = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos']  = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        return df

    def _add_amount_zscore(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Adiciona Z-score do valor por canal."""
        df = df.copy()
        df['amount_zscore'] = 0.0

        for channel in df['channel'].unique():
            mask = df['channel'] == channel
            vals = df.loc[mask, 'amount'].values.reshape(-1, 1)

            if fit:
                scaler = StandardScaler()
                df.loc[mask, 'amount_zscore'] = scaler.fit_transform(vals).ravel()
                self.scaler = scaler
            else:
                df.loc[mask, 'amount_zscore'] = self.scaler.transform(vals).ravel()

        return df

    def build(
        self,
        max_per_source: int = None,
        save_path:      str = "data/processed/unified/",
    ) -> pd.DataFrame:
        """
        Carrega, unifica e salva o dataset.

        Args:
            max_per_source: Limite de registros por fonte (None = todos)
            save_path:      Onde salvar

        Returns:
            DataFrame unificado
        """
        logger.info("=" * 55)
        logger.info("  Construindo Dataset Unificado")
        logger.info("=" * 55)

        dfs = []

        # 1. Carregar cada fonte
        loaders = [
            ("Credit Card",        self.loader.load_credit_card),
            ("IEEE-CIS",           self.loader.load_ieee_cis),
            ("FraudTrain/Test",    self.loader.load_fraud_train_test),
            ("PIX Fraud BR",       self.loader.load_pix_fraud),
        ]

        for name, load_fn in loaders:
            try:
                df = load_fn()
                if df.empty:
                    logger.warning(f"  ⚠️  {name}: sem dados")
                    continue

                # Limitar por fonte se necessário
                if max_per_source and len(df) > max_per_source:
                    # Manter proporção de fraudes
                    fraud    = df[df['is_fraud'] == 1]
                    normal   = df[df['is_fraud'] == 0]
                    n_fraud  = min(len(fraud),  max_per_source // 5)
                    n_normal = min(len(normal), max_per_source - n_fraud)
                    df = pd.concat([
                        fraud.sample(n=n_fraud,   random_state=42),
                        normal.sample(n=n_normal, random_state=42),
                    ]).sort_values('timestamp').reset_index(drop=True)

                self.sources[name] = len(df)
                dfs.append(df)
                logger.info(f"  ✅ {name}: {len(df):,} registros")

            except Exception as e:
                logger.error(f"  ❌ {name}: {e}")

        if not dfs:
            logger.error("Nenhum dataset carregado!")
            return pd.DataFrame()

        # 2. Combinar
        logger.info("\nCombinando datasets...")
        unified = pd.concat(dfs, ignore_index=True)

        # 3. Ordenar por timestamp
        unified = unified.sort_values('timestamp').reset_index(drop=True)

        # 4. Features cíclicas
        unified = self._add_cyclic_features(unified)

        # 5. Z-score do valor
        unified = self._add_amount_zscore(unified, fit=True)

        # 6. Limpar NaN
        unified = unified.dropna(subset=['timestamp', 'amount', 'is_fraud'])
        unified['hour']        = unified['hour'].fillna(0).astype(int)
        unified['day_of_week'] = unified['day_of_week'].fillna(0).astype(int)

        # 7. Garantir tipos corretos
        unified['is_fraud']    = unified['is_fraud'].astype(int)
        unified['timestamp']   = unified['timestamp'].astype(float)

        # 8. Salvar
        Path(save_path).mkdir(parents=True, exist_ok=True)
        unified.to_csv(f"{save_path}/unified_fraud.csv", index=False)

        # 9. Relatório
        self._print_report(unified)

        return unified

    def _print_report(self, df: pd.DataFrame):
        print("\n" + "="*55)
        print("  DATASET UNIFICADO — RELATÓRIO")
        print("="*55)
        print(f"  Total de transações : {len(df):>12,}")
        print(f"  Total de fraudes    : {df['is_fraud'].sum():>12,}")
        print(f"  Taxa de fraude      : {df['is_fraud'].mean()*100:>11.3f}%")
        print(f"  Período             : {df['timestamp'].min():.0f} → {df['timestamp'].max():.0f} seg")

        print(f"\n  Por canal:")
        for channel, grp in df.groupby('channel'):
            print(f"    {channel:<15}: {len(grp):>8,} tx | {grp['is_fraud'].sum():>6,} fraudes ({grp['is_fraud'].mean()*100:.2f}%)")

        print(f"\n  Por fonte:")
        for source, grp in df.groupby('source'):
            print(f"    {source:<30}: {len(grp):>8,} tx | {grp['is_fraud'].sum():>6,} fraudes")

        print(f"\n  Colunas: {list(df.columns)}")
        print("="*55)

    def split_temporal(
        self,
        df:          pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio:   float = 0.15,
        save_path:   str   = "data/processed/unified/",) -> tuple:
        """
        Split temporal estratificado por canal E por classe.
        Garante proporção similar de fraudes em todos os splits.
        """
        splits = {'train': [], 'val': [], 'test': []}

        for channel, grp in df.groupby('channel'):
            grp = grp.sort_values('timestamp').reset_index(drop=True)

            # Separar fraudes e normais dentro do canal
            fraud  = grp[grp['is_fraud'] == 1]
            normal = grp[grp['is_fraud'] == 0]

            def temporal_split(sub_df):
                """Split temporal simples."""
                n     = len(sub_df)
                n_tr  = int(n * train_ratio)
                n_val = int(n * val_ratio)
                return (
                    sub_df.iloc[:n_tr],
                    sub_df.iloc[n_tr:n_tr + n_val],
                    sub_df.iloc[n_tr + n_val:],
                )

            # Split independente para fraudes e normais
            f_tr, f_val, f_te = temporal_split(fraud)
            n_tr, n_val, n_te = temporal_split(normal)

            splits['train'].append(pd.concat([f_tr, n_tr]))
            splits['val'].append(pd.concat([f_val, n_val]))
            splits['test'].append(pd.concat([f_te, n_te]))

        # Concatenar e ordenar
        train = pd.concat(splits['train']).sort_values('timestamp').reset_index(drop=True)
        val   = pd.concat(splits['val']).sort_values('timestamp').reset_index(drop=True)
        test  = pd.concat(splits['test']).sort_values('timestamp').reset_index(drop=True)

        Path(save_path).mkdir(parents=True, exist_ok=True)
        train.to_csv(f"{save_path}/train_unified.csv", index=False)
        val.to_csv(f"{save_path}/val_unified.csv",     index=False)
        test.to_csv(f"{save_path}/test_unified.csv",   index=False)

        logger.info(f"\n✅ Split estratificado por canal + classe:")
        for name, split in [('Treino', train), ('Val', val), ('Teste', test)]:
            rate = split['is_fraud'].mean() * 100
            logger.info(f"   {name:<7}: {len(split):>8,} | "
                        f"Fraudes: {split['is_fraud'].sum():>6,} ({rate:.2f}%)")

        return train, val, test

# ─── Standalone ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    builder = UnifiedDatasetBuilder()

    # Construir dataset unificado
    # max_per_source=50000 para não demorar demais
    unified = builder.build(max_per_source=50000)

    if not unified.empty:
        # Split temporal
        train, val, test = builder.split_temporal(unified)

        print(f"\n✅ Dataset unificado pronto!")
        print(f"   Salvo em: data/processed/unified/")
        print(f"   Arquivos: unified_fraud.csv, train_unified.csv, val_unified.csv, test_unified.csv")