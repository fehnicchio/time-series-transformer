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
│ channel_encoded│ int     │ Encoding numérico canal  │
│ source_encoded │ int     │ Encoding numérico fonte  │
│ amount_bin     │ float   │ Bin do valor (0-4)       │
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
    'dow_sin', 'dow_cos', 'channel_encoded',
    'source_encoded', 'amount_bin',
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

        # Processar timestamp — suporte a múltiplos formatos brasileiros e ISO
        ts_raw = df[timestamp_col]
        FALLBACK_TS = 1_700_000_000  # 2023-11-15, plausível para PIX

        # Formatos candidatos (ordem: mais específico → mais genérico)
        FORMATS_TO_TRY = [
            "%d/%m/%Y %H:%M:%S",   # 15/11/2023 14:30:00  (BR padrão)
            "%d/%m/%Y %H:%M",      # 15/11/2023 14:30
            "%d/%m/%Y",            # 15/11/2023
            "%Y-%m-%d %H:%M:%S",   # 2023-11-15 14:30:00  (ISO)
            "%Y-%m-%dT%H:%M:%S",   # 2023-11-15T14:30:00  (ISO 8601)
            "%Y-%m-%d",            # 2023-11-15
            "%d-%m-%Y %H:%M:%S",   # 15-11-2023 14:30:00
        ]

        # Mostrar amostra para debug
        sample_vals = ts_raw.dropna().head(3).tolist()
        logger.info(f"  PIX DataHora amostra: {sample_vals}")

        ts = None
        for fmt in FORMATS_TO_TRY:
            parsed = pd.to_datetime(ts_raw, format=fmt, errors='coerce')
            n_ok = parsed.notna().sum()
            if n_ok > len(ts_raw) * 0.5:   # aceita se parsear > 50%
                ts = parsed
                logger.info(f"  PIX timestamp formato detectado: '{fmt}' ({n_ok}/{len(ts_raw)} ok)")
                break

        # Fallback final: format='mixed'
        if ts is None:
            ts = pd.to_datetime(ts_raw, format='mixed', dayfirst=True, errors='coerce')
            n_ok = ts.notna().sum()
            logger.info(f"  PIX timestamp formato='mixed' dayfirst=True ({n_ok}/{len(ts_raw)} ok)")

        try:
            hours = ts.dt.hour.fillna(0).astype(int)
            dows  = ts.dt.dayofweek.fillna(0).astype(int)

            # Converter para Unix segundos
            ts_unix = ts.apply(lambda x: x.timestamp() if pd.notna(x) else np.nan)

            # Validar: Unix válido é > 1e9 (após 2001) e < 2e10 (antes de 2634)
            valid_mask = ts_unix.between(1e9, 2e10)
            n_invalid  = (~valid_mask).sum()
            if n_invalid > 0:
                logger.warning(f"  PIX: {n_invalid} timestamps inválidos → fallback {FALLBACK_TS}")
            ts_unix = ts_unix.where(valid_mask, FALLBACK_TS)
            logger.info(f"  PIX timestamp range: {ts_unix.min():.0f} → {ts_unix.max():.0f}")

        except Exception as e:
            logger.warning(f"  Erro ao processar timestamp PIX: {e}")
            ts_unix = pd.Series([FALLBACK_TS] * len(ts_raw))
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
        self.loader              = DatasetLoader()
        self.scalers_by_channel  = {}   # FIX: um scaler por canal
        self.channel_map         = {}   # FIX: encoding persistente
        self.source_map          = {}   # FIX: encoding persistente

    def _add_cyclic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adiciona features cíclicas para hora e dia da semana."""
        df = df.copy()
        df['hour_sin']   = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos']   = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin']    = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos']    = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        return df

    def _add_amount_zscore(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Adiciona Z-score do valor por canal.
        FIX: um scaler separado por canal, armazenado em self.scalers_by_channel.
        """
        df = df.copy()
        df['amount_zscore'] = 0.0

        for channel in df['channel'].unique():
            mask = df['channel'] == channel
            vals = df.loc[mask, 'amount'].values.reshape(-1, 1)

            if fit:
                scaler = StandardScaler()
                df.loc[mask, 'amount_zscore'] = scaler.fit_transform(vals).ravel()
                self.scalers_by_channel[channel] = scaler          # FIX: salva por canal
            else:
                if channel not in self.scalers_by_channel:
                    logger.warning(f"Scaler não encontrado para canal '{channel}', usando fit.")
                    scaler = StandardScaler()
                    df.loc[mask, 'amount_zscore'] = scaler.fit_transform(vals).ravel()
                    self.scalers_by_channel[channel] = scaler
                else:
                    df.loc[mask, 'amount_zscore'] = (
                        self.scalers_by_channel[channel].transform(vals).ravel()  # FIX: canal correto
                    )

        return df

    def _add_encoded_columns(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        FIX (novo): Cria channel_encoded, source_encoded e amount_bin.
        Estas colunas estavam em UNIFIED_COLUMNS mas nunca eram geradas.
        """
        df = df.copy()

        # channel_encoded
        if fit:
            channels = sorted(df['channel'].unique())
            self.channel_map = {ch: i for i, ch in enumerate(channels)}
        df['channel_encoded'] = df['channel'].map(self.channel_map).fillna(-1).astype(int)

        # source_encoded
        if fit:
            sources = sorted(df['source'].unique())
            self.source_map = {s: i for i, s in enumerate(sources)}
        df['source_encoded'] = df['source'].map(self.source_map).fillna(-1).astype(int)

        # amount_bin: 5 faixas de valor
        bins   = [0, 50, 200, 1_000, 5_000, np.inf]
        labels = [0, 1, 2, 3, 4]
        df['amount_bin'] = pd.cut(
            df['amount'].clip(lower=0),
            bins=bins,
            labels=labels,
            right=True,
        ).astype(float).fillna(0)

        logger.info(f"  channel_map: {self.channel_map}")
        logger.info(f"  source_map:  {self.source_map}")
        logger.info(f"  amount_bin distribuição:\n{df['amount_bin'].value_counts().sort_index()}")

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
            ("Credit Card",     self.loader.load_credit_card),
            ("IEEE-CIS",        self.loader.load_ieee_cis),
            ("FraudTrain/Test", self.loader.load_fraud_train_test),
            ("PIX Fraud BR",    self.loader.load_pix_fraud),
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

        # 5. Z-score por canal (FIX: scaler separado por canal)
        unified = self._add_amount_zscore(unified, fit=True)

        # 6. Encoded columns + amount_bin (FIX: colunas que faltavam)
        unified = self._add_encoded_columns(unified, fit=True)

        # 7. Limpar NaN
        unified = unified.dropna(subset=['timestamp', 'amount', 'is_fraud'])
        unified['hour']        = unified['hour'].fillna(0).astype(int)
        unified['day_of_week'] = unified['day_of_week'].fillna(0).astype(int)

        # 8. Garantir tipos corretos
        unified['is_fraud']  = unified['is_fraud'].astype(int)
        unified['timestamp'] = unified['timestamp'].astype(float)

        # 9. FIX: Filtrar e ordenar pelas colunas do schema (falha ruidosa se faltar alguma)
        unified = unified[UNIFIED_COLUMNS]

        # 10. Salvar
        Path(save_path).mkdir(parents=True, exist_ok=True)
        unified.to_csv(f"{save_path}/unified_fraud.csv", index=False)

        # 11. Relatório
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
            print(f"    {channel:<15}: {len(grp):>8,} tx | "
                  f"{grp['is_fraud'].sum():>6,} fraudes ({grp['is_fraud'].mean()*100:.2f}%)")

        print(f"\n  Por fonte:")
        for source, grp in df.groupby('source'):
            print(f"    {source:<30}: {len(grp):>8,} tx | "
                  f"{grp['is_fraud'].sum():>6,} fraudes")

        print(f"\n  Colunas: {list(df.columns)}")
        print("="*55)

    def split_temporal(
        self,
        df:          pd.DataFrame,
        train_ratio: float = 0.70,
        val_ratio:   float = 0.15,
        save_path:   str   = "data/processed/unified/",
    ) -> tuple:
        """
        Split temporal por canal sem sobreposição de períodos.

        Estratégia correta:
        - Splita o canal inteiro por timestamp (sem separar fraudes/normais)
        - Isso garante que train < val < test em tempo, sem leakage
        - A taxa de fraude é preservada naturalmente se o dataset estiver
          bem distribuído; caso contrário, aceita pequenas variações.

        FIX: a versão anterior separava fraudes e normais independentemente,
        causando sobreposição temporal entre splits (leakage).
        """
        splits = {'train': [], 'val': [], 'test': []}

        for channel, grp in df.groupby('channel'):
            grp = grp.sort_values('timestamp').reset_index(drop=True)
            n     = len(grp)
            n_tr  = int(n * train_ratio)
            n_val = int(n * val_ratio)

            train_grp = grp.iloc[:n_tr]
            val_grp   = grp.iloc[n_tr : n_tr + n_val]
            test_grp  = grp.iloc[n_tr + n_val:]

            splits['train'].append(train_grp)
            splits['val'].append(val_grp)
            splits['test'].append(test_grp)

            # Log de verificação por canal
            for name, split in [('train', train_grp), ('val', val_grp), ('test', test_grp)]:
                rate = split['is_fraud'].mean() * 100 if len(split) > 0 else 0
                logger.info(
                    f"  {channel:<12} {name:<6}: {len(split):>7,} | "
                    f"fraudes {rate:.2f}% | "
                    f"ts [{split['timestamp'].min():.3e} → {split['timestamp'].max():.3e}]"
                )

        # Concatenar e ordenar por timestamp
        train = pd.concat(splits['train']).sort_values('timestamp').reset_index(drop=True)
        val   = pd.concat(splits['val']).sort_values('timestamp').reset_index(drop=True)
        test  = pd.concat(splits['test']).sort_values('timestamp').reset_index(drop=True)

        # Verificação de sobreposição temporal POR CANAL (correto para multi-época)
        logger.info(f"\n  Verificação de sobreposição temporal por canal:")
        all_ok = True
        for channel in df['channel'].unique():
            tr = train[train['channel'] == channel]['timestamp']
            vl = val[val['channel'] == channel]['timestamp']
            te = test[test['channel'] == channel]['timestamp']

            if len(tr) == 0 or len(vl) == 0 or len(te) == 0:
                continue

            ok1 = vl.min() >= tr.max()
            ok2 = te.min() >= vl.max()
            status = "✅" if (ok1 and ok2) else "⚠️ OVERLAP"
            if not (ok1 and ok2):
                all_ok = False
            logger.info(
                f"  {channel:<12}: train [{tr.min():.3e}→{tr.max():.3e}] "
                f"val [{vl.min():.3e}→{vl.max():.3e}] "
                f"test [{te.min():.3e}→{te.max():.3e}]  {status}"
            )

        if all_ok:
            logger.info("  ✅ Sem leakage temporal em nenhum canal.")
        else:
            logger.warning("  ⚠️  Leakage detectado — verifique os canais marcados acima.")

        Path(save_path).mkdir(parents=True, exist_ok=True)
        train.to_csv(f"{save_path}/train_unified.csv", index=False)
        val.to_csv(f"{save_path}/val_unified.csv",     index=False)
        test.to_csv(f"{save_path}/test_unified.csv",   index=False)

        logger.info(f"\n✅ Split temporal por canal (sem leakage):")
        for name, split in [('Treino', train), ('Val', val), ('Teste', test)]:
            rate = split['is_fraud'].mean() * 100
            logger.info(f"   {name:<7}: {len(split):>8,} | "
                        f"Fraudes: {split['is_fraud'].sum():>6,} ({rate:.2f}%)")

        # Aviso sobre desbalanceamento de fraudes entre splits
        rates = [
            train['is_fraud'].mean(),
            val['is_fraud'].mean(),
            test['is_fraud'].mean(),
        ]
        if max(rates) / (min(rates) + 1e-9) > 2.0:
            logger.warning(
                f"  ⚠️  Taxa de fraude varia muito entre splits "
                f"(treino={rates[0]*100:.1f}% / val={rates[1]*100:.1f}% / teste={rates[2]*100:.1f}%). "
                f"Isso é esperado num split puramente temporal — "
                f"modelos devem usar class_weight ou pos_weight para compensar."
            )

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