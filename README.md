# Detecção de fraude com Temporal Fusion Transformer

Este projeto dá a cada transação financeira uma nota de suspeita, de 0 a 1, e a transforma em alerta ou não alerta. O modelo olha a transação atual e as 48 anteriores do mesmo canal (cartão de crédito, e-commerce ou PIX) e é entregue como uma API REST.

## Sumário

- [Como funciona](#como-funciona)
- [Resultados](#resultados)
- [Dados](#dados)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Instalação](#instalação)
- [Como usar](#como-usar)
- [API](#api)
- [Como interpretar o resultado](#como-interpretar-o-resultado)
- [Conceitos em linguagem simples](#conceitos-em-linguagem-simples)
- [Limitações](#limitações)
- [Guia de uso e demonstração](docs/GUIA_DE_USO_E_DEMO.md)

## Como funciona

```
transação atual + 48 anteriores do mesmo canal
                |
                v
   cálculo de 8 características por transação
   (valor, hora, dia da semana)
                |
                v
     Temporal Fusion Transformer
                |
                v
      score de 0 a 1  ->  score >= limiar (0.6615)?  ->  alerta: sim / não
```

1. **Dados.** Quatro fontes de transações são unificadas em um formato único e divididas por ordem de tempo em treino (70%), validação (15%) e teste (15%).
2. **Características.** Cada transação vira 8 números: o valor em três formas e a hora e o dia da semana em forma de círculo (seno e cosseno).
3. **Modelo.** Um Temporal Fusion Transformer lê a janela de 49 transações e produz o score da última.
4. **Limiar.** O limiar de 0.6615 foi escolhido na validação, no ponto que melhor equilibra acertos e alarmes falsos, e depois aplicado no teste sem ajustes.
5. **Serviço.** Uma API em FastAPI recebe o canal, o histórico e a transação atual, e devolve o score e o alerta.

## Resultados

Comparação no conjunto de teste temporal (24 mil transações, cerca de 11,7% de fraude). As duas métricas abaixo não dependem do limiar escolhido.

| Modelo | ROC-AUC | PR-AUC |
|---|---|---|
| Sorteio aleatório (referência mínima) | 0.5006 | 0.1170 |
| Regressão logística | 0.7132 | 0.3692 |
| TFT, versão inicial | 0.8031 | 0.3445 |
| XGBoost | 0.8929 | 0.6169 |
| **TFT, versão final** | **0.9039** | **0.6552** |

O XGBoost usa apenas as características de cada transação, sem histórico, e chega perto do TFT. O ganho do TFT existe, mas é pequeno, e ainda não foi isolado para dizer quanto vem do histórico.

Desempenho do TFT final com o limiar 0.6615, no teste:

| | Valor |
|---|---|
| Fraudes detectadas | 1.916 de 2.799 (recall de 68,5%) |
| Fraudes perdidas | 883 |
| Alertas que eram fraude (precisão) | 42,8% |
| Alarmes falsos | 2.560, entre cerca de 21 mil transações normais |
| F1 | 0.5267 |

A versão inicial do TFT não via o valor da transação que estava julgando, só o das anteriores. Corrigir isso elevou a PR-AUC de 0.34 para 0.66.

## Dados

O projeto unifica quatro fontes. Os arquivos brutos não estão no repositório: baixe-os nas fontes originais e coloque-os nos caminhos abaixo.

| Fonte | Canal | Arquivo esperado |
|---|---|---|
| Credit Card Fraud (Kaggle) | credit_card | `data/raw/creditcard.csv` |
| FraudTrain e FraudTest | credit_card | `data/raw/fraud-train-test/fraudTrain.csv` e `fraudTest.csv` |
| IEEE-CIS Fraud Detection | ecommerce | `data/raw/ieee-cis/train_transaction.csv` |
| Comprovantes PIX com anomalias | pix | `data/raw/pix-fraud/comprovantes_pix_10000_anomalias.csv` |

Cada fonte é limitada a 50 mil linhas, com no máximo 20% de fraudes. Por isso a taxa de fraude do projeto (cerca de 14% no treino) é muito maior que a de um sistema real. O resultado tem 160 mil transações: 112 mil no treino, 24 mil na validação e 24 mil no teste.

Características calculadas para cada transação:

| Característica | O que representa |
|---|---|
| `amount_log` | logaritmo do valor, para valores muito altos não dominarem |
| `amount_zscore` | quanto o valor se afasta da média do próprio canal |
| `amount_bin` | faixa do valor, de 0 a 4 (cortes em 50, 200, 1.000 e 5.000) |
| `hour_sin`, `hour_cos` | a hora do dia como posição em um círculo |
| `dow_sin`, `dow_cos` | o dia da semana como posição em um círculo |
| `is_weekend` | 1 para sábado e domingo |

## Estrutura do repositório

```
src/
  data/
    unified_schema.py            une as quatro fontes e faz a divisão por tempo
  models/
    tft_model_v3.py              treino e avaliação do TFT final
    tft_losses.py                função de perda com peso maior para fraude
    tft_features.py              cálculo das características a partir de dados brutos
    export_service_artifacts.py  gera os arquivos que a API precisa
    tft_predictor.py             núcleo de inferência usado pela API
    verify_predictor.py          confere que a API reproduz a avaliação
  service/
    app.py                       API FastAPI
    example_request.py           exemplo de chamada com uma transação real
    demo_scenarios.py            gera cenários de demonstração
  dashboard/
    app.py                       dashboard de comparação dos modelos
docs/
  GUIA_DE_USO_E_DEMO.md          guia da interface e roteiro de demonstração
results/                         checkpoints, métricas e artefatos do serviço
```

## Instalação

Requer Python 3.12.

```
python -m venv venv
venv\Scripts\activate                      # Windows
# source venv/bin/activate                 # Linux ou macOS

pip install torch lightning "pytorch-forecasting==1.8.0" pandas scikit-learn xgboost fastapi uvicorn
```

O `xgboost` é usado apenas nos modelos de comparação. O treino roda em CPU; uma época leva cerca de 18 minutos no hardware usado no projeto.

## Como usar

Execute os comandos a partir da raiz do projeto.

**1. Preparar os dados**

```
python src/data/unified_schema.py
```

Gera `data/processed/unified/train_unified.csv`, `val_unified.csv` e `test_unified.csv`.

**2. Treinar o modelo**

```
python src/models/tft_model_v3.py
```

Salva o melhor checkpoint em `results/tft_checkpoints_v3/` e as métricas em `results/run3/tft_v3_metrics.json`. A opção `--max-epochs N` limita o número de épocas.

**3. Gerar os arquivos da API**

```
python src/models/export_service_artifacts.py
```

Valida que as características são recalculadas exatamente como no treino e grava, em `results/run3/service/`, o checkpoint, os parâmetros do dataset, as estatísticas por canal e o limiar.

**4. Conferir o serviço**

```
python src/models/verify_predictor.py
```

Compara o score da API com o da avaliação em transações reais do teste. O esperado é a mensagem de que o serviço reproduz a avaliação.

**5. Subir a API**

```
uvicorn app:app --app-dir src/service --port 8000
```

Espere a mensagem "Modelo carregado e aquecido". A documentação interativa fica em `http://localhost:8000/docs`.

**6. Fazer uma chamada**

Em outro terminal:

```
python src/service/example_request.py --channel ecommerce --fraud
python src/service/demo_scenarios.py
```

O primeiro usa a primeira fraude real do canal no teste. O segundo monta cenários de demonstração (detectada, perdida, falso alarme) e grava os pedidos em `demo_payloads/`.

## API

| Método | Rota | Função |
|---|---|---|
| GET | `/health` | mostra modelo, limiar, canais aceitos e tamanho do histórico |
| POST | `/predict` | pontua uma transação |

**Pedido para `/predict`**

O `history` tem de 24 a 48 transações anteriores do mesmo canal, da mais antiga para a mais recente. Se vier mais que 48, as 48 mais recentes são usadas. O histórico não precisa de rótulo de fraude.

```json
{
  "channel": "ecommerce",
  "history": [
    {"amount": 120.50, "hour": 14, "day_of_week": 2},
    {"amount": 89.90, "hour": 15, "day_of_week": 2}
  ],
  "current": {"amount": 3500.00, "hour": 3, "day_of_week": 2}
}
```

O exemplo acima está abreviado: o `history` real precisa de pelo menos 24 itens.

| Campo | Regra |
|---|---|
| `channel` | `credit_card`, `ecommerce` ou `pix` |
| `amount` | número maior ou igual a zero |
| `hour` | inteiro de 0 a 23 |
| `day_of_week` | inteiro de 0 (segunda) a 6 (domingo) |

**Resposta**

```json
{
  "channel": "ecommerce",
  "score": 0.7421,
  "threshold": 0.6615,
  "alert": true,
  "history_used": 48,
  "model": "TFT-v3"
}
```

Entradas inválidas (histórico com menos de 24 itens, canal desconhecido, hora fora da faixa) retornam status 422 com uma mensagem explicando o problema.

## Como interpretar o resultado

- **score**: a saída do modelo. Serve para ordenar transações da mais para a menos suspeita. Não é uma probabilidade: um score de 0.74 não significa 74% de chance de fraude.
- **threshold**: o limiar de decisão. Se o score for maior ou igual a ele, há alerta.
- **alert**: o resultado da comparação entre score e limiar.

Dois tipos de erro são inevitáveis:

- **Falso negativo**: uma fraude que não gerou alerta. Acontece, por exemplo, com uma fraude de score 0.64 diante de um limiar de 0.6615.
- **Falso positivo**: uma transação normal que gerou alerta.

Baixar o limiar detecta mais fraudes e gera mais alarmes falsos; subir faz o contrário. O limiar fica em `results/run3/service/service_config.json` (campo `threshold`) e pode ser alterado reiniciando o servidor. O script `demo_scenarios.py` mostra, com os dados de teste, o efeito de cada limiar.

## Conceitos em linguagem simples

**Modelo de referência (baseline).** Uma solução simples usada como ponto de comparação. Serve para saber se um modelo mais complexo realmente vale o esforço.

**Precisão e recall.** De todos os alertas disparados, a precisão diz quantos eram fraude de verdade. De todas as fraudes que existiam, o recall diz quantas foram detectadas. **F1** é um único número que combina os dois e só é alto quando ambos são razoáveis.

**ROC-AUC.** Sorteie uma fraude e uma transação normal. A ROC-AUC é a chance de o modelo dar o score maior para a fraude. 0.5 equivale a um sorteio e 1.0 é perfeito.

**PR-AUC.** Ordene as transações da mais para a menos suspeita e percorra a lista. A PR-AUC resume o quanto os alertas no topo da lista são mesmo fraude. Com fraude rara, é mais exigente e mais informativa que a ROC-AUC. Um modelo aleatório fica próximo da taxa de fraude, cerca de 0.12 neste teste.

**Seno e cosseno para hora e dia.** A hora 23 e a hora 0 estão a uma hora de distância, mas, como números, parecem estar a 23 de distância. Para o modelo entender que o relógio é um círculo, cada hora vira um ponto nele, representado por dois números (seno e cosseno). Assim 23h e 0h ficam vizinhas (distância 0,26) e 0h e 12h ficam opostas (distância 2,0). Os dois números são necessários porque, sozinho, o seno dá o mesmo valor para duas horas diferentes (por exemplo, 3h e 9h).

## Limitações

- As fontes de dados são misturadas e amostradas, e a taxa de fraude é inflada. Com 1% de fraude real, a mesma capacidade de detecção resultaria em uma precisão da ordem de 5%, uma estimativa de ordem de grandeza.
- O histórico de 48 transações é do canal inteiro, não de um cliente. O modelo não conhece o comportamento individual de quem comprou.
- O modelo só vê valor, hora e dia da semana. Fraudes com valor e horário comuns são difíceis de separar de compras normais.
- O score não é uma probabilidade calibrada.
- Os resultados vêm de uma única execução de treino.
- A taxa de fraude varia entre treino (14,1%), validação (6,8%) e teste (11,7%), efeito de dividir os dados por tempo.