# Link Video de Apresentação - https://drive.google.com/file/d/1-TlHHMBFnBBw-jAnBBQpq28NxNJ0GsRv/view?usp=sharing

# Poker Rule Induction — Trabalho Prático de Machine Learning (UPF)

Comparação de três técnicas de aprendizado supervisionado — **regressão logística**, **floresta aleatória** e **rede neural (MLP)** — no desafio [Poker Rule Induction](https://www.kaggle.com/c/poker-rule-induction) do Kaggle, em três representações das cartas (crua, intermediária e completa).

- **Tarefa:** classificação multiclasse (10 classes de mão de pôquer, alvo `hand`)
- **Métrica oficial:** acurácia
- **Protocolo:** validação cruzada estratificada de 5 folds, semente 42, folds gravados na coluna `fold` e usados por todas as técnicas
- **Baseline:** classe majoritária (acurácia 0,4995)

Autores: João Paulo Gatto e Augusto Bilhar Rosa · Disciplina de Machine Learning · Prof. Diego Inácio Patricio · 2026/2

## Estrutura

```
poker_trabalho_ml/
├── dados/                          <- dados do Kaggle (não versionados; ver abaixo)
├── src/
│   ├── poker_features.py           atributos derivados das cartas (sem vazamento: cálculo linha a linha)
│   └── preparar_dados.py           EDA, figuras, atributos derivados e atribuição dos folds
├── notebooks/
│   ├── 01_regressao_logistica.ipynb   baseline e tentativa 1
│   ├── 02_random_forest.ipynb         tentativa 2
│   └── 03_rede_neural.ipynb           tentativa 3
├── saida/                          figuras e resumo da EDA (os CSVs gerados não são versionados)
├── submissions/                    arquivos de submissão gerados (não versionados)
├── docs/
│   └── regras_poker_atributos.xlsx
├── requirements.txt
└── README.md
```

## Como reproduzir

### 1. Dados

Os dados não estão no repositório. Baixe `train.csv`, `test.csv` e `sampleSubmission.csv` na aba **Data** do desafio (https://www.kaggle.com/c/poker-rule-induction/data) e coloque os três arquivos em `dados/`. É preciso ter conta no Kaggle e aceitar as regras do desafio.

### 2. Ambiente

Testado com Python 3.14.6 e scikit-learn 1.9.1 (versões completas em `requirements.txt`).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Ordem de execução

Na pasta `poker_trabalho_ml`:

```bash
python src/preparar_dados.py dados saida
```

Gera `saida/train_prep.csv` (colunas brutas + 40 atributos derivados + `hand` + `fold`), `saida/test_prep.csv`, `saida/eda_resumo.txt` e as figuras da EDA.

Depois, execute os notebooks em ordem, cada um do início ao fim (**Restart + Run All**):

| Notebook | Conteúdo | Gera |
|---|---|---|
| `01_regressao_logistica.ipynb` | Baseline, regressão logística nas três representações, ajuste de `C`, métricas por classe | `saida/fig_cm_rl_inter.png`, `submissions/rl_*.csv` |
| `02_random_forest.ipynb` | Floresta aleatória nas três representações, ajuste de `max_features` e `class_weight`, análise dos erros | `saida/fig_cm_rf_inter.png`, `submissions/rf_*.csv` |
| `03_rede_neural.ipynb` | Rede neural (crua escalada e one-hot, intermediária, completa), ajuste da arquitetura, curvas de treino | `saida/fig_curvas_mlp.png`, `submissions/mlp_*.csv` |

Os notebooks leem `../saida/train_prep.csv` e `../saida/test_prep.csv`, por isso devem ser abertos a partir da pasta `notebooks/`. Todos os modelos com sorteio usam `random_state=42`. A busca de hiperparâmetros da rede neural leva alguns minutos.

## Representações

| Representação | Colunas | Descrição |
|---|---|---|
| Crua | 10 | Naipe (`S1`–`S5`) e valor (`C1`–`C5`) de cada carta; testada também em one-hot (85 colunas) |
| Intermediária | 26 | Valores ordenados, diferenças entre eles e contagens por valor e por naipe |
| Completa | 50 | Todas as colunas, incluindo indicadores das combinações (`is_flush`, `is_straight`, `is_royal` etc.) |

## Resultados (acurácia)

| Técnica | Crua | Intermediária | Completa |
|---|---|---|---|
| Regressão logística | 0,4995 / 0,50120 | 0,6018 / 0,60031 | 1,0000 / 1,00000 |
| Floresta aleatória | 0,6151 / 0,61959 | 0,9996 / 0,99990 | 0,9999 / 1,00000 |
| Rede neural | 0,9736 / 0,98140 (one-hot) | 0,9964 / 0,99739 | 0,9999 / 0,99963 |

Cada célula mostra **validação cruzada / Kaggle**. A análise completa está no relatório.

## Links

- Relatório: [link ou `ML_Kaggle_Gatto_Rosa.pdf`]
- Vídeo de apresentação: [link]

## Créditos e uso de IA

O Claude (Anthropic) foi usado como apoio na codificação e na elaboração do relatório; os detalhes estão no Apêndice C do relatório. Nenhum notebook público do Kaggle foi utilizado.
