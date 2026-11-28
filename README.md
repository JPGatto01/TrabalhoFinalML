# Poker Rule Induction – preparação dos dados

## Estrutura
```
poker_trabalho_ml/
├── dados/               <- coloque aqui train.csv, test.csv, sampleSubmission.csv
├── src/
│   ├── poker_features.py   (atributos derivados das cartas)
│   └── preparar_dados.py   (EDA + preparação + folds)
├── saida/               <- arquivos gerados pelo script
├── docs/
│   └── regras_poker_atributos.xlsx
└── requirements.txt
```

## Como executar
1. Instale as dependências (Python 3.9+):
   `pip install -r requirements.txt`
2. Copie os três CSVs do Kaggle para `dados/`.
3. Na pasta `poker_trabalho_ml`, rode:
   `python src/preparar_dados.py dados saida`

## O que é gerado em `saida/`
- `eda_resumo.txt` – números da EDA para o relatório
- `fig_alvo.png`, `fig_ranks_naipes.png`, `fig_features_vs_alvo.png`
- `train_prep.csv` – colunas brutas + 40 atributos derivados + `hand` + `fold`
- `test_prep.csv` – o mesmo para o teste, sem `hand` (~111 MB)

## Protocolo de avaliação (usar em todos os modelos)
- Validação cruzada estratificada de 5 folds, semente 42, já gravada na coluna `fold`.
- Métrica oficial: acurácia (confirme na aba Evaluation do Kaggle).
- Baseline: classe majoritária (~0,4995).
- Escala (se o modelo precisar): `StandardScaler` dentro de um `Pipeline`, ajustado só no treino de cada fold.
- Colunas brutas: S1..S5, C1..C5. Atributos derivados: todas as demais, exceto `hand` e `fold`.

## Formato da submissão
CSV com as colunas `id,hand`, ids de 1 a 1.000.000, como em `sampleSubmission.csv`.
