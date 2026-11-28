"""EDA + preparação dos dados do Poker Rule Induction.

Uso:  python preparar_dados.py <pasta_com_train.csv_e_test.csv> [pasta_saida]

Saídas (pasta_saida, padrão ./saida):
  eda_resumo.txt, fig_*.png
  train_prep.csv  -> id, colunas brutas, atributos derivados, hand, fold (CV 5 folds estratificado, seed=42)
  test_prep.csv   -> id, colunas brutas, atributos derivados
"""
import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from poker_features import engineer, RAW_COLS, SUIT_COLS, RANK_COLS, CLASS_NAMES

SEED = 42
src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else "saida"
os.makedirs(dst, exist_ok=True)

train = pd.read_csv(f"{src}/train.csv")
test = pd.read_csv(f"{src}/test.csv")
log = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)

# ---------------- EDA ----------------
P("== Dimensões ==")
P("treino:", train.shape, "| teste:", test.shape)
P("colunas do treino:", list(train.columns))
P("\n== Tipos ==\n", train.dtypes.value_counts().to_string())
P("\n== Valores ausentes (treino/teste) ==", int(train.isna().sum().sum()), "/", int(test.isna().sum().sum()))
P("Duplicatas exatas (sem id) no treino:", int(train.drop(columns="id", errors="ignore").duplicated().sum()))
P("\n== Domínios ==")
P("naipes (S*):", [int(x) for x in sorted(np.unique(train[SUIT_COLS]))], "| ranks (C*):", [int(x) for x in sorted(np.unique(train[RANK_COLS]))])
bad = ((train[SUIT_COLS] < 1) | (train[SUIT_COLS] > 4)).any(axis=None) or ((train[RANK_COLS] < 1) | (train[RANK_COLS] > 13)).any(axis=None)
P("valores fora do domínio:", bool(bad))

vc = train["hand"].value_counts().sort_index()
dist = pd.DataFrame({"classe": [CLASS_NAMES[i] for i in vc.index], "n": vc.values,
                     "%": (100 * vc.values / len(train)).round(3)}, index=vc.index)
P("\n== Distribuição da variável-alvo (hand) ==\n", dist.to_string())
P("Baseline 'classe majoritária' (acurácia):", round(vc.max() / len(train), 4))
if vc.min() < 5:
    P(f"ATENÇÃO: classe com só {vc.min()} exemplos; StratifiedKFold(5) precisa de >=5 por classe.")

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar([CLASS_NAMES[i] for i in vc.index], vc.values, color="#4C78A8")
ax.set_yscale("log"); ax.set_ylabel("nº de mãos (escala log)"); ax.set_title("Distribuição da variável-alvo")
plt.xticks(rotation=40, ha="right"); plt.tight_layout(); plt.savefig(f"{dst}/fig_alvo.png", dpi=150); plt.close()

# distribuição de ranks e naipes (esperado: uniforme)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.5))
axs[0].bar(range(1, 14), [(train[RANK_COLS] == k).to_numpy().sum() for k in range(1, 14)], color="#4C78A8")
axs[0].set_title("Frequência dos ranks (C1..C5)"); axs[0].set_xlabel("rank")
axs[1].bar(range(1, 5), [(train[SUIT_COLS] == k).to_numpy().sum() for k in range(1, 5)], color="#F58518")
axs[1].set_title("Frequência dos naipes (S1..S5)"); axs[1].set_xlabel("naipe"); axs[1].set_xticks(range(1, 5))
plt.tight_layout(); plt.savefig(f"{dst}/fig_ranks_naipes.png", dpi=150); plt.close()

# relação das colunas brutas com o alvo: praticamente nula (ordem das cartas não importa)
corr = train[RAW_COLS + ["hand"]].corr()["hand"].drop("hand")
P("\n== |correlação| das colunas BRUTAS com o alvo (máx) ==", round(corr.abs().max(), 4),
  "-> colunas brutas quase não informam sozinhas; a classe depende de PADRÕES entre cartas.")

# ---------------- Preparação ----------------
F_train = engineer(train)
F_test = engineer(test)
assert list(F_train.columns) == list(F_test.columns)

# Verificação: os atributos derivados concordam com o rótulo? (sanidade da engenharia)
chk = pd.crosstab(train["hand"], [F_train["is_flush"], F_train["is_straight"]])
P("\n== Sanidade: classe x (is_flush, is_straight) ==\n", chk.to_string())
P("\n== Atributos derivados: média por classe ==")
P(F_train[["n_distinct_ranks", "max_same_rank", "n_pairs", "is_flush", "is_straight"]]
  .groupby(train["hand"]).mean().round(3).to_string())

fig, ax = plt.subplots(figsize=(7, 4))
(F_train.groupby(train["hand"])[["is_flush", "is_straight", "has_trips", "n_pairs"]].mean()).plot(ax=ax)
ax.set_xlabel("classe (hand)"); ax.set_title("Atributos derivados vs. classe"); plt.tight_layout()
plt.savefig(f"{dst}/fig_features_vs_alvo.png", dpi=150); plt.close()

# Protocolo único de avaliação: 5-fold estratificado, semente fixa. A coluna 'fold' é
# compartilhada por TODAS as técnicas -> comparações justas.
train_out = pd.concat([train, F_train], axis=1)
train_out["fold"] = -1
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for k, (_, va) in enumerate(skf.split(train_out, train_out["hand"])):
    train_out.loc[train_out.index[va], "fold"] = k
P("\n== Folds: tamanho e classes raras por fold ==")
P(train_out.groupby("fold")["hand"].agg(n="size", raras=lambda x: int((x >= 7).sum())).to_string())

train_out.to_csv(f"{dst}/train_prep.csv", index=False)
pd.concat([test, F_test], axis=1).to_csv(f"{dst}/test_prep.csv", index=False)
open(f"{dst}/eda_resumo.txt", "w").write("\n".join(log))
P("\nArquivos salvos em", dst)
