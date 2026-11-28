"""Funções de engenharia de atributos para o Poker Rule Induction.

Todas as transformações são determinísticas e linha a linha (não aprendem nada
dos dados), portanto NÃO causam vazamento entre treino e validação.
Escalonamento (StandardScaler) deve ficar dentro de um Pipeline do sklearn,
ajustado apenas no treino de cada fold.
"""
import numpy as np
import pandas as pd

SUIT_COLS = [f"S{i}" for i in range(1, 6)]
RANK_COLS = [f"C{i}" for i in range(1, 6)]
RAW_COLS = [c for i in range(1, 6) for c in (f"S{i}", f"C{i}")]

CLASS_NAMES = {
    0: "Nada", 1: "Um par", 2: "Dois pares", 3: "Trinca", 4: "Sequência",
    5: "Flush", 6: "Full house", 7: "Quadra", 8: "Straight flush", 9: "Royal flush",
}


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Gera atributos invariantes à ordem das cartas a partir das colunas brutas."""
    s = df[SUIT_COLS].to_numpy()
    r = df[RANK_COLS].to_numpy()
    n = len(df)
    out = {}

    # 1) Ranks ordenados (a mão é um conjunto: a ordem das cartas é irrelevante)
    rs = np.sort(r, axis=1)
    for i in range(5):
        out[f"rank_sorted_{i+1}"] = rs[:, i]
    gaps = np.diff(rs, axis=1)
    for i in range(4):
        out[f"gap_{i+1}"] = gaps[:, i]

    # 2) Contagem por rank (13) e por naipe (4)
    rank_counts = np.zeros((n, 13), dtype=int)
    for k in range(1, 14):
        rank_counts[:, k - 1] = (r == k).sum(axis=1)
    suit_counts = np.zeros((n, 4), dtype=int)
    for k in range(1, 5):
        suit_counts[:, k - 1] = (s == k).sum(axis=1)
    for k in range(13):
        out[f"cnt_rank_{k+1}"] = rank_counts[:, k]
    for k in range(4):
        out[f"cnt_suit_{k+1}"] = suit_counts[:, k]

    # 3) Atributos de padrão (o que realmente define a classe)
    n_distinct_ranks = (rank_counts > 0).sum(axis=1)
    max_same_rank = rank_counts.max(axis=1)
    n_pairs = (rank_counts == 2).sum(axis=1)
    has_trips = (rank_counts == 3).any(axis=1)
    has_quads = (rank_counts == 4).any(axis=1)
    out["n_distinct_ranks"] = n_distinct_ranks
    out["max_same_rank"] = max_same_rank
    out["n_pairs"] = n_pairs
    out["has_trips"] = has_trips.astype(int)
    out["has_quads"] = has_quads.astype(int)
    out["is_full_house"] = (has_trips & (n_pairs == 1)).astype(int)

    is_flush = suit_counts.max(axis=1) == 5
    out["max_same_suit"] = suit_counts.max(axis=1)
    out["is_flush"] = is_flush.astype(int)

    span = rs[:, 4] - rs[:, 0]
    normal_straight = (n_distinct_ranks == 5) & (span == 4)
    ace_high = (n_distinct_ranks == 5) & (rs[:, 0] == 1) & (rs[:, 1] == 10)  # A,10,J,Q,K
    is_straight = normal_straight | ace_high
    out["is_straight"] = is_straight.astype(int)
    out["is_straight_flush"] = (is_straight & is_flush).astype(int)
    out["is_royal"] = (ace_high & is_flush).astype(int)

    # 4) Atributos auxiliares (podem ajudar modelos como k-NN/MLP)
    out["rank_sum"] = rs.sum(axis=1)
    out["rank_span"] = span
    out["has_ace"] = (rank_counts[:, 0] > 0).astype(int)

    return pd.DataFrame(out, index=df.index)


def evaluate_hand(suits, ranks) -> int:
    """Avaliador de mão (regras do UCI/Kaggle). Usado só para gerar dados sintéticos de teste."""
    from collections import Counter
    cnt = sorted(Counter(ranks).values(), reverse=True)
    flush = len(set(suits)) == 1
    rs = sorted(ranks)
    straight = (len(set(rs)) == 5 and (rs[-1] - rs[0] == 4 or rs == [1, 10, 11, 12, 13]))
    if straight and flush:
        return 9 if rs == [1, 10, 11, 12, 13] else 8
    if cnt[0] == 4: return 7
    if cnt[:2] == [3, 2]: return 6
    if flush: return 5
    if straight: return 4
    if cnt[0] == 3: return 3
    if cnt[:2] == [2, 2]: return 2
    if cnt[0] == 2: return 1
    return 0
