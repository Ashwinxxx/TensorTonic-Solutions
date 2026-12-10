
def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    top_k = recommended[:k]

    hits = len(set(top_k) & set(relevant))

    precision = hits / k
    recall = hits / len(relevant)

    return [precision, recall]
