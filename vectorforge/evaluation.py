def recall_at_k(exact, approx, k: int):
    if k <= 0:
        raise ValueError("k must be positive")

    exact_ids = {i for i, _ in exact[:k]}
    approx_ids = {i for i, _ in approx[:k]}
    if not exact_ids:
        return 1.0  
    return len(exact_ids & approx_ids) / len(exact_ids) if len(exact_ids) < k \
        else len(exact_ids & approx_ids) / k


def mean_recall_at_k(exact_results, approx_results, k: int):
    if len(exact_results) != len(approx_results):
        raise ValueError("exact and approx must cover the same number of queries")
    if not exact_results:
        raise ValueError("no queries to evaluate")
    scores = [recall_at_k(e, a, k) for e, a in zip(exact_results, approx_results)]
    return sum(scores) / len(scores)