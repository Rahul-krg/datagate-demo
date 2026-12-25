"""The Go / Conditional Go / No-Go rule. A copy of validator/verdict.py, kept identical so the demo
decides exactly as the full product does."""

GO, CONDITIONAL, NO_GO = "Go", "Conditional Go", "No-Go"


def deviation(original_score, candidate_score):
    """Percentage by which the candidate-trained model falls short of the original-trained one.
    Negative means the candidate did better."""
    return (original_score - candidate_score) / original_score * 100


def decide(deviation_percent, go_below, nogo_above):
    if deviation_percent < go_below:
        return GO
    return CONDITIONAL if deviation_percent <= nogo_above else NO_GO
