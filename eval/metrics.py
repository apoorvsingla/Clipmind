"""How well do picked moments match the moments a human chose?"""


def iou(a: tuple, b: tuple) -> float:
    """Temporal intersection-over-union of two (start, end) ranges: 1.0 = identical, 0 = no overlap."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def score_picks(predicted: list, human: list, threshold: float = 0.3) -> dict:
    """precision: share of picks that match a human moment.
    recall: share of human moments that the picker found.
    mean_iou: average best overlap of each pick with any human moment."""
    if not predicted or not human:
        return {"precision": 0.0, "recall": 0.0, "mean_iou": 0.0}
    best_for_pred = [max(iou(p, h) for h in human) for p in predicted]
    best_for_human = [max(iou(h, p) for p in predicted) for h in human]
    return {
        "precision": sum(x >= threshold for x in best_for_pred) / len(predicted),
        "recall": sum(x >= threshold for x in best_for_human) / len(human),
        "mean_iou": sum(best_for_pred) / len(predicted),
    }
