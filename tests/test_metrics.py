from eval.metrics import iou, score_picks


def test_iou():
    assert iou((0, 10), (0, 10)) == 1.0
    assert iou((0, 10), (20, 30)) == 0.0
    assert abs(iou((0, 10), (5, 15)) - 5 / 15) < 1e-9


def test_perfect_and_partial_scores():
    human = [(0, 30), (100, 130)]
    assert score_picks(human, human) == {"precision": 1.0, "recall": 1.0, "mean_iou": 1.0}
    s = score_picks([(0, 30), (300, 330)], human)
    assert s["precision"] == 0.5 and s["recall"] == 0.5
