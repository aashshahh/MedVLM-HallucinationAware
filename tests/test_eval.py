import numpy as np

from src.eval import CalibrationECE, NLGMetrics


def test_identical_text_scores_high():
    text = "The nodule is solid and it is hypoechoic with a smooth margin."
    scores = NLGMetrics().compute(text, text)
    assert scores["bleu1"] == 1.0 and scores["rougeL"] == 1.0


def test_calibration_counts_fully_confident_answers():
    """Confidence 1.0 and always wrong is the worst case, so the error is 1."""
    assert CalibrationECE().compute(np.ones(4), np.zeros(4)) == 1.0


def test_perfect_calibration_is_zero():
    assert CalibrationECE().compute(np.ones(4), np.ones(4)) == 0.0
