"""
Text scores and calibration.
Filename: src/eval.py
Imported as: from src.eval import NLGMetrics, CalibrationECE

Fact-level checks (wrong, missing, cannot tell) live in src/facts.py.
"""
import numpy as np


# NLG metrics (BLEU + ROUGE)

class NLGMetrics:
    def compute(self, generated: str, reference: str) -> dict:
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        except ImportError:
            raise ImportError("Run:  pip install nltk")

        try:
            from rouge_score import rouge_scorer
        except ImportError:
            raise ImportError("Run:  pip install rouge-score")

        import nltk
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)

        gen_tok = generated.lower().split()
        ref_tok = reference.lower().split()
        smooth  = SmoothingFunction().method1

        bleu1 = sentence_bleu(
            [ref_tok], gen_tok, weights=(1, 0, 0, 0),
            smoothing_function=smooth
        )
        bleu4 = sentence_bleu(
            [ref_tok], gen_tok, weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smooth
        )

        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )
        rouge = scorer.score(reference, generated)

        return {
            "bleu1":  round(bleu1, 4),
            "bleu4":  round(bleu4, 4),
            "rouge1": round(rouge["rouge1"].fmeasure, 4),
            "rouge2": round(rouge["rouge2"].fmeasure, 4),
            "rougeL": round(rouge["rougeL"].fmeasure, 4),
        }


# ECE (Expected Calibration Error)

class CalibrationECE:
    def compute(
        self, probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
    ) -> float:
        bin_edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            # the last bin includes 1.0, otherwise fully confident answers are skipped
            mask = (probs >= lo) & ((probs <= hi) if hi == bin_edges[-1] else (probs < hi))
            if mask.sum() == 0:
                continue
            acc  = labels[mask].mean()
            conf = probs[mask].mean()
            ece += mask.sum() / len(probs) * abs(acc - conf)
        return float(round(ece, 4))
