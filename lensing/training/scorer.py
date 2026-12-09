"""The exact competition metric, ported from starting_kit/scoring_program/score.py.

Verified line-for-line against that file. Never use roc_auc_score to compare
candidates -- this metric reads only FPR in [0.001, 0.05] and a change that
improves mean separation while thickening that tail scores WORSE.
"""
import numpy as np
from sklearn.metrics import roc_curve

MIN_FPR, MAX_FPR, NGRID = 0.001, 0.05, 100


def phase2_score(labels, ood_scores):
    """labels: 0=InD, 1=OoD.  ood_scores: higher = more OoD."""
    fpr, tpr, _ = roc_curve(labels, ood_scores)
    grid = np.logspace(np.log10(MIN_FPR), np.log10(MAX_FPR), NGRID)
    return float(np.mean(np.interp(grid, fpr, tpr)))


def tie_diagnostic(scores):
    """Fraction of the score vector sitting in its single largest tie block.

    The kit's -p_value construction saturates; ties in the low-FPR band are the
    dominant failure mode for this metric, so track this on every candidate.
    """
    s = np.asarray(scores)
    _, counts = np.unique(s, return_counts=True)
    return float(counts.max()) / len(s), int((counts > 1).sum())
