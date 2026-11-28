"""Matice záměn a Matthewsův korelační koeficient (MCC)."""
import numpy as np


def matice_zamen(y_true, y_pred) -> tuple[int, int, int, int]:
    """Vrátí (tp, tn, fp, fn) pro binární 0/1 vektory."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def mcc(tp: int, tn: int, fp: int, fn: int) -> float:
    """MCC z prvků matice záměn; při nulovém jmenovateli vrací 0."""
    jmenovatel = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if jmenovatel == 0:
        return 0.0
    return float((tp * tn - fp * fn) / jmenovatel)
