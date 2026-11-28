"""Trénování modelu.

Natrénuje LDA včetně naučeného předzpracování a uloží ho do models/model.joblib.

"""
import sys
from pathlib import Path

import joblib
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from dataio.loader import nacti_xy
from src.preprocessing import build_preprocessor

SLOZKA = Path(__file__).resolve().parent
MODEL_PATH = SLOZKA / "models" / "model.joblib"


def build_model() -> Pipeline:
    """Předzpracování + LDA; vše v jednom pipeline."""
    prep = build_preprocessor(
        imputer="iterative", scaler="standard", winsor=(0.01, 0.99), log=True,
        missing=None, engineer=("diff"), n_neighbors=7,
    )
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return Pipeline(list(prep.steps) + [("model", lda)])


def main() -> None:
    """Natrénuje model a uloží vše, co potřebuje testing.py."""
    cesta = sys.argv[1] if len(sys.argv) > 1 else SLOZKA / "data" / "train.csv"
    X, y = nacti_xy(cesta)
    model = build_model().fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model uložen: {MODEL_PATH}")


if __name__ == "__main__":
    main()
