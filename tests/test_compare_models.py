from src.training.compare_models import candidates
from src.training.ml_glossary import REGRESSION_LINEAIRE_MULTIPLE


def test_glossary_never_says_multiplex():
    assert REGRESSION_LINEAIRE_MULTIPLE == "Régression linéaire multiple"
    assert "multiplex" not in REGRESSION_LINEAIRE_MULTIPLE.lower()


def test_candidates_are_classifiers_not_linear_regression():
    names = [name for name, _ in candidates()]
    assert "logistic_regression" in names
    assert "naive_bayes" in names
    assert "linear_svc" in names
    assert "random_forest" in names
    assert "linear_regression" not in names
