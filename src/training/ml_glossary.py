"""Vocabulaire du cours ML — à afficher dans la démo et la doc.

Régression linéaire multiple : un modèle linéaire avec plusieurs variables
explicatives et une cible CONTINUE. Orthographe exacte : « multiple ».

Ce projet résout une classification (PERSON / NON_PERSON) : la régression
linéaire multiple n'est pas l'estimateur de production. On utilise la
régression logistique (scikit-learn).
"""

REGRESSION_LINEAIRE_MULTIPLE = "Régression linéaire multiple"
GLOSSARY = {
    "regression_lineaire_multiple": (
        "Régression linéaire multiple : cible continue, plusieurs variables "
        "explicatives. Orthographe correcte : « multiple » (terme exact du cours)."
    ),
    "regression_logistique": (
        "Régression logistique : classifieur pour une cible discrète "
        "(ici PERSON vs NON_PERSON). C'est le modèle servi par /analyze."
    ),
}
