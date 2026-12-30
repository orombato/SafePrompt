# Auteurs et contributions

## Membres du groupe

1. **RANDRIANALISON Orombato Fitia**
2. **FANOMEZANIRINA Fitiavana Mendrika**
3. **ANDRINIAINA Miantsa Fitia**
4. **RASOLOMALALA Tefy Harisson**

## Répartition

### RANDRIANALISON Orombato Fitia — réalisation technique

- **Étape 1 — Training** : pipeline de données versionné avec DVC (`dvc.yaml`, `dvc.lock`),
  entraînement scikit-learn (TF-IDF + régression logistique) et suivi MLflow
  (`src/training/prepare_data.py`, `train_mlflow.py`, `retrain_from_feedback.py`),
  publication de `models/model.pkl`.
- **Étape 2 — API** : service FastAPI (`api/main.py`) — `/proxy` (détection regex + NER,
  masquage local, appel LLM, restitution), `/analyze` (second avis du modèle),
  `/feedback*`, `/monitoring/export` et endpoints `/demo/*`.
- **Étape 3 — CI/CD** : workflow `.github/workflows/ci-cd.yml` (ruff, 194 tests pytest,
  build Docker, publication GHCR, déclenchement du hook de déploiement Render).
- **Étape 4 — Build** : `Dockerfile` (API), `demo_app/Dockerfile` (démo, utilisateur non-root,
  mode allégé mémoire pour le plan gratuit), `docker-compose.yml`, `requirements*.txt`.
- **Étape 5 — Deploy** : blueprint `render.yaml`, déploiement public de l'API et de la démo
  sur Render (Frankfurt), synchronisation automatique avec `main`.
- **Étape 6 — Monitoring / Feedback loop** : statistiques anonymes de requêtes,
  détection de dérive Evidently (`monitoring/check_drift.py`, seuil 20 %),
  boucle 6.2 (`retrain_pipeline.py`) : export → dérive → version DVC → réentraînement →
  garde anti-régression sur le F1 macro → promotion de `models/model.pkl` → rechargement par l'API.
- **Interface de démonstration** : `demo_app/app.py` et `helpers.py` (4 onglets guidés,
  sans icônes, données fictives uniquement), guide d'utilisation et parcours correcteur.
- **Qualité et documentation** : 194 tests (`tests/`), scripts `scripts/smoke_test.py` et
  `scripts/verify_demo.py`, `README.md` et glossaire « Régression linéaire multiple ».

Preuves dans le dépôt : `git shortlog -sne --all` (58 commits sous `fify <randrianalisonorombato@gmail.com>`),
commits `9a52be8f`, `c60e2b4c`, `ff52e064`, `4512f41d`, `98c4348a`, `65d1fb92`,
et les exécutions GitHub Actions (https://github.com/orombato/SafePrompt/actions).

### FANOMEZANIRINA Fitiavana Mendrika

- A assuré les essais manuels de l’interface Streamlit déployée : parcours Prédiction avec prompts fictifs (nom, email, téléphone et cas sans entité), contrôle du masquage et de la restitution, vérification du second avis /analyze et de l’affichage après réveil du plan gratuit (~50 s). A signalé les incohérences de libellés constatées lors des essais.

### ANDRINIAINA Miantsa Fitia

- A rejoué et vérifié le scénario « Dérive des données » : injection d’un lot de statistiques anonymes, comparaison Evidently face à la référence (alerte au-delà du seuil de 20 %), contrôle des métriques p95 et du taux d’erreur. A également vérifié la boucle 6.2 (F1 avant/après, garde anti-régression, rechargement du modèle) et l’absence de données réelles dans les journaux.

### RASOLOMALALA Tefy Harisson

- A participé à la relecture du README et du guide d’utilisation intégré : clarté du parcours correcteur, cohérence de la terminologie « Régression linéaire multiple », suppression des éléments superflus de l’interface. A vérifié la cohérence entre les liens publiés (démo, API, dépôt GitHub) et le fonctionnement observé.

## Preuves communes du fonctionnement

- Dépôt et historique : https://github.com/orombato/SafePrompt
- CI/CD (lint, tests, build, publication, deploy) : https://github.com/orombato/SafePrompt/actions
- Démo publique : https://safeprompt-demo.onrender.com/
- API : https://safeprompt-api.onrender.com/health
- Vérification bout-en-bout : `SAFEPROMPT_API_KEY=<clé> python scripts/verify_demo.py https://safeprompt-api.onrender.com` → 5/5 contrôles OK.
