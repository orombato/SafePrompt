# SafePrompt

[![CI](https://github.com/orombato/SafePrompt/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/orombato/SafePrompt/actions/workflows/ci-cd.yml)

Proxy de sécurité placé entre un utilisateur et un LLM externe. Les données sensibles sont détectées et remplacées **localement** par des tokens avant l'envoi au LLM, puis restaurées dans la réponse. Le LLM ne reçoit jamais les valeurs réelles.

## Parcours du correcteur (3 min)

Démo publique : **https://safeprompt-demo.onrender.com/** (API : https://safeprompt-api.onrender.com/health).
La connexion à l'API est préremplie ; sur le plan gratuit, le premier accès après inactivité peut prendre ~50 s.

| Étape | Onglet / action | Résultat attendu |
|---|---|---|
| 1 | `Prédiction` → « Lancer la prédiction » | `Données masquées > 0` (`[PERSON_1]`, `[EMAIL_1]`), réponse restituée, `/analyze` : verdict + confiance |
| 2 | `Dérive des données` → « Injecter un lot décalé » puis « Vérifier la dérive (Evidently) » | `ALERTE DRIFT` : ~69 % (9 colonnes) > seuil 20 %, p95 et taux d'erreur affichés |
| 3 | `Réentraînement (6.2)` → « Lancer le réentraînement » | DVC → scikit-learn → MLflow → `models/model.pkl`, F1 macro avant/après (`0.9429 → 0.9429`), modèle rechargé par l'API |

Vérification sans clic (rejoue les 3 étapes par HTTP et imprime un rapport) :

```bash
SAFEPROMPT_API_KEY=<clé> python scripts/verify_demo.py https://safeprompt-api.onrender.com
```

En local : `cp .env.example .env && docker compose up --build`, puis `.venv/bin/python -m pytest -q`
et `.venv/bin/python scripts/verify_demo.py http://127.0.0.1:8000`.

Tout le déploiement est automatique : `git push origin main` → GitHub Actions (lint, 194 tests, Docker, GHCR)
→ Sync Hook Render → redéploiement de l'API et de la démo. Aucune installation ni clé côté correcteur.

## Architecture

```mermaid
flowchart LR
    U[Utilisateur] --> D["Détection locale : regex + camembert-ner"]
    D --> M["Masking : PERSON_1, EMAIL_1, PHONE_1..."]
    M --> L[LLM externe]
    L --> X[Unmasking local]
    X --> R[Réponse finale]
    M -. mapping local, expire en 5 min .-> S[(Store en mémoire)]
    S -. mapping .-> X
    D -. stats anonymes .-> J[(Journal de requêtes)]
    J -. export .-> EV[Evidently : dérive]
    EV -. si dérive .-> RT[Réentraînement avec garde anti-régression]
```

Exemple :

| Étape | Texte |
|---|---|
| Prompt original | `Écris à Jean Dupont (jean.dupont@example.com).` |
| Envoyé au LLM | `Écris à [PERSON_1] ([EMAIL_1]).` |
| Réponse du LLM | `Bonjour [PERSON_1], ...` |
| Réponse restituée | `Bonjour Jean Dupont, ...` |

Le mapping `token -> valeur` reste en mémoire sur le serveur, expire après 5 minutes et est supprimé dès la réponse, même en cas d'erreur du LLM.

## Auteurs / Contributions

Évaluation : suivi du dépôt GitHub + démonstration en ligne (pas de soutenance orale).

Travail de groupe : RANDRIANALISON Orombato Fitia, FANOMEZANIRINA Fitiavana Mendrika,
ANDRINIAINA Miantsa Fitia, RASOLOMALALA Tefy Harisson.

La répartition détaillée est dans [AUTEURS.md](AUTEURS.md). La réalisation technique du
pipeline, de l'API, de la démo, du monitoring/boucle 6.2, de la CI/CD et du déploiement est
attestée par l'historique Git (`git shortlog -sne --all`) et par les exécutions
GitHub Actions (https://github.com/orombato/SafePrompt/actions).

## Ce qui est détecté

| Type | Méthode |
|---|---|
| EMAIL, PHONE, CREDIT_CARD, IBAN, API_KEY | expressions régulières (`src/detection/regex_rules.py`) |
| PERSON | modèle NER pré-entraîné `Jean-Baptiste/camembert-ner` |

Téléphones : format international (`+261…`), national malgache (`032`, `033`, `034`, `037`, `038`) et national français.

Un second avis facultatif (`POST /analyze`) utilise un modèle `model.pkl` (TF-IDF + régression logistique, entraîné via DVC/MLflow) pour signaler les cas où la détection principale pourrait avoir raté une personne. Il ne décide jamais du masquage lui-même, désactivé par défaut (voir plus bas).

## API

| Route | Rôle | Protégée par clé |
|---|---|---|
| `GET /health` | état du service | non |
| `POST /proxy` | masque, appelle le LLM (avec reprises sur erreurs passagères), restaure | oui |
| `POST /analyze` | second avis du modèle `model.pkl`, désactivé par défaut (`SAFEPROMPT_ENABLE_ANALYZE=1`) | oui |
| `POST /feedback` | signaler une donnée ratée, **sans contenu** (type et forme seulement) | oui |
| `GET /feedback/summary` | compteurs de feedback | oui |
| `GET /feedback/export` | export du journal de feedback (type/entité/forme), utilisé par la boucle de réentraînement | oui |
| `GET /monitoring/export` | export CSV des statistiques anonymes de requêtes (aucun texte), utilisé par Evidently | oui |

La clé d'accès se passe dans l'en-tête `X-API-Key`. Elle n'est exigée que si `SAFEPROMPT_API_KEY` est définie. Une limite globale de 30 requêtes par minute protège le quota du LLM. L'appel au LLM reprend automatiquement sur les erreurs passagères (429, 5xx, réseau), avec un modèle de secours optionnel (`LLM_FALLBACK_MODEL`) ; si le LLM reste indisponible, `/proxy` répond `502`.

```bash
curl -X POST http://127.0.0.1:8000/proxy \
  -H "Content-Type: application/json" -H "X-API-Key: <votre clé>" \
  -d '{"prompt": "Rédige un remerciement pour Marie Rakoto (marie@example.org)."}'
```

N'utilisez que des données fictives avec une instance publique.

## Arborescence

```text
.
├── api/main.py                    # FastAPI : Pydantic, /proxy, /analyze, /feedback, /monitoring/export, /demo/*
├── data/
│   ├── raw/                       # données sources (DVC)
│   ├── external/                  # augmentation WikiNER (DVC)
│   ├── feedback/                  # journal de feedback + production_stats.csv (DVC)
│   └── processed/                 # train.csv, val.csv, test.csv (DVC)
├── demo_app/
│   ├── app.py                     # UI Streamlit (prédiction, drift, boucle 6.2)
│   ├── helpers.py                 # fonctions pures appelables par les tests
│   └── Dockerfile                 # image de la démo
├── mlflow/Dockerfile              # serveur MLflow
├── monitoring/
│   ├── check_drift.py             # Evidently + infra + déclenchement du réentraînement
│   ├── drift_check.py             # alias académique (--pipeline)
│   ├── evidently_report.py        # rapports HTML/JSON
│   ├── build_stats.py             # génération des jeux de stats de référence
│   ├── data/                      # reference_stats.csv, control_stats.csv, drift_stats.csv
│   └── reports/                   # rapports générés
├── src/
│   ├── analysis.py                # chargement / second avis models/model.pkl
│   ├── anon_stats.py, demo_ops.py, feedback.py, request_log.py, security.py, ...
│   ├── detection/                 # regex + camembert-ner + model.pkl
│   └── training/
│       ├── prepare_data.py, train.py, train_mlflow.py, compare_models.py
│       ├── ml_glossary.py         # terminologie « Régression linéaire multiple »
│       ├── feedback_examples.py   # génération d'exemples fictifs depuis les formes
│       └── retrain_from_feedback.py  # dvc repro + garde anti-régression + models/model.pkl
├── scripts/verify_demo.py         # parcours complet de vérification HTTP pour le correcteur
├── tests/                         # pytest (API, modèle, DVC, drift, démo)
├── .github/workflows/ci-cd.yml    # lint, tests, chargement modèle, Docker, publication GHCR
├── retrain_pipeline.py            # étape 6.2 : export → Evidently → DVC → sklearn → MLflow → modèle
├── Dockerfile, docker-compose.yml # API seule ou pile complète API + MLflow + démo
├── dvc.yaml, dvc.lock, .dvc/      # pipeline et versions de données
└── requirements*.txt              # runtime, dev, monitoring, demo
```

## Démarrage rapide de la démo (< 5 minutes)

### Option A — Docker Compose (API + serveur MLflow + interface Streamlit)

```bash
cp .env.example .env          # facultatif : sans clé LLM, un faux LLM local est utilisé
docker compose up --build
```

- Interface de démo : http://localhost:8501
- API FastAPI / Swagger : http://localhost:8000/docs
- Suivi MLflow : http://localhost:5000

`docker compose` utilise `.env` si présent (`required: false`). Les volumes partagent `./models`
et le dépôt avec la démo : après un réentraînement, `POST /demo/reload-model` recharge le
nouveau `models/model.pkl` dans l'API sans redémarrage.

### Option B — En local (sans Docker)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt -r requirements-monitoring.txt streamlit==1.69.0
cp .env.example .env   # ne jamais le commiter

SAFEPROMPT_ENABLE_DEMO=1 SAFEPROMPT_ENABLE_ANALYZE=1 uvicorn api.main:app --port 8000
# dans un second terminal, avec le même venv activé :
SAFEPROMPT_ENABLE_DEMO=1 streamlit run demo_app/app.py --server.port 8501
```

Sans clé LLM, un faux LLM qui répète le prompt masqué est utilisé : tout le flux se teste sans réseau.

### Interface de démonstration (`demo_app/app.py`)

| Onglet | Action |
|---|---|
| Prédiction | Curseurs + formulaire (prompt fictif) → `/proxy` (masquage/restauration) et `/analyze` (verdict + confiance du modèle) |
| Dérive des données | Bouton « Injecter un lot décalé » → `/demo/inject-drift` (stats anonymes uniquement), puis vérification Evidently face à `reference_stats.csv` (alerte si > 20 % des colonnes dérivent, p95, taux d'erreur) |
| Réentraînement (6.2) | Bouton « Lancer le réentraînement » : assure la dérive + un feedback fictif, puis `retrain_pipeline.py` (version DVC → `dvc repro` / sklearn → MLflow → `models/model.pkl` avec garde anti-régression), recharge le modèle via `/demo/reload-model` et affiche les métriques F1 avant/après et le hash du modèle |
| Guide | Guide d'utilisation pas à pas et tableau du workflow MLOps en 6 étapes (texte seul, sans image ni icône), plus les commandes de démarrage et de test |

Le glossaire intégré rappelle la correction terminologique de l'étape 1.2 :
**« Régression linéaire multiple »** (terme exact) désigne une cible **continue**
avec plusieurs variables explicatives. SafePrompt résout une **classification** binaire
(PERSON / NON_PERSON) : le modèle servi est une régression logistique TF-IDF, pas une
régression linéaire multiple.

### Variables d'environnement

| Variable | Rôle |
|---|---|
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | LLM compatible API OpenAI (par défaut Gemini `gemini-3.5-flash-lite`) |
| `LLM_FALLBACK_MODEL` | modèle de secours si le principal échoue après reprises |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | alternative : Claude (prioritaire si définie) |
| `SAFEPROMPT_API_KEY` | clé d'accès exigée sur `/proxy`, `/analyze`, `/feedback*`, `/monitoring/export`, `/demo/*` |
| `SAFEPROMPT_RATE_LIMIT` | requêtes par minute (30 par défaut, 0 pour désactiver) |
| `SAFEPROMPT_ENABLE_ANALYZE` | active `/analyze` (désactivé par défaut, coûte ~20-70 Mo de mémoire) |
| `SAFEPROMPT_ENABLE_DEMO` | active `/demo/inject-drift` et `/demo/reload-model` (désactivé par défaut) |
| `SAFEPROMPT_API_URL` | URL de l'API utilisée par la démo Streamlit (défaut `http://127.0.0.1:8000`) |
| `SAFEPROMPT_FEEDBACK_FILE`, `SAFEPROMPT_FEEDBACK_MAX` | journal de feedback et son plafond |
| `SAFEPROMPT_REQUEST_LOG_FILE`, `SAFEPROMPT_REQUEST_LOG_MAX` | journal de statistiques de requêtes et son plafond |
| `MLFLOW_TRACKING_URI` | serveur MLflow (défaut : local `mlruns` ; `http://mlflow:5000` sous Compose) |

### Docker (API seule)

```bash
docker build -t safeprompt .
docker run -p 8000:8000 --env-file .env safeprompt
```

L'image (environ 2,9 Go) utilise PyTorch CPU, contient le modèle NER et `model.pkl` (démarrage hors ligne), tourne sans privilèges root, et ne contient ni `.env` ni clé. Le port est lu dans la variable `PORT`.
Pour la pile complète (API + MLflow + démo), voir `docker compose up --build` ci-dessus.

## Tests

```bash
python -m pytest                    # ~192 tests, dont certains dépendent de DVC ou d'une clé LLM
python scripts/smoke_test.py URL    # test de fumée sur un serveur lancé
```

`scripts/e2e_leak_check.py` lance un faux LLM et vérifie, côté réseau, qu'aucune valeur sensible n'atteint le LLM (voir « Résultats »).

## Pipeline MLOps

| Outil | Usage |
|---|---|
| DVC | versionnement du dataset (`data/feedback/production_stats.csv`) et pipeline `prepare` puis `train` (`dvc repro`), y compris les exemples fictifs issus du feedback |
| scikit-learn | TF-IDF + régression logistique (classification PERSON / NON_PERSON) et comparaison de modèles (`src/training/compare_models.py`) |
| MLflow | suivi des runs (accuracy, F1, ROC-AUC, splits train/val/test) + registre `safeprompt_detector`, serveur dans `docker-compose.yml` |
| FastAPI + Pydantic | validation stricte des entrées, erreurs HTTP 422/401/503, routes de démo |
| GitHub Actions | `.github/workflows/ci-cd.yml` : `lint` (ruff), `test` (pytest + chargement de `models/model.pkl` + smoke test), `docker` (validation Compose + build API/démo + smoke test), `publish` (GHCR) |
| Docker / Compose | API (`Dockerfile`), serveur MLflow (`mlflow/Dockerfile`), démo Streamlit (`demo_app/Dockerfile`) |
| Render (offre gratuite) | déploiement public de l'API |
| Evidently | rapport de dérive, sur des **statistiques anonymes** simulées et sur l'export réel des requêtes |
| Streamlit | interface interactive (`demo_app/app.py`) connectée à l'API et à la boucle 6.2 |

Monitoring hors ligne (environnement séparé, jamais dans l'image API) :

```bash
python3.12 -m venv .venv-monitoring && .venv-monitoring/bin/pip install -r requirements-monitoring.txt
PYTHONPATH=. python monitoring/build_stats.py
.venv-monitoring/bin/python monitoring/evidently_report.py
```

### Boucle 6.2 — feedback automatique (`retrain_pipeline.py`)

```bash
SAFEPROMPT_API_KEY=<clé> PYTHONPATH=. .venv/bin/python retrain_pipeline.py \
  --url http://127.0.0.1:8000 --retrain --json
```

Le script :
1. télécharge `/monitoring/export` (minimum 30 requêtes, sinon il s'arrête) ;
2. calcule la dérive Evidently (et latence p95 / taux d'erreur) face à `monitoring/data/reference_stats.csv` ;
3. si **> 20 % des colonnes** dérivent, enregistre le lot comme nouvelle version du dataset avec **DVC** (`dvc add data/feedback/production_stats.csv`) ;
4. télécharge `/feedback/export`, génère des exemples fictifs de même forme et lance `src/training/retrain_from_feedback.py` → `dvc repro` (préparation + `train_mlflow.py` : **scikit-learn** + **MLflow**) ;
5. ne promeut le nouveau modèle (**`models/model.pkl`**) que si le F1 macro ne baisse pas ; les fichiers suivis sont restaurés sinon ; la sortie `--json` contient les métriques F1 avant/après pour la démo.

`monitoring/check_drift.py --url <URL> [--retrain] [--dry-run]` et
`monitoring/drift_check.py --pipeline --url <URL> --retrain` exposent la même boucle.

Le monitoring n'enregistre jamais de texte : seulement des nombres (longueur, nombre de détections par type, durée, statut HTTP). De même, `/feedback` n'accepte que le **type** et la **forme** (`DDD DD DDD DD`) d'une donnée ratée, jamais sa valeur : cela suffit à écrire une règle de détection corrigée, ou à générer des exemples fictifs pour réentraîner.

## Résultats

- Détection sur les 70 exemples du jeu de départ : 25/25 personnes, 5/5 pour chaque autre type, 0 faux positif sur 20 phrases neutres. **Ces exemples ont servi à écrire les règles : les scores sont optimistes.**
- Temps de détection : environ 90 ms par prompt sur une machine de développement.
- Test de bout en bout : 13 valeurs sensibles fictives, 0 fuite vers le LLM, en local et dans le container.
- Cycle complet de dérive → réentraînement testé en simulation (prompts fictifs) : dérive détectée (9/13 colonnes, 69 %), version DVC créée, `dvc repro` + MLflow exécutés, F1 inchangé (0,9429 → 0,9429), `models/model.pkl` promu puis rechargé par `/demo/reload-model` ; en mode essai ou en cas de baisse du F1, les fichiers sont restaurés.

## Limites connues

- Une donnée **non détectée part en clair** vers le LLM. C'est la limite fondamentale du projet.
- Non couverts : les préfixes malgaches `035`, `036`, `039`, les fixes `020`, les numéros français sans séparateurs hors `06`/`07`, et les formats d'autres pays.
- Une référence qui ressemble à un numéro (par exemple commençant par `034`) sera masquée à tort.
- Le modèle `model.pkl` (PERSON ou non) sert de second avis optionnel dans `/analyze`, désactivé sur l'offre gratuite de Render faute de marge mémoire ; son score repose sur 18 exemples de test.
- La boucle de réentraînement n'améliore pas réellement le modèle : les exemples fictifs générés à partir du feedback (type + forme) sont trop peu nombreux et trop pauvres en contenu pour changer un score basé sur 6000+ exemples. Elle démontre le mécanisme (détection de dérive, déclenchement, garde anti-régression), pas un gain de performance.
- Le journal de requêtes et le journal de feedback sont stockés sur un disque éphémère (perdus à chaque redémarrage sur Render) et plafonnés.
- Offre gratuite de Render : 0,1 CPU, 512 Mo, mise en veille après inactivité, requêtes lentes (12-20 s par appel LLM observés).
- La limite de débit est globale, pas par utilisateur.
- La dérive détectée sur de vraies requêtes ne couvre que data drift (entrées) et une latence/taux d'erreur basiques ; ni concept drift (baisse de précision du modèle) ni usage CPU/mémoire ne sont surveillés, car cela exigerait soit des étiquettes sur les requêtes réelles, soit un accès aux métriques d'infrastructure de Render.
