# SafePrompt

Proxy de sécurité placé entre un utilisateur et un LLM externe. Les données sensibles sont détectées et remplacées **localement** par des tokens avant l'envoi au LLM, puis restaurées dans la réponse. Le LLM ne reçoit jamais les valeurs réelles.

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

## Démarrage

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # à créer, voir le tableau ci-dessous (ne jamais le commiter)
uvicorn api.main:app --port 8000
```

Sans clé LLM, un faux LLM qui répète le prompt masqué est utilisé : tout le flux se teste sans réseau.

### Variables d'environnement

| Variable | Rôle |
|---|---|
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | LLM compatible API OpenAI (par défaut Gemini `gemini-3.5-flash-lite`) |
| `LLM_FALLBACK_MODEL` | modèle de secours si le principal échoue après reprises |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | alternative : Claude (prioritaire si définie) |
| `SAFEPROMPT_API_KEY` | clé d'accès exigée sur `/proxy`, `/analyze`, `/feedback*`, `/monitoring/export` |
| `SAFEPROMPT_RATE_LIMIT` | requêtes par minute (30 par défaut, 0 pour désactiver) |
| `SAFEPROMPT_ENABLE_ANALYZE` | active `/analyze` (désactivé par défaut, coûte ~20-70 Mo de mémoire) |
| `SAFEPROMPT_FEEDBACK_FILE`, `SAFEPROMPT_FEEDBACK_MAX` | journal de feedback et son plafond |
| `SAFEPROMPT_REQUEST_LOG_FILE`, `SAFEPROMPT_REQUEST_LOG_MAX` | journal de statistiques de requêtes et son plafond |

### Docker

```bash
docker build -t safeprompt .
docker run -p 8000:8000 --env-file .env safeprompt
```

L'image (environ 2,9 Go) utilise PyTorch CPU, contient le modèle NER et `model.pkl` (démarrage hors ligne), tourne sans privilèges root, et ne contient ni `.env` ni clé. Le port est lu dans la variable `PORT`.

## Tests

```bash
python -m pytest                    # ~164 tests, dont certains dépendent de DVC ou d'une clé LLM
python scripts/smoke_test.py URL    # test de fumée sur un serveur lancé
```

`scripts/e2e_leak_check.py` lance un faux LLM et vérifie, côté réseau, qu'aucune valeur sensible n'atteint le LLM (voir « Résultats »).

## Pipeline MLOps

| Outil | Usage |
|---|---|
| DVC | jeu de données et pipeline `prepare` puis `train` (`dvc repro`), y compris les exemples fictifs issus du feedback |
| MLflow | suivi des runs (accuracy, F1, validation croisée) |
| GitHub Actions | `lint` (ruff), `test` (pytest, smoke test), `docker` (build + smoke test) |
| Docker | image de l'API (FastAPI + `model.pkl` + modèle NER) |
| Render (offre gratuite) | déploiement public |
| Evidently | rapport de dérive, sur des **statistiques anonymes** simulées et sur l'export réel des requêtes |

Monitoring hors ligne (environnement séparé, jamais dans l'image) :

```bash
python3.12 -m venv .venv-monitoring && .venv-monitoring/bin/pip install -r requirements-monitoring.txt
PYTHONPATH=. python monitoring/build_stats.py
.venv-monitoring/bin/python monitoring/evidently_report.py
```

Vérification de dérive sur une instance en production, et réentraînement conditionnel :

```bash
SAFEPROMPT_API_KEY=<clé> .venv-monitoring/bin/python monitoring/check_drift.py --url <URL> [--retrain] [--dry-run]
```

Le script télécharge `/monitoring/export` (minimum 30 requêtes, sinon il s'arrête), calcule la dérive avec Evidently ainsi que latence/p95/taux d'erreur, et, si la part de colonnes en dérive dépasse 0,5 et que `--retrain` est passé, télécharge `/feedback/export` et relance `src/training/retrain_from_feedback.py` (qui ne promeut le nouveau modèle que si le F1 ne baisse pas).

Le monitoring n'enregistre jamais de texte : seulement des nombres (longueur, nombre de détections par type, durée, statut HTTP). De même, `/feedback` n'accepte que le **type** et la **forme** (`DDD DD DDD DD`) d'une donnée ratée, jamais sa valeur : cela suffit à écrire une règle de détection corrigée, ou à générer des exemples fictifs pour réentraîner.

## Résultats

- Détection sur les 70 exemples du jeu de départ : 25/25 personnes, 5/5 pour chaque autre type, 0 faux positif sur 20 phrases neutres. **Ces exemples ont servi à écrire les règles : les scores sont optimistes.**
- Temps de détection : environ 90 ms par prompt sur une machine de développement.
- Test de bout en bout : 13 valeurs sensibles fictives, 0 fuite vers le LLM, en local et dans le container.
- Cycle complet de dérive → réentraînement testé en simulation (prompts fictifs en anglais) : dérive détectée (11/13 colonnes), réentraînement déclenché, F1 inchangé (0,9429), fichiers restaurés en mode essai.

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
