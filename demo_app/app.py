"""Interface de démonstration interactive SafePrompt (Streamlit).

Lancer : streamlit run demo_app/app.py --server.port 8501
L'application parle à l'API FastAPI et, pour la boucle 6.2, pilote
retrain_pipeline.py (DVC + scikit-learn + MLflow + Evidently).

Rappel terminologique (Étape 1.2) : « régression linéaire multiple » désigne un
modèle linéaire à plusieurs variables explicatives et une cible CONTINUE
(orthographe exacte : « multiple »). Le modèle de production de SafePrompt
est une classification binaire (PERSON / NON_PERSON) par TF-IDF + régression
logistique.
"""
from __future__ import annotations

import os

import streamlit as st

from demo_app import helpers

st.set_page_config(page_title="SafePrompt — Démo MLOps", layout="wide")


def api_config() -> tuple[str, str]:
    with st.sidebar:
        st.header("Connexion à l'API")
        base_url = st.text_input(
            "URL de l'API FastAPI",
            value=os.getenv("SAFEPROMPT_API_URL", "http://127.0.0.1:8000"),
        ).strip().rstrip("/")
        api_key = st.text_input(
            "Clé API (X-API-Key)",
            value=os.getenv("SAFEPROMPT_API_KEY", ""),
            type="password",
            help="Optionnelle si SAFEPROMPT_API_KEY n'est pas définie côté serveur",
        ).strip()
        st.caption("Données fictives uniquement : aucun texte réel n'est journalisé.")
    return base_url, api_key


def show_status(base_url: str, api_key: str) -> dict | None:
    try:
        status = helpers.fetch_status(base_url, api_key)
    except RuntimeError as exc:
        st.error(f"API indisponible : {exc}")
        st.info(
            "Démarrez l'API avec `SAFEPROMPT_ENABLE_DEMO=1 SAFEPROMPT_ENABLE_ANALYZE=1` "
            "(ou `docker compose up --build`)."
        )
        return None
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("API", status.get("status", "?"))
    col2.metric("Démo active", "oui" if status.get("demo_enabled") else "non")
    col3.metric("/analyze", "actif" if status.get("analyze_enabled") else "désactivé")
    model = status.get("model", {})
    col4.metric("Modèle (sha256)", model.get("sha256", "absent"))
    return status


def tab_prediction(base_url: str, api_key: str) -> None:
    st.subheader("Prédiction et masquage en temps réel")
    st.caption(
        "Les curseurs construisent un prompt **fictif** ; vous pouvez aussi le modifier "
        "directement. `/proxy` masque puis restaure les données sensibles, `/analyze` "
        "donne l'avis du modèle (régression logistique)."
    )

    c1, c2, c3 = st.columns(3)
    n_words = c1.slider("Nombre de mots", 6, 40, 18)
    digit_ratio = c2.slider("Part de jetons numériques", 0.0, 0.4, 0.0, 0.05)
    seed = c3.number_input("Graine (reproductibilité)", 1, 9999, 5)

    p1, p2, p3 = st.columns(3)
    include_person = p1.checkbox("Inclure un nom fictif", True)
    include_email = p2.checkbox("Inclure un email fictif", False)
    include_phone = p3.checkbox("Inclure un téléphone fictif", False)

    generated = helpers.build_prompt(
        n_words=n_words,
        digit_ratio=digit_ratio,
        include_person=include_person,
        include_email=include_email,
        include_phone=include_phone,
        seed=seed,
    )
    prompt = st.text_area("Prompt à tester", value=generated, height=110)

    if st.button("Lancer la prédiction", type="primary"):
        try:
            result = helpers.predict(prompt, base_url, api_key)
        except RuntimeError as exc:
            st.error(str(exc))
            return

        proxy = result["proxy"]
        left, right = st.columns(2)
        left.metric("Données masquées", proxy["masked_count"])
        left.markdown("**Réponse restituée (après unmasking local)**")
        left.code(proxy["response"], language="text")

        right.markdown("**Second avis du modèle (`/analyze`)**")
        if result["analyze"]:
            analysis = result["analyze"]
            right.metric("Verdict", analysis["verdict"])
            right.metric("Confiance", analysis["confidence"])
            right.metric("Détections", analysis["n_detections"])
            right.write(f"À vérifier (PERSON sans détection) : {analysis['review']}")
            right.caption(analysis["detected"])
        else:
            right.warning(result["analyze_error"] or "/analyze indisponible")


def tab_drift(base_url: str, api_key: str) -> None:
    st.subheader("Simulation de Data Drift (Evidently AI)")
    st.caption(
        "Un bouton envoie un lot de **statistiques anonymes** décalées (aucun texte) "
        "à `/demo/inject-drift`, puis compare le journal à la référence avec Evidently."
    )

    c1, c2 = st.columns(2)
    n = c1.slider("Taille du lot injecté", 10, 150, 40)
    intensity = c2.slider("Intensité du décalage", 1.0, 8.0, 4.0, 0.5)

    col_inject, col_check = st.columns(2)
    if col_inject.button("Injecter un lot décalé", type="primary"):
        try:
            injected = helpers.inject_drift(n, intensity, base_url, api_key)
            st.success(f"{injected['added']} ligne(s) de stats anonymes ajoutée(s)")
        except RuntimeError as exc:
            st.error(str(exc))

    if col_check.button("Vérifier la dérive (Evidently)"):
        show_drift_report(base_url, api_key)


def show_drift_report(base_url: str, api_key: str) -> dict | None:
    try:
        report = helpers.evaluate_drift(base_url, api_key)
    except (RuntimeError, ImportError) as exc:
        st.error(f"Vérification impossible : {exc}")
        return None

    st.metric("Lignes analysées", report["n_rows"])
    if report["drift"] is None:
        st.warning(report["message"])
        return report

    drift = report["drift"]
    infra = report["infra"]
    if report["alert"]:
        st.error(f"ALERTE DRIFT — {report['message']}")
    else:
        st.success(f"Pas d'alerte — {report['message']}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Colonnes en dérive", f"{drift['count']} ({drift['share']:.0%})")
    m2.metric("Latence p95", f"{infra['p95_latency_ms']} ms")
    m3.metric("Taux d'erreur", f"{infra['error_rate']:.1%}")

    if drift["drifted"]:
        st.bar_chart({col: 1 for col in drift["drifted"]})
        st.caption("Colonnes en dérive (p < 0,05) : " + ", ".join(drift["drifted"]))
    return report


def tab_retrain(base_url: str, api_key: str) -> None:
    st.subheader("Boucle 6.2 — Feedback Loop automatique")
    st.caption(
        "Si la part de colonnes en dérive dépasse 20 %, le pipeline : "
        "**versionne le dataset avec DVC → réentraîne avec scikit-learn → "
        "enregistre dans MLflow → met à jour `models/model.pkl`** "
        "(avec garde anti-régression sur le F1 macro)."
    )

    if st.button("Lancer le réentraînement", type="primary"):
        with st.spinner("Dérive → DVC → sklearn → MLflow → mise à jour du modèle…"):
            try:
                result = helpers.run_retrain_loop(base_url, api_key)
            except (RuntimeError, ImportError) as exc:
                st.error(f"Échec de la boucle : {exc}")
                return

        with st.expander("Étapes exécutées", expanded=True):
            for step in result["steps"]:
                st.write(step)

        pipeline = result["pipeline"]
        if result["promoted"]:
            st.success("Nouveau modèle promu et rechargé par l'API")
        else:
            st.warning(f"Modèle non promu : {pipeline['action']}")

        before = result["drift_before"]
        if before["drift"]:
            st.metric(
                "Dérive au déclenchement",
                f"{before['drift']['share']:.0%} ({before['drift']['count']} colonnes)",
            )

        metrics = pipeline.get("metrics", {})
        if "f1_before" in metrics and "f1_after" in metrics:
            st.markdown("### Métriques avant / après")
            st.dataframe(
                {
                    "Métrique": ["F1 macro (test)"],
                    "Avant": [f"{metrics['f1_before']:.4f}"],
                    "Après": [f"{metrics['f1_after']:.4f}"],
                    "Delta": [f"{metrics.get('f1_delta', 0):+.4f}"],
                },
                use_container_width=True,
                hide_index=True,
            )

        snapshot = pipeline.get("dvc_snapshot")
        if snapshot:
            st.caption(
                f"Dataset versionné : `{snapshot['path']}` ({snapshot['rows']} lignes, "
                f"DVC : {'ok' if snapshot['versioned'] else 'indisponible'})"
            )

        sb = result["status_before"].get("model", {})
        sa = result["status_after"].get("model", {})
        if sb.get("sha256") != sa.get("sha256"):
            st.metric("Version du modèle", sa.get("sha256", "?"), delta=sb.get("sha256", ""))
        else:
            st.caption(f"Modèle inchangé ({sa.get('sha256', '?')})")


def tab_guide() -> None:
    st.subheader("Guide d'utilisation et workflow MLOps")
    st.caption(
        "Utilisez les onglets dans l'ordre ci-dessous pour parcourir les 6 étapes du cycle."
    )

    st.markdown("### Parcours du correcteur (3 clics)")
    st.markdown(
        "| Ordre | Onglet / action | Résultat attendu |\n"
        "|---|---|---|\n"
        "| 1 | `Prédiction` → « Lancer la prédiction » | "
        "Données masquées > 0 (`[PERSON_1]`, `[EMAIL_1]`), réponse restituée, "
        "`/analyze` : verdict et confiance |\n"
        "| 2 | `Dérive des données` → « Injecter un lot décalé » puis « Vérifier la dérive (Evidently) » | "
        "ALERTE DRIFT : ~69 % (9 colonnes) > seuil 20 %, p95 et taux d'erreur |\n"
        "| 3 | `Réentraînement (6.2)` → « Lancer le réentraînement » | "
        "DVC → scikit-learn → MLflow → `models/model.pkl`, F1 macro 0.9429 → 0.9429, "
        "modèle promu et rechargé par l'API |"
    )
    st.caption(
        "Vérification équivalente sans clic : "
        "`SAFEPROMPT_API_KEY=<clé> python scripts/verify_demo.py <URL de l'API>`."
    )

    st.markdown("### Workflow MLOps — 6 étapes")
    st.markdown(
        "| Étape | Contenu |\n"
        "|---|---|\n"
        "| 1. Training | DVC (données versionnées) → scikit-learn → MLflow → `Model.pkl` |\n"
        "| 2. API | FastAPI charge `Model.pkl` ; Evidently prépare le monitoring |\n"
        "| 3. CI/CD | GitHub Actions : lint, tests, chargement du modèle, build Docker |\n"
        "| 4. Build | Images Docker pour l'API et la démo |\n"
        "| 5. Deploy | Publication GHCR + déploiement public sur Render (`render.yaml`) |\n"
        "| 6. Monitoring | Evidently : data drift, latence/erreurs, boucle de rétroaction vers l'entraînement |\n\n"
        "**Boucle de rétroaction** : si plus de 20 % des colonnes dérivent, l'étape 6 relance l'étape 1."
    )

    st.markdown("### Démarrer le projet")
    st.code(
        "cp .env.example .env\n"
        "docker compose up --build\n\n"
        "# Démo : http://localhost:8501 | API : http://localhost:8000/docs | MLflow : http://localhost:5000",
        language="bash",
    )

    st.markdown("### Vérifier le fonctionnement")
    st.code(
        ".venv/bin/python -m pytest -q\n"
        ".venv/bin/ruff check src api tests scripts monitoring demo_app retrain_pipeline.py\n"
        ".venv/bin/python scripts/smoke_test.py http://127.0.0.1:8000\n"
        ".venv/bin/python scripts/verify_demo.py http://127.0.0.1:8000",
        language="bash",
    )

    st.info(
        "Données fictives uniquement : aucun texte réel n'est envoyé pour simuler "
        "la dérive ou le feedback (seules des statistiques anonymes et des formes de données)."
    )


def main() -> None:
    st.title("SafePrompt — Démonstration MLOps")
    st.caption(
        "DVC · scikit-learn · MLflow · FastAPI · Evidently AI "
        "· GitHub Actions · Docker · Render"
    )

    base_url, api_key = api_config()
    show_status(base_url, api_key)

    try:
        glossary = helpers.fetch_glossary(base_url, api_key)
    except RuntimeError:
        glossary = {
            "regression_lineaire_multiple": "Régression linéaire multiple",
            "production_model": "TF-IDF + régression logistique (classification)",
            "entries": {},
        }

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Prédiction", "Data Drift", "Réentraînement (6.2)", "Guide"]
    )
    with tab1:
        tab_prediction(base_url, api_key)
    with tab2:
        tab_drift(base_url, api_key)
    with tab3:
        tab_retrain(base_url, api_key)
    with tab4:
        tab_guide()

    with st.expander("Glossaire — terminologie Étape 1.2"):
        st.write(glossary["regression_lineaire_multiple"])
        st.write(glossary["production_model"])
        for entry in glossary.get("entries", {}).values():
            st.write(entry)


if __name__ == "__main__":
    main()
