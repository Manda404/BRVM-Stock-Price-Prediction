"""Interface Streamlit ; aucun entraînement avant le clic explicite."""

import json
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError

import pandas as pd
import streamlit as st

from ..config.project import load_project_settings
from ..config.settings import ForecastConfig
from ..data.splitting import chronological_split
from ..tracking.artifacts import save_experiment
from ..tracking.fingerprint import data_fingerprint
from ..tracking.logging import configure_logging, logger
from ..training.experiment import run_experiment
from .charts import chronological_figure
from .forms import render_configuration
from .reporting import render_results


def render_machine_learning(
    series: pd.Series, chart: Callable[..., None], theme_color: Callable[[str], str]
) -> None:
    """Afficher les paramètres et comparer les expériences déclenchées par le bouton."""
    configure_logging()
    st.markdown(
        '<div class="section-label">Laboratoire de forecasting</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Comparer cinq approches sur les mêmes dates, avec une référence naïve. Les données utilisées sont celles de la période sélectionnée dans la barre latérale."
    )
    with st.expander("Modèles et protocole", expanded=False):
        st.markdown(
            "**ARIMA** : dépendances temporelles et différenciation. **Holt amorti** : niveau et tendance amortie. **Theta** : lissage et tendance. **CatBoost** : apprentissage des variations logarithmiques à partir de leurs retards, puis projection récursive. **Chronos-Bolt Tiny** : modèle préentraîné évalué sans réentraînement sur tes données."
        )
        st.write(
            "Trois modèles statistiques, CatBoost et Chronos préentraîné. Aucune saisonnalité annuelle n’est imposée à cet historique court. Les modèles utilisent les cours uniquement, sans volume futur inconnu."
        )
        st.write(
            "Train → validation → test, sans mélange. Sur chaque bloc, toutes les prévisions sont émises depuis son début : aucun cours réel du bloc ne corrige la trajectoire. Le modèle retenu minimise la MAE de validation, référence naïve incluse. Avant le test, les modèles locaux sont réentraînés sur train + validation ; Chronos reçoit ce même historique comme contexte, sans fine-tuning."
        )
        st.caption(
            "Le test perd son indépendance si ses résultats servent à régler répétitivement les hyperparamètres. Pour conclure, conserver une nouvelle période réellement inédite. Le protocole multi-pas diffère de la référence glissante à un pas de l’onglet Prévision."
        )
    try:
        defaults = ForecastConfig.from_yaml()
        project = load_project_settings()
    except (ValueError, OSError) as error:
        logger.exception("Configuration du dashboard invalide")
        st.error(f"Configuration invalide : {error}")
        return
    config = render_configuration(defaults)
    try:
        train, validation, test = chronological_split(series, config)
    except ValueError as error:
        logger.warning("Entraînement indisponible : {}", error)
        st.info(str(error))
        return
    st.caption(
        f"{len(train)} train · {len(validation)} validation · {len(test)} test. Horizon = observations valides successives, parfois séparées par plusieurs jours ; calendrier BRVM non reconstruit."
    )
    fig = chronological_figure(train, validation, test, theme_color("#b8ed71"))
    chart(
        fig,
        "Le découpage chronologique",
        "FCFA",
        subtitle="Les observations les plus récentes restent dans le test",
        legend=True,
    )
    identity = data_fingerprint(series) + json.dumps(
        {"forecasting": config.to_dict(), "project": project.to_dict()}, sort_keys=True
    )
    if st.button(
        "Entraîner les modèles et évaluer Chronos", type="primary", key="ml_train"
    ):
        logger.info("Demande utilisateur : entraîner et comparer les modèles")
        bar = st.progress(0.0, text="Initialisation…")
        try:
            with st.spinner("Entraînement local, chargement de Chronos et évaluation…"):
                result = run_experiment(
                    series,
                    config,
                    lambda value, name: bar.progress(value, text=f"{name} évalué"),
                    project=project,
                )
            st.session_state["ml_result"] = result
            st.session_state["ml_identity"] = identity
            try:
                folder = save_experiment(result, project.artifacts)
                st.session_state["ml_artifact"] = str(folder)
            except (OSError, PackageNotFoundError) as error:
                logger.exception(
                    "Échec d’export ; les résultats restent disponibles en session"
                )
                st.session_state["ml_artifact"] = None
                st.warning(
                    f"Résultats disponibles, mais export local impossible : {error}"
                )
        except (ValueError, RuntimeError) as error:
            logger.exception("Expérience interrompue dans le dashboard")
            st.error(f"Expérience interrompue : {error}")
            return
        finally:
            bar.empty()
    if st.session_state.get("ml_identity") != identity:
        st.info(
            "Cliquez sur Entraîner pour calculer les résultats de cette configuration. Les anciens résultats ne sont pas réutilisés si les données ou les paramètres changent."
        )
        return
    render_results(
        series,
        train,
        validation,
        test,
        st.session_state["ml_result"],
        config,
        chart,
        theme_color,
    )
