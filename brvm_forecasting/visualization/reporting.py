"""Vues des résultats : comparaison, diagnostics, projections et exports."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..config.settings import BASELINE, ForecastConfig
from ..training.result import ExperimentResult
from .charts import comparison_figure

COLORS = {
    "ARIMA": "#387a99",
    "Holt amorti": "#a57a23",
    "Theta": "#a586bd",
    "CatBoost": "#56866c",
    "Chronos": "#d77739",
    BASELINE: "#b34d48",
}


def render_results(
    series: pd.Series,
    train: pd.Series,
    validation: pd.Series,
    test: pd.Series,
    result: ExperimentResult,
    config: ForecastConfig,
    chart: Callable[..., None],
    theme_color: Callable[[str], str],
) -> None:
    """Présenter les résultats cohérents avec les données et paramètres affichés."""
    failures = result["logs"].loc[result["logs"]["Statut"].eq("Échec")]
    if not failures.empty:
        st.warning(
            f"{len(failures)} ajustement(s) ont échoué : voir le journal. Les modèles concernés ne sont pas remplacés par un autre algorithme."
        )
    selected = result["metadata"]["selected_on_validation"]
    st.success(
        f"Référence retenue sur la validation : {selected}. Ce choix n’utilise pas les erreurs du test."
    )
    st.markdown("#### Le test prédit dans l’historique complet")
    test_predictions = result["predictions"]["test"]
    test_models = [name for name in test_predictions if name != "Observé"]
    comparison_models = st.multiselect(
        "Modèles superposés au test réel",
        test_models,
        default=test_models,
        key="ml_full_comparison",
    )
    fig = comparison_figure(
        train,
        validation,
        test,
        test_predictions,
        comparison_models,
        COLORS,
        theme_color("#b8ed71"),
    )
    chart(
        fig,
        "Historique réel et test prédit",
        "FCFA",
        height=530,
        subtitle="Traits pleins : cours réels · pointillés : prévisions du test",
        legend=True,
    )
    st.caption(
        "Même découpage que le premier graphique. Chaque prévision commence à la première date du test, après la frontière validation/test. Les cours réels de la validation sont connus à cette origine ; les cours réels du test ne sont jamais réinjectés. Masquez des modèles pour examiner chaque trajectoire."
    )
    phase = st.radio(
        "Bloc à examiner", ["test", "validation"], horizontal=True, key="ml_phase"
    )
    scores = result["scores"].query("Bloc == @phase").copy()
    base_mae = float(scores.loc[scores["Modèle"].eq(BASELINE), "MAE"].iloc[0])
    scores["Gain MAE vs naïf (%)"] = (
        (1 - scores["MAE"] / base_mae) * 100 if base_mae > 0 else np.nan
    )
    st.dataframe(
        scores.drop(columns="Bloc").sort_values("MAE").round(3),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "MAE et RMSE en FCFA : plus bas = mieux. MAPE en %. MASE : erreur normalisée par la variation absolue moyenne du train correspondant. Biais = prédit − observé. Gain positif = MAE inférieure au naïf, au même horizon. Un MASE < 1 ne garantit pas de battre ce naïf multi-pas."
    )
    predicted = result["predictions"][phase]
    choices = [name for name in predicted.columns if name != "Observé"]
    visible = st.multiselect(
        "Courbes à comparer", choices, default=choices, key=f"ml_curves_{phase}"
    )
    fig = go.Figure(
        go.Scatter(
            x=predicted.index,
            y=predicted["Observé"],
            name="Cours observé",
            line=dict(color=theme_color("#b8ed71"), width=3),
        )
    )
    for name in visible:
        fig.add_scatter(
            x=predicted.index,
            y=predicted[name],
            name=name,
            line=dict(color=COLORS[name], dash="dot" if name == BASELINE else "solid"),
        )
    chart(
        fig,
        f"Prévisions et observations · {phase}",
        "FCFA",
        subtitle="Origine fixe · aucune observation du bloc réinjectée",
        legend=True,
        height=450,
    )
    render_errors(predicted, selected, phase, chart)
    render_projection(series, config, result, chart)
    render_exports(result)


def render_errors(
    predicted: pd.DataFrame, selected: str, phase: str, chart: Callable[..., None]
) -> None:
    """Afficher les erreurs datées et la MAE cumulée du modèle choisi."""
    choices = [name for name in predicted if name != "Observé"]
    model = st.selectbox(
        "Modèle à analyser",
        choices,
        index=choices.index(selected) if selected in choices else 0,
        key=f"ml_diagnostic_{phase}",
    )
    error = predicted[model] - predicted["Observé"]
    left, right = st.columns(2)
    with left:
        fig = go.Figure(
            go.Bar(
                x=error.index,
                y=error,
                marker_color=[
                    COLORS[BASELINE] if value > 0 else "#387a99" for value in error
                ],
            )
        )
        chart(
            fig,
            "Quand le modèle se trompe-t-il ?",
            "Erreur (FCFA)",
            subtitle="Prédit − observé · positif = surestimation",
        )
    with right:
        cumulative = error.abs().expanding().mean()
        naive = (predicted[BASELINE] - predicted["Observé"]).abs().expanding().mean()
        fig = go.Figure()
        fig.add_scatter(
            x=error.index, y=cumulative, name=model, line_color=COLORS[model]
        )
        fig.add_scatter(
            x=error.index,
            y=naive,
            name=BASELINE,
            line=dict(color=COLORS[BASELINE], dash="dot"),
        )
        chart(
            fig,
            "L’erreur s’accumule-t-elle ?",
            "MAE cumulée (FCFA)",
            subtitle="Erreur absolue moyenne depuis le début du bloc",
            legend=True,
        )


def render_projection(
    series: pd.Series,
    config: ForecastConfig,
    result: ExperimentResult,
    chart: Callable[..., None],
) -> None:
    """Distinguer les projections non observées de l'évaluation historique."""
    st.markdown("#### Projection après la dernière observation")
    st.caption(
        f"Réentraînement séparé sur tout l’historique sélectionné, après évaluation. Les {config.future_steps} pas futurs n’ont pas encore de cours observé : aucune mesure de précision ni garantie ne leur est associée. Les pas ne sont pas des dates de séance BRVM."
    )
    fig = go.Figure()
    for name in result["future"]:
        fig.add_scatter(
            x=result["future"].index,
            y=result["future"][name],
            name=name,
            line=dict(color=COLORS[name], dash="dot" if name == BASELINE else "solid"),
        )
    fig.update_xaxes(title_text="Observations futures · pas 1, 2, …", dtick=1)
    chart(
        fig,
        "Les trajectoires projetées",
        "FCFA",
        subtitle=f"Origine : {series.index[-1]:%d/%m/%Y} · estimations ponctuelles",
        legend=True,
    )
    st.caption(
        "Pas d’intervalle de confiance commun calibré à ce stade. Une trajectoire plausible visuellement ne prouve pas la capacité à anticiper les cours."
    )


def render_exports(result: ExperimentResult) -> None:
    """Rendre accessibles le journal, la configuration et les fichiers de résultats."""
    with st.expander("Journal, configuration et exports"):
        st.dataframe(result["logs"], hide_index=True, width="stretch")
        st.json(result["metadata"])
        if st.session_state.get("ml_artifact"):
            st.caption("Expérience enregistrée : " + st.session_state["ml_artifact"])
        st.download_button(
            "Télécharger les scores",
            result["scores"].to_csv(index=False).encode("utf-8-sig"),
            "forecasting_scores.csv",
            "text/csv",
        )
        st.download_button(
            "Télécharger les prévisions du test",
            result["predictions"]["test"].to_csv().encode("utf-8-sig"),
            "forecasting_test.csv",
            "text/csv",
        )
