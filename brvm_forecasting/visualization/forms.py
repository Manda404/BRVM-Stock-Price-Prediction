"""Formulaire d'expérience alimenté par les valeurs YAML validées."""

from dataclasses import replace

import streamlit as st

from ..config.settings import ForecastConfig


def render_configuration(defaults: ForecastConfig) -> ForecastConfig:
    """Construire une configuration d'expérience à partir des contrôles utilisateur."""
    with st.expander("Configurer les découpages et les hyperparamètres", expanded=True):
        a, b, c = st.columns(3)
        validation_pct = a.number_input(
            "Validation (%)",
            10.0,
            30.0,
            float(defaults.validation_fraction * 100),
            1.0,
            key="ml_validation",
        )
        test_pct = b.number_input(
            "Test (%)",
            10.0,
            30.0,
            float(defaults.test_fraction * 100),
            1.0,
            key="ml_test",
        )
        future_steps = c.slider(
            "Horizon de projection (observations)",
            1,
            30,
            defaults.future_steps,
            key="ml_future",
        )
        a, b = st.columns(2)
        with a:
            st.markdown("**ARIMA et Holt**")
            p, d, q = st.columns(3)
            arima_p = p.number_input("ARIMA · p", 0, 5, defaults.arima_p, key="ml_p")
            arima_d = d.number_input("ARIMA · d", 0, 2, defaults.arima_d, key="ml_d")
            arima_q = q.number_input("ARIMA · q", 0, 5, defaults.arima_q, key="ml_q")
            damping = st.number_input(
                "Holt · amortissement",
                0.80,
                0.999,
                float(defaults.damping),
                0.001,
                key="ml_damping",
            )
            theta = st.number_input(
                "Theta · coefficient",
                1.0,
                10.0,
                float(defaults.theta),
                0.1,
                key="ml_theta",
            )
        with b:
            st.markdown("**CatBoost avec retards**")
            lags = st.slider("Nombre de retards", 2, 30, defaults.lags, key="ml_lags")
            iterations = st.slider(
                "Nombre d’itérations",
                10,
                500,
                defaults.iterations,
                10,
                key="ml_iterations",
            )
            rate = st.number_input(
                "Taux d’apprentissage",
                min_value=0.0001,
                max_value=0.5,
                value=float(defaults.learning_rate),
                step=0.001,
                format="%.4f",
                key="ml_rate",
            )
            depth = st.slider(
                "CatBoost · profondeur des arbres",
                2,
                8,
                defaults.depth,
                key="ml_catboost_depth",
            )
            regularization = st.number_input(
                "CatBoost · régularisation L2",
                0.0,
                30.0,
                float(defaults.l2_leaf_reg),
                0.1,
                key="ml_catboost_l2",
            )
    with st.expander("Chronos · modèle préentraîné", expanded=True):
        use_chronos = st.checkbox(
            "Inclure Chronos-Bolt", value=defaults.use_chronos, key="ml_chronos"
        )
        chronos_context = st.number_input(
            "Historique maximal fourni à Chronos",
            32,
            2048,
            defaults.chronos_context,
            key="ml_chronos_context",
        )
        st.caption(
            "Chargement via BaseChronosPipeline, sur CPU. Les poids sont téléchargés au premier lancement puis gardés en cache local. Chronos utilise le passé disponible, pas les cibles du bloc à prédire. Il n’est pas entraîné avec le bouton."
        )
    st.caption(
        f"Checkpoint Chronos configuré : {defaults.chronos_model_id} · révision : {defaults.chronos_revision}"
    )
    config = replace(
        defaults,
        validation_fraction=validation_pct / 100,
        test_fraction=test_pct / 100,
        arima_p=arima_p,
        arima_d=arima_d,
        arima_q=arima_q,
        damping=damping,
        theta=theta,
        lags=lags,
        iterations=iterations,
        learning_rate=rate,
        depth=depth,
        l2_leaf_reg=regularization,
        future_steps=future_steps,
        use_chronos=use_chronos,
        chronos_context=chronos_context,
    )
    return config
