"""Courbes réelles segmentées et prévisions aux seules dates hors échantillon."""

import pandas as pd
import plotly.graph_objects as go


def chronological_figure(
    train: pd.Series, validation: pd.Series, test: pd.Series, train_color: str
) -> go.Figure:
    """Tracer les cours réels en trois segments reliés avec leurs frontières."""
    fig = go.Figure()
    previous = None
    for label, series, color in [
        ("Train réel", train, train_color),
        ("Validation réelle", validation, "#a57a23"),
        ("Test réel", test, "#387a99"),
    ]:
        # Le dernier point du bloc précédent assure la continuité visuelle.
        shown = (
            pd.concat([previous.iloc[-1:], series]) if previous is not None else series
        )
        fig.add_scatter(
            x=shown.index,
            y=shown,
            name=label,
            line=dict(color=color, width=3),
            legendgroup=label,
        )
        previous = series
    for boundary in (validation.index[0], test.index[0]):
        fig.add_vline(x=boundary.isoformat(), line_dash="dot", line_color="#81968a")
    return fig


def comparison_figure(
    train: pd.Series,
    validation: pd.Series,
    test: pd.Series,
    predicted: pd.DataFrame,
    visible: list[str],
    colors: dict[str, str],
    train_color: str,
) -> go.Figure:
    """Superposer les prévisions du test à l’historique réel segmenté."""
    fig = chronological_figure(train, validation, test, train_color)
    for name in visible:
        if name not in predicted or name == "Observé":
            continue
        fig.add_scatter(
            x=predicted.index,
            y=predicted[name],
            name=f"{name} · test prédit",
            line=dict(color=colors[name], width=2, dash="dash"),
        )
    return fig
