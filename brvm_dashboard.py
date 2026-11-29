"""Dashboard BRVM, présentation adaptée du NVIDIA Market Observatory."""
import math
from importlib import reload
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from brvm_forecasting.tracking.logging import configure_logging, logger

configure_logging()
logger.debug("Rendu du dashboard BRVM")

import market_analysis

# Un serveur déjà ouvert peut conserver les anciens calculs dans sys.modules.
# Recharger ce module local sans état avant de lier ses fonctions à l'interface.
reload(market_analysis)
from market_analysis import PRICE, load_data, analyze, naive_backtest

st.set_page_config(page_title="BRVM · Market Observatory", page_icon="◈", layout="wide")
# Le choix reste actif pendant la session, y compris lors des changements de filtres.
st.session_state.setdefault("light_theme", True)


def toggle_theme():
    st.session_state.light_theme = not st.session_state.light_theme
    logger.info("Changement de thème : {}", "clair" if st.session_state.light_theme else "sombre")


st.button(
    "☾ Passer au thème sombre" if st.session_state.light_theme else "☀ Passer au thème clair",
    key="theme_button", on_click=toggle_theme,
    help="Changer les couleurs de l'interface et des graphiques.",
)

LIGHT_COLORS = {
    "#182217": "#e5efdc", "#0b100f": "#f5f7f2", "#edf3ed": "#1d3025",
    "#101714": "#edf2e9", "#26332b": "#cbd8c8", "#2a362e": "#cbd8c8",
    "#a5d875": "#426b20", "#f1f5ef": "#182b20", "#94a59b": "#526459",
    "#425738": "#a8bd99", "#b8ed71": "#47751b", "#92a398": "#526459",
    "#1b261d": "#ffffff", "#121a16": "#edf3e7", "#2a392e": "#cbd8c8",
    "#a4b4a9": "#526459", "#d5f5a4": "#345d17", "#29372e": "#cbd8c8",
    "#91a397": "#526459", "#81968a": "#526459", "#131c17": "#ffffff",
    "#9db0a2": "#526459", "#24352a": "#e7efdf", "#25342b": "#e1e8dc",
    "#415447": "#a3b49e", "#8ea99a": "#5b7185", "#ee9c94": "#b34d48",
    "#f2e8c9": "#9b751e", "#7ea8b6": "#387a99", "#91bfa6": "#56866c",
}


def theme_color(value):
    return LIGHT_COLORS.get(value, value) if st.session_state.light_theme else value


css = """
<style>
.stApp {background: radial-gradient(ellipse at 85% 0%, #182217 0%, #0b100f 45%); color: #edf3ed;}
.block-container {max-width: 1580px; padding: 3rem 2.5rem 2rem;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: #101714; border-right: 1px solid #26332b;}
.hero {display: flex; justify-content: space-between; align-items: center; gap: 24px;
 padding: 20px 0 28px; border-bottom: 1px solid #2a362e; margin-bottom: 24px;}
.brand-dot {color: #b8ed71;}
.eyebrow {font-size: 11px; letter-spacing: 3px; color: #a5d875; font-weight: 700; text-transform: uppercase;}
.hero h1 {font-size: clamp(32px, 4vw, 52px); letter-spacing: -2px; font-weight: 650;
 line-height: 1.1; margin: 10px 0; padding: 0; color: #f1f5ef;}
.hero .author {color: #b8ed71; font-size: 18px; font-weight: 600; margin: 0 0 12px;}
.hero p {color: #94a59b; font-size: 14px; margin: 0;}
.ticker {padding: 12px 20px; border: 1px solid #425738; border-radius: 40px;
 background: #b8ed7110; color: #b8ed71; font-size: 13px; letter-spacing: 2px; white-space: nowrap;}
.section-label {margin: 28px 0 14px; font-size: 11px; letter-spacing: 2px; color: #92a398; text-transform: uppercase;}
[data-testid="stMetric"] {background: linear-gradient(135deg, #1b261d, #121a16);
 border: 1px solid #2a392e; border-radius: 16px; padding: 20px 18px; min-height: 135px;}
[data-testid="stMetricLabel"] {color: #a4b4a9; font-size: 12px;}
[data-testid="stMetricValue"] {color: #d5f5a4; font-size: clamp(22px, 2.2vw, 34px); font-weight: 600; letter-spacing: -1px;}
[data-testid="stPlotlyChart"] {border: 1px solid #29372e; border-radius: 18px; overflow: hidden;}
[data-testid="stCaptionContainer"] {color: #91a397;}
.footer {border-top: 1px solid #29372e; margin-top: 26px; padding-top: 18px;
 display: flex; justify-content: space-between; gap: 12px; color: #81968a; font-size: 11px;}
@media (max-width: 700px) {
 .block-container {padding: 2rem 1rem;} .hero {align-items: flex-start; flex-direction: column;}
 .hero h1 {letter-spacing: -1px;} .footer {flex-direction: column;}
}
/* Les contrôles natifs suivent aussi la palette choisie. */
.stApp, [data-testid="stSidebar"], [data-testid="stMain"] {
 --text-color: #edf3ed;
 --background-color: #0b100f;
 --secondary-background-color: #131c17;
 color-scheme: THEME_SCHEME;
}
[data-testid="stWidgetLabel"], [data-testid="stMarkdownContainer"],
[data-testid="stMetricLabel"] p {color: #edf3ed;}
[data-testid="stDateInput"] input, [data-baseweb="input"],
[data-baseweb="input"] > div, [data-baseweb="calendar"] {
 background-color: #131c17; color: #edf3ed;
}
[data-testid="stBaseButton-secondary"] {
 background-color: #131c17; color: #edf3ed; border-color: #425738;
 border-radius: 24px;
}
[data-testid="stBaseButton-secondary"]:hover {border-color: #b8ed71; color: #b8ed71;}
</style>
"""
if st.session_state.light_theme:
    # Longest values first prevents replacing a prefix inside another color.
    for dark, light in sorted(LIGHT_COLORS.items(), key=lambda item: -len(item[0])):
        css = css.replace(dark, light)
css = css.replace("THEME_SCHEME", "light" if st.session_state.light_theme else "dark")
st.markdown(css, unsafe_allow_html=True)

st.markdown("""
<div class="hero">
 <div><div class="eyebrow">Market Observatory / 01</div>
 <h1>Coris Bank<span class="brand-dot">.</span> Analytics</h1>
 <p class="author">Par Manda Surel</p>
 <p>Comprendre le cours, mesurer le risque, préparer la prévision.</p></div>
 <div class="ticker">CORIS BANK &nbsp; / &nbsp; BRVM</div>
</div>
""", unsafe_allow_html=True)


dark = not st.session_state.light_theme
green, red, gold = (theme_color(value) for value in ("#b8ed71", "#ee9c94", "#f2e8c9"))
try:
    history, quality = load_data()
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f'Impossible de lire les données : {error}')
    st.stop()
if history.empty:
    st.warning('Le fichier ne contient aucun cours exploitable.')
    st.stop()
with st.sidebar:
    st.markdown('### Explorer le marché')
    st.caption('Ajustez la période et les courbes de tendance.')
    start = st.date_input('Date de début', history.index.min().date(), min_value=history.index.min().date(), max_value=history.index.max().date())
    end = st.date_input('Date de fin (incluse)', history.index.max().date(), min_value=history.index.min().date(), max_value=history.index.max().date())
    st.divider()
    st.markdown('**Indicateurs techniques**')
    windows = [n for n in (20, 50, 200) if st.toggle(f'Moyenne mobile · {n} observations', n in (20, 50))]
    with st.expander('Convention de calcul'):
        sessions = st.number_input('Séances par an', min_value=1, max_value=366, value=252, help='Convention d’annualisation modifiable ; calendrier BRVM non vérifié.')
    st.caption('Source : data/coris-bank.csv · cours fournis, ajustements non documentés.')
if start > end:
    st.warning('La date de début doit précéder la date de fin.')
    st.stop()
logger.info("Filtres : début={}, fin={}, annualisation={}", start, end, sessions)
frame, metrics = analyze(history, start, end, sessions)
if len(frame) < 2:
    st.warning('Sélectionnez au moins deux observations valides.')
    st.stop()
st.caption(f'{start:%d/%m/%Y} → {end:%d/%m/%Y} · {len(frame)} observations valides · dernière observation : {frame.index[-1]:%d/%m/%Y}')
if quality['excluded']:
    st.info(f"Qualité des données : {quality['excluded']} ligne(s) sans date ou cours positif exclue(s), sur {quality['rows']}. Aucun cours manquant n’est interpolé.")
def fmt(value, suffix=' %', signed=False):
    if not math.isfinite(value):
        return '—'
    return (f'{value:+.1f}' if signed else f'{value:.1f}') + suffix


def chart(fig, title, ytitle, height=370, subtitle="", legend=False):
    fig.update_layout(
        template="plotly_white" if st.session_state.light_theme else "plotly_dark",
        paper_bgcolor=theme_color("#131c17"), plot_bgcolor=theme_color("#131c17"),
        title=dict(text=f"{title}<br><sup>{subtitle}</sup>", x=0.06, y=0.92,
                   font=dict(size=17, color=theme_color("#edf3ed"))),
        height=height, margin=dict(l=55, r=25, t=90, b=55),
        font=dict(family="Arial, sans-serif", size=11, color=theme_color("#9db0a2")),
        hovermode="x unified", hoverlabel=dict(bgcolor=theme_color("#24352a"), font_color=theme_color("#edf3ed")),
        showlegend=legend, legend=dict(orientation="h", y=-0.18, x=0),
    )
    if ytitle is not None:
        fig.update_layout(yaxis_title=ytitle)
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=theme_color("#25342b"), zerolinecolor=theme_color("#415447"), automargin=True)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, theme=None)



overview, details, forecast_tab, ml_tab = st.tabs(['Vue investisseur', 'Analyse détaillée', 'Prévision', 'Machine learning'])

with overview:
    st.markdown('<div class="section-label">01 / Les repères essentiels</div>', unsafe_allow_html=True)
    cols = st.columns(5)
    cols[0].metric('Dernier cours · FCFA', f"{metrics['last']:,.0f}", f"{metrics['change']:+.2f} % · dernière variation", help=f"Observation du {frame.index[-1]:%d/%m/%Y}, comparée au cours valide précédent de la sélection.")
    cols[1].metric('Depuis janvier', fmt(metrics['ytd'], signed=True), help='Variation depuis le dernier cours disponible de l’année précédente jusqu’à la dernière observation sélectionnée. Indépendante du filtre de début. Dividendes exclus.')
    cols[2].metric('Sur la période', fmt(metrics['performance'], signed=True), help='Variation du cours entre les deux extrémités de la sélection, hors dividendes et frais.')
    cols[3].metric('Sous le sommet', fmt(metrics['current_drawdown']), help='Écart du dernier cours au plus haut de la période sélectionnée. Ce sommet peut être différent du plus haut historique.')
    cols[4].metric('Pire repli', fmt(metrics['drawdown']), help='Plus forte baisse depuis un sommet déjà atteint dans la sélection.')
    if metrics['ytd_reference'] is None:
        st.caption('Depuis janvier : indisponible, faute de cours de référence de l’année précédente. Aucune performance partielle n’est présentée comme annuelle.')
    else:
        st.caption(f"Depuis janvier : référence au {metrics['ytd_reference']:%d/%m/%Y}. Performances du cours, hors dividendes et frais.")

    st.markdown('<div class="section-label">02 / Le cours et les échanges, sur les mêmes dates</div>', unsafe_allow_html=True)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.73, 0.27])
    fig.add_trace(go.Scatter(x=frame.index, y=frame[PRICE], name='Coris Bank', line=dict(color=green, width=2.5)), row=1, col=1)
    for window, color in ((20, gold), (50, theme_color('#7ea8b6')), (200, '#a586bd')):
        if window in windows:
            fig.add_trace(go.Scatter(x=frame.index, y=frame[f'MA{window}'], name=f'MM {window}', line=dict(color=color, width=1.3, dash='dot')), row=1, col=1)
    fig.add_trace(go.Bar(x=frame.index, y=frame['Volume'], name='Volume', marker_color=theme_color('#91bfa6'), opacity=0.7), row=2, col=1)
    fig.add_trace(go.Scatter(x=frame.index, y=frame['VolumeMA20'], name='Volume moyen · 20 obs.', line=dict(color=gold, width=1.5)), row=2, col=1)
    fig.update_yaxes(title_text='Volume fourni', row=2, col=1)
    fig.update_yaxes(title_text='FCFA', row=1, col=1)
    chart(fig, 'La trajectoire Coris Bank', None, height=530, subtitle='Cours en FCFA · activité alignée sous le cours', legend=True)
    st.caption('En haut : cours et tendances. En bas : volumes observés. Les moyennes utilisent aussi l’historique antérieur au filtre ; elles apparaissent une fois leur fenêtre complète.')

    st.markdown('<div class="section-label">03 / Les horizons de performance et l’évolution du risque</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap='medium')
    with left:
        horizons = metrics['horizons']
        valid = horizons.dropna(subset=['Performance'])
        if valid.empty:
            st.info('Historique insuffisant pour calculer une performance à 1, 3 ou 6 mois.')
        else:
            fig = go.Figure(go.Bar(x=valid['Performance'], y=valid.index, orientation='h',
                marker_color=[green if value >= 0 else red for value in valid['Performance']],
                customdata=[[date.strftime('%d/%m/%Y')] for date in valid['Reference']],
                text=[f'{value:+.1f} %' for value in valid['Performance']], textposition='auto',
                hovertemplate='%{y} : %{x:+.2f} %<br>Référence : %{customdata[0]}<extra></extra>'))
            fig.update_yaxes(autorange='reversed')
            fig.update_xaxes(title_text='Performance du cours (%)')
            chart(fig, 'La progression selon l’horizon', None, subtitle=f'À la date du {frame.index[-1]:%d/%m/%Y} · hors dividendes')
        missing = horizons.index[horizons['Performance'].isna()].tolist()
        st.caption('Horizons calendaires calculés jusqu’à la dernière observation, avec l’historique avant le filtre de début. Référence : dernier cours à ou avant la date cible, au plus 7 jours avant.')
        if missing:
            st.caption('Horizon(s) indisponible(s) : ' + ', '.join(missing) + '.')
    with right:
        volatility = frame['Volatility20'].dropna()
        if volatility.empty:
            st.info('Il faut 21 cours historiques pour calculer la première volatilité glissante.')
        else:
            fig = go.Figure(go.Scatter(x=volatility.index, y=volatility, line=dict(color=gold, width=2),
                hovertemplate='%{x|%d/%m/%Y}<br>%{y:.1f} % annualisés<extra></extra>'))
            chart(fig, 'Le risque augmente-t-il ?', 'Volatilité (%)', subtitle='Écart-type glissant sur 20 variations · annualisé')
        st.caption(f'Chaque point utilise uniquement les 20 variations précédentes et courante, annualisées sur {sessions} observations. Une hausse indique davantage de fluctuations, sans prévoir le sens du cours.')

    st.markdown('<div class="section-label">04 / La performance et le risque de baisse</div>', unsafe_allow_html=True)
    left, right = st.columns(2, gap='medium')
    with left:
        monthly = frame[PRICE].resample('ME').last().pct_change(fill_method=None).dropna() * 100
        if monthly.empty:
            st.info('La performance mensuelle nécessite des cours sur deux mois consécutifs.')
        else:
            fig = go.Figure(go.Bar(x=monthly.index, y=monthly, marker_color=[green if value >= 0 else red for value in monthly], hovertemplate='%{x|%m/%Y}<br>%{y:+.2f} %<extra></extra>'))
            chart(fig, 'Quels mois ont porté la performance ?', 'Variation (%)', subtitle='Variation entre les derniers cours disponibles de deux mois consécutifs')
        st.caption('Premier mois sans rendement affiché. Le dernier mois peut être partiel ; les barres sont datées à la fin du mois calendaire.')
    with right:
        fig = go.Figure(go.Scatter(x=frame.index, y=frame['Drawdown'], fill='tozeroy', line=dict(color=red, width=1.6), fillcolor='rgba(179,77,72,0.12)' if not dark else 'rgba(238,156,148,0.12)', hovertemplate='%{x|%d/%m/%Y}<br>%{y:.2f} %<extra></extra>'))
        chart(fig, 'Baisse depuis le dernier sommet', 'Repli (%)', subtitle='0 % = sommet atteint · sous zéro = cours sous un sommet précédent')
        st.caption(f"Dernier plus haut de la sélection : {metrics['peak_date']:%d/%m/%Y}, il y a {metrics['days_since_peak']} jours calendaires à la dernière observation. Repli actuel : {metrics['current_drawdown']:.1f} %.")
        current, longest = st.columns(2)
        current.metric('Baisse en cours', f"{metrics['current_underwater_days']} jours", help='Jours calendaires depuis le dernier sommet égalé de la sélection. Zéro si le cours a retrouvé son sommet.')
        longest.metric('Plus longue baisse', f"{metrics['longest_underwater_days']} jours", help='Durée maximale du sommet à sa récupération ou à la fin de la sélection si l’épisode reste en cours. Bornée par l’historique sélectionné.')


    st.markdown('<div class="section-label">05 / Risque récent et activité</div>', unsafe_allow_html=True)
    risk, activity, volume = st.columns(3)
    risk.metric('Volatilité récente · annualisée', fmt(metrics['recent_volatility']), help=f'Écart-type des 20 dernières variations disponibles jusqu’à la date de fin × √{sessions}. Utilise l’historique avant le filtre de début ; nécessite 21 cours.')
    activity.metric('Activité récente / précédente', fmt(metrics['volume_ratio'], ' ×'), help='Volume médian des 20 dernières observations divisé par celui des 20 précédentes. Deux fenêtres complètes sans volume manquant sont nécessaires. Un ratio supérieur à 1 indique davantage de volume, pas une garantie de liquidité.')
    volume.metric('Volume médian · 20 dernières obs.', fmt(metrics['recent_volume_median'], ''), help='Médiane des 20 dernières observations à la date de fin. Unité de volume à confirmer auprès de la source.')
    st.caption('Les indicateurs récents se terminent à la dernière observation sélectionnée et utilisent l’historique disponible. Volumes : unité non documentée ; ni carnet d’ordres ni écart acheteur-vendeur disponibles.')
    st.write(f"Sur la période, le cours passe de **{frame[PRICE].iloc[0]:,.0f}** à **{metrics['last']:,.0f} FCFA** (**{metrics['performance']:+.1f} %**). Il termine **{abs(metrics['current_drawdown']):.1f} %** sous le sommet de la sélection, après un repli maximal de **{abs(metrics['drawdown']):.1f} %**.")
    st.caption('Lecture du cours fourni : dividendes, frais et opérations sur titres non intégrés. La comparaison au marché et la valorisation nécessitent un indice BRVM comparable et les données financières de Coris Bank.')

with details:
    st.markdown('<div class="section-label">Distribution et mesures sur la période</div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 1], gap='medium')
    with left:
        fig = go.Figure(go.Histogram(x=frame['Return'].dropna() * 100, nbinsx=30, marker_color=theme_color('#91bfa6')))
        fig.update_xaxes(title_text='Variation (%)')
        chart(fig, 'Comment se répartissent les variations ?', 'Observations', subtitle='Rendements entre cours valides consécutifs')
    with right:
        st.metric('Volatilité sur la période · annualisée', fmt(metrics['volatility']), help=f'Écart-type échantillonnal des variations × √{sessions}. Indisponible avec moins de deux variations.')
        st.metric('Variations nulles', fmt(metrics['unchanged']), help='Cours identique au précédent ; ne prouve pas une absence de transaction.')
        st.caption('Les cours valides consécutifs peuvent être séparés par plusieurs jours. Aucun cours absent n’est interpolé. L’annualisation est une convention, pas une prévision du risque.')

    st.markdown('<div class="section-label">Les épisodes extrêmes et la position du cours</div>', unsafe_allow_html=True)
    best, worst, position = st.columns(3)
    best.metric('Meilleure variation', fmt(metrics['best_return'], signed=True), help=f"Entre deux observations valides, terminant le {metrics['best_date']:%d/%m/%Y}.")
    best.caption(f"Date : {metrics['best_date']:%d/%m/%Y}")
    worst.metric('Pire variation', fmt(metrics['worst_return'], signed=True), help=f"Entre deux observations valides, terminant le {metrics['worst_date']:%d/%m/%Y}.")
    worst.caption(f"Date : {metrics['worst_date']:%d/%m/%Y}")
    position.metric('Position dans l’intervalle récent', fmt(metrics['range_position']), help='(Dernier cours − plus bas) / (plus haut − plus bas), sur les 6 derniers mois calendaires disponibles. 0 % = plus bas ; 100 % = plus haut. Indisponible si le cours est constant.')
    position.caption(f"{metrics['range_low']:,.0f} → {metrics['range_high']:,.0f} FCFA · du {metrics['range_start']:%d/%m/%Y} au {frame.index[-1]:%d/%m/%Y}")
    st.caption('Les variations extrêmes sont observées, parfois sur plusieurs jours en cas de cours manquant. L’intervalle utilise au maximum 6 mois et peut être partiel. Aucun de ces repères ne constitue un signal d’achat ou de vente.')
    with st.expander('Dates de référence des performances'):
        references = metrics['horizons'].rename(columns={'Target': 'Date cible', 'Reference': 'Cours de référence daté', 'Performance': 'Performance (%)'})
        st.dataframe(references, width='stretch')
    with st.expander('Historique des épisodes de baisse'):
        episodes = metrics['episodes']
        if episodes.empty:
            st.write('Aucune baisse sous un sommet observée dans la sélection.')
        else:
            st.dataframe(episodes.rename(columns={'Peak': 'Sommet', 'Trough': 'Creux', 'End': 'Récupération ou fin', 'Drawdown': 'Repli minimal (%)', 'Days': 'Durée (jours calendaires)', 'Status': 'Statut'}), hide_index=True, width='stretch')
        st.caption('Un épisode commence au dernier sommet égalé et se termine quand ce niveau est retrouvé ou dépassé. La durée inclut les jours sans cotation. Les baisses antérieures à la sélection sont inconnues.')
    with st.expander('Données nécessaires pour compléter l’analyse investisseur'):
        st.dataframe(pd.DataFrame([
            {'Analyse': 'Performance face au marché', 'Données manquantes': 'Historique daté d’un indice BRVM de prix comparable, sur les mêmes dates.'},
            {'Analyse': 'Rendement total et dividendes', 'Données manquantes': 'Dividendes par action, dates de détachement et opérations sur titres.'},
            {'Analyse': 'Valorisation et santé de la banque', 'Données manquantes': 'Bénéfice par action, capitaux propres par action, ROE, qualité des crédits et solvabilité datés.'},
            {'Analyse': 'Liquidité et coût d’exécution', 'Données manquantes': 'Valeurs échangées, nombre de transactions, carnet d’ordres et unité des volumes confirmée.'},
        ]), hide_index=True, width='stretch')
        st.caption('Ces données ne figurent pas dans le CSV actuel. Aucun ratio fondamental, rendement total ou indice de comparaison n’est estimé à partir des seuls cours.')

with forecast_tab:
    st.markdown('<div class="section-label">Une référence pour les futurs modèles</div>', unsafe_allow_html=True)
    backtest, scores = naive_backtest(frame)
    if scores:
        left, right = st.columns([1.2, 1], gap="medium")
        with left:
            fig = go.Figure()
            fig.add_scatter(x=backtest.index, y=backtest['Actual'], name='Cours observé', line=dict(color=green, width=2.5))
            fig.add_scatter(x=backtest.index, y=backtest['Prediction'], name='Dernier cours connu', line=dict(color=theme_color('#8ea99a'), dash='dot'))
            chart(fig, 'La référence à battre', 'FCFA', subtitle='Prévision naïve · une observation à l’avance', legend=True)
        with right:
            st.markdown('#### Quelle précision sans modèle complexe ?')
            st.caption(f"Évaluation chronologique : {len(backtest)} observations finales, soit environ 20 % de la sélection. À chaque étape, seul le cours précédent est utilisé.")
            ma, rm = st.columns(2)
            ma.metric('MAE · FCFA', f"{scores['mae']:,.1f}", help='Moyenne des erreurs absolues : écart moyen entre prévision et cours observé.')
            rm.metric('RMSE · FCFA', f"{scores['rmse']:,.1f}", help='Racine de l’erreur quadratique moyenne : pénalise davantage les grandes erreurs.')
            st.caption('Référence historique à un pas, actualisée après chaque observation. Aucun modèle appris ni prévision de cours futurs. Les futurs modèles devront être évalués sur les mêmes dates et au même horizon.')
    else:
        st.info('Au moins 10 observations sont nécessaires pour afficher cette première évaluation chronologique.')


with ml_tab:
    from brvm_forecasting.visualization.dashboard import render_machine_learning
    render_machine_learning(frame[PRICE], chart, theme_color)


with st.expander('Données, méthode et limites'):
    st.write(f"Fichier : {quality['rows']} lignes ; {quality['excluded']} exclue(s) ; {quality['missing_volume']} volume(s) absent(s) ou invalide(s) parmi les cours conservés. Colonnes vides ignorées. Dates dupliquées bloquantes.")
    st.write('Rendement = cours / cours précédent − 1. Aucun remplissage des dates ou des cours. Les observations absentes ne sont pas assimilées à des séances sans variation. Annualisation indicative selon la convention choisie.')
    st.write('Les cours ne sont pas identifiés comme ajustés. Un split, un dividende ou une erreur de saisie peut modifier l’interprétation. La provenance et l’unité des volumes restent à documenter. Une référence naïve est évaluée historiquement ; aucun cours futur n’est estimé.')
    st.dataframe(frame.rename_axis('Date'), width="stretch")
    st.download_button('Télécharger la sélection (CSV)', frame.to_csv(sep=';').encode('utf-8-sig'), 'coris-bank-analyse.csv', 'text/csv')
st.markdown(f"""<div class="footer"><span>BRVM / MARKET OBSERVATORY</span><span>Coris Bank · Dernière observation : {frame.index[-1]:%d/%m/%Y} · FCFA · Historique local</span></div>""", unsafe_allow_html=True)
