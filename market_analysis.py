"""Lecture et calculs indépendants de l'interface Streamlit."""
import math
import pandas as pd

from brvm_forecasting.config.project import load_project_settings
from brvm_forecasting.data.loading import load_data

PRICE = load_project_settings().data.price_column
DATA_PATH = load_project_settings().data.path


def horizon_performance(history, months=(1, 3, 6)):
    """Horizon calendaire, dernier cours à ou avant la cible (tolérance 7 jours)."""
    rows = []
    asof = history.index[-1]
    last = history[PRICE].iloc[-1]
    for month in months:
        target = asof - pd.DateOffset(months=month)
        references = history.loc[:target]
        reference = references.index[-1] if not references.empty else None
        valid = reference is not None and (target - reference).days <= 7
        rows.append({'Horizon': f'{month} mois', 'Target': target,
                     'Reference': reference if valid else pd.NaT,
                     'Performance': (last / references[PRICE].iloc[-1] - 1) * 100 if valid else float('nan')})
    return pd.DataFrame(rows).set_index('Horizon')


def drawdown_episodes(prices):
    """Épisodes de baisse du dernier sommet égalé jusqu'à récupération ou fin."""
    columns = ['Peak', 'Trough', 'End', 'Drawdown', 'Days', 'Status']
    if prices.empty:
        return pd.DataFrame(columns=columns)
    peak_date, peak = prices.index[0], prices.iloc[0]
    trough_date, trough = peak_date, peak
    active = False
    episodes = []
    for date, price in prices.iloc[1:].items():
        if price >= peak:
            if active:
                episodes.append([peak_date, trough_date, date,
                                 (trough / peak - 1) * 100, (date - peak_date).days, 'Récupéré'])
            peak_date, peak = date, price
            trough_date, trough = date, price
            active = False
        else:
            active = True
            if price < trough:
                trough_date, trough = date, price
    if active:
        end = prices.index[-1]
        episodes.append([peak_date, trough_date, end,
                         (trough / peak - 1) * 100, (end - peak_date).days, 'En cours'])
    return pd.DataFrame(episodes, columns=columns)


def analyze(data, start, end, sessions=252):
    # Les moyennes mobiles utilisent l'historique antérieur aux filtres.
    history = data.copy()
    for window in (20, 50, 200):
        history[f'MA{window}'] = history[PRICE].rolling(window).mean()
    history['Volatility20'] = history[PRICE].pct_change(fill_method=None).rolling(20).std() * sessions ** 0.5 * 100
    history['VolumeMA20'] = history['Volume'].rolling(20).mean()
    frame = history.loc[str(start):str(end)].copy()
    frame['Return'] = frame[PRICE].pct_change(fill_method=None)
    frame['Drawdown'] = (frame[PRICE] / frame[PRICE].cummax() - 1) * 100
    returns = frame['Return'].dropna()
    metrics = {}
    if len(frame) >= 2:
        asof = frame.index[-1]
        available = history.loc[:asof]
        previous_year = available.loc[available.index.year == asof.year - 1]
        ytd = (frame[PRICE].iloc[-1] / previous_year[PRICE].iloc[-1] - 1) * 100 if not previous_year.empty else float('nan')
        recent_returns = available[PRICE].pct_change(fill_method=None).dropna().tail(20)
        recent_volatility = recent_returns.std() * sessions ** 0.5 * 100 if len(recent_returns) == 20 else float('nan')
        # Comparer deux fenêtres disjointes ; pas de référence partielle.
        recent_volume = available['Volume'].tail(20)
        previous_volume = available['Volume'].iloc[-40:-20]
        volume_ratio = float('nan')
        if len(recent_volume) == len(previous_volume) == 20 and recent_volume.notna().all() and previous_volume.notna().all() and previous_volume.median() > 0:
            volume_ratio = recent_volume.median() / previous_volume.median()
        peak_date = frame.index[frame[PRICE].eq(frame[PRICE].max())][-1]
        episodes = drawdown_episodes(frame[PRICE])
        current_days = int(episodes.iloc[-1]['Days']) if not episodes.empty and episodes.iloc[-1]['Status'] == 'En cours' else 0
        recent_range = available.loc[asof - pd.DateOffset(months=6):, PRICE]
        low, high = recent_range.min(), recent_range.max()
        metrics = {
            'horizons': horizon_performance(available),
            'episodes': episodes,
            'current_underwater_days': current_days,
            'longest_underwater_days': int(episodes['Days'].max()) if not episodes.empty else 0,
            'best_return': returns.max() * 100,
            'best_date': returns.idxmax(),
            'worst_return': returns.min() * 100,
            'worst_date': returns.idxmin(),
            'range_low': low,
            'range_high': high,
            'range_start': recent_range.index[0],
            'range_position': (frame[PRICE].iloc[-1] - low) / (high - low) * 100 if high > low else float('nan'),
            'ytd': ytd,
            'ytd_reference': previous_year.index[-1] if not previous_year.empty else None,
            'current_drawdown': frame['Drawdown'].iloc[-1],
            'peak_date': peak_date,
            'days_since_peak': (asof - peak_date).days,
            'recent_volatility': recent_volatility,
            'volume_ratio': volume_ratio,
            'recent_volume_median': recent_volume.median() if len(recent_volume) == 20 and recent_volume.notna().all() else float('nan'),
            'last': frame[PRICE].iloc[-1],
            'change': returns.iloc[-1] * 100,
            'performance': (frame[PRICE].iloc[-1] / frame[PRICE].iloc[0] - 1) * 100,
            'volatility': returns.std() * sessions ** 0.5 * 100,
            'drawdown': frame['Drawdown'].min(),
            'unchanged': returns.eq(0).mean() * 100,
        }
    return frame, metrics


def naive_backtest(frame):
    """Évaluation à un pas sur les 20 % finaux, avec historique passé uniquement."""
    if len(frame) < 10:
        return pd.DataFrame(), {}
    size = math.ceil(len(frame) * 0.2)
    result = pd.DataFrame({
        'Actual': frame[PRICE],
        'Prediction': frame[PRICE].shift(1),
    }).iloc[-size:].copy()
    errors = result['Actual'] - result['Prediction']
    return result, {'mae': errors.abs().mean(), 'rmse': (errors.pow(2).mean()) ** 0.5}
