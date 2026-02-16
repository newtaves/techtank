import numpy as np
import pandas as pd

def adaptive_window(n: int, max_window: int, min_window: int = 5) -> int | None:
    """
    Shrinks window to fit available data.
    Returns None if data is too short to be meaningful.
    """
    if n < min_window:
        return None
    return min(max_window, n)

def log_ret(close: pd.Series) -> pd.Series:
    """Daily logarithmic returns"""
    return np.log(close / close.shift(1))


def support_n_resistance(close: pd.Series, window: int = 20) -> tuple[float, float]:
    """
    Simple recent support/resistance levels using rolling min/max.
    Returns the most recent values.
    """
    rolling_max = close.rolling(window=window).max()
    rolling_min = close.rolling(window=window).min()
    
    latest_support = rolling_min.iloc[-1] if not rolling_min.empty else np.nan
    latest_resistance = rolling_max.iloc[-1] if not rolling_max.empty else np.nan
    
    return float(latest_support), float(latest_resistance)


def rolling_etx(close: pd.Series, window: int = 20) -> float:
    """
    Rolling "Extension" or position within recent range.
    (close - recent min) / (recent max - recent min)
    Returns latest value (between 0 and 1 ideally)
    """
    rolling_max = close.rolling(window=window).max()
    rolling_min = close.rolling(window=window).min()
    
    range_width = rolling_max - rolling_min
    position = (close - rolling_min) / (range_width + 1e-10)
    
    return float(position.iloc[-1]) if not position.empty else np.nan


def roc(close: pd.Series, periods: int = 14) -> float:
    """Rate of Change - percentage change over n periods (latest value)"""
    change = close.pct_change(periods=periods)
    return float(change.iloc[-1]) if not change.empty else np.nan


def MAS(close: pd.Series, window: int = 20) -> float:
    """Returns the **latest** moving average slope (difference from previous MA)"""
    if len(close) < window:
        return np.nan
    ma = close.rolling(window=window).mean()
    ma_slope = ma.diff()
    return float(ma_slope.iat[-1]) if len(ma_slope) > 0 and not pd.isna(ma_slope.iat[-1]) else np.nan

def roc(close: pd.Series, periods: int = 14) -> float:
    """Rate of Change - percentage change over n periods (latest value)"""
    change = close.pct_change(periods=periods)
    return float(change.iloc[-1]) if not change.empty else np.nan

def MAD(close: pd.Series, short: int = 20, long: int = 50) -> float | None:
    n = len(close)

    short_w = adaptive_window(n, short, min_window=5)
    long_w  = adaptive_window(n, long,  min_window=10)

    if short_w is None or long_w is None or short_w >= long_w:
        return None

    ma_short = close.rolling(short_w).mean()
    ma_long  = close.rolling(long_w).mean()

    divergence = (ma_short - ma_long) / (ma_long + 1e-10)
    v = divergence.iloc[-1]

    return float(v) if pd.notna(v) and np.isfinite(v) else None



def vol(close: pd.Series, window: int = 20) -> float:
    """
    Rolling volatility (annualized not needed for comparison)
    Standard deviation of daily returns
    """
    returns = close.pct_change()
    volatility = returns.rolling(window=window).std()
    return float(volatility.iloc[-1]) if not volatility.empty else np.nan


def vol_ratio(close: pd.Series, short: int = 20, long: int = 50) -> float | None:
    returns = close.pct_change().dropna()
    n = len(returns)

    if n < 10:
        return None

    # adaptive windows
    long_w = min(long, n)
    short_w = min(short, long_w - 1)

    # enforce minimum meaning
    if short_w < 5 or long_w < 10:
        return None

    vol_short = returns.rolling(short_w).std()
    vol_long  = returns.rolling(long_w).std()

    v = (vol_short / (vol_long + 1e-10)).iloc[-1]

    return float(v) if pd.notna(v) and np.isfinite(v) else None
