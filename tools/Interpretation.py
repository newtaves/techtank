INTERPRETATIONS = {
    "Log Return": {
        "stable": "Log returns tightly clustered around zero → stable prices, no strong trend.",
        "volatile": "Large dispersion in log returns → elevated short-term uncertainty and risk."
    },
    "Support": {
        "near": "Price close to support → potential bounce or seller exhaustion.",
        "broken": "Price broken below support → bearish breakdown likely.",
        "neutral": "Price well above support → no immediate downside pressure."
    },
    "Resistance": {
        "near": "Price near resistance → possible rejection or profit-taking.",
        "broken": "Price broken above resistance → bullish continuation signal.",
        "neutral": "Price below resistance → no breakout yet."
    },
    "Rolling Extreme": {
        "new_high": "New rolling high → strong bullish momentum / breakout.",
        "new_low": "New rolling low → bearish pressure / downside risk.",
        "neutral": "Within recent range → consolidation."
    },
    "Volatility": {
        "low": "Low volatility → calm and stable market.",
        "high": "High volatility → increased risk and choppy price action.",
        "clustered": "Volatility clustering → risk appears in regimes, not randomly."
    },
    "Volatility Ratio": {
        "expanding": "Volatility expanding → rising risk, possible regime shift.",
        "contracting": "Volatility contracting → calming down after stress period.",
        "neutral": "Volatility stable → no major change in market regime."
    },
    "MAD": {  # Moving Average Distance
        "trend_strong": "Price far from moving average → strong directional trend.",
        "trend_weak": "Price close to moving average → weak trend / ranging."
    },
    "MA Slope": {
        "uptrend": "Positive slope → sustained uptrend.",
        "downtrend": "Negative slope → sustained downtrend.",
        "flat": "Flat slope → sideways market or trend exhaustion."
    },
}


def interpret_log_return(series):
    if series is None or len(series) < 5:
        return None, None
    std = series.std()
    mean = series.mean()
    key = "volatile" if std > abs(mean) * 3 else "stable"
    return key, INTERPRETATIONS["Log Return"].get(key)


def interpret_support(level, price, threshold=0.01):
    if level is None or price is None or price <= 0:
        return None, None
    dist = abs(price - level) / price
    if dist < threshold:
        key = "near"
    elif price < level:
        key = "broken"
    else:
        key = "neutral"
    return key, INTERPRETATIONS["Support"].get(key)


def interpret_resistance(level, price, threshold=0.01):
    if level is None or price is None or price <= 0:
        return None, None
    dist = abs(level - price) / price
    if dist < threshold:
        key = "near"
    elif price > level:
        key = "broken"
    else:
        key = "neutral"
    return key, INTERPRETATIONS["Resistance"].get(key)


def interpret_rolling_extreme(series):
    if series is None or len(series) < 2:
        return None, None
    latest = series.iloc[-1]
    if latest >= series.max():
        key = "new_high"
    elif latest <= series.min():
        key = "new_low"
    else:
        key = "neutral"
    return key, INTERPRETATIONS["Rolling Extreme"].get(key)


def interpret_volatility(vol_series):
    if vol_series is None or len(vol_series) < 10:
        return None, None
    latest = vol_series.iloc[-1]
    mean_vol = vol_series.mean()
    autocorr = vol_series.autocorr(lag=1) if len(vol_series) >= 3 else 0
    if latest > 2 * mean_vol:
        key = "high"
    elif autocorr > 0.5:
        key = "clustered"
    else:
        key = "low"
    return key, INTERPRETATIONS["Volatility"].get(key)


def interpret_vol_ratio(series):
    if series is None or len(series) == 0:
        return None, None
    latest = series.iloc[-1]
    if latest > 1.5:
        key = "expanding"
    elif latest < 0.7:
        key = "contracting"
    else:
        key = "neutral"
    return key, INTERPRETATIONS["Volatility Ratio"].get(key)


def interpret_mad(series):
    if series is None or len(series) == 0:
        return None, None
    latest_abs = abs(series.iloc[-1])
    std = series.std()
    key = "trend_strong" if latest_abs > std else "trend_weak"
    return key, INTERPRETATIONS["MAD"].get(key)


def interpret_ma_slope(series):
    if series is None or len(series) == 0:
        return None, None
    latest = series.iloc[-1]
    if latest > 0:
        key = "uptrend"
    elif latest < 0:
        key = "downtrend"
    else:
        key = "flat"
    return key, INTERPRETATIONS["MA Slope"].get(key)