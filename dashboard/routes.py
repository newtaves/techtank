from flask import Blueprint, render_template, request, jsonify
import yfinance as yf
import numpy as np
import pandas as pd
from datetime import datetime

from tools.market import options_map, period_options, ticker_currency
from tools.metrics import log_ret, support_n_resistance, rolling_etx, MAS, MAD, vol, vol_ratio
from tools.lstm_model import fullmodel_ohlc
from tools.pattern_model import predict_pattern
from tools.Interpretation import (
    interpret_log_return,
    interpret_support,
    interpret_resistance,
    interpret_rolling_extreme,
    interpret_volatility,
    interpret_vol_ratio,
    interpret_mad,
    interpret_ma_slope,
)


dashboard_market_bp = Blueprint(
    "dashboard_market",
    __name__,
    url_prefix="/dashboard-market"
)


def safe_round(value, decimals=4, default=None):
    """
    Safely round a value (scalar, Series, array, etc.) while handling NaN/inf.
    Returns default (usually None) on failure/invalid.
    """
    if value is None:
        return default

    # Extract scalar from Series / array-like
    if isinstance(value, pd.Series):
        if value.empty:
            return default
        value = value.iloc[-1]
    elif isinstance(value, (np.ndarray, list)) and len(value) > 0:
        value = value[-1]

    try:
        value = float(value)
        if np.isnan(value) or np.isinf(value):
            return default
        return round(value, decimals)
    except (TypeError, ValueError):
        return default


@dashboard_market_bp.route("/")
def dashboard_market():
    return render_template(
        'dashboard.html',
        options_map=options_map,
        period_options=period_options,
        ticker_currency=ticker_currency,
    )


@dashboard_market_bp.route('/get_market_data', methods=['POST'])
def get_market_data():
    if not request.is_json:
        return jsonify({"status": "error", "message": "Expected JSON"}), 415

    data = request.get_json()
    if not data:
        return jsonify({"status": "error", "message": "No data received"}), 400

    region = data.get('Region')
    ticker_symbol = data.get('market')          # e.g. "^NSEI"
    period = data.get('period')                 # chart period
    market_name = data.get('market_name')       # display name e.g. "NIFTY 50"
    currency_symbol = ticker_currency.get(ticker_symbol, "")

    if not ticker_symbol or not market_name or market_name not in options_map.get(region, {}):
        return jsonify({"status": "error", "message": "Invalid market/index selected"}), 400

    try:
        PROBLEMATIC_INDICES = {"^IPSA", "^JALSH", "^CASE30"}
        ticker = yf.Ticker(ticker_symbol)

        # Use history for consistency (indices often have incomplete .info)
        if ticker_symbol in PROBLEMATIC_INDICES:
            # Use download() — ignores broken metadata
            hist = yf.download(
                ticker_symbol,
                period=hist_period,
                interval="1d",
                auto_adjust=True,
                progress=False
            )
            print(len(hist))
        else:
            hist_period = period if period in ['1d', '5d', '1mo', '3mo', '6mo', '1y', 'max'] else '1mo'
            hist = ticker.history(period=hist_period, interval="1d")
            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)

        if hist.empty:
            return jsonify({"status": "error", "message": "No historical data available"}), 503

        # Latest and previous candle
        current = hist.iloc[-1]
        previous = hist.iloc[-2] if len(hist) > 1 else current

        change = current['Close'] - previous['Close']
        change_pct = (change / previous['Close']) * 100 if previous['Close'] != 0 else 0

        # Core metrics
        metrics = {
            "market_name": market_name or ticker_symbol,
            "symbol": ticker_symbol,
            "current_price": round(current['Close'], 2),
            "change": round(change, 2),
            "change_percent": round(change_pct, 2),
            "open": round(current['Open'], 2),
            "high": round(current['High'], 2),
            "low": round(current['Low'], 2),
            "previous_close": round(previous['Close'], 2),
            "volume": int(current.get('Volume', 0)),
            "timestamp": current.name.strftime("%Y-%m-%d %H:%M IST") if hasattr(current.name, 'strftime') else str(current.name),
        }

        # Try to enrich from .info (some fields may not exist for indices)
        info = ticker.info or {}
        metrics.update({
            "fifty_two_week_high": safe_round(info.get('fiftyTwoWeekHigh'), decimals=2),
            "fifty_two_week_low": safe_round(info.get('fiftyTwoWeekLow'), decimals=2),
            "trailing_pe": safe_round(info.get('trailingPE'), decimals=2),
            "market_cap": info.get('marketCap'),
        })

        # Multi-period returns
        returns = {}
        periods = ["1d", "5d", "1mo", "3mo", "6mo", "1y", "5y", "max"]
        for p in periods:
            try:
                if p == "1d":
                    h = ticker.history(period="2d", interval="1d")
                else:
                    h = ticker.history(period=p, interval="1d")
                h = h.dropna(subset=["Close"])
                if len(h) >= 2:
                    start_price = h["Close"].iloc[0]
                    end_price = h["Close"].iloc[-1]
                    ret = (end_price / start_price - 1) * 100
                    returns[p] = round(ret, 2) if not (np.isnan(ret) or np.isinf(ret)) else None
                else:
                    returns[p] = None
            except:
                returns[p] = None

        metrics["returns"] = returns

        # Advanced metrics (with safe handling)
        closes = hist['Close']

        # Log return — last value only
        log_series = log_ret(closes)
        metrics['log_return'] = safe_round(log_series, decimals=4, default=None)

        # Support / Resistance
        snr = support_n_resistance(closes)
        if isinstance(snr, dict):
            metrics['support'] = safe_round(snr.get('support'), decimals=2)
            metrics['resistance'] = safe_round(snr.get('resistance'), decimals=2)
        elif isinstance(snr, (list, tuple)) and len(snr) >= 2:
            metrics['support'] = safe_round(snr[0], decimals=2)
            metrics['resistance'] = safe_round(snr[1], decimals=2)
        else:
            metrics['support'] = metrics['resistance'] = None

        metrics['rolling_etx'] = safe_round(rolling_etx(closes), decimals=4, default=None)
        metrics['ma_slope']   = safe_round(MAS(closes), decimals=4, default=None)
        metrics['mad']        = safe_round(MAD(closes), decimals=6, default=None)
        metrics['vol']        = safe_round(vol(closes), decimals=4, default=None)
        metrics['vol_ratio']  = safe_round(vol_ratio(closes), decimals=2, default=None)

        # Final safety net: replace any remaining NaN/inf with None
        for key, value in list(metrics.items()):
            if isinstance(value, (int, float, np.floating)) and (np.isnan(value) or np.isinf(value)):
                metrics[key] = None

        interpretations = {}

        # Log Return
        key, text = interpret_log_return(log_series)
        interpretations["log_return"] = {"key": key, "text": text}

        # Support
        key, text = interpret_support(metrics.get("support"), metrics.get("current_price"))
        interpretations["support"] = {"key": key, "text": text}

        # Resistance
        key, text = interpret_resistance(metrics.get("resistance"), metrics.get("current_price"))
        interpretations["resistance"] = {"key": key, "text": text}

        # Rolling Extreme
        rolling_series = rolling_etx(closes)
        key, text = interpret_rolling_extreme(rolling_series if isinstance(rolling_series, pd.Series) else None)
        interpretations["rolling_extreme"] = {"key": key, "text": text}

        # Volatility
        vol_series = vol(closes)
        key, text = interpret_volatility(vol_series if isinstance(vol_series, pd.Series) else None)
        interpretations["volatility"] = {"key": key, "text": text}

        # Volatility Ratio
        vr_series = vol_ratio(closes)
        key, text = interpret_vol_ratio(vr_series if isinstance(vr_series, pd.Series) else None)
        interpretations["vol_ratio"] = {"key": key, "text": text}

        # MAD
        mad_series = MAD(closes)
        key, text = interpret_mad(mad_series if isinstance(mad_series, pd.Series) else None)
        interpretations["mad"] = {"key": key, "text": text}

        # MA Slope
        mas_series = MAS(closes)
        key, text = interpret_ma_slope(mas_series if isinstance(mas_series, pd.Series) else None)
        interpretations["ma_slope"] = {"key": key, "text": text}

        metrics["interpretations"] = interpretations

        # Chart data (last 100 candles)
        chart_data = hist.tail(100).reset_index().to_dict(orient="records")
        for row in chart_data:
            row['Date'] = row['Date'].strftime("%Y-%m-%d")

        try:
            # Fetch longer history suitable for training (2 years daily)
            predict_data = ticker.history(period="2y", interval="1d")

            if not predict_data.empty and len(predict_data) >= 30:  # minimum reasonable length
                original_ohlc, future_df = fullmodel_ohlc(
                    predict_data,
                    n_days=10,
                    window_size=10
                )

            # Prepare future chart data (same format as historical chart_data)
                future_chart_data = future_df.reset_index().rename(
                    columns={'index': 'Date'}
                ).to_dict(orient="records")

                for row in future_chart_data:
                    row['Date'] = row['Date'].strftime("%Y-%m-%d")
                    # Ensure all OHLC keys exist and are floats
                    for col in ['Open', 'High', 'Low', 'Close']:
                        row[col] = float(row.get(col, row.get('Close', 0)))

                model_predictions = future_chart_data  # we'll send this
            else:
                model_predictions = []
        except Exception as e:
            print("LSTM forecast failed:", str(e))
            model_predictions = []

        # --- Pattern Match Prediction ---
        try:
            pattern_res = predict_pattern(ticker_symbol, k=5)
            if pattern_res:
                avg_pred = pattern_res['average_prediction']
                # avg_pred is OHLC relative to current price (factors)
                # But looking at pattern_model.py:177: pred_ohlc = current_price * future_pct
                # Actually predict_pattern calls predict_ticker, which calls predict.
                # predict returns pred_ohlc = current_price * future_pct.
                # Wait, pattern_model.py:113-114 says outputs are rel_out (out / ref).
                # pattern_model.py:177 says pred_ohlc = current_price * future_pct.
                # So the values in average_prediction ARE absolute prices.

                pattern_chart_data = []
                # Generate future dates for pattern prediction (1 to 30 days ahead)
                last_date = hist.index[-1]
                for i in range(len(avg_pred)):
                    # Simple business day logic
                    last_date += pd.Timedelta(days=1)
                    while last_date.weekday() > 4:
                        last_date += pd.Timedelta(days=1)
                    
                    pattern_chart_data.append({
                        "Date": last_date.strftime("%Y-%m-%d"),
                        "Open": float(avg_pred[i][0]),
                        "High": float(avg_pred[i][1]),
                        "Low": float(avg_pred[i][2]),
                        "Close": float(avg_pred[i][3])
                    })
                
                pattern_prediction = {
                    "chart_data": pattern_chart_data,
                    "debug_info": pattern_res['debug_info']
                }
            else:
                pattern_prediction = None
        except Exception as e:
            print("Pattern prediction failed:", str(e))
            pattern_prediction = None

        print("everything is done, preparing response...")

        # ── Final response ──────────────────────────────────────
        response = {
            "status": "success",
            "metrics": metrics,
            "interpretations": interpretations,  # ← ADD THIS
            "chart_data": chart_data,
            "future_chart_data": model_predictions,
            "pattern_prediction": pattern_prediction,
            "currency": currency_symbol,
            "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S IST"),
        }


        return jsonify(response)
    except Exception as e:
        print("Error fetching market data:", str(e))
        return jsonify({"status": "error", "message": "Failed to fetch market data"}), 500