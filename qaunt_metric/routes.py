from flask import Blueprint, render_template, request, jsonify
import yfinance as yf
import pandas as pd
import numpy as np
import json
import warnings

# Silence the specific pandas FutureWarning coming from metrics.py
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message="Calling float on a single element Series is deprecated",
)

# Assuming these are correctly implemented in your tools/
from tools.metrics import (
    log_ret, support_n_resistance, rolling_etx, roc, MAS, MAD, vol, vol_ratio
)
#from tools.Interpretation import interpret_metric

quant_metrics_bp = Blueprint(
    "quant_metrics",
    __name__,
    url_prefix="/quant-metrics",
    template_folder="templates"   # adjust if needed
)

@quant_metrics_bp.route("/")
def quant_metrics():
    region = request.args.get('region')
    ticker = request.args.get('market')           # e.g. "^GSPC", "^DJI"
    market_name = request.args.get('market_name', 'Unknown Market')
    period = request.args.get('period', '1y')

    if not ticker:
        return render_template(
            "quant_metrics.html",
            error="No market ticker provided.",
            market_name="Error",
            region=region,
            period=period
        )

    try:
        # ── Download data ───────────────────────────────────────
        data = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if data.empty:
            return render_template(
                "quant_metrics.html",
                error="No data returned from Yahoo Finance.",
                market_name=market_name,
                region=region,
                period=period
            )

        close = data["Close"].dropna()

        if len(close) < 10:
            return render_template(
                "quant_metrics.html",
                error="Insufficient data points.",
                market_name=market_name,
                region=region,
                period=period
            )

        current_price = float(close.iloc[-1])   # explicit conversion (safe)

        # ── Compute metrics ─────────────────────────────────────
        resistance, support = support_n_resistance(close)
        df_metrics = pd.DataFrame({
            "Date": close.index.date,
            "Close": close.values,
            "Log Return": log_ret(close),
            "Support": support,
            "Resistance": resistance,
            "Rolling Extreme": rolling_etx(close),
            "ROC (Daily)": roc(close, 1),
            "ROC (Weekly)": roc(close, 5),
            "ROC (Monthly)": roc(close, 21),
            "Volatility": vol(close),
            "Volatility Ratio": vol_ratio(close),
            "MA Distance": MAD(close),
            "MA Slope": MAS(close),
        }).set_index("Date")

        # Prepare data for line charts (JSON for Plotly)
        chart_data = {}
        for col in df_metrics.columns:
            if col == "Close":
                continue
            series = df_metrics[col].dropna()
            chart_data[col] = {
                "x": series.index.astype(str).tolist(),
                "y": series.round(6).tolist(),
                "name": col
            }

        # Simple interpretations (expand as needed)
        interpretations = {}
        for metric in chart_data.keys():
            series = df_metrics[metric].dropna()
            interp = interpret_metric(
                metric_name=metric,
                series=series,
                price=current_price
            )
            interpretations[metric] = interp

        return render_template(
            "quant_metrics.html",
            market_name=market_name,
            ticker=ticker,
            period=period,
            current_price=round(current_price, 2),
            chart_data_json=json.dumps(chart_data),
            interpretations=interpretations,
            metrics_list=list(chart_data.keys()),
            error=None
        )

    except Exception as e:
        return render_template(
            "quant_metrics.html",
            error=f"Error: {str(e)}",
            market_name=market_name,
            region=region,
            period=period
        )