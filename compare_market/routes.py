from flask import Blueprint, render_template, request, jsonify
import yfinance as yf
import pandas as pd
from tools.market import get_market_data, options_map, period_options

compare_market_bp = Blueprint(
    "compare_market",
    __name__,
    url_prefix="/compare-market"
)

@compare_market_bp.route("/", methods=["GET", "POST"])
def compare_market():
    if request.method == "POST":
        try:
            data = request.json
            
            # Helper to fetch and process returns
            def fetch_processed(m_cat, m_name, p_label):
                ticker = options_map[m_cat][m_name]
                df = get_market_data(ticker, period=period_options[p_label])
                
                # Calculate % Cumulative Return
                # (Price / First Price - 1) * 100
                first_price = df['Close'].iloc[0]
                returns = ((df['Close'] / first_price) - 1) * 100
                
                return {
                    "dates": df.index.strftime('%Y-%m-%d').tolist(),
                    "prices": df['Close'].tolist(),
                    "returns": returns.tolist(),
                    "name": m_name,
                    "currency": yf.Ticker(ticker).info.get('currency', 'USD')
                }

            m1_data = fetch_processed(data['cat1'], data['mkt1'], data['per1'])
            m2_data = fetch_processed(data['cat2'], data['mkt2'], data['per2'])

            return jsonify({"success": True, "m1": m1_data, "m2": m2_data})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)})

    return render_template("compare_market.html", options=options_map, periods=period_options)