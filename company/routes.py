from flask import Blueprint, render_template, request, jsonify
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import json

# Assuming you have this in tools/market.py or similar
from tools.market import period_options  # your dict of period labels → yfinance intervals

company_dashboard_bp = Blueprint(
    "company_dashboard",
    __name__,
    url_prefix="/company-dashboard",
    template_folder="templates"
)


@company_dashboard_bp.route("/")
def dashboard():
    return render_template(
        "company_dashboard.html",
        period_options=period_options
    )


@company_dashboard_bp.route('/get_company_data', methods=['POST'])
def get_company_data():
    if not request.is_json:
        return jsonify({"status": "error", "message": "Expected JSON"}), 415

    payload = request.get_json()
    if not payload:
        return jsonify({"status": "error", "message": "Empty JSON payload"}), 400   
    
    ticker_input = payload.get('ticker')
    selected_period = "5y"  # the main chart period, e.g. "1y"
    print("got the data")

    if not ticker_input or not selected_period:
        return jsonify({
            "status": "error",
            "message": "Missing ticker or period"
        }), 400

    ticker_str = ticker_input.strip().upper()

    try:
        stock = yf.Ticker(ticker_str)
        info = stock.info

        if not info or 'regularMarketPrice' not in info:
            return jsonify({
                "status": "error",
                "message": f"Could not load data for {ticker_str}"
            }), 404

        # ── Main historical data for selected period ───────────────────────
        main_hist = stock.history(period=selected_period, interval="1d")
        if main_hist.empty:
            return jsonify({"status": "error", "message": "No historical data"}), 400

        main_hist = main_hist.dropna(subset=["Open", "High", "Low", "Close"])
        main_hist = main_hist.reset_index()
        main_hist['Date'] = main_hist['Date'].dt.strftime('%Y-%m-%d')

        chart_data = main_hist[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].to_dict(orient='records')

        # ── Current price & day metrics ────────────────────────────────────
        current_price = info.get('regularMarketPrice') or info.get('currentPrice') or main_hist['Close'].iloc[-1]
        previous_close = info.get('regularMarketPreviousClose') or (main_hist['Close'].iloc[-2] if len(main_hist) > 1 else None)

        change = current_price - previous_close if previous_close else 0
        change_percent = (change / previous_close * 100) if previous_close else 0

        metrics = {
            "current_price": round(float(current_price), 2),
            "change": round(float(change), 2),
            "change_percent": round(float(change_percent), 2),
            "open": round(float(info.get('regularMarketOpen', main_hist['Open'].iloc[-1])), 2),
            "high": round(float(info.get('regularMarketDayHigh', main_hist['High'].max())), 2),
            "low": round(float(info.get('regularMarketDayLow', main_hist['Low'].min())), 2),
            "previous_close": round(float(previous_close), 2) if previous_close else None,
            "volume": int(info.get('regularMarketVolume', main_hist['Volume'].iloc[-1])),
            "market_cap": info.get('marketCap'),
            "fifty_two_week_low": info.get('fiftyTwoWeekLow'),
            "fifty_two_week_high": info.get('fiftyTwoWeekHigh'),
            "trailing_pe": info.get('trailingPE'),
            "forward_pe": info.get('forwardPE'),
            "dividend_yield": info.get('dividendYield'),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M UTC"),
        }

        # ── Returns for ALL periods ────────────────────────────────────────
        returns = {}
        for label, per in period_options.items():
            try:
                hist = stock.history(period=per, interval="1d")
                hist.fillna(hist.mean(numeric_only=True),inplace=True)
                if len(hist) < 2:
                    returns[label] = None
                    continue
                start_price = hist['Close'].iloc[0]
                end_price = hist['Close'].iloc[-1]
                ret = ((end_price - start_price) / start_price) * 100
                returns[label] = round(float(ret), 2)
            except:
                returns[label] = None

        metrics["returns"] = returns

        # ── Major Shareholders ─────────────────────────────────────────────
        major_holders = stock.major_holders
        institutional_holders = stock.institutional_holders

        shareholders = []

        # Format major holders (usually % of shares held by institutions, insiders, etc.)
        # Major holders
        if major_holders is not None and not major_holders.empty:
            if isinstance(major_holders, pd.Series):
                major_dict = major_holders.to_dict()
                for key, value in major_dict.items():
                    if 'Percent' in key and isinstance(value, (int, float)) and 0 <= value <= 1:
                        category = key.replace('PercentHeld', '').replace('Percent', '').strip()
                        if category:
                            shareholders.append({
                                "category": category.capitalize(),
                                "percentage": round(value, 4)  # already 0-1
                            })
                    # Optional: institutionsCount can be added as text somewhere else if desired
            elif isinstance(major_holders, pd.DataFrame):
                # Fallback for older yfinance format (if it ever returns DF again)
                for _, row in major_holders.iterrows():
                    try:
                        val_str = str(row.iloc[0]).strip()
                        if '%' in val_str:
                            perc_str, cat = val_str.split(maxsplit=1)
                            perc = float(perc_str.rstrip('%')) / 100
                            shareholders.append({
                                "category": cat.strip(),
                                "percentage": round(perc, 4)
                            })
                    except:
                        pass

        # ── Top Institutional Holders ──────────────────────────────────────────
        if institutional_holders is not None and not institutional_holders.empty:
            # Use correct column name: 'pctHeld' (not '% Out')
            top_insts = institutional_holders.head(10)
            for _, row in top_insts.iterrows():
                pct = row.get('pctHeld', 0)
                if pct > 0:
                    shareholders.append({
                        "name": row.get('Holder', 'Unknown'),
                        "percentage": round(float(pct), 4),   # already 0-1
                        "shares": int(row.get('Shares', 0)),
                        "value": int(row.get('Value', 0)),
                        "type": "Institutional"
                    })

        # ── Prepare small graph data (examples) ─────────────────────────────
        # 1. Volume series
        volume_data = main_hist[['Date', 'Volume']].to_dict(orient='records')

        # 2. Simple 20-day & 50-day SMA for overlay on price chart (or separate small graph)
        if len(main_hist) >= 50:
            main_hist['SMA20'] = main_hist['Close'].rolling(window=20).mean()
            main_hist['SMA50'] = main_hist['Close'].rolling(window=50).mean()
            ma_data = main_hist[['Date', 'SMA20', 'SMA50']].tail(120).to_dict(orient='records')
        else:
            ma_data = []

        print(f"Fetched data for {ticker_str}: {len(chart_data)} daily bars, {len(shareholders)} shareholders")  # Debug log

        # You can add more later: RSI, MACD, etc.

        # ── Final response ─────────────────────────────────────────────────
        response = {
            "status": "success",
            "ticker": ticker_str,
            "company_name": info.get('longName', info.get('shortName', ticker_str)),
            "metrics": metrics,
            "chart_data": chart_data,               # main candlestick
            "volume_data": volume_data,             # for small volume chart
            "ma_data": ma_data,                     # moving averages
            "shareholders": shareholders[:15],      # limit to avoid huge payload
            # "future_chart_data": [],              # ← add when you implement forecast
        }

        return jsonify(response)

    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return jsonify({
            "status": "error",
            "message": f"Error: {str(e)}"
        }), 500