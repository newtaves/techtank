from flask import Blueprint, render_template, request, jsonify
import plotly.graph_objects as go
import plotly.utils as utils
import json

from tools.market import options_map, period_options, ticker_currency, get_market_data

market_bp = Blueprint(
    "market",            
    __name__,
    url_prefix="/market"
)

@market_bp.route("/")
def market():
    return render_template("market_page.html",
                            options_map=options_map, 
                            period_options=period_options)

@market_bp.route('/add_to_dashboard', methods=['POST'])
def add_to_dashboard():
    if not request.is_json:
        return jsonify({"status": "error", "message": "Expected JSON"}), 415

    data = request.get_json()
    if not data:
        return jsonify({"status": "error", "message": "No data received"}), 400

    region   = data.get('Region')
    ticker   = data.get('market')   
    period   = data.get('period')  
    market_name = data.get('market_name')

    print(f"Received → Region={region}, Ticker={ticker}, Period={period}")

    # Fetch market data (pandas DataFrame assumed)
    df = get_market_data(ticker, period)
    print(len(df))

    if df.empty:
        return jsonify({"status": "error", "message": "No data for this ticker/period"}), 404

    # Prepare data for Plotly
    dates = df.index.strftime('%Y-%m-%d').tolist()          # or .to_list() if newer pandas
    closes = df['Close'].round(2).tolist()
    symbol = ticker_currency[ticker]

    # Optional: create Plotly figure here and send div/json
    fig = go.Figure()

    # You can make this much nicer later:
    # fig.add_trace(go.Candlestick(...)) etc.

    
    fig.add_trace(go.Scatter(
        x=dates,
        y=closes,
        mode="lines",
        name=f"Price ({symbol})",
        hovertemplate = (
            "<b>Date:</b> %{x}<br>"
            "<b>Price:</b> %{y:.2f}"
            "<extra></extra>"
        ),
        line=dict(color="#636EFA")
    ))

    fig.update_layout(
        title=None,
        xaxis_title="Date",
        yaxis_title=f"Price ({ticker_currency[ticker]})",
        template="plotly_white",
        height=450,
        margin=dict(l=50, r=30, t=20, b=60),
        hovermode="x unified",
        dragmode="pan",
        showlegend=False
    )

    graph_json = json.dumps(fig, cls=utils.PlotlyJSONEncoder)

    return jsonify({
        "status": "success",
        "chart_data": {
            "name": f"{market_name} ({period})",
            "plotly_json": graph_json,
            # optional fallback fields if you want
            "dates": df.index.strftime('%Y-%m-%d').tolist(),
            "closes": df['Close'].round(2).tolist()
        }
    })

@market_bp.route('/quant-metrics')
def quant_metrics():
    region      = request.args.get('region')
    ticker      = request.args.get('market')
    market_name = request.args.get('market_name')
    period      = request.args.get('period')

    if not all([ticker, period]):
        return "Missing required parameters", 400

    # Here: load advanced metrics, ratios, risk stats, performance attribution, etc.
    # You can reuse similar logic as in your /market/add_to_dashboard endpoint

    return render_template(
        'quant_metrics.html',
        region=region,
        ticker=ticker,
        market_name=market_name,
        period=period,
        # pass more computed data...
    )