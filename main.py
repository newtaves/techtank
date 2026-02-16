from flask import Flask, render_template, request, redirect, url_for

from market.routes import market_bp
from compare_market.routes import compare_market_bp 
from dashboard.routes import dashboard_market_bp
from qaunt_metric.routes import quant_metrics_bp
from ask_ai.routes import ai_bp
from company.routes import company_dashboard_bp

app = Flask(__name__)

app.register_blueprint(market_bp)
app.register_blueprint(compare_market_bp)
app.register_blueprint(dashboard_market_bp)
app.register_blueprint(ai_bp)
app.register_blueprint(quant_metrics_bp)
app.register_blueprint(company_dashboard_bp)

@app.route("/")
def home():
    return render_template("home_page.html")

@app.route("/handle_buttons", methods=['POST'])
def handle_buttons():
    if "action" in request.form:
        if request.form['action'] == 'market_redirect':
            return redirect(url_for('market.market'))
        elif request.form['action'] == 'compare_market_redirect':
            return redirect(url_for('compare_market.compare_market'))
        elif request.form['action'] == 'dashboard_market_redirect':
            return redirect(url_for('dashboard_market.dashboard_market'))
        elif request.form['action'] == 'ai_redirect':
            return redirect(url_for('ask_ai.ask_ai'))
        elif request.form['action'] == 'company_dashboard_redirect':
            return redirect(url_for('company_dashboard.dashboard'))
        
    return redirect(url_for('home'))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=80)