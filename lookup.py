import numpy as np
import pandas as pd
import yfinance as yf
import faiss
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from datetime import datetime, timedelta
import os
import pickle

# --- 1. CONFIGURATION & TICKERS ---
TICKERS = [
    'AAPL', 'MSFT', 'GOOGL', 'TSLA', 'AMZN', 'META', 'NVDA', 'AVGO', 'ORCL',
    'V', 'MA', 'JPM', 'BAC', 'GS', 'HDB', 'WMT', 'COST', 'PG', 'KO', 'PEP',
    'NKE', 'LLY', 'UNH', 'JNJ', 'PFE', 'GE', 'CAT', 'XOM', 'CVX', 'TSM',
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'ICICIBANK.NS', 'INFY.NS',
    'SBIN.NS', 'BHARTIARTL.NS', 'LTIM.NS', 'ITC.NS', 'HINDUNILVR.NS',
    'LT.NS', 'AXISBANK.NS', 'KOTAKBANK.NS', 'ADANIENT.NS', 'SUNPHARMA.NS',
    'MARUTI.NS', 'NTPC.NS', 'TATAMOTORS.NS', 'TITAN.NS', 'ONGC.NS',
    '7203.T', '6758.T', '9984.T', '8035.T', '7974.T',
    '9983.T', '8306.T', '6501.T', '7267.T', '7735.T'
]
INPUT_LEN = 30
OUTPUT_LEN = 30
START_DATE = '2018-01-01'

# --- 2. DATA ENGINE ---
def build_vector_database(tickers):
    all_inputs = []
    all_outputs = []
    metadata = [] # To track which stock/date the match came from

    print(f"Downloading data for {len(tickers)} stocks...")
    for ticker in tickers:
        try:
            df = yf.download(ticker, start=START_DATE, progress=False)
            # Extract separate OHLC arrays (handle MultiIndex returned by newer yfinance)
            if isinstance(df.columns, pd.MultiIndex): # Handle yfinance 2024+ format
                opens = df['Open'][ticker].values.flatten()
                highs = df['High'][ticker].values.flatten()
                lows = df['Low'][ticker].values.flatten()
                closes = df['Close'][ticker].values.flatten()
                dates = df.index.values
            else:
                opens = df['Open'].values.flatten()
                highs = df['High'].values.flatten()
                lows = df['Low'].values.flatten()
                closes = df['Close'].values.flatten()
                dates = df.index.values

            # Build windows using closes as the model input and full OHLC as output
            for i in range(len(closes) - (INPUT_LEN + OUTPUT_LEN)):
                in_win = closes[i : i + INPUT_LEN]
                out_op = opens[i + INPUT_LEN : i + INPUT_LEN + OUTPUT_LEN]
                out_hi = highs[i + INPUT_LEN : i + INPUT_LEN + OUTPUT_LEN]
                out_lo = lows[i + INPUT_LEN : i + INPUT_LEN + OUTPUT_LEN]
                out_cl = closes[i + INPUT_LEN : i + INPUT_LEN + OUTPUT_LEN]

                # Z-Score Normalize input (close history)
                mean, std = in_win.mean(), in_win.std()
                if std == 0: continue
                norm_in = (in_win - mean) / std

                # Outcomes as multipliers relative to last close in input
                ref = in_win[-1]
                rel_out = np.stack([
                    out_op / ref,
                    out_hi / ref,
                    out_lo / ref,
                    out_cl / ref
                ], axis=1)  # shape (OUTPUT_LEN, 4) columns = [O,H,L,C]

                all_inputs.append(norm_in)
                all_outputs.append(rel_out)
                metadata.append((ticker, dates[i + INPUT_LEN]))
        except Exception as e:
            print(f"Skipping {ticker}: {e}")

    return np.array(all_inputs).astype('float32'), np.array(all_outputs).astype('float32'), metadata

# Initialize Database
def save_vector_database(index, inputs, outputs, meta, folder='data_store'):
    os.makedirs(folder, exist_ok=True)
    faiss.write_index(index, os.path.join(folder, 'faiss.index'))
    np.save(os.path.join(folder, 'inputs.npy'), inputs)
    np.save(os.path.join(folder, 'outputs.npy'), outputs)
    with open(os.path.join(folder, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)


def load_vector_database(folder='data_store'):
    idx_path = os.path.join(folder, 'faiss.index')
    if not os.path.exists(idx_path):
        return None
    index = faiss.read_index(idx_path)
    inputs = np.load(os.path.join(folder, 'inputs.npy')).astype('float32')
    outputs = np.load(os.path.join(folder, 'outputs.npy'), allow_pickle=False).astype('float32')
    with open(os.path.join(folder, 'meta.pkl'), 'rb') as f:
        meta = pickle.load(f)
    return inputs, outputs, meta, index


DATA_STORE = 'data_store'

# Try to load an existing persisted database, otherwise build and save
loaded = load_vector_database(DATA_STORE)
if loaded is not None:
    inputs, outputs, meta, index = loaded
    d = inputs.shape[1]
    print(f"Loaded persisted database: {index.ntotal} patterns indexed.")
else:
    inputs, outputs, meta = build_vector_database(TICKERS)
    d = inputs.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(inputs)
    try:
        save_vector_database(index, inputs, outputs, meta, DATA_STORE)
        print(f"Database built and saved: {index.ntotal} patterns indexed.")
    except Exception as e:
        print(f"Database built but failed to save: {e}")

# --- 3. INFERENCE & DEBUG LOGIC ---
def predict_with_debug(current_data, k=5):
    mean, std = current_data.mean(), current_data.std()
    norm_query = ((current_data - mean) / std).reshape(1, -1).astype('float32')

    distances, indices = index.search(norm_query, k)

    individual_predictions = []
    debug_info = []
    current_price = current_data[-1]

    for i in range(k):
        idx = indices[0][i]
        dist = distances[0][i]

        # Calculate Correlation
        correlation = np.corrcoef(norm_query.flatten(), inputs[idx])[0, 1]

        # Outcome calculation: outputs[idx] has shape (OUTPUT_LEN, 4)
        future_pct = outputs[idx]
        pred_ohlc = current_price * future_pct  # shape (OUTPUT_LEN, 4) columns [O,H,L,C]
        individual_predictions.append(pred_ohlc)

        ticker, date = meta[idx]
        # Clean up timestamp for display
        date_str = pd.to_datetime(date).strftime('%Y-%m-%d')

        # final-day close multiplier for return display
        final_close_mul = float(future_pct[-1, 3])
        debug_info.append({
            "rank": i + 1,
            "ticker": ticker,
            "date": date_str,
            "l2_dist": round(float(dist), 4),
            "corr": round(float(correlation), 4),
            "ret": round((final_close_mul - 1) * 100, 2)
        })

    avg_pred = np.mean(individual_predictions, axis=0)  # shape (OUTPUT_LEN, 4)
    return avg_pred, individual_predictions, debug_info
import pandas as pd
import matplotlib.pyplot as plt

def run_visual_backtest(ticker, test_date, k=5):
    """
    Simulates a prediction at a specific point in the past and plots the outcome.
    """
    # 1. Download data for the specific test window
    # We need 30 days before the test_date (input) and 30 days after (actual)
    start_fetch = pd.to_datetime(test_date) - pd.Timedelta(days=60)
    end_fetch = pd.to_datetime(test_date) + pd.Timedelta(days=45)

    df = yf.download(ticker, start=start_fetch, end=end_fetch, progress=False)
    # Extract full OHLC series (handle MultiIndex)
    if isinstance(df.columns, pd.MultiIndex):
        full_op = df['Open'][ticker]
        full_hi = df['High'][ticker]
        full_lo = df['Low'][ticker]
        full_closes = df['Close'][ticker]
    else:
        full_op = df['Open']
        full_hi = df['High']
        full_lo = df['Low']
        full_closes = df['Close']

    # Find the index of the test_date to split data accurately
    test_idx = full_closes.index.get_indexer([pd.to_datetime(test_date)], method='nearest')[0]

    # Slice the windows (use close prices for input and plotting)
    input_window = full_closes.iloc[test_idx - 30 : test_idx].values.flatten()
    actual_op = full_op.iloc[test_idx : test_idx + OUTPUT_LEN].values.flatten()
    actual_hi = full_hi.iloc[test_idx : test_idx + OUTPUT_LEN].values.flatten()
    actual_lo = full_lo.iloc[test_idx : test_idx + OUTPUT_LEN].values.flatten()
    actual_cl = full_closes.iloc[test_idx : test_idx + OUTPUT_LEN].values.flatten()
    time_input = full_closes.index[test_idx - 30 : test_idx]
    time_future = full_closes.index[test_idx : test_idx + OUTPUT_LEN]

    # helper: draw candlesticks on an axis
    def plot_candles(ax, dates, opens, highs, lows, closes, width=0.6, color_up='green', color_down='red', alpha=1.0, label=None):
        xs = mdates.date2num(dates)
        half_width = width / 2.0
        for x, o, h, l, c in zip(xs, opens, highs, lows, closes):
            # wick
            ax.plot([x, x], [l, h], color='black', linewidth=1, alpha=alpha)
            # body
            lower = min(o, c)
            height = max(abs(c - o), 1e-6)
            color = color_up if c >= o else color_down
            rect = Rectangle((x - half_width, lower), half_width * 2, height, facecolor=color, edgecolor='black', alpha=alpha)
            ax.add_patch(rect)
        # set x-axis to dates
        ax.xaxis_date()
        if label:
            ax.plot([], [], color='black', label=label)

    # 2. Run Inference (Using the function from your previous script)
    # Note: Ensure 'predict_with_debug' is defined in your environment

    prediction, individual_preds, debug_data = predict_with_debug(input_window, k=k)

    # 3. Plotting the Results: candlestick chart overlaying actual and predicted OHLC
    fig, ax = plt.subplots(figsize=(14, 6))

    # prediction shape: (OUTPUT_LEN, 4). Columns [O,H,L,C]
    pred_mean_op = prediction[:, 0]
    pred_mean_hi = prediction[:, 1]
    pred_mean_lo = prediction[:, 2]
    pred_mean_cl = prediction[:, 3]

    # Plot actual candlesticks
    plot_candles(ax, time_future, actual_op, actual_hi, actual_lo, actual_cl, width=0.8, color_up='green', color_down='red', alpha=0.9, label='Actual')

    # Plot predicted mean candlesticks (narrower, semi-transparent)
    plot_candles(ax, time_future, pred_mean_op, pred_mean_hi, pred_mean_lo, pred_mean_cl, width=0.5, color_up='dodgerblue', color_down='orangered', alpha=0.6, label='Predicted Mean')

    # Plot historical input (close) before test date
    ax.plot(time_input, input_window, label='Input (30 days prior)', color='black', linewidth=1.5)

    # Plot individual neighbor predicted closes as thin lines
    indiv_pred_closes = [p[:, 3] for p in individual_preds]
    for ip in indiv_pred_closes:
        ax.plot(time_future, ip, color='orange', alpha=0.35, linewidth=0.8)

    # Styling
    ax.axvline(x=full_closes.index[test_idx], color='blue', linestyle=':', label='Test Date')
    ax.set_ylabel('Price ($)')
    ax.set_xlabel('Date')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    fig.suptitle(f"Candlestick Backtest: {ticker} (Test Date: {test_date})")
    plt.tight_layout()
    plt.show()

    return debug_data

# --- RUN BACKTEST ---
# Pick any date from 2024 to see how the model would have performed then
results = run_visual_backtest('^NSEI', '2026-01-01')
