import numpy as np
import pandas as pd
import yfinance as yf
import faiss
import os
import pickle
from datetime import datetime, timedelta

# --- CONFIGURATION ---
DEFAULT_TICKERS = [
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

class PatternMatchModel:
    def __init__(self, data_store_path='data_store'):
        self.data_store_path = data_store_path
        self.index = None
        self.inputs = None
        self.outputs = None
        self.meta = None
        self.is_loaded = False
        
        # Try loading on init
        self.load_model()

    def load_model(self):
        """Loads the vector database from disk."""
        idx_path = os.path.join(self.data_store_path, 'faiss.index')
        if not os.path.exists(idx_path):
            return False
            
        try:
            self.index = faiss.read_index(idx_path)
            self.inputs = np.load(os.path.join(self.data_store_path, 'inputs.npy')).astype('float32')
            self.outputs = np.load(os.path.join(self.data_store_path, 'outputs.npy'), allow_pickle=False).astype('float32')
            with open(os.path.join(self.data_store_path, 'meta.pkl'), 'rb') as f:
                self.meta = pickle.load(f)
            self.is_loaded = True
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def build_model(self, tickers=None):
        """Builds the vector database from scratch."""
        if tickers is None:
            tickers = DEFAULT_TICKERS
            
        all_inputs = []
        all_outputs = []
        metadata = []

        print(f"Building pattern database for {len(tickers)} stocks...")
        for ticker in tickers:
            try:
                df = yf.download(ticker, start=START_DATE, progress=False, auto_adjust=True)
                if df.empty:
                    continue
                    
                # Extract separate OHLC arrays
                if isinstance(df.columns, pd.MultiIndex):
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

                # Build windows
                for i in range(len(closes) - (INPUT_LEN + OUTPUT_LEN)):
                    in_win = closes[i : i + INPUT_LEN]
                    out_op = opens[i + INPUT_LEN : i + INPUT_LEN + OUTPUT_LEN]
                    out_hi = highs[i + INPUT_LEN : i + INPUT_LEN + OUTPUT_LEN]
                    out_lo = lows[i + INPUT_LEN : i + INPUT_LEN + OUTPUT_LEN]
                    out_cl = closes[i + INPUT_LEN : i + INPUT_LEN + OUTPUT_LEN]

                    # Z-Score Normalize input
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
                    ], axis=1)

                    all_inputs.append(norm_in)
                    all_outputs.append(rel_out)
                    metadata.append((ticker, dates[i + INPUT_LEN]))
            except Exception as e:
                print(f"Skipping {ticker}: {e}")

        self.inputs = np.array(all_inputs).astype('float32')
        self.outputs = np.array(all_outputs).astype('float32')
        self.meta = metadata
        
        d = self.inputs.shape[1]
        self.index = faiss.IndexFlatL2(d)
        self.index.add(self.inputs)
        
        self.save_model()
        self.is_loaded = True
        return True

    def save_model(self):
        """Saves the current model to disk."""
        if not self.is_loaded:
            return
            
        os.makedirs(self.data_store_path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(self.data_store_path, 'faiss.index'))
        np.save(os.path.join(self.data_store_path, 'inputs.npy'), self.inputs)
        np.save(os.path.join(self.data_store_path, 'outputs.npy'), self.outputs)
        with open(os.path.join(self.data_store_path, 'meta.pkl'), 'wb') as f:
            pickle.dump(self.meta, f)

    def predict(self, current_data, k=5, current_price=None):
        """
        Predicts future price movement based on similar past patterns.
        
        Args:
            current_data (np.array): Array of last INPUT_LEN close prices.
            k (int): Number of neighbors to consider.
            current_price (float): The current price to scale predictions. 
                                   If None, uses the last value of current_data.
                                   
        Returns:
            dict: containing 'average_prediction', 'individual_predictions', 'debug_info'
        """
        if not self.is_loaded:
            # Attempt to build if not loaded, but this might be slow
            if not self.load_model():
                raise RuntimeError("Model not loaded and could not be found.")

        if len(current_data) != INPUT_LEN:
            raise ValueError(f"Input data length must be {INPUT_LEN}, got {len(current_data)}")

        if current_price is None:
            current_price = current_data[-1]

        mean, std = current_data.mean(), current_data.std()
        if std == 0:
            std = 1e-6 # Avoid division by zero
            
        norm_query = ((current_data - mean) / std).reshape(1, -1).astype('float32')
        distances, indices = self.index.search(norm_query, k)

        individual_predictions = []
        debug_info = []

        for i in range(k):
            idx = indices[0][i]
            dist = distances[0][i]

            correlation = np.corrcoef(norm_query.flatten(), self.inputs[idx])[0, 1]
            future_pct = self.outputs[idx]
            pred_ohlc = current_price * future_pct
            individual_predictions.append(pred_ohlc)

            ticker, date = self.meta[idx]
            date_str = pd.to_datetime(date).strftime('%Y-%m-%d')
            final_close_mul = float(future_pct[-1, 3])
            
            debug_info.append({
                "rank": i + 1,
                "ticker": ticker,
                "date": date_str,
                "l2_dist": round(float(dist), 4),
                "corr": round(float(correlation), 4),
                "ret": round((final_close_mul - 1) * 100, 2)
            })

        avg_pred = np.mean(individual_predictions, axis=0)
        
        return {
            "average_prediction": avg_pred, # Shape (OUTPUT_LEN, 4)
            "individual_predictions": individual_predictions,
            "debug_info": debug_info
        }

    def predict_ticker(self, ticker, k=5):
        """Fetches data for a ticker and runs prediction."""
        # Fetch slightly more data to ensure we have enough trading days
        df = yf.download(ticker, period="3mo", progress=False, auto_adjust=True)
        
        if df.empty:
            return None
            
        if isinstance(df.columns, pd.MultiIndex):
            closes = df['Close'][ticker].values
        else:
            closes = df['Close'].values
            
        if len(closes) < INPUT_LEN:
             return None
             
        current_window = closes[-INPUT_LEN:]
        return self.predict(current_window, k=k)

    def backtest(self, ticker, test_date, k=5):
        """
        Runs a backtest for a specific date.
        
        Returns:
            dict: {
                'actual': {'dates': [], 'ohlc': []},
                'predicted': {'dates': [], 'ohlc': []},
                'input': {'dates': [], 'close': []},
                'debug_info': [],
                'individual_preds': []
            }
        """
        if not self.is_loaded:
             if not self.load_model():
                raise RuntimeError("Model not loaded.")

        test_dt = pd.to_datetime(test_date)
        start_fetch = test_dt - timedelta(days=90) # Buffer for input
        end_fetch = test_dt + timedelta(days=60)   # Buffer for output
        
        df = yf.download(ticker, start=start_fetch, end=end_fetch, progress=False, auto_adjust=True)
        
        if df.empty:
            raise ValueError(f"No data found for {ticker} around {test_date}")

        # Handle MultiIndex
        if isinstance(df.columns, pd.MultiIndex):
            full_op = df['Open'][ticker]
            full_hi = df['High'][ticker]
            full_lo = df['Low'][ticker]
            full_cl = df['Close'][ticker]
        else:
            full_op = df['Open']
            full_hi = df['High']
            full_lo = df['Low']
            full_cl = df['Close']
            
        # Find index of test_date
        try:
            # method='nearest' might pick a date *after* test_date if it's a weekend, 
            # ideally we want the latest trading day on or before.
            # let's stick to nearest for simplicity as per original script
            test_idx = full_cl.index.get_indexer([test_dt], method='nearest')[0]
        except:
             raise ValueError(f"Date {test_date} not in data range.")

        # Check bounds
        if test_idx < INPUT_LEN:
             raise ValueError("Not enough history before test date.")
        if test_idx + OUTPUT_LEN > len(full_cl):
             # We can still predict, but actuals will be truncated
             pass

        input_window = full_cl.iloc[test_idx - INPUT_LEN : test_idx].values.flatten()
        input_dates = full_cl.index[test_idx - INPUT_LEN : test_idx]
        
        # Run prediction
        prediction_result = self.predict(input_window, k=k)
        avg_pred = prediction_result['average_prediction']
        
        # Prepare actuals
        actual_len = min(OUTPUT_LEN, len(full_cl) - test_idx)
        actual_dates = full_cl.index[test_idx : test_idx + actual_len]
        
        actual_data = []
        for i in range(actual_len):
            actual_data.append([
                float(full_op.iloc[test_idx + i]),
                float(full_hi.iloc[test_idx + i]),
                float(full_lo.iloc[test_idx + i]),
                float(full_cl.iloc[test_idx + i])
            ])
            
        # Prepare predicted
        # dates for prediction match actual dates (or extended if actual is short)
        # For plotting, we usually want dates. If actuals are short (recent date), generate future dates.
        future_dates = []
        current_d = full_cl.index[test_idx-1]
        for i in range(OUTPUT_LEN):
            # Simple business day approximation if we don't have actual dates for all
            if i < len(actual_dates):
                future_dates.append(actual_dates[i])
            else:
                # Add 1 day logic (skipping weekends is hard without library, simple add is approx)
                current_d += timedelta(days=1)
                while current_d.weekday() > 4: # Skip Sat/Sun
                     current_d += timedelta(days=1)
                future_dates.append(current_d)

        predicted_data = []
        for i in range(OUTPUT_LEN):
            predicted_data.append([
                float(avg_pred[i][0]),
                float(avg_pred[i][1]),
                float(avg_pred[i][2]),
                float(avg_pred[i][3])
            ])

        return {
            "ticker": ticker,
            "test_date": test_date,
            "input": {
                "dates": [d.strftime('%Y-%m-%d') for d in input_dates],
                "close": input_window.tolist()
            },
            "actual": {
                "dates": [d.strftime('%Y-%m-%d') for d in actual_dates],
                "ohlc": actual_data
            },
            "predicted": {
                "dates": [d.strftime('%Y-%m-%d') for d in future_dates],
                "ohlc": predicted_data
            },
            "individual_predictions": [p.tolist() for p in prediction_result['individual_predictions']],
            "debug_info": prediction_result['debug_info']
        }

# Global instance helper if needed
_model_instance = None

def get_model():
    global _model_instance
    if _model_instance is None:
        _model_instance = PatternMatchModel()
    return _model_instance

def predict_pattern(ticker, k=5):
    """Module-level helper to predict for a ticker."""
    model = get_model()
    return model.predict_ticker(ticker, k=k)

def backtest_pattern(ticker, test_date, k=5):
    """Module-level helper to backtest."""
    model = get_model()
    return model.backtest(ticker, test_date, k=k)

def get_market_prediction(ticker: str) -> str:
    """
    Fetches a 30-day price prediction for a given stock/market ticker based on 
    matching current price patterns with similar historical ones.
    
    Args:
        ticker (str): The stock or market symbol (e.g., 'AAPL', '^NSEI').
        
    Returns:
        str: A summary of the 30-day forecast and details of the top 3 similar 
             historical patterns found (date, ticker, and correlation).
    """
    try:
        res = predict_pattern(ticker, k=5)
        if not res:
            return f"No prediction data available for ticker: {ticker}"
            
        avg_pred = res['average_prediction']
        debug_info = res['debug_info']
        
        # Summary of prediction
        start_price = float(avg_pred[0, 3])
        end_price = float(avg_pred[-1, 3])
        total_change_pct = (end_price / start_price - 1) * 100
        
        summary = [
            f"--- 30-Day Pattern Forecast for {ticker} ---",
            f"Forecasted trend over 30 days: {'Bullish' if total_change_pct > 0 else 'Bearish'}",
            f"Expected total change: {total_change_pct:.2f}%",
            f"Forecasted price in 30 days: {end_price:.2f}",
            "",
            "Top 3 Similar Historical Patterns Found:"
        ]
        
        for i in range(min(3, len(debug_info))):
            info = debug_info[i]
            summary.append(f"- Match #{info['rank']}: {info['ticker']} on {info['date']} (Correlation: {info['corr']:.4f})")
            
        return "\n".join(summary)
        
    except Exception as e:
        return f"Error fetching prediction for {ticker}: {str(e)}"

