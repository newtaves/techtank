import numpy as np
import pandas as pd
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras import layers
from keras.optimizers import Adam

def df_to_windowed_df_multi(df, first_date, last_date, n):
    dates = []
    X = []
    y = []  # will be [Open, High, Low, Close]

    for i in range(n, len(df)):
        if df.index[i] < first_date or df.index[i] > last_date:
            continue
        dates.append(df.index[i])
        X.append(df.iloc[i-n:i].values)           # shape: (n, 4)
        y.append(df.iloc[i][['Open','High','Low','Close']].values)  # shape: (4,)

    return pd.DataFrame({'Date': dates, 'X': X, 'y': y})


def windowed_df_to_date_X_y_multi(windowed_df):
    dates = windowed_df['Date'].values
    X = np.array(windowed_df['X'].tolist())     # (samples, window, 4)
    y = np.array(windowed_df['y'].tolist())     # (samples, 4)
    return dates, X, y


def predict_next_n_days_multi(model, last_window, ndays, scaler):
    preds = []
    current_window = last_window.copy()   # (window, 4)

    for _ in range(ndays):
        pred_scaled = model.predict(
            current_window.reshape(1, *current_window.shape),
            verbose=0
        )[0]                              # shape: (4,)

        preds.append(pred_scaled)

        # Shift window: remove oldest, append new prediction
        current_window = np.vstack([current_window[1:], [pred_scaled]])

    preds_scaled = np.array(preds)            # (ndays, 4)
    preds_original = scaler.inverse_transform(preds_scaled)
    return preds_original


def fullmodel_ohlc(data, n_days=20, window_size=10):
    """
    data: pd.DataFrame with index = dates, columns = ['Open','High','Low','Close']
    """
    if len(data) <= window_size:
        raise ValueError(f"Not enough data points ({len(data)}) for window size {window_size}")

    df = data[['Open','High','Low','Close']].copy()
    df.index = pd.to_datetime(df.index)

    original_ohlc = df.copy()

    scaler = MinMaxScaler()
    df_scaled = pd.DataFrame(
        scaler.fit_transform(df),
        columns=df.columns,
        index=df.index
    )

    start_date = df.index[window_size]
    end_date   = df.index[-1]

    windowed_df = df_to_windowed_df_multi(df_scaled, start_date, end_date, window_size)

    if windowed_df.empty:
        raise ValueError("Windowed dataframe is empty")

    dates, X, y = windowed_df_to_date_X_y_multi(windowed_df)

    # Build LSTM model for multi-output (4 values: OHLC)
    model = Sequential([
        layers.Input(shape=(window_size, 4)),
        layers.LSTM(64, return_sequences=False),
        layers.Dense(64, activation='relu'),
        layers.Dense(32, activation='relu'),
        layers.Dense(4)                    # output: Open, High, Low, Close
    ])

    model.compile(
        loss='mse',
        optimizer=Adam(learning_rate=0.001),
        metrics=['mean_absolute_error']
    )

    model.fit(X, y, epochs=80, batch_size=32, verbose=0)

    last_window = X[-1]   # (window_size, 4)

    future_preds = predict_next_n_days_multi(model, last_window, n_days, scaler)

    future_dates = pd.date_range(
        start=df.index[-1] + pd.Timedelta(days=1),
        periods=n_days,
        freq='B'   # business days
    )

    future_df = pd.DataFrame(
        future_preds,
        columns=['Open','High','Low','Close'],
        index=future_dates
    )

    return original_ohlc, future_df
