

# model.py
"""
Data + ML utilities with technical indicators.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

# ---- Data fetch ----
def fetch_data(symbol: str, period: str = "5y") -> pd.DataFrame:
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period)
    if df.empty:
        return pd.DataFrame()
    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df.index = pd.to_datetime(df.index)
    return df

# ---- Basic features ----
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['MA10'] = df['Close'].rolling(window=10, min_periods=1).mean()
    df['MA20'] = df['Close'].rolling(window=20, min_periods=1).mean()
    df['Return'] = df['Close'].pct_change().fillna(0)
    df['Target'] = df['Close'].shift(-1)
    df = df.dropna().copy()
    return df

def prepare_X_y(df: pd.DataFrame):
    features = ['Close', 'MA10', 'MA20', 'Return', 'Volume']
    features = [f for f in features if f in df.columns]
    X = df[features].values
    y = df['Target'].values
    return X, y

# ---- Models ----
def train_models(X_train: np.ndarray, y_train: np.ndarray, rf_n_estimators: int = 100):
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=rf_n_estimators, random_state=42)
    rf.fit(X_train, y_train)
    return lr, rf

def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray):
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    return rmse, preds

def save_model(model, filename: str):
    joblib.dump(model, filename)

def load_model(filename: str):
    return joblib.load(filename)

# ---- Technical indicators ----
def sma(series: pd.Series, window: int):
    return series.rolling(window=window, min_periods=1).mean()

def ema(series: pd.Series, span: int):
    return series.ewm(span=span, adjust=False).mean()

def rsi(series: pd.Series, period: int = 14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.ewm(com=(period-1), adjust=False).mean()
    ma_down = down.ewm(com=(period-1), adjust=False).mean()
    rs = ma_up / (ma_down + 1e-9)
    return 100 - (100 / (1 + rs))

def macd(series: pd.Series, span_short=12, span_long=26, span_signal=9):
    ema_short = series.ewm(span=span_short, adjust=False).mean()
    ema_long = series.ewm(span=span_long, adjust=False).mean()
    macd_line = ema_short - ema_long
    signal = macd_line.ewm(span=span_signal, adjust=False).mean()
    hist = macd_line - signal
    return macd_line, signal, hist

def bollinger_bands(series: pd.Series, window=20, n_std=2):
    ma = series.rolling(window=window, min_periods=1).mean()
    std = series.rolling(window=window, min_periods=1).std().fillna(0)
    upper = ma + (std * n_std)
    lower = ma - (std * n_std)
    return upper, lower

def atr(df: pd.DataFrame, window: int = 14):
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(window=window, min_periods=1).mean()
    return atr

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds indicators to df and returns it.
    df must have columns: Open, High, Low, Close, Volume
    """
    df = df.copy()
    df['SMA10'] = sma(df['Close'], 10)
    df['SMA20'] = sma(df['Close'], 20)
    df['EMA12'] = ema(df['Close'], 12)
    df['EMA26'] = ema(df['Close'], 26)
    df['RSI14'] = rsi(df['Close'], 14)
    macd_line, macd_signal, macd_hist = macd(df['Close'])
    df['MACD'] = macd_line
    df['MACD_Signal'] = macd_signal
    df['MACD_Hist'] = macd_hist
    df['BB_upper'], df['BB_lower'] = bollinger_bands(df['Close'], window=20)
    df['ATR14'] = atr(df, window=14)

    # forward/backfill small gaps, then fill zeros
    df.fillna(method='ffill', inplace=True)
    df.fillna(method='bfill', inplace=True)
    df.fillna(0, inplace=True)
    return df

# ---- Prepare features with technicals ----
def prepare_X_y_tech(df: pd.DataFrame):
    # choose a balanced subset (avoid exact duplicates)
    features = [
        'Close', 'MA10', 'MA20', 'Return', 'Volume',
        'SMA10', 'SMA20', 'EMA12', 'RSI14', 'MACD', 'MACD_Signal', 'ATR14'
    ]
    features = [f for f in features if f in df.columns]
    X = df[features].values
    y = df['Target'].values
    return X, y

# ---- Iterative multi-day prediction (unchanged) ----
def _build_feature_vector_from_window(df_window: pd.DataFrame, feature_names: list):
    """
    Given a df_window (chronological, indexed by date) this builds a 1xN feature vector
    matching the order in feature_names. If some technical features are missing in df_window,
    compute them on-the-fly from Close series.
    """
    close = df_window['Close'].iloc[-1]
    # compute simple base features
    ma10 = df_window['Close'].rolling(window=10, min_periods=1).mean().iloc[-1]
    ma20 = df_window['Close'].rolling(window=20, min_periods=1).mean().iloc[-1]
    ret = (df_window['Close'].iloc[-1] - df_window['Close'].iloc[-2]) / df_window['Close'].iloc[-2] if len(df_window) >= 2 else 0.0
    vol = df_window['Volume'].iloc[-1]

    # compute additional technicals if requested
    series = df_window['Close']
    # on-the-fly calculations (fast, using last values)
    sma10 = series.rolling(window=10, min_periods=1).mean().iloc[-1]
    sma20 = series.rolling(window=20, min_periods=1).mean().iloc[-1]
    ema12 = series.ewm(span=12, adjust=False).mean().iloc[-1]
    # simple RSI calc for last value
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.ewm(com=(14-1), adjust=False).mean()
    ma_down = down.ewm(com=(14-1), adjust=False).mean()
    rs = ma_up / (ma_down + 1e-9)
    rsi14 = (100 - (100 / (1 + rs))).iloc[-1]
    # MACD components
    ema_short = series.ewm(span=12, adjust=False).mean()
    ema_long = series.ewm(span=26, adjust=False).mean()
    macd_line = (ema_short - ema_long).iloc[-1]
    macd_signal = (ema_short - ema_long).ewm(span=9, adjust=False).mean().iloc[-1]
    # ATR approx (use last window)
    high_low = df_window['High'] - df_window['Low']
    high_close = (df_window['High'] - df_window['Close'].shift()).abs()
    low_close = (df_window['Low'] - df_window['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=1).mean().iloc[-1]
    # Bollinger not used as numeric feature here, but available if needed

    # mapping for easy lookup
    mapping = {
        'Close': close,
        'MA10': ma10,
        'MA20': ma20,
        'Return': ret,
        'Volume': vol,
        'SMA10': sma10,
        'SMA20': sma20,
        'EMA12': ema12,
        'RSI14': rsi14,
        'MACD': macd_line,
        'MACD_Signal': macd_signal,
        'ATR14': atr14
    }

    # build vector in requested order
    vec = [mapping[f] if f in mapping else 0.0 for f in feature_names]
    return np.array(vec).reshape(1, -1)


def predict_future_iterative(model, last_window_df: pd.DataFrame, days: int) -> pd.DataFrame:
    """
    Iteratively predict `days` business days ahead, building feature vectors that match training.
    This version inspects the model to infer expected number of features using a standard feature list
    (must match prepare_X_y_tech's feature ordering).
    """
    if last_window_df.empty:
        return pd.DataFrame()

    # canonical feature list used in prepare_X_y_tech
    canonical_features = [
        'Close', 'MA10', 'MA20', 'Return', 'Volume',
        'SMA10', 'SMA20', 'EMA12', 'RSI14', 'MACD', 'MACD_Signal', 'ATR14'
    ]

    # Determine which subset of canonical_features the trained model expects.
    # We can't always read the exact names from the model; instead infer using model.coef_ or n_features_in_
    expected_n = None
    if hasattr(model, 'n_features_in_'):
        expected_n = int(model.n_features_in_)
    else:
        # fallback: try coef_ shape (works for LinearRegression)
        if hasattr(model, 'coef_'):
            expected_n = model.coef_.shape[-1]
    # If we couldn't detect, default to canonical length
    if expected_n is None:
        expected_n = len(canonical_features)

    # choose first expected_n features from canonical list (must match prepare_X_y_tech used during training)
    feature_names = canonical_features[:expected_n]

    preds = []
    df_window = last_window_df.copy()
    last_date = df_window.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=days)

    for future_date in future_dates:
        # build feature vector matching training features
        x = _build_feature_vector_from_window(df_window, feature_names)
        pred_close = float(model.predict(x)[0])

        preds.append({'Date': future_date, 'PredictedClose': pred_close})

        # append predicted row so next iteration can compute indicators
        new_row = {
            'Open': pred_close,
            'High': pred_close,
            'Low': pred_close,
            'Close': pred_close,
            'Volume': df_window['Volume'].iloc[-1]  # carry last known volume
        }
        df_window = pd.concat([df_window, pd.DataFrame(new_row, index=[future_date])])
        df_window = df_window.sort_index()

    future_df = pd.DataFrame(preds).set_index('Date')
    return future_df
