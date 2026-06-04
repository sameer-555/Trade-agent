"""
backtest/strategies.py — 14 trading strategies for backtesting.

Sources / inspirations:
  - CurrentBot: existing RSI+MACD+EMA scoring from market_data.py
  - RSI_Reversal: Wilder (1978) classic oversold/overbought mean reversion
  - MACD_Crossover: Appel (1979) signal-line crossover
  - EMA_Crossover: dual moving average golden/death cross (public domain)
  - Bollinger_Reversion / Bollinger_Breakout: Bollinger (1983)
  - Supertrend: Olivier Seban — ATR-based trend following (very popular NSE)
  - RSI_BB_Confluence: combo sourced from multiple open-source backtesters
  - Stochastic_Reversal: Lane (1950s) stochastic oscillator
  - ADX_Trend: Wilder DMI/ADX trend filter
  - Momentum_Breakout: N-period price channel breakout
  - ORB: Opening Range Breakout (Toby Crabel 1990, adapted for 15m candles)
  - VWAP_Reversion: volume-weighted average price deviation
  - ML_Logistic: logistic regression on indicator features (scikit-learn)

Each strategy is a callable class with:
  generate_signals(df: pd.DataFrame) -> pd.DataFrame
    — adds a 'signal' column: +1 buy, -1 sell/exit, 0 hold
    — may also add 'stop_loss' and 'target' columns (price levels)
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning, module="backtest.strategies")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series, fast=12, slow=26, signal=9):
    fast_ema = _ema(close, fast)
    slow_ema = _ema(close, slow)
    macd_line = fast_ema - slow_ema
    signal_line = _ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def _atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, adjust=False).mean()


def _bollinger(close: pd.Series, period=20, std_dev=2.0):
    mid = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower


def _stochastic(high, low, close, k_period=14, d_period=3):
    lowest_low = low.rolling(k_period).min()
    highest_high = high.rolling(k_period).max()
    k = 100 * (close - lowest_low) / (highest_high - lowest_low).replace(0, np.nan)
    d = k.rolling(d_period).mean()
    return k, d


def _adx(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    dm_pos = high.diff().clip(lower=0)
    dm_neg = (-low.diff()).clip(lower=0)
    dm_pos = dm_pos.where(dm_pos > dm_neg, 0.0)
    dm_neg = dm_neg.where(dm_neg > dm_pos, 0.0)

    atr_s = tr.ewm(com=period - 1, adjust=False).mean()
    di_pos = 100 * dm_pos.ewm(com=period - 1, adjust=False).mean() / atr_s
    di_neg = 100 * dm_neg.ewm(com=period - 1, adjust=False).mean() / atr_s
    dx = (100 * (di_pos - di_neg).abs() / (di_pos + di_neg).replace(0, np.nan))
    adx = dx.ewm(com=period - 1, adjust=False).mean()
    return adx, di_pos, di_neg


def _vwap(df: pd.DataFrame) -> pd.Series:
    """Intraday VWAP — resets at midnight."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3
    date_group = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize().values
    cum_tpv = (tp * df["Volume"]).groupby(date_group).cumsum()
    cum_vol = df["Volume"].groupby(date_group).cumsum()
    return cum_tpv / cum_vol.replace(0, np.nan)


# ---------------------------------------------------------------------------
# 1. CurrentBot — mirrors existing agent scoring logic
# ---------------------------------------------------------------------------

class CurrentBot:
    name = "CurrentBot"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        rsi = _rsi(df["Close"])
        _, _, macd_hist = _macd(df["Close"])
        ema9 = _ema(df["Close"], 9)
        ema21 = _ema(df["Close"], 21)
        vol_ma = df["Volume"].rolling(20).mean()

        score = pd.Series(0.0, index=df.index)
        score += (rsi < 40).astype(float)
        score += (rsi > 30).astype(float)
        score += (macd_hist > 0).astype(float)
        score += (ema9 > ema21).astype(float)
        score += (df["Volume"] > vol_ma * 1.5).astype(float)

        df["signal"] = 0
        df.loc[score >= 4, "signal"] = 1
        df.loc[(rsi > 60) | (macd_hist < 0), "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 1.5 * atr
        df["target"] = df["Close"] + 2.0 * atr
        return df


# ---------------------------------------------------------------------------
# 2. RSI_Reversal — classic Wilder oversold/overbought
# ---------------------------------------------------------------------------

class RSI_Reversal:
    name = "RSI_Reversal"

    def __init__(self, oversold=30, overbought=70, period=14):
        self.oversold = oversold
        self.overbought = overbought
        self.period = period

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        rsi = _rsi(df["Close"], self.period)
        df["signal"] = 0
        df.loc[rsi < self.oversold, "signal"] = 1
        df.loc[rsi > self.overbought, "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 1.5 * atr
        df["target"] = df["Close"] + 2.0 * atr
        return df


# ---------------------------------------------------------------------------
# 3. MACD_Crossover — signal-line bullish/bearish crossover
# ---------------------------------------------------------------------------

class MACD_Crossover:
    name = "MACD_Crossover"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        macd_line, signal_line, _ = _macd(df["Close"])
        prev_macd = macd_line.shift(1)
        prev_sig = signal_line.shift(1)

        bullish = (prev_macd < prev_sig) & (macd_line > signal_line)
        bearish = (prev_macd > prev_sig) & (macd_line < signal_line)

        df["signal"] = 0
        df.loc[bullish, "signal"] = 1
        df.loc[bearish, "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 1.5 * atr
        df["target"] = df["Close"] + 2.0 * atr
        return df


# ---------------------------------------------------------------------------
# 4. EMA_Crossover — 9/21 golden cross / death cross
# ---------------------------------------------------------------------------

class EMA_Crossover:
    name = "EMA_Crossover"

    def __init__(self, fast=9, slow=21):
        self.fast = fast
        self.slow = slow

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        fast = _ema(df["Close"], self.fast)
        slow = _ema(df["Close"], self.slow)
        prev_fast = fast.shift(1)
        prev_slow = slow.shift(1)

        golden = (prev_fast < prev_slow) & (fast > slow)
        death = (prev_fast > prev_slow) & (fast < slow)

        df["signal"] = 0
        df.loc[golden, "signal"] = 1
        df.loc[death, "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 1.5 * atr
        df["target"] = df["Close"] + 2.5 * atr
        return df


# ---------------------------------------------------------------------------
# 5. Bollinger_Reversion — buy at lower band, sell at middle
# ---------------------------------------------------------------------------

class Bollinger_Reversion:
    name = "Bollinger_Reversion"

    def __init__(self, period=20, std_dev=2.0):
        self.period = period
        self.std_dev = std_dev

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        upper, mid, lower = _bollinger(df["Close"], self.period, self.std_dev)

        touch_lower = df["Close"] < lower
        touch_upper = df["Close"] > upper

        df["signal"] = 0
        df.loc[touch_lower, "signal"] = 1
        df.loc[touch_upper, "signal"] = -1

        df["stop_loss"] = lower * 0.99
        df["target"] = mid
        return df


# ---------------------------------------------------------------------------
# 6. Bollinger_Breakout — breakout above upper band with volume surge
# ---------------------------------------------------------------------------

class Bollinger_Breakout:
    name = "Bollinger_Breakout"

    def __init__(self, period=20, std_dev=2.0, vol_multiplier=1.5):
        self.period = period
        self.std_dev = std_dev
        self.vol_mult = vol_multiplier

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        upper, mid, lower = _bollinger(df["Close"], self.period, self.std_dev)
        vol_ma = df["Volume"].rolling(20).mean()

        breakout = (df["Close"] > upper) & (df["Volume"] > vol_ma * self.vol_mult)
        breakdown = (df["Close"] < lower) & (df["Volume"] > vol_ma * self.vol_mult)

        df["signal"] = 0
        df.loc[breakout, "signal"] = 1
        df.loc[breakdown, "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 2.0 * atr
        df["target"] = df["Close"] + 3.0 * atr
        return df


# ---------------------------------------------------------------------------
# 7. Supertrend — ATR-based trend following (Seban, widely used on NSE)
# ---------------------------------------------------------------------------

class Supertrend:
    name = "Supertrend"

    def __init__(self, period=7, multiplier=3.0):
        self.period = period
        self.mult = multiplier

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        atr = _atr(df["High"], df["Low"], df["Close"], self.period)
        hl2 = (df["High"] + df["Low"]) / 2

        upper_band = hl2 + self.mult * atr
        lower_band = hl2 - self.mult * atr

        supertrend = pd.Series(np.nan, index=df.index)
        direction = pd.Series(1, index=df.index)  # 1=bullish, -1=bearish

        for i in range(1, len(df)):
            prev_upper = upper_band.iloc[i - 1]
            prev_lower = lower_band.iloc[i - 1]
            prev_close = df["Close"].iloc[i - 1]

            upper_band.iloc[i] = min(upper_band.iloc[i], prev_upper) if prev_close <= prev_upper else upper_band.iloc[i]
            lower_band.iloc[i] = max(lower_band.iloc[i], prev_lower) if prev_close >= prev_lower else lower_band.iloc[i]

            if df["Close"].iloc[i] > upper_band.iloc[i - 1]:
                direction.iloc[i] = 1
            elif df["Close"].iloc[i] < lower_band.iloc[i - 1]:
                direction.iloc[i] = -1
            else:
                direction.iloc[i] = direction.iloc[i - 1]

            supertrend.iloc[i] = lower_band.iloc[i] if direction.iloc[i] == 1 else upper_band.iloc[i]

        prev_dir = direction.shift(1)
        df["signal"] = 0
        df.loc[(direction == 1) & (prev_dir == -1), "signal"] = 1
        df.loc[(direction == -1) & (prev_dir == 1), "signal"] = -1

        df["stop_loss"] = supertrend
        df["target"] = df["Close"] + 2.0 * atr
        return df


# ---------------------------------------------------------------------------
# 8. RSI_BB_Confluence — RSI oversold at Bollinger lower band
# ---------------------------------------------------------------------------

class RSI_BB_Confluence:
    name = "RSI_BB_Confluence"

    def __init__(self, rsi_low=35, rsi_high=65, bb_period=20):
        self.rsi_low = rsi_low
        self.rsi_high = rsi_high
        self.bb_period = bb_period

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        rsi = _rsi(df["Close"])
        upper, mid, lower = _bollinger(df["Close"], self.bb_period)

        buy = (rsi < self.rsi_low) & (df["Close"] < lower)
        sell = (rsi > self.rsi_high) & (df["Close"] > upper)

        df["signal"] = 0
        df.loc[buy, "signal"] = 1
        df.loc[sell, "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 1.5 * atr
        df["target"] = mid
        return df


# ---------------------------------------------------------------------------
# 9. Stochastic_Reversal — %K/%D crossover in oversold/overbought zone
# ---------------------------------------------------------------------------

class Stochastic_Reversal:
    name = "Stochastic_Reversal"

    def __init__(self, oversold=20, overbought=80):
        self.oversold = oversold
        self.overbought = overbought

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        k, d = _stochastic(df["High"], df["Low"], df["Close"])
        prev_k = k.shift(1)
        prev_d = d.shift(1)

        buy = (prev_k < prev_d) & (k > d) & (k < self.oversold + 20)
        sell = (prev_k > prev_d) & (k < d) & (k > self.overbought - 20)

        df["signal"] = 0
        df.loc[buy, "signal"] = 1
        df.loc[sell, "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 1.5 * atr
        df["target"] = df["Close"] + 2.0 * atr
        return df


# ---------------------------------------------------------------------------
# 10. ADX_Trend — trade only when ADX > 25 (trend is strong)
# ---------------------------------------------------------------------------

class ADX_Trend:
    name = "ADX_Trend"

    def __init__(self, adx_threshold=25, ema_fast=9, ema_slow=21):
        self.threshold = adx_threshold
        self.fast = ema_fast
        self.slow = ema_slow

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        adx, di_pos, di_neg = _adx(df["High"], df["Low"], df["Close"])
        fast_ema = _ema(df["Close"], self.fast)
        slow_ema = _ema(df["Close"], self.slow)
        trending = adx > self.threshold

        buy = trending & (di_pos > di_neg) & (fast_ema > slow_ema)
        sell = trending & (di_neg > di_pos) & (fast_ema < slow_ema)

        buy_entry = buy & ~buy.shift(1).fillna(value=False).astype(bool)
        sell_entry = sell & ~sell.shift(1).fillna(value=False).astype(bool)

        df["signal"] = 0
        df.loc[buy_entry, "signal"] = 1
        df.loc[sell_entry, "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 2.0 * atr
        df["target"] = df["Close"] + 3.0 * atr
        return df


# ---------------------------------------------------------------------------
# 11. Momentum_Breakout — N-period price channel breakout
# ---------------------------------------------------------------------------

class Momentum_Breakout:
    name = "Momentum_Breakout"

    def __init__(self, lookback=20, vol_multiplier=1.3):
        self.lookback = lookback
        self.vol_mult = vol_multiplier

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        rolling_high = df["High"].rolling(self.lookback).max().shift(1)
        rolling_low = df["Low"].rolling(self.lookback).min().shift(1)
        vol_ma = df["Volume"].rolling(20).mean()

        breakout = (df["Close"] > rolling_high) & (df["Volume"] > vol_ma * self.vol_mult)
        breakdown = (df["Close"] < rolling_low) & (df["Volume"] > vol_ma * self.vol_mult)

        df["signal"] = 0
        df.loc[breakout, "signal"] = 1
        df.loc[breakdown, "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 2.0 * atr
        df["target"] = df["Close"] + 3.0 * atr
        return df


# ---------------------------------------------------------------------------
# 12. ORB — Opening Range Breakout (Toby Crabel, adapted for 15m candles)
#     Uses first 15m candle of day as the opening range.
#     Only valid for intraday (15m) data.
# ---------------------------------------------------------------------------

class ORB:
    name = "ORB"

    def __init__(self, sl_atr_mult=1.0, target_rr=2.0):
        self.sl_mult = sl_atr_mult
        self.target_rr = target_rr

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["signal"] = 0
        df["stop_loss"] = np.nan
        df["target"] = np.nan

        if not hasattr(df.index, "date"):
            return df

        atr = _atr(df["High"], df["Low"], df["Close"])

        for day, group in df.groupby(df.index.date):
            if len(group) < 2:
                continue
            orb_high = group["High"].iloc[0]
            orb_low = group["Low"].iloc[0]
            orb_range = orb_high - orb_low

            for i in range(1, len(group)):
                idx = group.index[i]
                price = group["Close"].iloc[i]
                atr_val = atr.loc[idx]

                if price > orb_high + 0.1 * orb_range:
                    df.at[idx, "signal"] = 1
                    df.at[idx, "stop_loss"] = price - self.sl_mult * atr_val
                    df.at[idx, "target"] = price + self.target_rr * self.sl_mult * atr_val
                    break
                elif price < orb_low - 0.1 * orb_range:
                    df.at[idx, "signal"] = -1
                    df.at[idx, "stop_loss"] = price + self.sl_mult * atr_val
                    df.at[idx, "target"] = price - self.target_rr * self.sl_mult * atr_val
                    break

        return df


# ---------------------------------------------------------------------------
# 13. VWAP_Reversion — trade deviations from intraday VWAP
#     Only valid for intraday (15m) data.
# ---------------------------------------------------------------------------

class VWAP_Reversion:
    name = "VWAP_Reversion"

    def __init__(self, deviation_pct=0.5):
        self.dev_pct = deviation_pct / 100.0

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        try:
            vwap = _vwap(df)
        except Exception:
            df["signal"] = 0
            return df

        deviation = (df["Close"] - vwap) / vwap
        rsi = _rsi(df["Close"])

        buy = (deviation < -self.dev_pct) & (rsi < 45)
        sell = (deviation > self.dev_pct) & (rsi > 55)

        df["signal"] = 0
        df.loc[buy, "signal"] = 1
        df.loc[sell, "signal"] = -1

        atr = _atr(df["High"], df["Low"], df["Close"])
        df["stop_loss"] = df["Close"] - 1.5 * atr
        df["target"] = vwap
        return df


# ---------------------------------------------------------------------------
# 14. ML_Logistic — logistic regression on indicator features
# ---------------------------------------------------------------------------

class ML_Logistic:
    name = "ML_Logistic"

    def __init__(self, train_frac=0.6, lookahead=4, ret_threshold=0.003):
        self.train_frac = train_frac
        self.lookahead = lookahead
        self.threshold = ret_threshold

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["signal"] = 0
        df["stop_loss"] = np.nan
        df["target"] = np.nan

        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            return df

        rsi = _rsi(df["Close"])
        macd_line, signal_line, macd_hist = _macd(df["Close"])
        ema9 = _ema(df["Close"], 9)
        ema21 = _ema(df["Close"], 21)
        upper, mid, lower = _bollinger(df["Close"])
        adx, di_pos, di_neg = _adx(df["High"], df["Low"], df["Close"])
        atr = _atr(df["High"], df["Low"], df["Close"])
        k, d = _stochastic(df["High"], df["Low"], df["Close"])

        feat = pd.DataFrame({
            "rsi": rsi,
            "macd_hist": macd_hist,
            "ema_diff": (ema9 - ema21) / df["Close"],
            "bb_pos": (df["Close"] - lower) / (upper - lower + 1e-9),
            "adx": adx,
            "stoch_k": k,
            "atr_pct": atr / df["Close"],
            "vol_ratio": df["Volume"] / df["Volume"].rolling(20).mean(),
        }, index=df.index).fillna(0)

        # Label: 1 if future return > threshold, 0 if < -threshold, NaN otherwise
        fut_ret = df["Close"].shift(-self.lookahead) / df["Close"] - 1
        labels = pd.Series(np.nan, index=df.index)
        labels[fut_ret > self.threshold] = 1
        labels[fut_ret < -self.threshold] = 0

        split_idx = int(len(df) * self.train_frac)
        train_mask = (labels.index < df.index[split_idx]) & labels.notna()
        test_mask = (labels.index >= df.index[split_idx]) & labels.notna()

        if train_mask.sum() < 30 or test_mask.sum() < 10:
            return df

        X_train = feat[train_mask].values
        y_train = labels[train_mask].values
        X_test = feat[test_mask].values

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        model = LogisticRegression(max_iter=200, C=0.5)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]

        test_indices = feat[test_mask].index
        for idx, prob in zip(test_indices, proba):
            if prob > 0.65:
                df.at[idx, "signal"] = 1
            elif prob < 0.35:
                df.at[idx, "signal"] = -1

        atr_series = atr
        df["stop_loss"] = df["Close"] - 1.5 * atr_series
        df["target"] = df["Close"] + 2.0 * atr_series
        return df


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ALL_STRATEGIES = [
    CurrentBot(),
    RSI_Reversal(),
    MACD_Crossover(),
    EMA_Crossover(),
    Bollinger_Reversion(),
    Bollinger_Breakout(),
    Supertrend(),
    RSI_BB_Confluence(),
    Stochastic_Reversal(),
    ADX_Trend(),
    Momentum_Breakout(),
    ORB(),
    VWAP_Reversion(),
    ML_Logistic(),
]
