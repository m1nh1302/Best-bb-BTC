import numpy as np
import pandas as pd
import joblib  
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
import matplotlib.pyplot as plt

from backtesting import Strategy
from backtesting.lib import crossover
import pandas as pd
import numpy as np

# ---------- Helpers ----------
def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()

def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=1).mean()

def tr_series(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    a = (high - low).abs()
    b = (high - prev_close).abs()
    c = (low - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)

def keltner_channels(source: pd.Series,
                     high: pd.Series,
                     low: pd.Series,
                     use_true_range: bool,
                     length: int,
                     mult: float):
    ma = sma(source, length)
    rng = tr_series(high, low, source) if use_true_range else (high - low)
    rng_ma = sma(rng, length)
    upper = ma + rng_ma * mult
    lower = ma - rng_ma * mult
    return ma, upper, lower

def adx_plus_minus(high: pd.Series, low: pd.Series, close: pd.Series, dilen: int, adxlen: int):
    up = high.diff()
    down = -low.diff()

    trr = tr_series(high, low, close).rolling(dilen, min_periods=1).mean()  # rma approx
    plus = (pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
            .rolling(dilen, min_periods=1).mean()) / trr
    minus = (pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
             .rolling(dilen, min_periods=1).mean()) / trr

    plus = (plus.replace([np.inf, -np.inf], np.nan) * 100).fillna(0.0)
    minus = (minus.replace([np.inf, -np.inf], np.nan) * 100).fillna(0.0)

    summ = (plus + minus).replace(0, np.nan)
    dx = ((plus - minus).abs() / summ) * 100
    adx = dx.rolling(adxlen, min_periods=1).mean()  # rma approx
    return adx.fillna(0.0), plus, minus

# ---------- Strategy ----------
class KeltnerDMILong(Strategy):
    # === Pine params (có thể optimize) ===
    ribbon_period: int = 46      # EMA/SMA trend lookback
    use_true_range: bool = True  # Keltner: dùng True Range
    length: int = 81             # Keltner length
    mult: float = 2.5            # Keltner multiplier

    dilen: int = 19              # DI length
    adxlen: int = 10             # ADX smoothing
    benchmark: int = 27          # DMI benchmark (so sánh với +DI)

    long_tp1_pct: float = 4.5    # %
    long_tp1_qty_pct: int = 15   # % vị thế hiện tại
    long_tp2_pct: float = 20.0   # %
    long_tp2_qty_pct: int = 100  # % phần còn lại (đặt 100 để đóng hết)
    long_sl_pct: float = 4.0     # %

    def init(self):
        o, h, l, c = map(pd.Series, (self.data.Open, self.data.High, self.data.Low, self.data.Close))

        # Trend lines
        self.lead1 = self.I(lambda x, n: ema(pd.Series(x), n).values, self.data.Close, self.ribbon_period)
        self.lead2 = self.I(lambda x, n: sma(pd.Series(x), n).values, self.data.Close, self.ribbon_period)

        # Keltner Channels
        def _kel(src, hh, ll, utr, n, m):
            ma, up, lo = keltner_channels(pd.Series(src), pd.Series(hh), pd.Series(ll), bool(utr), int(n), float(m))
            return np.vstack([ma.values, up.values, lo.values])  # shape (3, len)
        self.kelt = self.I(_kel, self.data.Close, self.data.High, self.data.Low,
                           int(self.use_true_range), self.length, self.mult)
        # indices: 0=ma, 1=upper, 2=lower

        # ADX / +DI / -DI
        def _adxpp(hh, ll, cc, di_n, ax_n):
            adx, plus, minus = adx_plus_minus(pd.Series(hh), pd.Series(ll), pd.Series(cc), int(di_n), int(ax_n))
            return np.vstack([adx.values, plus.values, minus.values])
        self.dmi = self.I(_adxpp, self.data.High, self.data.Low, self.data.Close, self.dilen, self.adxlen)
        # indices: 0=adx, 1=+DI, 2=-DI

        # flags cho partial TP
        self._tp1_hit = False
        self._tp2_hit = False

        self._entry_price = None   # <— lưu giá vào lệnh hiện tại
        self._tp1_hit = False
        self._tp2_hit = False

    def next(self):
        i = -1
        price_o = float(self.data.Open[i])
        price_c = float(self.data.Close[i])
        price_l = float(self.data.Low[i])

        # chặn NaN
        if not np.isfinite(price_o) or not np.isfinite(price_c) or not np.isfinite(price_l):
            return

        kel_mid = float(self.kelt[0][i])
        kel_up  = float(self.kelt[1][i])
        kel_low = float(self.kelt[2][i])

        adx      = float(self.dmi[0][i])
        di_plus  = float(self.dmi[1][i])
        di_minus = float(self.dmi[2][i])

        UT = self.lead2[i] < self.lead1[i]

        entry_long = (price_o > kel_low) and (price_o < kel_up) and (price_c > kel_up) \
                    and (di_plus > di_minus) and (di_plus > self.benchmark)

        # ----- Fallback: nếu chưa có entry_price thì dùng close hiện tại -----
        ref_price = self._entry_price if (self._entry_price is not None) else price_c

        # Tính levels từ ref_price (giống Pine: % quanh avg price)
        tp1 = ref_price * (1 + self.long_tp1_pct / 100.0)
        tp2 = ref_price * (1 + self.long_tp2_pct / 100.0)
        sl_level = ref_price * (1 - self.long_sl_pct / 100.0)

        if UT:
            # Entry
            if (not self.position) and entry_long:
                self.buy()
                # ghi nhận entry_price ngay khi vào (ước lượng bằng close hiện tại)
                self._entry_price = price_c
                self._tp1_hit = False
                self._tp2_hit = False

            # Quản trị lệnh & TP/SL
            if self.position:
                # --- TP1: SELL một phần (size phải là số nguyên) ---
                if (not self._tp1_hit) and (price_c >= tp1) and self.position.size > 0:
                    frac = max(0.0, min(1.0, self.long_tp1_qty_pct / 100.0))
                    units_to_close = int(round(self.position.size * frac))
                    units_to_close = max(1, min(units_to_close, int(round(self.position.size))))
                    if units_to_close >= 1:
                        self.sell(size=units_to_close)
                        self._tp1_hit = True

                # --- TP2: SELL hết phần còn lại ---
                if (not self._tp2_hit) and (price_c >= tp2) and self.position.size > 0:
                    remaining = int(round(self.position.size))
                    if remaining >= 1:
                        self.sell(size=remaining)
                        self._tp2_hit = True
                        self._entry_price = None  # reset vì đã thoát hết

                # --- Exit điều kiện Pine: close < lower OR low < SL ---
                if (price_c < kel_low) or (price_l < sl_level):
                    if self.position.size > 0:
                        remaining = int(round(self.position.size))
                        if remaining >= 1:
                            self.sell(size=remaining)
                    self._tp1_hit = False
                    self._tp2_hit = False
                    self._entry_price = None
        else:
            # Ngoài uptrend → đóng nếu còn vị thế
            if self.position and self.position.size > 0:
                remaining = int(round(self.position.size))
                if remaining >= 1:
                    self.sell(size=remaining)
            self._tp1_hit = False
            self._tp2_hit = False
            self._entry_price = None



datas = joblib.load('/home/dmin/CODE/BACKTEST/data/1h.joblib')
df = datas['BTCUSDT'].copy()
df.columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
df.set_index('Date', inplace=True)
df.index = pd.to_datetime(df.index, utc=True)
df = df[['Open', 'High', 'Low', 'Close', 'Volume']].sort_index()

bt = Backtest(df, KeltnerDMILong,
              cash=10_000_000_000, commission=0.0007, exclusive_orders=True)

# chạy 1 set mặc định
stats = bt.run()
print(stats[['Return [%]','Max. Drawdown [%]','# Trades']])

# optimize (ví dụ)
best = bt.optimize(
    ribbon_period=range(30, 61, 5),
    length=range(60, 101, 5),
    mult=[2.0, 2.5, 3.0],
    dilen=[14, 19, 25],
    adxlen=[10, 14, 20],
    benchmark=[20, 23, 27, 30],
    long_tp1_pct=[3.0, 4.5, 6.0],
    long_tp1_qty_pct=[10, 15, 25],
    long_tp2_pct=[15, 20, 25],
    long_sl_pct=[3.0, 4.0, 5.0],
    maximize=lambda s: s['Return [%]']  # hoặc dùng Sortino như bạn đã set up
)
print(best)