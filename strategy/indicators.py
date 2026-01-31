import pandas as pd
import numpy as np
from typing import Tuple, Optional

class TechnicalIndicators: 
      
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """
        Calculate Average True Range (ATR) using Wilder's smoothing method.
        This is the standard method used by most trading platforms.
        """
        # Calculate True Range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        
        # True Range is the maximum of the three
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # Calculate ATR using Wilder's smoothing
        atr = pd.Series(index=true_range.index, dtype=float)
        
        # Need at least period data points
        if len(true_range) < period:
            return atr
        
        # First ATR is simple average of first 'period' True Range values
        # Skip the first NaN from shift() and use next 'period' values
        atr.iloc[period-1] = true_range.iloc[1:period+1].mean()
        
        # Subsequent ATR values using Wilder's smoothing
        # Formula: ATR = [(Previous ATR × (period-1)) + Current TR] / period
        for i in range(period, len(true_range)):
            atr.iloc[i] = (atr.iloc[i-1] * (period - 1) + true_range.iloc[i]) / period
        
        return atr
    
    @staticmethod
    def macd(data: pd.Series, fast_period: int = 12, slow_period: int = 26, signal_period: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:

        # Calculate EMAs
        ema_fast = data.ewm(span=fast_period, adjust=False).mean()
        ema_slow = data.ewm(span=slow_period, adjust=False).mean()
        
        # MACD line
        macd_line = ema_fast - ema_slow
        
        # Signal line (EMA of MACD line)
        signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
        
        # Histogram (MACD - Signal)
        histogram = macd_line - signal_line
        
        return macd_line, signal_line, histogram
    
    @staticmethod
    def volume_oscillator(volume: pd.Series, fast_period: int = 5, slow_period: int = 10) -> pd.Series:
        """
        Calculate Volume Oscillator
        Formula: (EMA5 - EMA10) / EMA10 * 100
        """
        vol_ema_fast = volume.ewm(span=fast_period, adjust=False).mean()
        vol_ema_slow = volume.ewm(span=slow_period, adjust=False).mean()
        
        # Calculate volume oscillator
        vol_osc = (vol_ema_fast - vol_ema_slow) / vol_ema_slow * 100
        
        return vol_osc.fillna(0)
    
    @staticmethod
    def rsi(close: pd.Series, rsi_length: int = 14) -> pd.Series:
        """
        Calculate RSI (Relative Strength Index)
        """
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).ewm(alpha=1/rsi_length, adjust=False, min_periods=rsi_length).mean()
        loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/rsi_length, adjust=False, min_periods=rsi_length).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)
    
    @staticmethod
    def fisher(high: pd.Series, low: pd.Series, fs_length: int = 9) -> Tuple[pd.Series, pd.Series]:
        """
        Calculate FS (Fisher Transform) and TR (Trigger) indicators
        Returns: (fisher, trigger)
        """
        # Preserve original index
        original_index = high.index
        
        high_vals = high.values
        low_vals = low.values
        median = (high_vals + low_vals) / 2
        
        value = np.zeros(len(median))
        fs = np.zeros(len(median))
        tr = np.zeros(len(median))
        
        # Initialize first values
        value[0] = 0
        fs[0] = 0
        tr[0] = 0
        
        for i in range(1, len(median)):
            if i < fs_length:
                # Not enough data for full window, use simple calculation
                window = median[:i+1]
                max_h = np.max(window)
                min_l = np.min(window)
            else:
                window = median[i-fs_length+1:i+1]
                max_h = np.max(window)
                min_l = np.min(window)
            
            if max_h != min_l:
                val = 0.33 * 2 * ((median[i] - min_l)/(max_h - min_l) - 0.5) + 0.67 * value[i-1]
                val = np.clip(val, -0.999, 0.999)
                value[i] = val
                fs[i] = 0.5 * np.log((1 + val)/(1 - val)) + 0.5 * fs[i-1]
                tr[i] = fs[i-1]
            else:
                value[i] = 0
                fs[i] = fs[i-1]
                tr[i] = tr[i-1]
        
        # Convert back to Series with original index
        fisher_series = pd.Series(fs, index=original_index)
        trigger_series = pd.Series(tr, index=original_index)
        
        return fisher_series, trigger_series