import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from .indicators import TechnicalIndicators
from config.settings import STRATEGY_CONFIG, TRADING_CONFIG

class Strategy:
    
    def __init__(self, config: Dict = None):
        self.config = config or STRATEGY_CONFIG
        self.trading_config = TRADING_CONFIG
        self.indicators = TechnicalIndicators()
        
        # Strategy state
        self.position = None  # 'long', 'short', or None
        self.entry_price = None
        self.stop_loss = None
        self.take_profit = None
        self.trailing_stop = None
        self.signals = []
        
    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate all technical indicators for multi-timeframe strategy
        - 5-min: RSI, Fisher Transform, ATR, Volume Oscillator
        - 1-hour: MACD, Fisher Transform (resampled from 5-min data)
        """
        df_calc = df.copy()
        
        # Ensure open_time is datetime and set as index for resampling
        if 'open_time' not in df_calc.columns:
            raise ValueError("DataFrame must have 'open_time' column")
        
        df_calc['open_time'] = pd.to_datetime(df_calc['open_time'])
        df_calc = df_calc.sort_values('open_time').reset_index(drop=True)
        
        # ===== 5-MINUTE TIMEFRAME INDICATORS =====
        
        # Calculate RSI (5-min)
        df_calc['rsi'] = self.indicators.rsi(df_calc['close'], rsi_length=self.config['rsi_period'])
        
        # Calculate Fisher Transform (5-min)
        fisher_line, fisher_trigger = self.indicators.fisher(
            df_calc['high'],
            df_calc['low'],
            fs_length=self.config['fisher_period']
        )
        df_calc['fisher'] = fisher_line
        df_calc['fisher_trigger'] = fisher_trigger
        
        # Calculate ATR (5-min)
        df_calc['atr'] = self.indicators.atr(
            df_calc['high'],
            df_calc['low'],
            df_calc['close'],
            self.config['atr_period']
        )
        
        # Calculate Volume Oscillator (5-min)
        df_calc['volume_oscillator'] = self.indicators.volume_oscillator(
            df_calc['volume'],
            fast_period=self.config['volume_oscillator_fast_period'],
            slow_period=self.config['volume_oscillator_slow_period']
        )
        
        # Mark candles where volume oscillator is below threshold
        df_calc['vol_osc_low'] = df_calc['volume_oscillator'] < self.config['volume_oscillator_threshold']
        
        # ===== 1-HOUR TIMEFRAME INDICATORS (MACD) =====
        
        # Create temporary dataframe with open_time as index for resampling
        df_temp = df_calc.set_index('open_time').copy()
        
        # Resample 5-min data to 1-hour (OHLC aggregation)
        # label='left' means the label is the start of the interval (e.g., 00:00:00 for 00:00-00:59)
        df_1h = df_temp.resample('1h', label='left', closed='left').agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })
        
        # Calculate MACD on 1-hour timeframe
        macd_line_1h, signal_line_1h, histogram_1h = self.indicators.macd(
            df_1h['close'],
            self.config['macd_fast_period'],
            self.config['macd_slow_period'],
            self.config['macd_signal_period']
        )
        
        # Calculate Fisher Transform on 1-hour timeframe
        fisher_line_1h, fisher_trigger_1h = self.indicators.fisher(
            df_1h['high'],
            df_1h['low'],
            fs_length=self.config['fisher_period']
        )
        
        # Create 1-hour dataframe with MACD histogram and Fisher Transform
        df_1h_indicators = pd.DataFrame({
            'macd_histogram_1h': histogram_1h,
            'fisher_1h': fisher_line_1h,
            'fisher_trigger_1h': fisher_trigger_1h
        }, index=df_1h.index)
        
        # Map 1-hour indicators to 5-minute candles
        # Each 5-min candle gets the indicators from the PREVIOUS 1-hour candle
        # Example: 00:00:00 indicators are used with 01:00:00, 01:05:00, 01:10:00, ..., 01:55:00 candles
        # Create mapping dictionaries: hour_start_time -> indicator value
        macd_dict = df_1h_indicators['macd_histogram_1h'].to_dict()
        fisher_1h_dict = df_1h_indicators['fisher_1h'].to_dict()
        fisher_trigger_1h_dict = df_1h_indicators['fisher_trigger_1h'].to_dict()
        
        # For each 5-min candle, get the PREVIOUS hour start time and look up the indicator values
        # Subtract 1 hour to get the previous hour's indicators
        df_calc['hour_start'] = df_calc['open_time'].dt.floor('1h') - pd.Timedelta(hours=1)
        df_calc['macd_histogram_1h'] = df_calc['hour_start'].map(macd_dict)
        df_calc['fisher_1h'] = df_calc['hour_start'].map(fisher_1h_dict)
        df_calc['fisher_trigger_1h'] = df_calc['hour_start'].map(fisher_trigger_1h_dict)
        
        # Drop the temporary hour_start column
        df_calc = df_calc.drop(columns=['hour_start'])
        
        return df_calc
    
    def check_fisher_bullish_crossover(self, current_fisher, prev_fisher, current_trigger, prev_trigger):
        """
        Check for Fisher bullish crossover (Fisher crosses above Trigger)
        """
        return prev_fisher <= prev_trigger and current_fisher >= current_trigger
    
    def check_fisher_bearish_crossover(self, current_fisher, prev_fisher, current_trigger, prev_trigger):
        """
        Check for Fisher bearish crossover (Fisher crosses below Trigger)
        """
        return prev_fisher >= prev_trigger and current_fisher <= current_trigger
    
    def check_fisher_long_threshold(self, fisher, trigger):
        """
        Check if Fisher line and trigger line >= threshold
        """
        threshold = self.config['fisher_long_threshold']
        return fisher <= threshold and trigger <= threshold
    
    def check_fisher_short_threshold(self, fisher, trigger):
        """
        Check if Fisher line and trigger line <= threshold
        """
        threshold = self.config['fisher_short_threshold']
        return fisher >= threshold and trigger >= threshold
    
    def check_fisher_1h_long_threshold(self, fisher_1h, fisher_trigger_1h):
        """
        Check if 1-hour Fisher line and trigger line <= threshold
        """
        threshold = self.config['fisher_1h_long_threshold']
        return fisher_1h <= threshold and fisher_trigger_1h <= threshold
    
    def check_fisher_1h_short_threshold(self, fisher_1h, fisher_trigger_1h):
        """
        Check if 1-hour Fisher line and trigger line >= threshold
        """
        threshold = self.config['fisher_1h_short_threshold']
        return fisher_1h >= threshold and fisher_trigger_1h >= threshold
    
    def check_rsi_long_condition(self, current_rsi, prev_rsi, double_prev_rsi):
        """
        Check if RSI values of 3 candles (current, previous, double previous) <= threshold
        """
        threshold = self.config['rsi_long_threshold']
        return (current_rsi <= threshold and prev_rsi <= threshold and double_prev_rsi <= threshold)
    
    def check_rsi_short_condition(self, current_rsi, prev_rsi, double_prev_rsi):
        """
        Check if RSI values of 3 candles (current, previous, double previous) >= threshold
        """
        threshold = self.config['rsi_short_threshold']
        return (current_rsi >= threshold and prev_rsi >= threshold and double_prev_rsi >= threshold)
    
    def check_macd_long_condition(self, current_histogram, prev_histogram, double_prev_histogram):
        """
        Check if MACD histogram is increasing: current > previous > double previous
        """
        return (current_histogram > prev_histogram and prev_histogram > double_prev_histogram)
    
    def check_macd_short_condition(self, current_histogram, prev_histogram, double_prev_histogram):
        """
        Check if MACD histogram is decreasing: current < previous < double previous
        """
        return (current_histogram < prev_histogram and prev_histogram < double_prev_histogram)

    def generate_entry_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate entry signals (buy/sell) based on new multi-timeframe strategy rules        
        """
        df_signals = df.copy()
        df_signals['signal'] = 0  # 0: hold, 1: buy, -1: sell
        df_signals['signal_type'] = ''
        
        # === Volatility / regime filter: compute rolling ATR mean ===
        atr_window = self.config.get('atr_volatility_window', 20)
        df_signals['atr_avg'] = df_signals['atr'].rolling(window=atr_window, min_periods=1).mean()
        atr_multiplier = self.config.get('atr_volatility_threshold_multiplier', 1.0)

        # Create a mapping of hour -> MACD value for efficient lookup
        # Each 5-min candle has MACD from (its hour - 1 hour)
        # So we create a dict: hour -> MACD value by looking at the first candle of each hour
        df_signals['current_hour'] = df_signals['open_time'].dt.floor('1h')
        macd_hour_dict = {}
        for hour in df_signals['current_hour'].unique():
            # Get the first candle of this hour and its MACD value (which is from previous hour)
            hour_candles = df_signals[df_signals['current_hour'] == hour]
            if not hour_candles.empty and not pd.isna(hour_candles.iloc[0]['macd_histogram_1h']):
                # The MACD value in this hour's candles is from (hour - 1)
                macd_hour_dict[hour - pd.Timedelta(hours=1)] = hour_candles.iloc[0]['macd_histogram_1h']
        
        for i in range(2, len(df_signals)):  # Start from index 2 to have double_prev_row
            current_row = df_signals.iloc[i]
            prev_row = df_signals.iloc[i-1]
            double_prev_row = df_signals.iloc[i-2]
            
            # Skip if we don't have enough data
            if (pd.isna(current_row['fisher']) or pd.isna(prev_row['fisher']) or
                pd.isna(current_row['fisher_trigger']) or pd.isna(prev_row['fisher_trigger']) or
                pd.isna(current_row['rsi']) or pd.isna(prev_row['rsi']) or pd.isna(double_prev_row['rsi']) or
                pd.isna(current_row['fisher_1h']) or pd.isna(current_row['fisher_trigger_1h'])):
                continue
            
            # Get MACD values from different 1-hour periods
            current_timestamp = current_row['open_time']
            current_hour = current_timestamp.floor('1h')
            
            # Current hour's MACD: from (current_hour - 1 hour)
            current_hour_macd_key = current_hour - pd.Timedelta(hours=1)
            current_hour_macd = macd_hour_dict.get(current_hour_macd_key)
            
            # Previous hour's MACD: from (current_hour - 2 hours)
            prev_hour_macd_key = current_hour - pd.Timedelta(hours=2)
            prev_hour_macd = macd_hour_dict.get(prev_hour_macd_key)
            
            # Double previous hour's MACD: from (current_hour - 3 hours)
            double_prev_hour_macd_key = current_hour - pd.Timedelta(hours=3)
            double_prev_hour_macd = macd_hour_dict.get(double_prev_hour_macd_key)
            
            # Check MACD conditions only if we have values from different hours
            if (current_hour_macd is None or prev_hour_macd is None or double_prev_hour_macd is None or
                pd.isna(current_hour_macd) or pd.isna(prev_hour_macd) or pd.isna(double_prev_hour_macd)):
                macd_long_condition = False
                macd_short_condition = False
            else:
                # Check Long Entry Conditions for MACD
                macd_long_condition = self.check_macd_long_condition(
                    current_hour_macd, 
                    prev_hour_macd, 
                    double_prev_hour_macd
                )
                # Check Short Entry Conditions for MACD
                macd_short_condition = self.check_macd_short_condition(
                    current_hour_macd, 
                    prev_hour_macd, 
                    double_prev_hour_macd
                )
            
            # Long Entry Conditions
            fisher_bullish_cross = self.check_fisher_bullish_crossover(
                current_row['fisher'], prev_row['fisher'],
                current_row['fisher_trigger'], prev_row['fisher_trigger']
            )
            fisher_long_threshold = self.check_fisher_long_threshold(
                current_row['fisher'], current_row['fisher_trigger']
            )
            rsi_long_condition = self.check_rsi_long_condition(
                current_row['rsi'], prev_row['rsi'], double_prev_row['rsi']
            )
            fisher_1h_long_threshold = self.check_fisher_1h_long_threshold(
                current_row['fisher_1h'], current_row['fisher_trigger_1h']
            )
            
            # ATR volatility condition: only enter if current ATR >= rolling average * multiplier
            atr_ok = (not pd.isna(current_row['atr']) and not pd.isna(current_row['atr_avg']) and
                      (current_row['atr'] >= current_row['atr_avg'] * atr_multiplier))

            if (fisher_bullish_cross and fisher_long_threshold and 
                fisher_1h_long_threshold and rsi_long_condition and macd_long_condition and atr_ok):
            
                df_signals.iloc[i, df_signals.columns.get_loc('signal')] = 1
                df_signals.iloc[i, df_signals.columns.get_loc('signal_type')] = 'long_entry'

            # Short entries disabled by default; only generate if explicitly allowed
            if self.config.get('allow_shorts', False):
                if (fisher_bearish_cross and fisher_short_threshold and 
                    fisher_1h_short_threshold and rsi_short_condition and macd_short_condition):
                    df_signals.iloc[i, df_signals.columns.get_loc('signal')] = -1
                    df_signals.iloc[i, df_signals.columns.get_loc('signal_type')] = 'short_entry'
            
        
        # Drop the temporary current_hour and atr_avg columns
        df_signals = df_signals.drop(columns=['current_hour', 'atr_avg'])
        
        return df_signals

    def generate_exit_signals(self, df: pd.DataFrame, position_entry_time: datetime = None, position_side: str = None) -> pd.DataFrame:
        """
        Generate exit signals based on volume using time-based candle counting for all position types
        """
        df_signals = df.copy()
        df_signals['exit_signal'] = False
        df_signals['exit_reason'] = ''
        df_signals['volume_exit_signal'] = False
        
        # vol_osc_low is already calculated in calculate_indicators method
        # No need to recalculate here - it's already in the dataframe
        
        # Find position entry point (all positions are passed as parameters in live trading)
        entry_points = []
        
        if position_entry_time is not None and position_side is not None:
            # Find the closest candle to the entry time
            entry_time_ts = pd.to_datetime(position_entry_time)
            time_diffs = abs(df_signals['open_time'] - entry_time_ts)
            closest_original_idx = time_diffs.idxmin()
            
            # Convert original index to current dataframe index
            closest_idx = df_signals.index.get_loc(closest_original_idx)
            
            entry_points.append({
                'index': closest_idx,
                'time': position_entry_time,
                'type': 'position'
            })
        
        # Process volume exits for all entry points using consistent time-based logic
        for entry_point in entry_points:
            entry_idx = entry_point['index']
            entry_time = entry_point['time']
            
            # Look ahead to find exit conditions in subsequent candles
            # Use position-based iteration for proper iloc access
            for j in range(entry_idx, len(df_signals)):
                current_row = df_signals.iloc[j]
                
                # Skip if we don't have enough data (only check volume oscillator data for volume exit logic)
                if pd.isna(current_row['volume_oscillator']):
                    continue
                
                # Check volume oscillator exit condition starting from configured candle after position entry
                # Calculate actual time difference and convert to candle count
                entry_time_ts = pd.to_datetime(entry_time)
                current_time = current_row['open_time']
                
                # Calculate time difference in minutes and round up to next candle boundary (5 minutes = 1 candle)
                time_diff_minutes = (current_time - entry_time_ts).total_seconds() / 60
                candles_since_entry = int(np.ceil(time_diff_minutes / 5)) + 1  # +1 because position entry candle is candle 1
                
                
                # Start checking from configured candle AND ensure we have enough candles to evaluate
                if candles_since_entry >= self.config['volume_exit_start_candle']:
                    # Get the last N candles from current position (not from entry)
                    start_idx = max(entry_idx, j - self.config['volume_candles_check'] + 1)
                    end_idx = j + 1
                    
                    # Count candles with volume oscillator < threshold (0) in the last N candles
                    vol_osc_low_count = df_signals['vol_osc_low'].iloc[start_idx:end_idx].sum()
                    
                    if vol_osc_low_count >= self.config['volume_candles_required']:
                        # Set volume exit signal at current position
                        df_signals.iloc[j, df_signals.columns.get_loc('volume_exit_signal')] = True
                        df_signals.iloc[j, df_signals.columns.get_loc('exit_signal')] = True
                        df_signals.iloc[j, df_signals.columns.get_loc('exit_reason')] = 'volume_exit'
                        # break 
        
        return df_signals   
    
# Keep the old class name for backward compatibility