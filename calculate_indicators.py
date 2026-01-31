#!/usr/bin/env python3
"""
Script to calculate technical indicators for multi-timeframe strategy:
- 5-min: RSI, Fisher Transform, ATR, Volume Oscillator
- 1-hour: MACD, Fisher Transform (resampled from 5-min data)
and save the results to a CSV file.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from strategy.indicators import TechnicalIndicators
from strategy.strategy import Strategy
from config.settings import STRATEGY_CONFIG

def load_ohlcv_data(file_path):
    """Load OHLCV data from CSV file."""
    print(f"Loading data from {file_path}...")
    
    # Read the CSV file with proper header handling
    df = pd.read_csv(file_path)
    
    # Rename the first column from 'open_time' to 'timestamp' for consistency
    df = df.rename(columns={'open_time': 'timestamp'})
    
    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Convert price columns to float
    price_columns = ['open', 'high', 'low', 'close']
    for col in price_columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Convert volume to float
    df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
    
    print(f"Loaded {len(df)} candles from {df['timestamp'].min()} to {df['timestamp'].max()}")
    return df

def calculate_indicators(df):
    """
    Calculate technical indicators for multi-timeframe strategy
    - 5-min: RSI, Fisher Transform, ATR, Volume Oscillator
    - 1-hour: MACD, Fisher Transform (resampled from 5-min data)
    """
    print("Calculating technical indicators...")
    
    # Initialize indicators calculator
    indicators = TechnicalIndicators()
    
    # Ensure timestamp is datetime and sorted
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # ===== 5-MINUTE TIMEFRAME INDICATORS =====
    
    # Calculate RSI (5-min)
    print(f"  - Calculating RSI ({STRATEGY_CONFIG['rsi_period']}-period)...")
    df['rsi'] = indicators.rsi(df['close'], rsi_length=STRATEGY_CONFIG['rsi_period'])
    
    # Calculate Fisher Transform (5-min)
    print(f"  - Calculating Fisher Transform ({STRATEGY_CONFIG['fisher_period']}-period)...")
    fisher_line, fisher_trigger = indicators.fisher(
        df['high'],
        df['low'],
        fs_length=STRATEGY_CONFIG['fisher_period']
    )
    df['fisher'] = fisher_line
    df['fisher_trigger'] = fisher_trigger
    
    # Calculate ATR (5-min)
    print(f"  - Calculating ATR ({STRATEGY_CONFIG['atr_period']}-period)...")
    df['atr'] = indicators.atr(
        df['high'],
        df['low'],
        df['close'],
        STRATEGY_CONFIG['atr_period']
    )
    
    # Calculate Volume Oscillator (5-min)
    print(f"  - Calculating Volume Oscillator ({STRATEGY_CONFIG['volume_oscillator_fast_period']}, {STRATEGY_CONFIG['volume_oscillator_slow_period']})...")
    df['volume_oscillator'] = indicators.volume_oscillator(
        df['volume'],
        fast_period=STRATEGY_CONFIG['volume_oscillator_fast_period'],
        slow_period=STRATEGY_CONFIG['volume_oscillator_slow_period']
    )
    
    # ===== 1-HOUR TIMEFRAME INDICATORS (MACD and Fisher Transform) =====
    
    print("  - Calculating 1-hour MACD and Fisher Transform (resampled from 5-min data)...")
    
    # Create temporary dataframe with timestamp as index for resampling
    df_temp = df.set_index('timestamp').copy()
    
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
    macd_line_1h, signal_line_1h, histogram_1h = indicators.macd(
        df_1h['close'],
        fast_period=STRATEGY_CONFIG['macd_fast_period'],
        slow_period=STRATEGY_CONFIG['macd_slow_period'],
        signal_period=STRATEGY_CONFIG['macd_signal_period']
    )
    
    # Calculate Fisher Transform on 1-hour timeframe
    fisher_line_1h, fisher_trigger_1h = indicators.fisher(
        df_1h['high'],
        df_1h['low'],
        fs_length=STRATEGY_CONFIG['fisher_period']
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
    df['hour_start'] = df['timestamp'].dt.floor('1h') - pd.Timedelta(hours=1)
    df['macd_histogram_1h'] = df['hour_start'].map(macd_dict)
    df['fisher_1h'] = df['hour_start'].map(fisher_1h_dict)
    df['fisher_trigger_1h'] = df['hour_start'].map(fisher_trigger_1h_dict)
    
    # Drop the temporary hour_start column
    df = df.drop(columns=['hour_start'])
    
    # ===== GENERATE ENTRY SIGNALS =====
    print("  - Generating entry signals and condition flags...")
    
    # Initialize strategy
    strategy = Strategy()
    
    # Strategy expects 'open_time' column, so temporarily rename 'timestamp' to 'open_time'
    df_temp_for_signals = df.copy()
    df_temp_for_signals = df_temp_for_signals.rename(columns={'timestamp': 'open_time'})
    
    # Initialize condition columns with "false" as default
    df['condition_1_fisher_crossover'] = 'false'
    df['condition_2_fisher_5m_threshold'] = 'false'
    df['condition_3_rsi'] = 'false'
    df['condition_4_macd'] = 'false'
    df['condition_5_fisher_1h_threshold'] = 'false'
    
    # Generate entry signals and check each condition
    for i in range(2, len(df_temp_for_signals)):  # Start from index 2 to have double_prev_row
        current_row = df_temp_for_signals.iloc[i]
        prev_row = df_temp_for_signals.iloc[i-1]
        double_prev_row = df_temp_for_signals.iloc[i-2]
        
        # Skip if we don't have enough data
        if (pd.isna(current_row['fisher']) or pd.isna(prev_row['fisher']) or
            pd.isna(current_row['fisher_trigger']) or pd.isna(prev_row['fisher_trigger']) or
            pd.isna(current_row['rsi']) or pd.isna(prev_row['rsi']) or pd.isna(double_prev_row['rsi']) or
            pd.isna(current_row['fisher_1h']) or pd.isna(current_row['fisher_trigger_1h'])):
            continue
        
        # Get MACD values from different 1-hour periods using the hour-based mapping
        # For a 5-min candle at time T, the MACD comes from hour (T - 1 hour)
        current_timestamp = df.iloc[i]['timestamp']
        current_hour = current_timestamp.floor('1h')
        
        # Current hour's MACD: from (current_hour - 1 hour)
        current_hour_macd_key = current_hour - pd.Timedelta(hours=1)
        current_hour_macd = macd_dict.get(current_hour_macd_key)
        
        # Previous hour's MACD: from (current_hour - 2 hours)
        prev_hour_macd_key = current_hour - pd.Timedelta(hours=2)
        prev_hour_macd = macd_dict.get(prev_hour_macd_key)
        
        # Double previous hour's MACD: from (current_hour - 3 hours)
        double_prev_hour_macd_key = current_hour - pd.Timedelta(hours=3)
        double_prev_hour_macd = macd_dict.get(double_prev_hour_macd_key)
        
        # Check MACD conditions only if we have values from different hours
        if (current_hour_macd is None or prev_hour_macd is None or double_prev_hour_macd is None or
            pd.isna(current_hour_macd) or pd.isna(prev_hour_macd) or pd.isna(double_prev_hour_macd)):
            macd_long_condition = False
            macd_short_condition = False
        else:
            # Check Long Entry Conditions for MACD
            macd_long_condition = strategy.check_macd_long_condition(
                current_hour_macd, 
                prev_hour_macd, 
                double_prev_hour_macd
            )
            # Check Short Entry Conditions for MACD
            macd_short_condition = strategy.check_macd_short_condition(
                current_hour_macd, 
                prev_hour_macd, 
                double_prev_hour_macd
            )
        
        # Check Long Entry Conditions (other than MACD)
        fisher_bullish_cross = strategy.check_fisher_bullish_crossover(
            current_row['fisher'], prev_row['fisher'],
            current_row['fisher_trigger'], prev_row['fisher_trigger']
        )
        fisher_long_threshold = strategy.check_fisher_long_threshold(
            current_row['fisher'], current_row['fisher_trigger']
        )
        rsi_long_condition = strategy.check_rsi_long_condition(
            current_row['rsi'], prev_row['rsi'], double_prev_row['rsi']
        )
        fisher_1h_long_threshold = strategy.check_fisher_1h_long_threshold(
            current_row['fisher_1h'], current_row['fisher_trigger_1h']
        )
        
        # Check Short Entry Conditions (other than MACD)
        fisher_bearish_cross = strategy.check_fisher_bearish_crossover(
            current_row['fisher'], prev_row['fisher'],
            current_row['fisher_trigger'], prev_row['fisher_trigger']
        )
        fisher_short_threshold = strategy.check_fisher_short_threshold(
            current_row['fisher'], current_row['fisher_trigger']
        )
        rsi_short_condition = strategy.check_rsi_short_condition(
            current_row['rsi'], prev_row['rsi'], double_prev_row['rsi']
        )
        fisher_1h_short_threshold = strategy.check_fisher_1h_short_threshold(
            current_row['fisher_1h'], current_row['fisher_trigger_1h']
        )
        
        # Set condition flags: "long" if long condition met, "short" if short condition met, "false" if neither
        # Condition 1: Fisher Crossover
        if fisher_bullish_cross:
            df.iloc[i, df.columns.get_loc('condition_1_fisher_crossover')] = 'long'
        elif fisher_bearish_cross:
            df.iloc[i, df.columns.get_loc('condition_1_fisher_crossover')] = 'short'
        else:
            df.iloc[i, df.columns.get_loc('condition_1_fisher_crossover')] = 'false'
        
        # Condition 2: Fisher 5m Threshold
        if fisher_long_threshold:
            df.iloc[i, df.columns.get_loc('condition_2_fisher_5m_threshold')] = 'long'
        elif fisher_short_threshold:
            df.iloc[i, df.columns.get_loc('condition_2_fisher_5m_threshold')] = 'short'
        else:
            df.iloc[i, df.columns.get_loc('condition_2_fisher_5m_threshold')] = 'false'
        
        # Condition 3: RSI
        if rsi_long_condition:
            df.iloc[i, df.columns.get_loc('condition_3_rsi')] = 'long'
        elif rsi_short_condition:
            df.iloc[i, df.columns.get_loc('condition_3_rsi')] = 'short'
        else:
            df.iloc[i, df.columns.get_loc('condition_3_rsi')] = 'false'
        
        # Condition 4: MACD
        if macd_long_condition:
            df.iloc[i, df.columns.get_loc('condition_4_macd')] = 'long'
        elif macd_short_condition:
            df.iloc[i, df.columns.get_loc('condition_4_macd')] = 'short'
        else:
            df.iloc[i, df.columns.get_loc('condition_4_macd')] = 'false'
        
        # Condition 5: Fisher 1h Threshold
        if fisher_1h_long_threshold:
            df.iloc[i, df.columns.get_loc('condition_5_fisher_1h_threshold')] = 'long'
        elif fisher_1h_short_threshold:
            df.iloc[i, df.columns.get_loc('condition_5_fisher_1h_threshold')] = 'short'
        else:
            df.iloc[i, df.columns.get_loc('condition_5_fisher_1h_threshold')] = 'false'
    
    # Generate entry signals using the strategy
    df_with_signals = strategy.generate_entry_signals(df_temp_for_signals)
    
    # Map signal values to text: 1 = "long_entry", -1 = "short_entry", 0 = "No signal"
    df['entry_signal'] = df_with_signals['signal'].map({
        1: 'long_entry',
        -1: 'short_entry',
        0: 'No signal'
    }).fillna('No signal')
    
    print("Indicator calculation completed!")
    return df

def save_indicators_to_csv(df, output_file):
    """Save the data with indicators to CSV file."""
    print(f"Saving results to {output_file}...")
    
    # Select columns to save
    columns_to_save = [
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'rsi', 'fisher', 'fisher_trigger', 'atr',
        'volume_oscillator',
        'macd_histogram_1h', 'fisher_1h', 'fisher_trigger_1h',
        'condition_1_fisher_crossover', 'condition_2_fisher_5m_threshold', 
        'condition_3_rsi', 'condition_4_macd', 'condition_5_fisher_1h_threshold',
        'entry_signal'
    ]
    
    # Create output dataframe
    output_df = df[columns_to_save].copy()
    
    # Round numeric columns for better readability
    numeric_columns = ['open', 'high', 'low', 'close', 'rsi', 'fisher', 'fisher_trigger',
                      'atr', 'volume_oscillator', 'macd_histogram_1h', 'fisher_1h', 'fisher_trigger_1h']
    for col in numeric_columns:
        if col in output_df.columns:
            output_df[col] = output_df[col].round(6)
    
    # Save to CSV
    output_df.to_csv(output_file, index=False)
    print(f"Results saved to {output_file}")
    print(f"Total rows: {len(output_df)}")
    
    return output_df

def print_sample_data(df, num_rows=10):
    """Print sample data for verification."""
    print(f"\nSample data (first {num_rows} rows):")
    print("=" * 120)
    
    # Select key columns for display
    display_columns = ['timestamp', 'close', 'rsi', 'fisher', 'fisher_trigger', 'atr', 'volume', 'volume_oscillator', 
                      'macd_histogram_1h', 'fisher_1h', 'fisher_trigger_1h',
                      'condition_1_fisher_crossover', 'condition_2_fisher_5m_threshold', 
                      'condition_3_rsi', 'condition_4_macd', 'condition_5_fisher_1h_threshold',
                      'entry_signal']
    sample_df = df[display_columns].head(num_rows)
    
    # Format the display
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)
    
    print(sample_df.to_string(index=False))
    print("=" * 120)

def main():
    """Main function."""
    print("=" * 60)
    print("TECHNICAL INDICATORS CALCULATOR")
    print("=" * 60)
    
    # File paths
    input_file = "data/btcusdt_binance_futures_5m_202301_to_202510.csv"
    output_file = "results_indicators/btcusdt_indicators_FT-R-M-A-VO_5m_202301_to_202510.csv"
    
    try:
        # Load OHLCV data
        df = load_ohlcv_data(input_file)
        
        # Calculate indicators
        df_with_indicators = calculate_indicators(df)
        
        # Create output directory if it doesn't exist
        import os
        os.makedirs("results_indicators", exist_ok=True)
        
        # Save to CSV
        output_df = save_indicators_to_csv(df_with_indicators, output_file)
        
        # Print sample data
        print_sample_data(df_with_indicators)
        
        # Print summary statistics
        print(f"\nSummary Statistics:")
        print(f"  - RSI range: {df_with_indicators['rsi'].min():.2f} to {df_with_indicators['rsi'].max():.2f}")
        print(f"  - Fisher range: {df_with_indicators['fisher'].min():.2f} to {df_with_indicators['fisher'].max():.2f}")
        print(f"  - Fisher Trigger range: {df_with_indicators['fisher_trigger'].min():.2f} to {df_with_indicators['fisher_trigger'].max():.2f}")
        print(f"  - ATR range: {df_with_indicators['atr'].min():.2f} to {df_with_indicators['atr'].max():.2f}")
        print(f"  - Volume range: {df_with_indicators['volume'].min():.2f} to {df_with_indicators['volume'].max():.2f}")
        print(f"  - Volume Oscillator range: {df_with_indicators['volume_oscillator'].min():.2f} to {df_with_indicators['volume_oscillator'].max():.2f}")
        print(f"  - MACD Histogram (1h) range: {df_with_indicators['macd_histogram_1h'].min():.2f} to {df_with_indicators['macd_histogram_1h'].max():.2f}")
        print(f"  - Fisher (1h) range: {df_with_indicators['fisher_1h'].min():.2f} to {df_with_indicators['fisher_1h'].max():.2f}")
        print(f"  - Fisher Trigger (1h) range: {df_with_indicators['fisher_trigger_1h'].min():.2f} to {df_with_indicators['fisher_trigger_1h'].max():.2f}")
        
        # Print entry signal statistics
        if 'entry_signal' in df_with_indicators.columns:
            signal_counts = df_with_indicators['entry_signal'].value_counts()
            print(f"\nEntry Signal Statistics:")
            for signal, count in signal_counts.items():
                print(f"  - {signal}: {count} ({count/len(df_with_indicators)*100:.2f}%)")
        
        print(f"\n✅ Successfully calculated indicators and saved to {output_file}")
        
    except FileNotFoundError:
        print(f"❌ Error: Input file '{input_file}' not found!")
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()
