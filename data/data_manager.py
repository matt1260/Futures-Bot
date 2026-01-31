import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import os
from config.settings import DATA_CONFIG

class DataManager:
    
    def __init__(self):
        self.data_config = DATA_CONFIG
        self.historical_data = None
        
    def load_historical_data(self, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """
        Load historical data from CSV file
        """
        try:
            df = pd.read_csv(self.data_config['csv_file'])
            df['open_time'] = pd.to_datetime(df['open_time'])
            
            # Filter by date range if provided
            if start_date:
                start_dt = pd.to_datetime(start_date)
                df = df[df['open_time'] >= start_dt]
            
            if end_date:
                end_dt = pd.to_datetime(end_date)
                df = df[df['open_time'] <= end_dt]
            
            self.historical_data = df
            return df
            
        except FileNotFoundError:
            print(f"Historical data file not found: {self.data_config['csv_file']}")
            return pd.DataFrame()
        except Exception as e:
            print(f"Error loading historical data: {e}")
            return pd.DataFrame()
    
    def get_data_for_period(self, start_date: str, end_date: str, 
                           timeframe: str = '5m') -> pd.DataFrame:
        """
        Get data for specific period and timeframe
        Note: This implementation assumes 5m data files are used directly
        """
        df = self.load_historical_data(start_date, end_date)
        # Since we use 5m data files directly, no resampling is needed
        return df
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate data quality
        """
        if df.empty:
            return False
        
        required_columns = ['open_time', 'open', 'high', 'low', 'close', 'volume']
        if not all(col in df.columns for col in required_columns):
            return False
        
        # Check for missing values
        if df[required_columns].isnull().any().any():
            print("Warning: Missing values found in data")
        
        # Check for invalid OHLC relationships
        invalid_ohlc = (
            (df['high'] < df['low']) |
            (df['high'] < df['open']) |
            (df['high'] < df['close']) |
            (df['low'] > df['open']) |
            (df['low'] > df['close'])
        )
        
        if invalid_ohlc.any():
            print(f"Warning: {invalid_ohlc.sum()} invalid OHLC relationships found")
        
        return True
    
    def save_results(self, results: pd.DataFrame, filename: str):
        """
        Save results to CSV file
        """
        output_dir = self.data_config['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        
        filepath = os.path.join(output_dir, filename)
        results.to_csv(filepath, index=False)
        print(f"Results saved to: {filepath}")
