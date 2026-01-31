import requests
import pandas as pd
from datetime import datetime, timedelta
import time

def fetch_binance_futures_klines(symbol, interval, start_time, end_time):
    """
    Fetch historical kline/candlestick data from Binance Futures
    
    Args:
        symbol: Trading pair (e.g., 'BTCUSDT')
        interval: Kline interval (e.g., '1h', '4h', '1d')
        start_time: Start timestamp in milliseconds
        end_time: End timestamp in milliseconds
    """
    base_url = "https://fapi.binance.com/fapi/v1/klines"
    all_data = []
    
    current_start = start_time
    limit = 1500  # Binance max limit per request
    
    print(f"Fetching {symbol} data from {datetime.fromtimestamp(start_time/1000)} to {datetime.fromtimestamp(end_time/1000)}")
    
    while current_start < end_time:
        params = {
            'symbol': symbol,
            'interval': interval,
            'startTime': current_start,
            'endTime': end_time,
            'limit': limit
        }
        
        try:
            response = requests.get(base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            if not data:
                break
            
            all_data.extend(data)
            
            # Update start time to the last candle's close time + 1ms
            current_start = data[-1][6] + 1
            
            print(f"Fetched {len(data)} candles. Total: {len(all_data)}. Last timestamp: {datetime.fromtimestamp(data[-1][0]/1000)}")
            
            # Rate limiting - be nice to the API
            time.sleep(0.5)
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data: {e}")
            time.sleep(5)
            continue
    
    return all_data

def process_klines_to_dataframe(klines):
    """
    Convert raw kline data to a pandas DataFrame
    """
    df = pd.DataFrame(klines, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades', 'taker_buy_base',
        'taker_buy_quote', 'ignore'
    ])
    
    # Convert timestamp to datetime and rename to open_time
    df['open_time'] = pd.to_datetime(df['timestamp'], unit='ms')
    
    # Convert string values to float for OHLCV columns
    numeric_columns = ['open', 'high', 'low', 'close', 'volume']
    df[numeric_columns] = df[numeric_columns].astype(float)
    
    # Select only the required columns: open_time, open, high, low, close, volume
    df = df[['open_time', 'open', 'high', 'low', 'close', 'volume']]
    
    return df

def main():
    # Configuration
    symbol = 'BTCUSDT'
    interval = '5m'  # 1-hour candles
    
    start_date = datetime(2020, 1, 1)
    end_date = datetime(2022, 12, 31, 23, 59, 59)
    
    # Convert to milliseconds
    start_time = int(start_date.timestamp() * 1000)
    end_time = int(end_date.timestamp() * 1000)
    
    print(f"Starting data fetch for {symbol} perpetual futures")
    print(f"Interval: {interval}")
    print(f"Date range: {start_date} to {end_date}")
    print("-" * 60)
    
    # Fetch the data
    klines = fetch_binance_futures_klines(symbol, interval, start_time, end_time)
    
    if not klines:
        print("No data fetched!")
        return
    
    print(f"\nTotal candles fetched: {len(klines)}")
    print("Processing data...")
    
    # Convert to DataFrame
    df = process_klines_to_dataframe(klines)
    
    # Save to CSV
    output_filename = 'btcusdt_binance_futures_5m_202001_to_202212.csv'
    df.to_csv(output_filename, index=False)
    
    print(f"\nData saved to: {output_filename}")
    print(f"Total rows: {len(df)}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nLast few rows:")
    print(df.tail())
    print(f"\nData summary:")
    print(df.describe())

if __name__ == "__main__":
    main()
