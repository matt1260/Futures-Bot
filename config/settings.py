# Trading Parameters
TRADING_CONFIG = {
    'symbol': 'BTCUSDT',
    'leverage': 20,
    'starting_balance': 10000,
    'margin_required_percent': 0.3,  # Updated to 30% margin
    'min_balance_threshold_percent': 0.2,
    'taker_fee': 0.0005,

    # Drawdown-based risk reduction: if drawdown exceeds this fraction of starting balance,
    # scale position sizes by `drawdown_risk_reduction_factor`
    'drawdown_risk_reduction_threshold': 0.10,  # 10% drawdown
    'drawdown_risk_reduction_factor': 0.5,  # reduce size to 50% when above threshold
}

# Strategy Parameters
STRATEGY_CONFIG = {
    'timeframe': '5m',

    # MACD Parameters (1-hour timeframe)
    'macd_fast_period': 12,
    'macd_slow_period': 26,
    'macd_signal_period': 9,
    
    # RSI Parameters (5-minute timeframe)
    'rsi_period': 14,
    'rsi_long_threshold': 48,
    'rsi_short_threshold': 52,
    
    # Fisher Transform Parameters (5-minute timeframe)
    'fisher_period': 9,
    'fisher_long_threshold': -0.8,
    'fisher_short_threshold': 0.8,
    
    # Fisher Transform Parameters (1-hour timeframe)
    'fisher_1h_long_threshold': -0.8,
    'fisher_1h_short_threshold': 0.5,

    # ATR Parameters
    'atr_period': 14,
    'atr_multiplier': 0.6,

    # Volume Oscillator Parameters (5-minute timeframe)
    'volume_oscillator_fast_period': 5,
    'volume_oscillator_slow_period': 10,
    'volume_oscillator_threshold': 3,
    'volume_exit_start_candle': 8,
    'volume_candles_check': 5,
    'volume_candles_required': 4,

    # Stop Loss Parameters
    'stop_loss_percent': 0.009,

    # Take Profit Parameters
    'take_profit_percent': 0.014,
    
    # Win Threshold Parameters
    'win_profit_threshold_percent': 0.001,

    # Strategy behavior flags
    'allow_shorts': False,  # Disable short entries by default
    'use_hard_stop': False,  # Disable fixed/hard stop losses by default
    'use_fixed_exit': False,  # Disable fixed take-profit exits by default
    # ATR volatility filter (only trade when ATR >= rolling_avg_atr * multiplier)
    'atr_volatility_threshold_multiplier': 1.0,
    'atr_volatility_window': 20,
    # Position sizing
    'volatility_sizing_enabled': True,
    'volatility_sizing_window': 20,
}


# Binance API Configuration
# Keys and secrets are loaded from environment variables (see .env.example). Do NOT store sensitive values in source.
import os
from pathlib import Path
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parents[1] / '.env'
    load_dotenv(dotenv_path=_env_path)
except Exception:
    # If python-dotenv is not installed, fall back to environment variables
    pass

BINANCE_CONFIG = {
    'api_key': os.getenv('BINANCE_API_KEY'),
    'api_secret': os.getenv('BINANCE_API_SECRET'),
    'testnet': os.getenv('BINANCE_TESTNET', 'True').lower() in ('1', 'true', 'yes'),
    'base_url': os.getenv('BINANCE_BASE_URL', 'https://fapi.binance.com'),
    'testnet_url': os.getenv('BINANCE_TESTNET_URL', 'https://testnet.binancefuture.com'),
}
 
# Backtesting Configuration
BACKTEST_CONFIG = {
    'start_date': '2023-01-01',
    'end_date': '2025-11-30',
    'maker_fee': 0.0002,  # 0.02%
    'taker_fee': 0.0005,  # 0.05%
}

# Data Configuration
DATA_CONFIG = {
    "csv_file": "data/btcusdt_binance_futures_5m_202301_to_202511.csv",
    "output_dir": "results_backtesting/",
}

# Live Trading Configuration
LIVE_CONFIG = {
    'websocket_url': 'wss://fstream.binance.com/ws/',
    'rest_api_url': 'https://fapi.binance.com',
    # WebSocket reconnection settings
    'websocket_reconnect_enabled': True,
    'websocket_max_reconnect_attempts': 10,
    'websocket_reconnect_delay': 1,  # Initial delay in seconds
    'websocket_max_reconnect_delay': 20,  # Maximum delay in seconds
    'websocket_heartbeat_interval': 10,  # Health check interval in seconds
    # Position mode settings
    'hedge_mode': False,  # Set to True for Hedge Mode, False for One-way Mode
}