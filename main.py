import argparse
import sys
from datetime import datetime

from backtesting.backtest_engine import BacktestEngine
from backtesting.optimize import optimize_parameters
from live_trading.live_trader import LiveTrader
from config.settings import BACKTEST_CONFIG, STRATEGY_CONFIG

"""
Examples (run these from the instance folder):

- Quick run (uses dates from BACKTEST_CONFIG):
  python3 main.py backtest

- Run with custom dates (fast smoke test):
  python3 main.py backtest --start-date 2023-01-01 --end-date 2023-01-10

- Use the workspace venv python explicitly:
  "/Users/spearhead/python projects/futures-bot-master/.venv/bin/python" main.py backtest --start-date 2023-02-01 --end-date 2023-02-28

- Run live trading (will prompt unless --auto-confirm provided):
  python3 main.py live
  python3 main.py live --auto-confirm

- Run directional/manual trading mode:
  python3 main.py directional

- Run optimization (adjust --trials):
  python3 main.py optimize --trials 100

Notes:
- Make sure dependencies are installed (pandas, numpy, matplotlib, optuna for optimize).
- For paper trading, set `BINANCE_CONFIG['testnet'] = True` and use testnet API keys in `config/settings.py`.
- Always confirm paths and run commands from the instance directory so the data CSV resolves correctly.
"""

def run_backtest(start_date: str = None, end_date: str = None):
    """
    Run backtesting
    """
    start_date = start_date or BACKTEST_CONFIG['start_date']
    end_date = end_date or BACKTEST_CONFIG['end_date']
    
    print("="*60)
    print("BINANCE FUTURES TRADING BOT - BACKTEST MODE")
    print("="*60)
    print(f"Symbol: BTCUSDT")
    print(f"Timeframe: {STRATEGY_CONFIG.get('timeframe', '5m')}")
    print(f"Period: {start_date} to {end_date}")
    print("="*60)
    
    engine = BacktestEngine()
    results = engine.run_backtest(start_date, end_date)
    
    if results and 'error' not in results:
        print("\nBacktest completed successfully!")
        print("Check the 'results' folder for detailed reports.")
    else:
        print("Backtest failed or no trades executed.")

def run_live_trading(auto_confirm=False, directional_mode=False):
    """
    Run live trading
    """
    if directional_mode:
        print("="*60)
        print("BINANCE FUTURES TRADING BOT - MANUAL TRADING MODE")
        print("="*60)
        print("This mode allows directional trading commands during live trading.")
        print("You can use commands like 'long', 'short', 'close', 'status', 'balance'")
        print("WARNING: This will execute real trades!")
        print("="*60)
    else:
        print("="*60)
        print("BINANCE FUTURES TRADING BOT - LIVE TRADING MODE")
        print("="*60)
        print("WARNING: This will execute real trades!")
        print("Make sure you have:")
        print("1. Set your API keys in config/settings.py")
        print("2. Tested the strategy thoroughly")
        print("3. Set appropriate risk limits")
        print("")
        print("="*60)
    
    if not auto_confirm:
        confirm = input("Do you want to continue? (yes/no): ").lower()
        if confirm != 'yes':
            print("Live trading cancelled.")
            return
    
    trader = LiveTrader()
    trader.start_trading(auto_mode=auto_confirm, directional_mode=directional_mode)

def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(description='BINANCE Futures Trading Bot')
    parser.add_argument('mode', choices=['backtest', 'live', 'directional', 'optimize'], 
                       help='Trading mode: backtest, live, directional, or optimize')
    parser.add_argument('--start-date', type=str, 
                       help='Start date for backtesting (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, 
                       help='End date for backtesting (YYYY-MM-DD)')
    parser.add_argument('--auto-confirm', action='store_true',
                       help='Skip confirmation prompt for live trading (for batch files)')
    parser.add_argument('--trials', type=int, default=3000,
                       help='Maximum number of optimization trials (default: 3000, continues until all months profitable)')
    
    args = parser.parse_args()
    
    if args.mode == 'backtest':
        run_backtest(args.start_date, args.end_date)
    elif args.mode == 'live':
        run_live_trading(auto_confirm=args.auto_confirm)
    elif args.mode == 'directional':
        run_live_trading(auto_confirm=args.auto_confirm, directional_mode=True)
    elif args.mode == 'optimize':
        optimize_parameters(max_trials=args.trials)

if __name__ == "__main__":
    main()