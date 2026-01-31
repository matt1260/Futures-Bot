import pandas as pd
import numpy as np
import time
import threading
import os
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple
import pytz

from .binance_client import BinanceClient
from strategy.strategy import Strategy
from config.settings import TRADING_CONFIG, STRATEGY_CONFIG, LIVE_CONFIG

class LiveTrader:
    
    def __init__(self):
        self.client = BinanceClient()
        self.strategy = Strategy()
        self.config = TRADING_CONFIG
        self.live_config = LIVE_CONFIG

        # Directional trading state (integrated with automated mode)
        self.directional_command_thread = None
        self.directional_is_running = False
        
        # Trading state
        self.symbol = self.config['symbol']
        self.is_running = False
        self.current_position = None
        self.df_1h = pd.DataFrame()  # 5-minute data for indicators
        
        # MACD-ATR-Volume strategy variables
        self.trailing_stop_price = None
        self.highest_price = None
        self.lowest_price = None
        self.entry_price = None
        self.entry_signal_type = None
        self.entry_fee = 0
        self.balance_before_position = 0
        self.position_size = 0
        self.stop_loss = None  # Store stop loss price
        self.take_profit = None  # Store take profit price 
        
        # Live trading logging
        self.results_live_dir = None
        self.trades_csv_path = None
        self.trades_data = []
        self.start_date = None      
             
        # Data update tracking
        self.last_kline_update = None
        self.kline_update_interval = 60 * 5  # 5 minutes in seconds
        
        # Status monitoring
        self.status_monitor_thread = None
        self.status_monitor_running = False
        self.status_interval = 60 * 5  # 5 minutes in seconds
        
        # UTC timezone
        self.utc_tz = pytz.UTC
        
    
    def calculate_position_size(self, balance: float, price: float) -> float:
        """
        Calculate position size based on medium margin requirement
        """
        margin_required_percent = self.config['margin_required_percent']
        leverage = self.config['leverage']
        
        # Calculate available margin
        available_margin = balance * margin_required_percent
        
        # Calculate position size
        position_size = (available_margin * leverage) / price

        return position_size
    
    def get_trailing_stop_price(self, reference_price: float, atr_value: float) -> Optional[float]:
        """
        Calculate trailing stop price using dynamic ATR multiplier
        For long positions, reference_price should be highest_price
        For short positions, reference_price should be lowest_price
        """
        atr_multiplier = self.strategy.config['atr_multiplier']
        if atr_multiplier is None:
            return None
        
        # Use actual position side instead of entry_signal_type to support existing positions
        position_side = self.current_position.get('side') if self.current_position else None
        
        if position_side == 'long':
            # For long positions, trailing stop is below reference price (highest price seen)
            trailing_stop = reference_price - (atr_value * atr_multiplier)
        elif position_side == 'short':
            # For short positions, trailing stop is above reference price (lowest price seen)
            trailing_stop = reference_price + (atr_value * atr_multiplier)
        else:
            return None
        
        return trailing_stop
    
    def update_trailing_stop(self, current_price: float, atr_value: float):
        """
        Update trailing stop based on current price and ATR
        Only updates if the new trailing stop price would be profitable
        """
        if self.entry_price is None:
            return
        
        # Use actual position side instead of entry_signal_type to support existing positions
        position_side = self.current_position.get('side') if self.current_position else None
        
        if position_side == 'long':
            # Update highest price if current price is higher
            if self.highest_price is None:
                self.highest_price = self.entry_price  # Initialize to entry price if None
            if current_price > self.highest_price:
                self.highest_price = current_price
            
            # Calculate trailing stop from highest price (not current price)
            new_trailing_stop = self.get_trailing_stop_price(self.highest_price, atr_value)
            if new_trailing_stop is None:
                # Clear trailing stop if ATR multiplier is not set
                self.trailing_stop_price = None
                return
            
            # Check profitability before updating trailing stop
            if not self._is_trade_profitable(new_trailing_stop):
                # Don't update trailing stop if it's not profitable
                return
            
            # Only update trailing stop if it moved favorably (higher for long positions)
            if self.trailing_stop_price is None or new_trailing_stop > self.trailing_stop_price:
                self.trailing_stop_price = new_trailing_stop
                
        elif position_side == 'short':
            # Update lowest price if current price is lower
            if self.lowest_price is None:
                self.lowest_price = self.entry_price  # Initialize to entry price if None
            if current_price < self.lowest_price:
                self.lowest_price = current_price
            
            # Calculate trailing stop from lowest price (not current price)
            new_trailing_stop = self.get_trailing_stop_price(self.lowest_price, atr_value)
            if new_trailing_stop is None:
                # Clear trailing stop if ATR multiplier is not set
                self.trailing_stop_price = None
                return
            
            # Check profitability before updating trailing stop
            if not self._is_trade_profitable(new_trailing_stop):
                # Don't update trailing stop if it's not profitable
                return
            
            # Only update trailing stop if it moved favorably (lower for short positions)
            if self.trailing_stop_price is None or new_trailing_stop < self.trailing_stop_price:
                self.trailing_stop_price = new_trailing_stop
    
    def check_trailing_stop(self, current_price: float) -> Tuple[bool, str, float]:
        """
        Check if trailing stop was triggered using real-time tick price
        Returns: (should_close, exit_reason, exit_price)
        Note: Profitability is already checked when updating trailing stop, so no need to check here
        """
        if self.trailing_stop_price is None:
            return False, '', 0.0
        
        # Use actual position side instead of entry_signal_type to support existing positions
        position_side = self.current_position.get('side') if self.current_position else None
        
        if position_side == 'long':
            # For long positions, check if current price hit trailing stop
            if current_price <= self.trailing_stop_price:
                return True, 'trailing_stop', self.trailing_stop_price
        elif position_side == 'short':
            # For short positions, check if current price hit trailing stop
            if current_price >= self.trailing_stop_price:
                return True, 'trailing_stop', self.trailing_stop_price
        
        return False, '', 0.0
    
    def calculate_stop_loss_take_profit(self, entry_price: float, position_side: str) -> Tuple[float, float]:
        """
        Calculate stop loss and take profit based on entry price and position side
        Returns: (stop_loss, take_profit)
        """
        stop_loss_percent = self.strategy.config['stop_loss_percent']
        take_profit_percent = self.strategy.config['take_profit_percent']
        
        if position_side == 'long':
            stop_loss = entry_price * (1 - stop_loss_percent)
            take_profit = entry_price * (1 + take_profit_percent)
        else:  # short position
            stop_loss = entry_price * (1 + stop_loss_percent)
            take_profit = entry_price * (1 - take_profit_percent)
        
        return stop_loss, take_profit

    def check_stop_loss_take_profit(self, current_price: float) -> Tuple[bool, str, float]:
        """
        Check if stop loss or take profit was triggered using real-time tick price
        Returns: (should_close, exit_reason, exit_price)
        """
        if self.current_position is None:
            return False, '', 0.0
        
        # Use actual position side instead of entry_signal_type to support existing positions
        position_side = self.current_position.get('side')
        entry_price = self.current_position.get('entry_price')
        
        # Calculate stop loss and take profit using the centralized method
        stop_loss, take_profit = self.calculate_stop_loss_take_profit(entry_price, position_side)
        
        if position_side == 'long':
            # For long positions: check if current price hit stop loss or take profit
            if current_price <= stop_loss:
                return True, 'stop_loss', stop_loss
            elif current_price >= take_profit:
                return True, 'take_profit', take_profit
        elif position_side == 'short':
            # For short positions: check if current price hit stop loss or take profit
            if current_price >= stop_loss:
                return True, 'stop_loss', stop_loss
            elif current_price <= take_profit:
                return True, 'take_profit', take_profit
        
        return False, '', 0.0
    
    def _is_trade_profitable(self, current_price: float) -> bool:
        """
        Check if a trade would be profitable considering both entry and exit fees
        """
        if self.current_position is None or self.entry_price is None:
            return False
        
        # Calculate price PnL based on position type
        if self.current_position['side'] == 'long':
            price_pnl = (current_price - self.entry_price) * self.position_size
        else:  # short
            price_pnl = (self.entry_price - current_price) * self.position_size
        
        # Calculate exit fees
        exit_trade_value = self.position_size * current_price
        exit_fee = exit_trade_value * self.config.get('taker_fee', 0.0005)  # Use taker fee for market orders
        
        # Calculate total PnL including both entry and exit fees
        total_pnl = price_pnl - self.entry_fee - exit_fee
        
        return total_pnl > 0

    def check_volume_exit_condition(self, current_price: float) -> bool:
        """
        Check if volume exit condition is met using strategy's logic
        """
        if self.current_position is None:
            return False
        
        # Get position information
        position_entry_time = self.current_position.get('entry_time')
        position_side = self.current_position.get('side')
        
        if position_entry_time is None or position_side is None:
            return False
        
        # Generate signals to check volume exit
        df_with_indicators = self.strategy.calculate_indicators(self.df_1h)
        df_with_entry = self.strategy.generate_entry_signals(df_with_indicators)
        df_with_signals = self.strategy.generate_exit_signals(df_with_entry, position_entry_time, position_side)
        
        if df_with_signals.empty:
            return False
        
        # Check if any volume exit signal is triggered in the dataframe
        volume_exit_signals = df_with_signals['volume_exit_signal']
        if volume_exit_signals.any():
            # Check profitability before triggering volume exit
            if not self._is_trade_profitable(current_price):
                print(f"DEBUG: Volume exit condition met but trade not profitable, skipping exit")
                return False
            return True
        
        return False
    
    def check_should_exit_conditions(self, current_price: float, atr_value: float, current_row: pd.Series) -> Tuple[bool, str, float]:
        """
        Check should exit conditions: stop loss, take profit, trailing stop
        Returns: (should_close, exit_reason, exit_price)
        """
        if self.current_position is None:
            return False, '', 0.0
        
        # Update trailing stop first (needs to be updated before checking)
        self.update_trailing_stop(current_price, atr_value)

        # Check trailing stop using real-time price
        should_close, exit_reason, exit_price = self.check_trailing_stop(current_price)
        if should_close:
            return should_close, exit_reason, exit_price

        # Check stop loss and take profit using real-time price
        should_close, exit_reason, exit_price = self.check_stop_loss_take_profit(current_price)
        if should_close:
            return should_close, exit_reason, exit_price       
        
        return False, '', 0.0
    
    def get_next_1h_interval(self) -> datetime:
        """
        Get the next 5-minute interval time (00:00, 00:05, 00:10, 00:15, ..., 01:00, etc. UTC)
        """
        now_utc = datetime.now(self.utc_tz)
        
        # Calculate the next 5-minute interval
        current_minute = now_utc.minute
        next_interval_minute = ((current_minute // 5) + 1) * 5
        
        if next_interval_minute >= 60:
            # Move to next hour
            next_interval = now_utc.replace(
                minute=0,
                second=0,
                microsecond=0
            ) + timedelta(hours=1)
        else:
            # Stay in current hour
            next_interval = now_utc.replace(
                minute=next_interval_minute,
                second=0,
                microsecond=0
            )
        
        return next_interval
    
    def get_current_1h_interval(self) -> datetime:
        """
        Get the current 5-minute interval time (00:00, 00:05, 00:10, 00:15, etc. UTC)
        """
        now_utc = datetime.now(self.utc_tz)
        
        # Calculate the current 5-minute interval
        current_minute = now_utc.minute
        interval_minute = (current_minute // 5) * 5
        
        current_interval = now_utc.replace(
            minute=interval_minute,
            second=0,
            microsecond=0
        )
        
        return current_interval
    
    def _set_leverage_comprehensive(self):
        """
        Comprehensive leverage setting with current leverage checking
        """
        try:
            # Get current leverage
            current_leverage = self.client.get_current_leverage(self.symbol)
            desired_leverage = self.config['leverage']
            
            if current_leverage is None:
                print("Warning: Could not retrieve current leverage. Proceeding to set leverage...")
                # Set leverage without knowing current value
                leverage_result = self.client.set_leverage(self.symbol, desired_leverage)
                if leverage_result and 'leverage' in leverage_result:
                    print(f"Leverage set to {desired_leverage}x")
                else:
                    print(f"Failed to set leverage: {leverage_result}")
                return
            
            # Compare current leverage with desired leverage
            if current_leverage == desired_leverage:
                print(f"Leverage already set to {current_leverage}x (no change needed)")
            else:
                print(f"Current leverage: {current_leverage}x, setting to {desired_leverage}x...")
                # Set leverage to desired value
                leverage_result = self.client.set_leverage(self.symbol, desired_leverage)
                if leverage_result and 'leverage' in leverage_result:
                    print(f"Leverage successfully changed from {current_leverage}x to {desired_leverage}x")
                else:
                    print(f"Failed to set leverage: {leverage_result}")
                    
        except Exception as e:
            print(f"Error in leverage setting process: {e}")
            # Fallback to simple leverage setting
            leverage_result = self.client.set_leverage(self.symbol, self.config['leverage'])
            if leverage_result and 'leverage' in leverage_result:
                print(f"Leverage set to {self.config['leverage']}x")
            else:
                print(f"Warning: Could not set leverage: {leverage_result}")
        
    def initialize(self):
        """
        Initialize live trading
        """
        print("Initializing live trader...")
        
        # Check and set position mode to One-way Mode
        try:
            position_mode = self.client.get_position_mode()
            if position_mode and position_mode.get('dualSidePosition', False):
                print("Setting position mode to One-way Mode...")
                mode_result = self.client.set_position_mode(dual_side_position=False)
                if mode_result:
                    print("Position mode set to One-way Mode")
                else:
                    print("Warning: Could not set position mode")
            else:
                print("Position mode is already set to One-way Mode")
        except Exception as e:
            print(f"Warning: Could not check/set position mode: {e}")
        
        # Set leverage with comprehensive checking
        self._set_leverage_comprehensive()
        
        # Get account info
        balance_info = self.client.get_balance()
        if balance_info is None:
            print("Warning: Could not retrieve account balance during initialization.")
            print("Please check your API keys and permissions.")
            return False        

        print("Loading initial historical data...")
        self.load_initial_data()
        if self.df_1h.empty:
            print("Warning: Could not load initial historical data.")
            return False
        print(f"Initial data loaded: {len(self.df_1h)} klines")
        
        # Check for existing positions after loading data (so trailing stop can be initialized)
        print("Checking for existing positions...")
        self.check_existing_positions()
        
        print(f"Account balance: ${balance_info['balance']:.2f} (Available: ${balance_info['available']:.2f})")
        
        # Initialize live trading logging
        self.initialize_live_logging()        
        
        print("Live trader initialized successfully")
        return True
    
    def check_existing_positions(self):
        """
        Check for existing positions on the account and initialize position state if found
        This is critical for handling positions that exist before the bot starts
        """
        try:
            position_info = self.client.get_position_info(self.symbol)
            
            if position_info and position_info.get('size', 0) != 0:
                # Position exists - initialize all position state variables
                print(f"Found existing position: {position_info['side']} {abs(position_info['size'])} at ${position_info['entry_price']:.2f}")
                
                # Get current balance for position tracking
                current_balance = self.client.get_balance()
                if current_balance is None:
                    print("Warning: Could not get current balance for existing position")
                    current_balance = {'balance': 0}
                
                # Initialize all position-related variables
                # Convert update_time from milliseconds to datetime
                entry_time = datetime.fromtimestamp(position_info['update_time'] / 1000, tz=self.utc_tz)
                
                # Calculate entry fee based on position size and taker_fee
                position_size = abs(position_info['size'])
                entry_price = position_info['entry_price']
                trade_value = position_size * entry_price
                entry_fee = trade_value * self.config['taker_fee']
                
                self.current_position = {
                    'side': position_info['side'],
                    'size': position_size,  # Make size positive
                    'entry_price': entry_price,
                    'entry_time': entry_time,  # Use actual update time from API
                    'signal_type': 'existing_position',  # Mark as existing position
                    'entry_balance': current_balance['balance'],
                    'entry_fee': entry_fee,  # Calculated entry fee
                    'stop_loss': None,  # Calculated dynamically in check_stop_loss_take_profit
                    'take_profit': None  # Calculated dynamically in check_stop_loss_take_profit
                }
                
                # Initialize strategy variables for existing position
                self.entry_price = entry_price
                self.entry_signal_type = 'existing_position'
                self.entry_fee = entry_fee
                self.balance_before_position = current_balance['balance']
                self.position_size = position_size
                
                # Initialize trailing stop variables based on historical price data
                self._initialize_trailing_stop_for_existing_position(entry_time, position_info['side'])
                
                # Stop loss and take profit are calculated dynamically in check_stop_loss_take_profit
                self.stop_loss = None
                self.take_profit = None
                
            else:
                # No position found, ensure clean state
                if self.current_position is not None:
                    print("No position found on account, clearing position state")
                    self.current_position = None
                    
                    # Reset all position-related variables to initial state
                    self.trailing_stop_price = None
                    self.highest_price = None
                    self.lowest_price = None
                    self.entry_price = None
                    self.entry_signal_type = None
                    self.entry_fee = 0
                    self.balance_before_position = 0
                    self.position_size = 0
                    self.stop_loss = None
                    self.take_profit = None
                
        except Exception as e:
            print(f"Error checking existing positions: {e}")
            # Don't clear position on error, just log it
            print("Continuing with current position state...")
    
    def _initialize_trailing_stop_for_existing_position(self, entry_time: datetime, side: str):
        """
        Initialize trailing stop for existing position using current price
        """
        try:
            # Get current price - try WebSocket first, then REST API for fresh price
            # During initialization, WebSocket may not be started yet, so use REST API
            current_price = None
            
            # Try WebSocket first (if available)
            tick_price = self.client.get_current_tick_price()
            if tick_price:
                current_price = tick_price
            else:
                # Fallback to REST API to get fresh current price (1-minute candle)
                try:
                    klines = self.client.get_klines(self.symbol, '1m', 1, include_current=True)
                    if klines and len(klines) > 0:
                        # Binance kline format: [open_time, open, high, low, close, volume, ...]
                        # close price is at index 4
                        current_price = float(klines[0][4])
                except Exception as e:
                    print(f"Warning: Could not get current price from REST API: {e}")
                    
            if current_price is None or current_price == 0:
                print("Warning: Could not get current price for trailing stop initialization")
                self.trailing_stop_price = None
                self.highest_price = None
                self.lowest_price = None
                return
            
            # Calculate indicators to get ATR value from latest candle
            df_with_indicators = self.strategy.calculate_indicators(self.df_1h)
            if df_with_indicators.empty:
                print("Warning: Could not generate signals for trailing stop initialization")
                self.trailing_stop_price = None
                self.highest_price = None
                self.lowest_price = None
                return
            
            # Get ATR value from the latest candle
            latest_candle = df_with_indicators.iloc[-1]
            atr_value = latest_candle.get('atr', 500)
            
            if atr_value == 0:
                print("Warning: ATR value is 0, cannot initialize trailing stop")
                self.trailing_stop_price = None
                self.highest_price = None
                self.lowest_price = None
                return
            
            if side == 'long':
                # For long positions, use maximum between entry price and current price as highest price
                # This ensures we track the highest price since entry
                reference_price = max(self.entry_price, current_price) if self.entry_price else current_price
                self.highest_price = reference_price
                
                # Calculate trailing stop based on reference price using centralized method
                calculated_trailing_stop = self.get_trailing_stop_price(reference_price, atr_value)
                if calculated_trailing_stop is None:
                    print("Warning: Could not calculate trailing stop (ATR multiplier not set)")
                    self.trailing_stop_price = None
                    return
                
                # Check profitability before setting trailing stop
                if not self._is_trade_profitable(calculated_trailing_stop):
                    print(f"Trailing stop initialization skipped for LONG position - not profitable at ${calculated_trailing_stop:.2f}")
                    # Keep highest_price set for tracking, but don't set trailing stop yet
                    self.trailing_stop_price = None
                    return
                
                self.trailing_stop_price = calculated_trailing_stop
                
                print(f"Trailing stop initialized for LONG position:")
                print(f"  Entry price: ${self.entry_price:.2f}")
                print(f"  Current price: ${current_price:.2f}")
                print(f"  Highest price (max): ${reference_price:.2f}")
                print(f"  ATR value: ${atr_value:.2f}")
                print(f"  Trailing stop set at: ${self.trailing_stop_price:.2f}")
            elif side == 'short':
                # For short positions, use minimum between entry price and current price as lowest price
                # This ensures we track the lowest price since entry
                reference_price = min(self.entry_price, current_price) if self.entry_price else current_price
                self.lowest_price = reference_price
                
                # Calculate trailing stop based on reference price using centralized method
                calculated_trailing_stop = self.get_trailing_stop_price(reference_price, atr_value)
                if calculated_trailing_stop is None:
                    print("Warning: Could not calculate trailing stop (ATR multiplier not set)")
                    self.trailing_stop_price = None
                    return
                
                # Check profitability before setting trailing stop
                if not self._is_trade_profitable(calculated_trailing_stop):
                    print(f"Trailing stop initialization skipped for SHORT position - not profitable at ${calculated_trailing_stop:.2f}")
                    # Keep lowest_price set for tracking, but don't set trailing stop yet
                    self.trailing_stop_price = None
                    return
                
                self.trailing_stop_price = calculated_trailing_stop
                
                print(f"Trailing stop initialized for SHORT position:")
                print(f"  Entry price: ${self.entry_price:.2f}")
                print(f"  Current price: ${current_price:.2f}")
                print(f"  Lowest price (min): ${reference_price:.2f}")
                print(f"  ATR value: ${atr_value:.2f}")
                print(f"  Trailing stop set at: ${self.trailing_stop_price:.2f}")
            else:
                raise ValueError(f"Unsupported position side: {side}")
                
        except Exception as e:
            print(f"Error initializing trailing stop for existing position: {e}")
            # Fallback to no trailing stop
            self.trailing_stop_price = None
            self.highest_price = None
    
    def initialize_live_logging(self):
        """
        Initialize live trading logging system
        """
        # Create results_live directory
        self.results_live_dir = 'results_live'
        os.makedirs(self.results_live_dir, exist_ok=True)
        
        # Set start year for filename (UTC) - annual logging
        self.start_year = datetime.now(self.utc_tz).strftime('%Y')
        
        # Create trades CSV file with annual naming
        self.trades_csv_path = os.path.join(
            self.results_live_dir, 
            f'trades_{self.start_year}.csv'
        )
        
        # Create CSV file with headers only if file doesn't exist
        headers = [
            'timestamp', 'action', 'price', 'size', 'fee', 'balance', 
            'signal_type', 'pnl', 'is_win', 'exit_reason'
        ]
        
        # Check if file exists, if not create it with headers
        if not os.path.exists(self.trades_csv_path):
            trades_df = pd.DataFrame(columns=headers)
            trades_df.to_csv(self.trades_csv_path, index=False)
            print(f"New annual log file created: {self.trades_csv_path}")
        else:
            print(f"Appending to existing annual log file: {self.trades_csv_path}")
        
        print(f"Live trading logs initialized: {self.trades_csv_path}")
    
    def log_trade(self, trade_data: Dict):
        """
        Log a trade to the CSV file (always appends to existing file)
        """
        if not self.trades_csv_path:
            return
        
        # Add timestamp if not present (UTC)
        if 'timestamp' not in trade_data:
            trade_data['timestamp'] = datetime.now(self.utc_tz).strftime('%Y-%m-%d %H:%M:%S UTC')
        
        # Set pnl to empty string for opening positions (BUY/SELL actions)
        # since PnL is always 0 for opening positions
        if trade_data['action'] in ['BUY', 'SELL']:
            trade_data['pnl'] = ''
        
        # Ensure all required columns are present with correct values
        required_columns = ['timestamp', 'action', 'price', 'size', 'fee', 'balance', 'signal_type', 'pnl', 'is_win', 'exit_reason']
        for col in required_columns:
            if col not in trade_data:
                trade_data[col] = ''
            elif trade_data[col] is None:
                trade_data[col] = ''
        
        # Append to trades data
        self.trades_data.append(trade_data)
        
        # Create DataFrame with correct column order and append to CSV
        trade_df = pd.DataFrame([trade_data])
        trade_df = trade_df[required_columns]  # Ensure correct column order

        # Always append to the file (never overwrite)
        trade_df.to_csv(self.trades_csv_path, mode='a', header=False, index=False)        
        
        print(f"Trade logged: {trade_data['action']} at ${trade_data['price']:.2f}")
    
    def load_initial_data(self):
        """
        Load initial historical 5-minute data for indicators
        """
        # Get last 100 5-minute klines via RESTful API (sufficient for indicators)
        klines = self.client.get_klines(self.symbol, '5m', 100)
        
        if klines:
            kline_data = []
            for kline in klines:
                kline_data.append({
                    'open_time': pd.to_datetime(kline[0], unit='ms', utc=True),
                    'open': float(kline[1]),
                    'high': float(kline[2]),
                    'low': float(kline[3]),
                    'close': float(kline[4]),
                    'volume': float(kline[5])
                })
            
            self.df_1h = pd.DataFrame(kline_data)
            # Sort by open_time to ensure chronological order for indicators
            self.df_1h = self.df_1h.sort_values('open_time').reset_index(drop=True)
            self.last_kline_update = datetime.now(self.utc_tz)
    
    def on_tick_update(self, tick_price: float):
        """
        Handle real-time tick price updates from WebSocket
        """                
        # Check exit conditions with real-time tick price
        if self.current_position is not None:
            # Get ATR value from latest data for trailing stop updates
            atr_value = 0
            if not self.df_1h.empty and len(self.df_1h) >= 100:
                try:
                    df_with_indicators = self.strategy.calculate_indicators(self.df_1h)
                    if not df_with_indicators.empty:
                        atr_value = df_with_indicators.iloc[-1].get('atr', 0)
                except:
                    pass
            
            # Check all exit conditions using real-time price
            should_close, exit_reason, exit_price = self.check_should_exit_conditions(
                tick_price, atr_value, pd.Series()  # Empty series for tick updates
            )
            
            if should_close:
                self.close_position(exit_price, exit_reason)
    
    def check_signals(self):
        """
        Check for trading signals using MACD-ATR-Volume strategy
        """
        if len(self.df_1h) < 100:  # Need enough data for indicators
            return
        
        # Generate signals using the strategy
        df_with_indicators = self.strategy.calculate_indicators(self.df_1h)
        df_with_entry = self.strategy.generate_entry_signals(df_with_indicators)
        df_with_signals = self.strategy.generate_exit_signals(df_with_entry)
        
        if df_with_signals.empty:
            return
        
        # Get latest signal
        latest_signal = df_with_signals.iloc[-1]
        
        # Check for exit signals FIRST (if we have a position)
        if self.current_position is not None:
            # Get current real-time price for exit checks
            current_price = self.get_real_time_price()
            if current_price is None:
                return
            
            # Get ATR value from latest signal
            atr_value = latest_signal.get('atr', 0)
            
            # Check volume exit condition (based on candle data)
            if self.check_volume_exit_condition(current_price):
                self.close_position(current_price, 'volume_exit')
                # Continue to check for entry signals after closing position
            else:
                # Check other exit conditions using real-time price
                should_close, exit_reason, exit_price = self.check_should_exit_conditions(
                    current_price, atr_value, latest_signal
                )
                
                if should_close:
                    self.close_position(exit_price, exit_reason)
                    # Continue to check for entry signals after closing position
        
        # Check for entry signals SECOND (after potential position closure)
        if latest_signal['signal'] != 0 and self.current_position is None:
            # Execute entry signal
            self.open_position(latest_signal)
    
    def get_real_time_price(self) -> float:
        """
        Get the most recent real-time price from WebSocket tick data
        """
        tick_price = self.client.get_current_tick_price()
        if tick_price:
            return tick_price
        else:
            # Fallback to 1-hour data if no WebSocket data available
            if not self.df_1h.empty:
                return self.df_1h['close'].iloc[-1]
            else:
                return 0.0
    
    def get_close_price(self) -> float:
        """
        Get the close price of the last candle (for logging purposes)
        """
        return self.df_1h['close'].iloc[-1]   
    
    def open_position(self, signal_data: pd.Series, macd_level: str):
        """
        Execute entry signal with MACD level-based position sizing
        """
        signal = signal_data['signal']
        signal_type = signal_data['signal_type']
        
        # Use close price of the last candle for entry
        price = self.get_close_price()
        
        print(f"Entry signal detected: {signal_type} at ${price:.2f}")
        print(f"MACD Level: {macd_level}")
        
        # Get account balance
        balance_info = self.client.get_balance()
        
        # If we can't get balance info due to API error, skip this signal
        if balance_info is None:
            print("Warning: Could not get balance info due to API error. Skipping signal.")
            return
            
        # Use AVAILABLE balance (not wallet balance) to avoid margin errors
        available_balance = balance_info['available']
        wallet_balance = balance_info['balance']
        
        # Calculate position size based on MACD level
        position_size = self.calculate_position_size(available_balance, price, macd_level)
        
        # Format position size according to symbol precision
        formatted_position_size = self.client.format_quantity(position_size, self.symbol)
        
        # Calculate margin required and fees using formatted position size
        trade_value = formatted_position_size * price
        margin_required_percent = self.get_margin_required_percent(macd_level)
        margin_required = available_balance * margin_required_percent
        fee = trade_value * self.config['taker_fee']
        
        # Check if sufficient balance for margin + fees
        if available_balance < (margin_required + fee):
            print(f"Insufficient balance. Required: ${margin_required + fee:.2f}, Available: ${available_balance:.2f}")
            return
        
        # Check if balance is below threshold
        starting_balance = self.config['starting_balance']
        balance_threshold = starting_balance * self.config['min_balance_threshold_percent']
        
        if available_balance < balance_threshold:
            print(f"Balance protection triggered. Available: ${available_balance:.2f}, Threshold: ${balance_threshold:.2f}")
            print("Trading stopped due to balance falling below threshold.")
            self.stop_trading()
            return
        
        # Determine order side
        side = 'BUY' if signal == 1 else 'SELL'
        
        # Place market order
        order_result = self.client.place_order(
            symbol=self.symbol,
            side=side,
            order_type='MARKET',
            quantity=formatted_position_size
        )
        
        if order_result and 'orderId' in order_result:
            print(f"Order placed successfully: {order_result['orderId']}")
            
            # Get balance after order placement
            balance_after_order = self.client.get_balance()
            if balance_after_order is None:
                print("Warning: Could not get balance after order placement.")
                current_balance = 0
            else:
                current_balance = balance_after_order['balance']
            
            # Store position info for strategy variables
            self.entry_price = price
            self.entry_signal_type = signal_type
            self.entry_fee = fee
            self.balance_before_position = available_balance
            self.position_size = formatted_position_size
            
            # Initialize trailing stop variables
            # Set highest/lowest price to entry price so trailing stop can start tracking immediately
            if signal == 1:  # Long position
                self.highest_price = price
                self.lowest_price = None
            else:  # Short position
                self.lowest_price = price
                self.highest_price = None
            self.trailing_stop_price = None  # Will be set when price moves favorably and trade is profitable
            
            # Stop loss and take profit are calculated dynamically in check_stop_loss_take_profit
            self.stop_loss = None
            self.take_profit = None
            
            # Log the entry trade
            entry_trade_data = {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'action': 'BUY' if signal == 1 else 'SELL',
                'price': price,
                'size': formatted_position_size,
                'fee': fee,
                'balance': current_balance,
                'signal_type': signal_type,
                'pnl': 0,
                'is_win': None,
                'exit_reason': '',
                'MACD_Level': macd_level,
                'Margin_Percent': margin_required_percent
            }
            
            self.log_trade(entry_trade_data)
            
            # Update position state
            self.current_position = {
                'side': 'long' if signal == 1 else 'short',
                'size': formatted_position_size,
                'entry_price': price,
                'entry_time': datetime.now(self.utc_tz),
                'signal_type': signal_type,
                'entry_balance': current_balance,
                'entry_fee': fee,
                'stop_loss': None,  # Calculated dynamically in check_stop_loss_take_profit
                'take_profit': None  # Calculated dynamically in check_stop_loss_take_profit
            }
            
            print(f"Position opened: {self.current_position['side']} {formatted_position_size} at ${price:.2f}")
            print(f"MACD Level: {macd_level}, Margin %: {margin_required_percent:.1%}")
        
        else:
            print(f"Failed to place order: {order_result}")
    
    def close_position(self, price: float, exit_reason: str):
        """
        Execute exit signal
        """
        if not self.current_position:
            return
        
        print(f"Exit signal: {exit_reason} at ${price:.2f}")
        
        # Determine order side (opposite of position)
        side = 'SELL' if self.current_position['side'] == 'long' else 'BUY'
        
        # Use the already formatted position size
        formatted_quantity = self.current_position['size']
        
        # Place market order to close position
        order_result = self.client.place_order(
            symbol=self.symbol,
            side=side,
            order_type='MARKET',
            quantity=formatted_quantity
        )
        
        if order_result and 'orderId' in order_result:
            # Get balance after order placement
            balance_after_order = self.client.get_balance()
            if balance_after_order is None:
                print("Warning: Could not get balance after order placement.")
                current_balance = 0
            else:
                current_balance = balance_after_order['balance']        
            
            # Calculate PnL based on balance difference and fees
            entry_balance = self.current_position.get('entry_balance', 0)
            
            # Get the fees from the current position (entry fee + exit fee)
            entry_fee = self.current_position.get('entry_fee', 0)
            
            # Calculate exit fee based on trade value
            trade_value = formatted_quantity * price
            exit_fee = trade_value * self.config.get('taker_fee', 0.0005)  # Use taker fee for market orders
            
            # Calculate PnL: (current_balance - entry_balance) - total_fees
            # This accounts for both price movement and trading costs
            balance_pnl = current_balance - entry_balance
            total_fees = entry_fee + exit_fee
            pnl = balance_pnl - total_fees
            
            # Determine if it's a win (positive PnL after fees)
            is_win = pnl > 0
            
            # Log the exit trade
            exit_trade_data = {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'action': f"CLOSE_{self.current_position['side'].upper()}",
                'price': price,
                'size': formatted_quantity,
                'fee': round(exit_fee, 2),  # Include actual exit fee
                'balance': current_balance,
                'signal_type': '',
                'pnl': round(pnl, 2),
                'is_win': is_win,
                'exit_reason': exit_reason
            }
            
            self.log_trade(exit_trade_data)
            
            print(f"Position closed: {self.current_position['side']} at ${price:.2f}")
            print(f"PnL: ${pnl:.2f} ({'WIN' if is_win else 'LOSS'})")
            
            # Reset position
            self.current_position = None
            
            # Reset strategy variables
            self.trailing_stop_price = None
            self.highest_price = None
            self.lowest_price = None
            self.entry_price = None
            self.entry_signal_type = None
            self.entry_fee = 0
            self.balance_before_position = 0
            self.position_size = 0
            self.stop_loss = None
            self.take_profit = None
        
        else:
            print(f"Failed to close position: {order_result}")
    
    def _display_status_output(self):
        """
        Display status output with balance and position information
        """
        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"\n{'='*60}")
        print(f"STATUS UPDATE - {current_time}")
        print(f"{'='*60}")
        
        # Display current indicator values
        self._display_current_indicators()
        
        # Display balance
        balance_info = self.client.get_balance()
        if balance_info:
            print(f"BALANCE: ${balance_info['balance']:.2f} | Available: ${balance_info['available']:.2f}")
        else:
            print("BALANCE: Could not retrieve")
        
        # Display position status if exists
        if self.current_position:
            side = self.current_position['side']
            entry_time = self.current_position['entry_time']
            entry_price = self.current_position['entry_price']
            size = self.current_position['size']
            
            # Get current price
            current_price = self.get_real_time_price()
            if current_price is None:
                current_price = self.get_close_price()
            
            if current_price:
                # Calculate PnL
                if side == 'long':
                    pnl_dollar = (current_price - entry_price) * size
                else:  # short
                    pnl_dollar = (entry_price - current_price) * size
                
                pnl_percent = (pnl_dollar / (entry_price * size)) * 100
                
                print(f"Side: {side.upper()}")
                print(f"Size: {size}")
                print(f"Entry Time: {entry_time}")
                print(f"Entry Price: ${entry_price:.2f}")
                print(f"Current Price: ${current_price:.2f}")
                print(f"Unrealized PnL: ${pnl_dollar:.2f} ({pnl_percent:+.2f}%)")
            else:
                print(f"Side: {side.upper()}")
                print(f"Size: {size}")
                print(f"Entry Time: {entry_time}")
                print(f"Entry Price: ${entry_price:.2f}")
                print(f"Current Price: Could not retrieve")
                print(f"Unrealized PnL: Could not calculate")
        else:
            print("STATUS: No active position")
        
        print(f"{'='*60}")
    
    def _display_current_indicators(self):
        """
        Display current indicator values (MACD, ATR, Volume)
        """
        if len(self.df_1h) < 100:  # Need enough data for indicators
            print("INDICATORS: Insufficient data for calculation")
            return
        
        try:
            # Calculate indicators using the strategy
            df_with_indicators = self.strategy.calculate_indicators(self.df_1h)
                        
            if df_with_indicators.empty:
                print("INDICATORS: Could not calculate")
                return
            
            # Get latest values
            latest = df_with_indicators.iloc[-1]
            latest_time = latest['open_time']
            
            # Format timestamp consistently in UTC
            if isinstance(latest_time, datetime):
                # Ensure timezone info is present
                if latest_time.tzinfo is None:
                    latest_time = latest_time.replace(tzinfo=self.utc_tz)
                timestamp_str = latest_time.strftime('%Y-%m-%d %H:%M:%S UTC')
            else:
                timestamp_str = str(latest_time)
            
            # Display indicator values
            print(f"INDICATORS (Data: {timestamp_str}):")
            print(f"  Close Price: {latest.get('close', 0):.2f}")
            print(f"  MACD Line: {latest.get('macd_line', 0):.4f}")
            print(f"  MACD Signal: {latest.get('macd_signal', 0):.4f}")
            print(f"  MACD Histogram: {latest.get('macd_histogram', 0):.4f}")
            print(f"  ATR: {latest.get('atr', 0):.2f}")
            print(f"  Volume: {latest.get('volume', 0):,.0f}")
            
        except Exception as e:
            print(f"INDICATORS: Error calculating - {e}")
    
    def wait_for_next_1h_interval(self):
        """
        Wait until the next 5-minute interval (00:00, 00:05, 00:10, 00:15, ..., 01:00, etc. UTC)
        """
        next_interval = self.get_next_1h_interval()
        now_utc = datetime.now(self.utc_tz)
        
        if next_interval > now_utc:
            wait_seconds = (next_interval - now_utc).total_seconds()
            print(f"Waiting {wait_seconds:.0f} seconds until next 5-minute interval: {next_interval.strftime('%H:%M UTC')}")
            time.sleep(wait_seconds)
        else:
            print(f"Next interval time {next_interval.strftime('%H:%M UTC')} has passed, proceeding immediately")
        
        return next_interval
    
    def wait_for_new_kline_data(self, expected_interval_time: datetime, max_wait_seconds: int = 10):
        """
        Wait for the next closed 5m kline by checking time difference between current time and latest kline's open_time.
        Returns True if the difference is less than 310 seconds (5 minutes + 10 seconds buffer), indicating fresh data.
        """
        start_time = datetime.now(self.utc_tz)
        
        # Small delay to allow the new candle to finalize
        time.sleep(1)
        
        while (datetime.now(self.utc_tz) - start_time).total_seconds() < max_wait_seconds:
            # Reload recent klines
            self.load_initial_data()
            
            if not self.df_1h.empty:
                try:
                    latest_open_time = self.df_1h['open_time'].iloc[-1]
                    current_time = datetime.now(self.utc_tz)
                    
                    # Calculate time difference between current time and latest kline's open_time
                    time_diff_seconds = (current_time - latest_open_time).total_seconds()
                    
                    # If difference is less than 310 seconds (5 minutes + 10 seconds buffer), we have fresh data
                    if time_diff_seconds < 310:
                        return True
                except Exception:
                    pass
            
            time.sleep(0.5)
        
        print(f"❌ Could not get new kline data within {max_wait_seconds} seconds")
        return False
    
    def _status_monitor_loop(self):
        """
        Status monitoring loop that runs every 5 minutes at proper intervals
        """
        while self.status_monitor_running:
            try:
                # Wait for the next 1-hour interval
                interval_time = self.wait_for_next_1h_interval()
                
                # Wait for new kline data to be available for this interval
                if self.wait_for_new_kline_data(interval_time):
                    # Display status with the new data
                    self._display_status_output()
                else:
                    print("Warning: Using existing data for status display")
                    self._display_status_output()
                
            except Exception as e:
                print(f"Status monitor error: {e}")
                time.sleep(60)  # Wait 1 minute before retrying
    
    def start_status_monitor(self):
        """
        Start the status monitoring thread
        """
        if not self.status_monitor_running:
            self.status_monitor_running = True
            self.status_monitor_thread = threading.Thread(target=self._status_monitor_loop)
            self.status_monitor_thread.daemon = True
            self.status_monitor_thread.start()
            
            # Show next interval time
            next_interval = self.get_next_1h_interval()
            print(f"Status monitor started - will display updates at 5-minute intervals (00:00, 00:05, 00:10, 00:15, etc. UTC)")
            print(f"Next status update at: {next_interval.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    
    def stop_status_monitor(self):
        """
        Stop the status monitoring thread
        """
        if self.status_monitor_running:
            self.status_monitor_running = False
            if self.status_monitor_thread:
                self.status_monitor_thread.join(timeout=5)
            print("Status monitor stopped")

    def start_trading(self, auto_mode=False, directional_mode=False):
        """
        Start live trading
        """
        if self.is_running:
            print("Trading is already running")
            return
        
        print("Starting live trading...")
        self.is_running = True

        # Initialize
        if not self.initialize():
            print("Initialization failed. Stopping live trading.")
            return
        
        # Start status monitor
        self.start_status_monitor()        
        
        # Start WebSocket for real-time tick data
        self.client.start_tick_websocket(self.symbol, self.on_tick_update)

        self.start_directional_trading_interface()
        
        # Main trading loop
        try:
            while self.is_running:
                # Wait for the next 5-minute interval
                next_interval = self.wait_for_next_1h_interval()
                
                # Wait for new kline data to be available
                if self.wait_for_new_kline_data(next_interval):
                    # Check for entry signals with fresh data
                    print(f"✅ Fresh data received, checking signals...")
                    self.check_signals()
                else:
                    print("⚠️ Warning: No fresh data available, skipping signal check to avoid stale data trading")
                    # Skip signal checking when data is stale to prevent incorrect trading decisions
                
        except KeyboardInterrupt:
            print("Trading interrupted by user")
        except Exception as e:
            print(f"Trading error: {e}")
        finally:
            self.stop_trading()

    def start_directional_trading_mode(self):
        """
        Start directional trading mode with both automated and directional capabilities
        """
        print("="*60)
        print("LIVE TRADING WITH DIRECTIONAL OVERRIDE MODE")
        print("="*60)
        print("This mode allows both automated trading and directional commands.")
        print("Automated trading will run in the background.")
        print("You can use directional commands to override positions.")
        print("="*60)
        
        # Initialize automated trading components
        if not self.initialize():
            print("Initialization failed. Stopping live trading.")
            return
        
        # Start status monitor
        self.start_status_monitor()
        
        # Start WebSocket for real-time tick data
        self.client.start_tick_websocket(self.symbol, self.on_tick_update)
        
        # Start directional trading interface in a separate thread
        self.start_directional_trading_interface()
        
        try:
            while self.is_running:
                time.sleep(1)  # Keep the loop running for manual commands
        except KeyboardInterrupt:
            print("Trading interrupted by user")
        except Exception as e:
            print(f"Trading error: {e}")
        finally:
            self.stop_trading()
    
    def stop_trading(self):
        """
        Stop live trading
        """
        print("Stopping live trading...")
        self.is_running = False

        # Stop directional trading
        self.stop_directional_trading_interface()
        
        # Stop status monitor
        self.stop_status_monitor()
        
        # Close WebSocket
        self.client.stop_websocket()
        
        # Close any open positions
        if self.current_position:
            tick_price = self.client.get_current_tick_price()
            if tick_price:
                self.close_position(tick_price, 'trading_stopped')
            else:
                # Fallback to 1-hour data
                if not self.df_1h.empty:
                    latest_price = self.df_1h['close'].iloc[-1]
                    self.close_position(latest_price, 'trading_stopped')
        
        print("Live trading stopped")

    # ==================== DIRECTIONAL TRADING METHODS ====================
    
    def start_directional_trading_interface(self):
        """
        Start directional trading command interface
        """
        # Directional trading interface started silently
        
        self.directional_is_running = True
        self.directional_command_thread = threading.Thread(target=self._directional_command_loop)
        self.directional_command_thread.daemon = True
        self.directional_command_thread.start()
        
    def stop_directional_trading_interface(self):
        """
        Stop directional trading command interface
        """
        self.directional_is_running = False
        if self.directional_command_thread:
            self.directional_command_thread.join(timeout=2)
            
    def _directional_command_loop(self):
        """
        Main command processing loop for directional trading
        """
        while self.directional_is_running:
            try:
                command = input("Progress> ").strip().lower()
                
                if not command:
                    continue
                    
                if command in ['quit', 'exit']:
                    print("Stopping directional trading commands...")
                    self.directional_is_running = False
                    break
                    
                elif command == 'help':
                    self._show_directional_help()
                    
                elif command.startswith('long'):
                    self._handle_directional_long_command(command)
                    
                elif command.startswith('short'):
                    self._handle_directional_short_command(command)
                    
                elif command == 'close':
                    self._handle_directional_close_command()
                    
                elif command == 'status':
                    self._handle_directional_status_command()
                    
                elif command == 'balance':
                    self._handle_directional_balance_command()
                    
                else:
                    print(f"Unknown command: {command}")
                    print("Type 'help' for available commands")
                    
            except KeyboardInterrupt:
                print("\nExiting directional trading mode...")
                self.directional_is_running = False
                break
            except Exception as e:
                print(f"Error processing command: {e}")
                
    def _show_directional_help(self):
        """
        Display help message for directional trading
        """
        print("\n" + "="*50)
        print("DIRECTIONAL TRADING COMMANDS")
        print("="*50)
        print("long [size]     - Open long position")
        print("                - If size not specified, uses default position sizing")
        print("                - Example: 'long' or 'long 0.01'")
        print()
        print("short [size]    - Open short position")
        print("                - If size not specified, uses default position sizing")
        print("                - Example: 'short' or 'short 0.01'")
        print()
        print("close           - Close current position")
        print("status          - Show current position details")
        print("balance         - Show account balance")
        print("help            - Show this help")
        print("quit/exit       - Stop directional trading commands")
        print("="*50 + "\n")
        
    def _handle_directional_long_command(self, command: str):
        """
        Handle long position command
        """
        try:
            # Parse size if provided
            size = None
            parts = command.split()
            if len(parts) > 1:
                try:
                    size = float(parts[1])
                    if size <= 0:
                        print("Error: Position size must be positive")
                        return
                except ValueError:
                    print("Error: Invalid position size format")
                    return
            
            # Check if already in position
            if self.current_position is not None:
                print(f"Error: Already in {self.current_position['side']} position. Close current position first.")
                return
                
            # Get current price
            current_price = self._get_directional_current_price()
            if current_price is None:
                print("Error: Could not get current price")
                return
                
            # Calculate position size if not provided
            if size is None:
                size = self._calculate_directional_position_size(current_price)
                
            # Execute long position
            success = self._open_directional_long_position(size, current_price)
            if success:
                print(f"✅ Long position opened: {size} {self.symbol} at ${current_price:.2f}")
            else:
                print("❌ Failed to open long position")
                
        except Exception as e:
            print(f"Error opening long position: {e}")
            
    def _handle_directional_short_command(self, command: str):
        """
        Handle short position command
        """
        try:
            # Parse size if provided
            size = None
            parts = command.split()
            if len(parts) > 1:
                try:
                    size = float(parts[1])
                    if size <= 0:
                        print("Error: Position size must be positive")
                        return
                except ValueError:
                    print("Error: Invalid position size format")
                    return
            
            # Check if already in position
            if self.current_position is not None:
                print(f"Error: Already in {self.current_position['side']} position. Close current position first.")
                return
                
            # Get current price
            current_price = self._get_directional_current_price()
            if current_price is None:
                print("Error: Could not get current price")
                return
                
            # Calculate position size if not provided
            if size is None:
                size = self._calculate_directional_position_size(current_price)
                
            # Execute short position
            success = self._open_directional_short_position(size, current_price)
            if success:
                print(f"✅ Short position opened: {size} {self.symbol} at ${current_price:.2f}")
            else:
                print("❌ Failed to open short position")
                
        except Exception as e:
            print(f"Error opening short position: {e}")
            
    def _handle_directional_close_command(self):
        """
        Handle close position command
        """
        try:
            if self.current_position is None:
                print("No position to close")
                return
                
            # Store position side before closing (since _close_directional_position sets current_position to None)
            position_side = self.current_position['side']
            success = self._close_directional_position()
            if success:
                print(f"✅ {position_side.capitalize()} position closed")
            else:
                print("❌ Failed to close position")
                
        except Exception as e:
            print(f"Error closing position: {e}")
            
    def _handle_directional_status_command(self):
        """
        Handle status command
        """
        try:
            if self.current_position is None:
                print("No active position")
                return
                
            # Get current price for PnL calculation
            current_price = self._get_directional_current_price()
            if current_price is None:
                print("Error: Could not get current price")
                return
                
            # Calculate PnL using unified position data
            pnl = self._calculate_directional_pnl(current_price)
            pnl_percent = (pnl / (self.current_position['entry_price'] * self.current_position['size'])) * 100
            
            print("\n" + "="*50)
            print("POSITION STATUS")
            print("="*50)
            print(f"Side: {self.current_position['side'].upper()}")
            print(f"Size: {self.current_position['size']}")
            print(f"Entry Price: ${self.current_position['entry_price']:.2f}")
            print(f"Current Price: ${current_price:.2f}")
            print(f"Entry Time: {self.current_position['entry_time']}")
            print(f"Signal Type: {self.current_position['signal_type']}")
            print(f"Unrealized PnL: ${pnl:.2f} ({pnl_percent:+.2f}%)")
            print("="*50 + "\n")
            
        except Exception as e:
            print(f"Error getting position status: {e}")
            
    def _handle_directional_balance_command(self):
        """
        Handle balance command
        """
        try:
            balance_info = self.client.get_balance()
            if balance_info is None:
                print("Error: Could not retrieve balance information")
                return
                
            print("\n" + "="*50)
            print("ACCOUNT BALANCE")
            print("="*50)
            print(f"Wallet Balance: ${balance_info['balance']:.2f} USDT")
            print(f"Available Balance: ${balance_info['available']:.2f} USDT")
            print(f"Symbol: {self.symbol}")
            print(f"Leverage: {self.config['leverage']}x")
            print("="*50 + "\n")
            
        except Exception as e:
            print(f"Error getting balance: {e}")
            
    def _get_directional_current_price(self) -> Optional[float]:
        """
        Get current market price for directional trading
        """
        try:
            # Try to get price from WebSocket first
            tick_price = self.client.get_current_tick_price()
            if tick_price:
                return tick_price
                
            # Fallback to REST API
            klines = self.client.get_klines(self.symbol, '1m', 1, include_current=True)
            if klines and len(klines) > 0:
                # Binance kline format: [open_time, open, high, low, close, volume, ...]
                # close price is at index 4
                return float(klines[0][4])
                
            return None
            
        except Exception as e:
            print(f"Error getting current price: {e}")
            return None
            
    def _calculate_directional_position_size(self, price: float) -> float:
        """
        Calculate default position size based on available balance using medium margin requirements and leverage
        """
        try:
            balance_info = self.client.get_balance()
            if balance_info is None:
                return 0.001  # Default small size
                
            # Use AVAILABLE balance (not wallet balance) to avoid margin errors
            available_balance = balance_info['available']
            wallet_balance = balance_info['balance']
            
            # Use medium margin requirement percentage from settings
            margin_required_percent = self.config['margin_required_percent_medium']
            leverage = self.config['leverage']
            
            # Calculate available margin
            available_margin = available_balance * margin_required_percent
            
            # Calculate position size using leverage
            position_size = (available_margin * leverage) / price
            
            # Format according to symbol precision
            formatted_size = self.client.format_quantity(position_size, self.symbol)
            
            return formatted_size
            
        except Exception as e:
            print(f"Error calculating position size: {e}")
            return 0.001  # Default small size
            
    def _open_directional_long_position(self, size: float, price: float) -> bool:
        """
        Open long position for directional trading
        """
        try:                
            # Place buy order
            order_result = self.client.place_order(
                symbol=self.symbol,
                side='Buy',
                order_type='Market',
                quantity=size
            )
            
            if order_result and 'orderId' in order_result:
                # Get balance after order placement
                balance_after_order = self.client.get_balance()
                if balance_after_order is None:
                    print("Warning: Could not get balance after order placement.")
                    current_balance = 0
                else:
                    current_balance = balance_after_order['balance']
                
                # Calculate entry fee
                trade_value = size * price
                entry_fee = trade_value * self.config.get('taker_fee', 0.0005)
                
                # Log the entry trade
                entry_trade_data = {
                    'timestamp': datetime.now(self.utc_tz).strftime('%Y-%m-%d %H:%M:%S UTC'),
                    'action': 'BUY',
                    'price': price,
                    'size': size,
                    'fee': round(entry_fee, 2),
                    'balance': current_balance,
                    'signal_type': 'directional_long',
                    'pnl': '',  # Empty for opening positions
                    'is_win': '',
                    'exit_reason': ''
                }
                
                self.log_trade(entry_trade_data)
                
                # Initialize strategy variables for trailing stop
                self.entry_price = price
                self.entry_signal_type = 'directional_long'
                self.entry_fee = entry_fee
                self.balance_before_position = current_balance
                self.position_size = size
                
                # Initialize trailing stop variables for long position
                self.highest_price = price
                self.lowest_price = None
                self.trailing_stop_price = None  # Will be set when price moves favorably and trade is profitable
                
                # Update unified position state (integrated with automated mode)
                self.current_position = {
                    'side': 'long',
                    'size': size,
                    'entry_price': price,
                    'entry_time': datetime.now(self.utc_tz),
                    'signal_type': 'directional_long',
                    'entry_balance': current_balance,
                    'entry_fee': entry_fee,
                    'stop_loss': None,  # Calculated dynamically in check_stop_loss_take_profit
                    'take_profit': None  # Calculated dynamically in check_stop_loss_take_profit
                }
                return True
            else:
                print(f"Order failed: {order_result}")
                return False
                
        except Exception as e:
            print(f"Error opening long position: {e}")
            return False
            
    def _open_directional_short_position(self, size: float, price: float) -> bool:
        """
        Open short position for directional trading
        """
        try:                
            # Place sell order
            order_result = self.client.place_order(
                symbol=self.symbol,
                side='Sell',
                order_type='Market',
                quantity=size
            )
            
            if order_result and 'orderId' in order_result:
                # Get balance after order placement
                balance_after_order = self.client.get_balance()
                if balance_after_order is None:
                    print("Warning: Could not get balance after order placement.")
                    current_balance = 0
                else:
                    current_balance = balance_after_order['balance']
                
                # Calculate entry fee
                trade_value = size * price
                entry_fee = trade_value * self.config.get('taker_fee', 0.0005)
                
                # Log the entry trade
                entry_trade_data = {
                    'timestamp': datetime.now(self.utc_tz).strftime('%Y-%m-%d %H:%M:%S UTC'),
                    'action': 'SELL',
                    'price': price,
                    'size': size,
                    'fee': round(entry_fee, 2),
                    'balance': current_balance,
                    'signal_type': 'directional_short',
                    'pnl': '',  # Empty for opening positions
                    'is_win': '',
                    'exit_reason': ''
                }
                
                self.log_trade(entry_trade_data)
                
                # Initialize strategy variables for trailing stop
                self.entry_price = price
                self.entry_signal_type = 'directional_short'
                self.entry_fee = entry_fee
                self.balance_before_position = current_balance
                self.position_size = size
                
                # Initialize trailing stop variables for short position
                self.lowest_price = price
                self.highest_price = None
                self.trailing_stop_price = None  # Will be set when price moves favorably and trade is profitable
                
                # Update unified position state (integrated with automated mode)
                self.current_position = {
                    'side': 'short',
                    'size': size,
                    'entry_price': price,
                    'entry_time': datetime.now(self.utc_tz),
                    'signal_type': 'directional_short',
                    'entry_balance': current_balance,
                    'entry_fee': entry_fee,
                    'stop_loss': None,  # Calculated dynamically in check_stop_loss_take_profit
                    'take_profit': None  # Calculated dynamically in check_stop_loss_take_profit
                }
                return True
            else:
                print(f"Order failed: {order_result}")
                return False
                
        except Exception as e:
            print(f"Error opening short position: {e}")
            return False
            
    def _close_directional_position(self) -> bool:
        """
        Close current position (works for both manual and automated positions)
        """
        try:
            if self.current_position is None:
                return False
                
            # Determine opposite side for closing
            close_side = 'Sell' if self.current_position['side'] == 'long' else 'Buy'
            
            # Place closing order
            order_result = self.client.place_order(
                symbol=self.symbol,
                side=close_side,
                order_type='Market',
                quantity=self.current_position['size']
            )
            
            if order_result and 'orderId' in order_result:
                # Get current price for logging
                current_price = self._get_directional_current_price()
                if current_price is None:
                    print("Warning: Could not get current price for logging")
                    current_price = self.current_position['entry_price']  # Fallback to entry price
                
                # Get balance after order placement
                balance_after_order = self.client.get_balance()
                if balance_after_order is None:
                    print("Warning: Could not get balance after order placement.")
                    current_balance = 0
                else:
                    current_balance = balance_after_order['balance']
                
                # Calculate PnL based on balance difference and fees
                entry_balance = self.current_position.get('entry_balance', 0)
                entry_fee = self.current_position.get('entry_fee', 0)
                
                # Calculate exit fee based on trade value
                trade_value = self.current_position['size'] * current_price
                exit_fee = trade_value * self.config.get('taker_fee', 0.0005)
                
                # Calculate PnL: (current_balance - entry_balance) - total_fees
                balance_pnl = current_balance - entry_balance
                total_fees = entry_fee + exit_fee
                pnl = balance_pnl - total_fees
                
                # Determine if it's a win (positive PnL after fees)
                is_win = pnl > 0
                
                # Log the exit trade
                exit_trade_data = {
                    'timestamp': datetime.now(self.utc_tz).strftime('%Y-%m-%d %H:%M:%S UTC'),
                    'action': f"CLOSE_{self.current_position['side'].upper()}",
                    'price': current_price,
                    'size': self.current_position['size'],
                    'fee': round(exit_fee, 2),
                    'balance': current_balance,
                    'signal_type': '',
                    'pnl': round(pnl, 2),
                    'is_win': is_win,
                    'exit_reason': 'directional_close'
                }
                
                self.log_trade(exit_trade_data)
                
                print(f"Position closed: {self.current_position['side']} at ${current_price:.2f}")
                print(f"PnL: ${pnl:.2f} ({'WIN' if is_win else 'LOSS'})")
                
                # Clear unified position state
                self.current_position = None
                return True
            else:
                print(f"Close order failed: {order_result}")
                return False
                
        except Exception as e:
            print(f"Error closing position: {e}")
            return False
            
    def _calculate_directional_pnl(self, current_price: float) -> float:
        """
        Calculate unrealized PnL for current position (works for both manual and automated positions)
        """
        if self.current_position is None:
            return 0.0
            
        if self.current_position['side'] == 'long':
            return (current_price - self.current_position['entry_price']) * self.current_position['size']
        else:  # short
            return (self.current_position['entry_price'] - current_price) * self.current_position['size']
            
    def get_directional_position_info(self) -> Dict:
        """
        Get current position information (works for both manual and automated positions)
        """
        if self.current_position is None:
            return {}
            
        return {
            'side': self.current_position['side'],
            'size': self.current_position['size'],
            'entry_price': self.current_position['entry_price'],
            'entry_time': self.current_position['entry_time'],
            'signal_type': self.current_position['signal_type']
        }