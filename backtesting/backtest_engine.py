import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.figure import Figure

from strategy.strategy import Strategy
from data.data_manager import DataManager
from config.settings import BACKTEST_CONFIG, TRADING_CONFIG

class BacktestEngine:

    def __init__(self):
        self.config = BACKTEST_CONFIG
        self.trading_config = TRADING_CONFIG
        self.strategy = Strategy()
        self.data_manager = DataManager()

        # Backtesting state
        self.balance = self.trading_config['starting_balance']
        self.initial_balance = self.trading_config['starting_balance']
        self.position = None
        self.position_size = 0
        self.entry_price = 0
        self.entry_time = None  # Store the entry time for volume exit logic
        self.entry_signal_type = None  # Store the signal type when opening position
        self.balance_before_position = 0  # Track balance before position was opened
        self.entry_fee = 0  # Store the entry fee for PnL calculation
        self.stop_loss = None  # Store stop loss price
        self.take_profit = None  # Store take profit price
        self.trades = []
        self.equity_curve = []
        
        # Trailing stop loss tracking
        self.trailing_stop_price = None
        self.highest_price = None  # For long positions
        self.lowest_price = None   # For short positions
        self.trailing_stop_just_updated = False  # Flag to prevent checking in same candle

    def format_quantity(self, quantity: float, symbol: str = None) -> float:
        """
        Format quantity according to symbol precision requirements
        For BTCUSDT, default precision is 3 decimal places
        """
        if symbol is None:
            symbol = self.trading_config.get('symbol', 'BTCUSDT')
        
        # Default precision for BTCUSDT is 3 decimal places
        # This matches Binance's LOT_SIZE filter stepSize of 0.001 for BTCUSDT
        quantity_precision = 3
        
        # Can be extended to support other symbols if needed
        if symbol == 'BTCUSDT':
            quantity_precision = 3
        elif symbol == 'ETHUSDT':
            quantity_precision = 3
        # Add more symbols as needed
        
        return round(quantity, quantity_precision)
    
    def calculate_position_size(self, balance: float, price: float, avg_atr: float = None, current_atr: float = None) -> float:
        """
        Calculate position size based on medium margin requirement
        Optionally adjust size based on volatility (ATR) and drawdown
        Returns formatted position size according to symbol precision
        """
        margin_required_percent = self.trading_config['margin_required_percent']
        base_position_size = (balance * margin_required_percent * self.trading_config['leverage']) / price
        
        scaling = 1.0
        # Volatility-based sizing: reduce size when current ATR > average ATR
        if self.strategy.config.get('volatility_sizing_enabled', False) and avg_atr and current_atr and current_atr > 0:
            # If current volatility is higher than average, reduce size proportionally
            try:
                vol_scale = avg_atr / current_atr
                # Bound the volatility scaling so it doesn't create extreme sizes
                vol_scale = max(0.25, min(vol_scale, 2.0))
                scaling *= vol_scale
            except Exception:
                pass

        # Drawdown-based risk reduction: if drawdown exceeds threshold, reduce size
        drawdown = max(0.0, (self.initial_balance - balance) / self.initial_balance)
        dd_threshold = self.trading_config.get('drawdown_risk_reduction_threshold', 0.10)
        dd_factor = self.trading_config.get('drawdown_risk_reduction_factor', 0.5)
        if drawdown > dd_threshold:
            # Scale down to dd_factor (e.g., 0.5 to halve position size)
            scaling *= dd_factor

        position_size = base_position_size * scaling
        
        # Format position size according to symbol precision
        symbol = self.trading_config.get('symbol', 'BTCUSDT')
        formatted_size = self.format_quantity(position_size, symbol)
        
        return formatted_size   
    
    def calculate_fees(self, trade_value: float, is_maker: bool = False) -> float:
        """
        Calculate trading fees
        """
        fee_rate = self.config['maker_fee'] if is_maker else self.config['taker_fee']
        return trade_value * fee_rate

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

    def open_position(self, signal: int, price: float, timestamp: pd.Timestamp, 
                     signal_type: str, row: pd.Series, df: pd.DataFrame = None, current_index: int = 0) -> Dict:
        """
        Execute a trade based on signal
        """
        trade_info = {
            'Timestamp': timestamp,
            'Action': '',
            'Price': price,
            'Size': 0,
            'Fee': 0,
            'Balance': self.balance,  # This will be updated to show balance before trade
            'Signal_type': signal_type,
            'Pnl': 0,
            'Is_win': None,
            'Histogram': row.get('macd_histogram', 0.0),  # Add MACD histogram value for entry
            'Exit_reason': '',  # Empty for entry trades
            'Margin_Percent': 0.0  # Will be set based on margin requirement
        }

        # Calculate average ATR for volatility sizing if available
        avg_atr = None
        if df is not None and 'atr' in df.columns and current_index is not None:
            window = self.strategy.config.get('volatility_sizing_window', 20)
            start_idx = max(0, current_index - window + 1)
            avg_atr = df['atr'].iloc[start_idx:current_index+1].mean()

        # Calculate position size using medium margin requirement, but adjust for volatility and drawdown
        self.position_size = self.calculate_position_size(self.balance, price, avg_atr=avg_atr, current_atr=row.get('atr', None))
        trade_value = self.position_size * price

        # Calculate fees
        fee = self.calculate_fees(trade_value, is_maker=False)

        # Calculate margin required using medium margin requirement
        margin_required_percent = self.trading_config['margin_required_percent']
        margin_required = self.balance * margin_required_percent
        total_required = margin_required + fee

        min_balance_threshold = self.initial_balance * self.trading_config['min_balance_threshold_percent']

        if self.balance > total_required and self.balance > min_balance_threshold and self.position is None:

            if signal == 1:  # Buy signal            
                # Record balance before the trade
                balance_before_trade = self.balance

                self.position = 'long'
                self.entry_price = price
                self.entry_time = timestamp  # Store entry time for volume exit logic
                self.entry_signal_type = signal_type  # Store the signal type
                self.balance_before_position = self.balance  # Store balance before position
                self.entry_fee = fee  # Store entry fee for PnL calculation
                self.balance -= fee  # Only deduct fees, margin remains in balance

                # Calculate and set risk levels based on entry price and position side
                # Only set hard stops if configured to use them
                if self.strategy.config.get('use_hard_stop', False):
                    self.stop_loss, self.take_profit = self.calculate_stop_loss_take_profit(price, 'long')
                else:
                    self.stop_loss, self.take_profit = (None, None)
                
                # Initialize trailing stop variables for long position
                self.trailing_stop_price = None  # Will be set when price moves favorably
                self.highest_price = price
                self.lowest_price = None
                
                if self.stop_loss is None:
                    print(f"DEBUG: Long position opened at {price:.2f}, SL: None, TP: None")
                else:
                    print(f"DEBUG: Long position opened at {price:.2f}, SL: {self.stop_loss:.2f}, TP: {self.take_profit:.2f}")

                print(f"DEBUG: Margin %: {margin_required_percent:.1%}")
                print(f"DEBUG: MACD Values - Line: {row.get('macd_line', 0):.2f}, Signal: {row.get('macd_signal', 0):.2f}, Histogram: {row.get('macd_histogram', 0):.2f}")
                print(f"DEBUG: Position size: {self.position_size:.4f}, Trade value: ${trade_value:.2f}, Margin required: ${margin_required:.2f}")

                trade_info.update({
                    'Action': 'BUY',
                    'Size': self.position_size,
                    'Fee': fee,
                    'Balance': round(balance_before_trade - fee, 2),
                    'Margin_Percent': margin_required_percent
                })

            elif signal == -1:  # Sell signal            
                # Record balance before the trade
                balance_before_trade = self.balance

                self.position = 'short'
                self.entry_price = price
                self.entry_time = timestamp  # Store entry time for volume exit logic
                self.entry_signal_type = signal_type  # Store the signal type
                self.balance_before_position = self.balance  # Store balance before position
                self.entry_fee = fee  # Store entry fee for PnL calculation
                self.balance -= fee  # Only deduct fees, margin remains in balance

                # Calculate and set risk levels based on entry price and position side
                self.stop_loss, self.take_profit = self.calculate_stop_loss_take_profit(price, 'short')
                
                # Initialize trailing stop variables for short position
                self.trailing_stop_price = None  # Will be set when price moves favorably
                self.highest_price = None
                self.lowest_price = price
                
                print(f"DEBUG: Short position opened at {price:.2f}, SL: {self.stop_loss:.2f}, TP: {self.take_profit:.2f}")
                print(f"DEBUG: Margin %: {margin_required_percent:.1%}")
                print(f"DEBUG: MACD Values - Line: {row.get('macd_line', 0):.2f}, Signal: {row.get('macd_signal', 0):.2f}, Histogram: {row.get('macd_histogram', 0):.2f}")                
                print(f"DEBUG: Position size: {self.position_size:.4f}, Trade value: ${trade_value:.2f}, Margin required: ${margin_required:.2f}")

                trade_info.update({
                    'Action': 'SELL',
                    'Size': self.position_size,
                    'Fee': fee,
                    'Balance': round(balance_before_trade - fee, 2),
                    'Margin_Percent': margin_required_percent
                })

        return trade_info

    def check_stop_loss_take_profit(self, row: pd.Series) -> Tuple[bool, str, float]:
        """
        Check if stop loss or take profit was triggered during the candle
        Returns: (should_close, exit_reason, exit_price)
        """
        # Respect configuration: if hard stops or fixed exits are disabled, skip this logic
        if not self.strategy.config.get('use_hard_stop', False) and not self.strategy.config.get('use_fixed_exit', False):
            return False, '', 0.0

        if self.position is None or self.stop_loss is None or self.take_profit is None:
            return False, '', 0.0
        
        high_price = row['high']
        low_price = row['low']
        close_price = row['close']
        
        if self.position == 'long':
            # For long positions: check if low hit stop loss or high hit take profit
            if low_price <= self.stop_loss:
                # Stop loss triggered - use stop loss price
                return True, 'stop_loss', self.stop_loss
            elif high_price >= self.take_profit:
                # Take profit triggered - use take profit price
                return True, 'take_profit', self.take_profit
                
        elif self.position == 'short':
            # For short positions: check if high hit stop loss or low hit take profit
            if high_price >= self.stop_loss:
                # Stop loss triggered - use stop loss price
                return True, 'stop_loss', self.stop_loss
            elif low_price <= self.take_profit:
                # Take profit triggered - use take profit price
                return True, 'take_profit', self.take_profit
        
        return False, '', 0.0

    def update_trailing_stop(self, high_price: float, low_price: float, atr_value: float) -> None:
        """
        Update trailing stop loss based on current price movement using high/low prices
        """
        if self.position is None:
            return
            
        atr_multiplier = self.strategy.config['atr_multiplier']
        
        if self.position == 'long':
            # For long positions: use high price to track highest price
            if self.highest_price is None or high_price > self.highest_price:
                self.highest_price = high_price
                new_trailing_stop = high_price - (atr_multiplier * atr_value)
                # Only update if new trailing stop is better (higher for long)
                if self.trailing_stop_price is None or new_trailing_stop > self.trailing_stop_price:
                    self.trailing_stop_price = new_trailing_stop
                    self.trailing_stop_just_updated = True  # Mark that trailing stop was just updated
                    print(f"DEBUG: Updated trailing stop for long position: {self.trailing_stop_price:.2f} (High: {high_price:.2f}, Highest: {self.highest_price:.2f}, ATR: {atr_value:.2f})")
                        
        elif self.position == 'short':
            # For short positions: use low price to track lowest price
            if self.lowest_price is None or low_price < self.lowest_price:
                self.lowest_price = low_price
                new_trailing_stop = low_price + (atr_multiplier * atr_value)
                # Only update if new trailing stop is better (lower for short)
                if self.trailing_stop_price is None or new_trailing_stop < self.trailing_stop_price:
                    self.trailing_stop_price = new_trailing_stop
                    self.trailing_stop_just_updated = True  # Mark that trailing stop was just updated
                    print(f"DEBUG: Updated trailing stop for short position: {self.trailing_stop_price:.2f} (Low: {low_price:.2f}, Lowest: {self.lowest_price:.2f}, ATR: {atr_value:.2f})")

    def check_trailing_stop(self, row: pd.Series) -> Tuple[bool, str, float]:
        """
        Check if trailing stop loss was triggered using high/low prices
        Returns: (should_close, exit_reason, exit_price)
        """
        if self.position is None or self.trailing_stop_price is None or self.trailing_stop_just_updated:        
            return False, '', 0.0
        
        # Check profitability first (optimization: avoid expensive price checks if not profitable)
        if not self._is_trade_profitable(self.trailing_stop_price):
            return False, '', 0.0
            
        high_price = row['high']
        low_price = row['low']
        
        if self.position == 'long':
            # For long positions: check if low price hit trailing stop
            if low_price <= self.trailing_stop_price:
                return True, 'trailing_stop', self.trailing_stop_price
        elif self.position == 'short':
            # For short positions: check if high price hit trailing stop
            if high_price >= self.trailing_stop_price:
                return True, 'trailing_stop', self.trailing_stop_price
                
        return False, '', 0.0

    def close_position(self, price: float, timestamp: pd.Timestamp, 
                      exit_reason: str, row: pd.Series = None) -> Dict:
        """
        Close current position
        """
        if self.position is None:
            return {}

        # Record balance before closing the position
        balance_before_close = self.balance

        # Calculate PnL based on price movement (simple price difference)
        if self.position == 'long':
            price_pnl = (price - self.entry_price) * self.position_size
        else:  # short
            price_pnl = (self.entry_price - price) * self.position_size      

        # Calculate exit fees
        exit_trade_value = self.position_size * price
        exit_fee = self.calculate_fees(exit_trade_value, is_maker=False)

        # Calculate total PnL including both entry and exit fees
        pnl = price_pnl - self.entry_fee - exit_fee

        # Update balance: closed balance = open balance + price_pnl - exit_fee
        self.balance = balance_before_close + price_pnl - exit_fee

        # Determine if it's a win based on total PnL (including fees)
        is_win = pnl > 0

        trade_info = {
            'Timestamp': timestamp,
            'Action': 'CLOSE_' + self.position.upper(),
            'Price': price,
            'Size': self.position_size,
            'Fee': round(exit_fee, 2),  # Add exit fee to trade info
            'Pnl': round(pnl, 2),
            'Signal_type': '',  # Empty for exit trades - signal_type is only for entry signals
            'Exit_reason': exit_reason,
            'Balance': round(self.balance, 2),
            'Is_win': is_win,
            'ATR': row.get('atr', 0.0) if row is not None else 0.0,  # Add ATR value for exit
            'Volume': row.get('prev_volume', 0.0) if row is not None else 0.0  # Add previous volume value for exit
        }

        # Reset position
        self.position = None
        self.position_size = 0
        self.entry_price = 0
        self.entry_time = None  # Reset entry time
        self.entry_signal_type = None  # Reset the stored signal type
        self.entry_fee = 0  # Reset entry fee
        self.stop_loss = None  # Reset stop loss price
        self.take_profit = None  # Reset take profit price
        
        # Reset trailing stop variables
        self.trailing_stop_price = None
        self.highest_price = None
        self.lowest_price = None
        self.trailing_stop_just_updated = False

        return trade_info
    
    def _is_trade_profitable(self, current_price: float) -> bool:
        """
        Check if a trade would be profitable considering both entry and exit fees
        Requires profit > 0.5% of position value
        """
        if self.position is None or self.entry_price is None:
            return False
        
        # Calculate price PnL based on position type
        if self.position == 'long':
            price_pnl = (current_price - self.entry_price) * self.position_size
        else:  # short
            price_pnl = (self.entry_price - current_price) * self.position_size
        
        # Calculate exit fees
        exit_trade_value = self.position_size * current_price
        exit_fee = self.calculate_fees(exit_trade_value, is_maker=False)
        
        # Calculate total PnL including both entry and exit fees
        total_pnl = price_pnl - self.entry_fee - exit_fee
        
        # # Profit must be > 0.5% of position value to be considered profitable
        # position_value = self.position_size * self.entry_price
        # win_threshold_percent = self.strategy.config.get('win_profit_threshold_percent', 0.005)  # Default 0.5%
        # profit_threshold = position_value * win_threshold_percent
        return total_pnl > 0
        # return total_pnl > profit_threshold

    def _check_volume_exit_dynamically(self, current_index: int, data: pd.DataFrame) -> Tuple[bool, str]:
        """
        Dynamically check volume exit conditions for the current active position
        Returns: (should_exit, exit_reason)
        """
        if self.position is None or self.entry_time is None:
            return False, ''
            
        # Get the current row and create a slice from entry to current position
        current_row = data.iloc[current_index]
        
        # Create a slice from the beginning to current position for volume exit analysis
        df_slice = data.iloc[:current_index + 1].copy()
        
        # Generate exit signals with position information
        df_with_signals = self.strategy.generate_exit_signals(
            df_slice, 
            self.entry_time, 
            self.position
        )
        
        # Check if the current row has a volume exit signal
        if not df_with_signals.empty and current_index < len(df_with_signals):
            current_signal_row = df_with_signals.iloc[current_index]
            if current_signal_row.get('volume_exit_signal', False):
                return True, 'volume_exit'
                
        return False, ''

    def run_backtest(self, start_date: str, end_date: str) -> Dict:
        """
        Run the complete backtest
        """
        print(f"Starting backtest from {start_date} to {end_date}")

        # Load and prepare data
        data = self.data_manager.get_data_for_period(start_date, end_date, '5m')

        if data.empty:
            print("No data available for backtesting")
            return {}

        print(f"Loaded {len(data)} candles for backtesting")

        # Calculate indicators first
        data_with_indicators = self.strategy.calculate_indicators(data)
        
        # Generate entry signals
        data_with_entry = self.strategy.generate_entry_signals(data_with_indicators)

        # Initialize tracking
        self.trades = []
        self.equity_curve = []

        # Process each candle
        for i, (idx, row) in enumerate(data_with_entry.iterrows()):
            # Use open time directly as execution timestamp
            timestamp = row['open_time']
            
            # Use current candle's close price for execution (same as indicator calculations)
            # This ensures indicators and execution price are from the same candle
            execution_price = row['close']  # Current candle's close price for execution
            price = row['close']  # Current candle's close for all calculations
            signal = row['signal']
            signal_type = row['signal_type']
            atr = row['atr']

            if self.position is not None:
                # Step 1: Check for trailing stop loss trigger first (highest priority)
                # This checks the trailing stop from the previous candle's update
                should_close_trailing, exit_reason_trailing, exit_price_trailing = self.check_trailing_stop(row)
                
                if should_close_trailing:
                    position_type = self.position  # Capture position type before closing
                    position_type_capitalized = position_type.capitalize() if position_type else position_type
                    print(f"DEBUG: {position_type_capitalized} position hit trailing stop at {exit_price_trailing:.2f}")
                    trade_info = self.close_position(exit_price_trailing, timestamp, exit_reason_trailing, row)
                    if trade_info:
                        self.trades.append(trade_info)
                        print(f"DEBUG: {position_type_capitalized} position closed due to {exit_reason_trailing}")
                
                # Step 2: Reset the trailing stop update flag
                self.trailing_stop_just_updated = False

                # Step 3: Update trailing stop loss
                # This updates the trailing stop for the next candle using high/low prices
                self.update_trailing_stop(row['high'], row['low'], atr)
                
                # Step 4: Check for stop loss and take profit triggers using high/low prices - only if not already closed by trailing stop
                if not should_close_trailing:
                    should_close, exit_reason, exit_price = self.check_stop_loss_take_profit(row)
                    
                    if should_close:
                        position_type = self.position  # Capture position type before closing
                        position_type_capitalized = position_type.capitalize() if position_type else position_type
                        print(f"DEBUG: {position_type_capitalized} position hit {exit_reason} at {exit_price:.2f} (SL: {self.stop_loss:.2f}, TP: {self.take_profit:.2f})")
                        trade_info = self.close_position(exit_price, timestamp, exit_reason, row)
                        if trade_info:
                            self.trades.append(trade_info)
                            print(f"DEBUG: {position_type_capitalized} position closed due to {exit_reason}")
                    
                    # Check volume exit dynamically - only if not already closed by trailing stop or stop loss/take profit
                    else:
                        # Check profitability first (optimization: avoid expensive volume exit calculation if not profitable)
                        if self._is_trade_profitable(price):
                            should_exit_volume, exit_reason_volume = self._check_volume_exit_dynamically(i, data_with_entry)
                            
                            if should_exit_volume:
                                position_type = self.position  # Capture position type before closing
                                position_type_capitalized = position_type.capitalize() if position_type else position_type
                                trade_info = self.close_position(price, timestamp, exit_reason_volume, row)
                                if trade_info:
                                    self.trades.append(trade_info)
                                    print(f"DEBUG: {position_type_capitalized} position closed due to {exit_reason_volume}")

            
            if signal != 0 and self.position is None:
                print(f"DEBUG: Signal detected - Signal: {signal}, Type: {signal_type}, Execution Price: {execution_price}, Current Close: {price}")
                trade_info = self.open_position(signal, execution_price, timestamp, signal_type, row, data_with_entry, i)
                print(f"DEBUG: Trade info: {trade_info}")
                if trade_info['Action']:
                    self.trades.append(trade_info)
                    print(f"DEBUG: Trade added to self.trades. Total trades: {len(self.trades)}")
                else:
                    print(f"DEBUG: No trade action generated")

            # Record equity curve
            current_equity = self.balance
            if self.position is not None:
                # Add unrealized PnL
                if self.position == 'long':
                    pnl = (price - self.entry_price) * self.position_size
                else:
                    pnl = (self.entry_price - price) * self.position_size
                current_equity += pnl

            self.equity_curve.append({
                'timestamp': timestamp,
                'equity': current_equity,
                'balance': self.balance,
                'position': self.position,
                'price': price
            })

        # Close any remaining position
        if self.position is not None:
            final_row = data_with_entry.iloc[-1]
            trade_info = self.close_position(
                final_row['close'], 
                final_row['open_time'], 
                'end_of_backtest',
                final_row
            )
            if trade_info:
                self.trades.append(trade_info)

        # Calculate performance metrics
        results = self.calculate_performance_metrics(start_date, end_date)

        # Only save results if we have valid results (not an error)
        if results and 'error' not in results:
            self.save_backtest_results(start_date, end_date, results)
            print(f"\nBacktest completed successfully!")
        else:
            print(f"\nBacktest completed but no trades were executed.")
            print("This could be due to:")
            print("1. Strategy conditions not being met in the selected period")
            print("2. Insufficient data for indicator calculations")
            print("3. Strategy parameters being too restrictive")
            
            no_trade_results = {
                "start_balance": self.initial_balance,
                "final_balance": self.balance,
                "total_return_pct": 0,
                "average_monthly_return_pct": 0,
                "total_pnl": 0,
                "total_fees": 0,
                "net_pnl": 0,
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate_pct": 0,
                "max_drawdown_pct": 0,
                "trades": [],
                "equity_curve": self.equity_curve,
            }

            self.save_backtest_results(start_date, end_date, no_trade_results)
            results = no_trade_results

        return results

    def calculate_performance_metrics(self, start_date: str = None, end_date: str = None) -> Dict:
        """
        Calculate comprehensive performance metrics
        """
        if not self.trades:
            return {'error': 'No trades executed'}

        trades_df = pd.DataFrame(self.trades)
        equity_df = pd.DataFrame(self.equity_curve)

        # Basic metrics
        total_trades = len(trades_df[trades_df['Action'].str.contains('CLOSE_')])
        winning_trades = len(trades_df[(trades_df['Action'].str.contains('CLOSE_')) & (trades_df['Is_win'] == True)])
        losing_trades = len(trades_df[(trades_df['Action'].str.contains('CLOSE_')) & (trades_df['Is_win'] == False)])

        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

        # PnL metrics
        net_pnl = trades_df[trades_df['Action'].str.contains('CLOSE_')]['Pnl'].sum()
        total_fees = trades_df['Fee'].sum()
        total_pnl = net_pnl + total_fees

        final_balance = self.balance
        total_return = ((final_balance - self.initial_balance) / self.initial_balance) * 100

        # Risk metrics - use balance for max drawdown calculation
        equity_series = pd.Series(equity_df['equity'].values)
        balance_series = pd.Series(equity_df['balance'].values)
        returns = equity_series.pct_change().dropna()

        # Calculate max drawdown directly
        # Formula: max_drawdown = (M - N) / M * 100%
        # Where M is the peak balance and N is the trough balance
        peak = balance_series.expanding().max()
        drawdown = (balance_series - peak) / peak * 100
        max_drawdown = drawdown.min()

        # Calculate average monthly return directly
        if start_date and end_date and not equity_df.empty:
            # Calculate total return percentage
            initial_equity = equity_df['equity'].iloc[0]
            final_equity = equity_df['equity'].iloc[-1]
            total_return_pct = ((final_equity - initial_equity) / initial_equity) * 100
            
            # Calculate number of months in the backtesting period
            start_dt = pd.to_datetime(start_date)
            end_dt = pd.to_datetime(end_date)
            
            # Calculate months difference
            months_diff = (end_dt.year - start_dt.year) * 12 + (end_dt.month - start_dt.month)
            
            # Add 1 to include both start and end months
            total_months = months_diff + 1
            
            # Calculate compound monthly return using POW formula
            if total_months > 0 and initial_equity > 0:
                # Calculate the compound monthly return rate
                # Formula: final_balance = initial_balance * (1 + monthly_rate)^months
                # Solving for monthly_rate: monthly_rate = (final_balance/initial_balance)^(1/months) - 1
                total_return_ratio = final_equity / initial_equity
                monthly_return_ratio = pow(total_return_ratio, 1.0 / total_months)
                average_monthly_return = (monthly_return_ratio - 1) * 100
            else:
                average_monthly_return = 0.0
            
            average_monthly_return = round(average_monthly_return, 2)
        else:
            average_monthly_return = 0.0

        results = {
            "start_balance": self.initial_balance,
            "final_balance": final_balance,
            "total_return_pct": total_return,
            "average_monthly_return_pct": average_monthly_return,
            "total_pnl": total_pnl,
            "total_fees": total_fees,
            "net_pnl": net_pnl,
            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "losing_trades": losing_trades,
            "win_rate_pct": win_rate,
            "max_drawdown_pct": max_drawdown,
            "trades": trades_df.to_dict("records"),
            "equity_curve": equity_df.to_dict("records"),
        }

        return results    

    def save_backtest_results(self, start_date: str, end_date: str, results: Dict):
        """
        Save backtest results to files
        """
        # Create results_backtesting directory
        os.makedirs('results_backtesting', exist_ok=True)

        # Save summary
        filename = f"backtesting_{start_date}_{end_date}.csv"

        # Create summary DataFrame
        summary_data = {
            "Metric": [
                "Start Balance",
                "Final Balance",
                "Total Return (%)",
                "Monthly Return (%)",
                "Total PnL",
                "Total Fees",
                "Net PnL",
                "Total Trades",
                "Winning Trades",
                "Losing Trades",
                "Win Rate (%)",
                "Max Drawdown (%)",
            ],
            "Value": [
                results["start_balance"],
                results["final_balance"],
                results["total_return_pct"],
                results.get("average_monthly_return_pct", 0),
                results["total_pnl"],
                results["total_fees"],
                results["net_pnl"],
                results["total_trades"],
                results["winning_trades"],
                results["losing_trades"],
                results["win_rate_pct"],
                results["max_drawdown_pct"],
            ],
        }

        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(f'results_backtesting/{filename}', index=False)

        # Save detailed trades
        if results['trades']:
            trades_df = pd.DataFrame(results['trades'])
            trades_df.to_csv(f'results_backtesting/trades_{start_date}_{end_date}.csv', index=False)

        # Save equity curve
        if results['equity_curve']:
            equity_df = pd.DataFrame(results['equity_curve'])
            equity_df.to_csv(f'results_backtesting/equity_curve_{start_date}_{end_date}.csv', index=False)

        # Create equity curve chart
        print("\nCreating equity curve chart...")
        self.create_equity_curve_chart(results, start_date, end_date)

        print(f"\nBacktest Results Summary:")
        print(f"{'='*50}")
        for metric, value in zip(summary_data['Metric'], summary_data['Value']):
            if isinstance(value, float):
                print(f"{metric}: {value:.2f}")
            else:
                print(f"{metric}: {value}")
        print(f"{'='*50}")

    def create_equity_curve_chart(self, results: Dict, start_date: str, end_date: str) -> None:
        """
        Create and save equity curve chart with price chart (candlestick), equity curve, and drawdown
        """
        if not results['equity_curve']:
            print("No equity curve data available for charting.")
            return
        
        # Load OHLC data for candlestick chart
        price_data = self.data_manager.get_data_for_period(start_date, end_date, '5m')
        if price_data.empty:
            print("Warning: Could not load price data for candlestick chart.")
            price_data = None
        
        # Create DataFrame from equity curve data
        equity_df = pd.DataFrame(results['equity_curve'])
        equity_df['timestamp'] = pd.to_datetime(equity_df['timestamp'])
        
        # Set up the plot with 3 subplots
        plt.style.use('default')
        fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(12, 14), sharex=True)
        
        # Set black background
        fig.patch.set_facecolor('#1e222d')
        ax0.set_facecolor('#1e222d')
        ax1.set_facecolor('#1e222d')
        ax2.set_facecolor('#1e222d')
        
        # Plot 0: Price Chart (Candlestick)
        if price_data is not None and not price_data.empty:
            price_data['open_time'] = pd.to_datetime(price_data['open_time'])
            price_data = price_data.sort_values('open_time').reset_index(drop=True)
            
            # Convert timestamps to numeric for efficient plotting
            timestamps = [mdates.date2num(ts) for ts in price_data['open_time']]
            
            # Calculate candle width (in days) - adjust based on data density
            if len(timestamps) > 1:
                avg_time_diff = np.mean(np.diff(timestamps))
                candle_width = avg_time_diff * 0.6  # 60% of average time difference
            else:
                candle_width = 0.5
            
            # Plot candlesticks
            for i in range(len(price_data)):
                open_price = price_data.iloc[i]['open']
                high_price = price_data.iloc[i]['high']
                low_price = price_data.iloc[i]['low']
                close_price = price_data.iloc[i]['close']
                timestamp = timestamps[i]
                
                # Determine if candle is bullish (green) or bearish (red)
                is_bullish = close_price >= open_price
                color = '#00c853' if is_bullish else '#ff1744'  # Green or Red
                
                # Draw wick (high-low line) - thin white line
                ax0.plot([timestamp, timestamp], [low_price, high_price], 
                        color='white', linewidth=0.5, alpha=0.8, zorder=1)
                
                # Draw body (rectangle)
                body_top = max(open_price, close_price)
                body_bottom = min(open_price, close_price)
                body_height = max(body_top - body_bottom, 0.001)  # Ensure minimum height for visibility
                
                # Create rectangle for candle body
                rect = plt.Rectangle(
                    (timestamp - candle_width/2, body_bottom),
                    candle_width,
                    body_height,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=0.5,
                    alpha=0.9,
                    zorder=2
                )
                ax0.add_patch(rect)
            
            ax0.set_title('Price Chart', fontsize=14, fontweight='bold', color='white')
            ax0.set_ylabel('Price ($)', fontsize=12, color='white')
            ax0.tick_params(colors='white')
            ax0.grid(True, alpha=0.3, color='gray')
            ax0.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # Plot 1: Equity Curve
        ax1.plot(equity_df['timestamp'], equity_df['balance'], 
                linewidth=2, color='blue')
        ax1.axhline(y=self.initial_balance, color='red', linestyle='--', 
                   alpha=0.7)
        
        # Add final balance line
        final_balance = results['final_balance']
        ax1.axhline(y=final_balance, color='green', linestyle='--', 
                   alpha=0.7)
        
        # Add trade markers
        if results['trades']:
            trades_df = pd.DataFrame(results['trades'])
            trades_df['Timestamp'] = pd.to_datetime(trades_df['Timestamp'])
            
            # Mark entry trades (BUY/SELL)
            entry_trades = trades_df[trades_df['Action'].isin(['BUY', 'SELL'])]
            if not entry_trades.empty:
                ax1.scatter(entry_trades['Timestamp'], entry_trades['Balance'], 
                           color='green', marker='^', s=50, alpha=0.7)
            
            # Mark exit trades (CLOSE_LONG/CLOSE_SHORT)
            exit_trades = trades_df[trades_df['Action'].str.contains('CLOSE_', na=False)]
            if not exit_trades.empty:
                ax1.scatter(exit_trades['Timestamp'], exit_trades['Balance'], 
                           color='red', marker='v', s=50, alpha=0.7)
        
        ax1.set_title('Equity Curve', fontsize=14, fontweight='bold', color='white')
        ax1.set_ylabel('Account Balance ($)', fontsize=12, color='white')
        ax1.tick_params(colors='white')
        ax1.grid(True, alpha=0.3, color='gray')
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # Plot 2: Drawdown
        equity_df['running_max'] = equity_df['balance'].expanding().max()
        equity_df['drawdown'] = equity_df['balance'] - equity_df['running_max']
        equity_df['drawdown_pct'] = (equity_df['drawdown'] / equity_df['running_max']) * 100
        
        ax2.fill_between(equity_df['timestamp'], equity_df['drawdown_pct'], 0, 
                        color='red', alpha=0.3)
        ax2.plot(equity_df['timestamp'], equity_df['drawdown_pct'], 
                color='red', linewidth=1, alpha=0.8)
        
        ax2.set_title('Drawdown Analysis', fontsize=14, fontweight='bold', color='white')
        ax2.set_ylabel('Drawdown (%)', fontsize=12, color='white')
        ax2.set_xlabel('Date', fontsize=12, color='white')
        ax2.tick_params(colors='white')
        ax2.grid(True, alpha=0.3, color='gray')
        
        # Format x-axis
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)        
        
        plt.tight_layout()
        
        # Save the chart
        chart_filename = f'results_backtesting/equity_curve_chart_{start_date}_{end_date}.png'
        plt.savefig(chart_filename, dpi=300, bbox_inches='tight')
        print(f"Equity curve chart saved to: {chart_filename}")
        
        # Also save as PDF for better quality
        pdf_filename = f'results_backtesting/equity_curve_chart_{start_date}_{end_date}.pdf'
        plt.savefig(pdf_filename, bbox_inches='tight')
        print(f"Equity curve chart (PDF) saved to: {pdf_filename}")
        
        # Close figure to avoid blocking in headless environments
        plt.close(fig)
        
        return chart_filename