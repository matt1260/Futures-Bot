import optuna
import numpy as np
import pandas as pd
from typing import Dict, Tuple
import sys
import os
import io
import contextlib

# Import modules
from backtesting.backtest_engine import BacktestEngine
from config import settings
from config.settings import BACKTEST_CONFIG, STRATEGY_CONFIG


def objective(trial: optuna.Trial) -> float:
    """
    Objective function for Optuna optimization
    Returns a metric to maximize (e.g., Sharpe ratio or total return)
    """
    # Suggest parameter values
    fisher_long_threshold = trial.suggest_float(
        'fisher_long_threshold', -2, -0.5, step=0.1
    )
    fisher_short_threshold = trial.suggest_float(
        'fisher_short_threshold', 0.5, 2, step=0.1
    )
    fisher_1h_long_threshold = trial.suggest_float(
        'fisher_1h_long_threshold', -2, -0.5, step=0.1
    )
    fisher_1h_short_threshold = trial.suggest_float(
        'fisher_1h_short_threshold', 0.5, 2, step=0.1
    )
    atr_multiplier = trial.suggest_float(
        'atr_multiplier', 0.5, 2.0, step=0.1
    )
    volume_oscillator_threshold = trial.suggest_int(
        'volume_oscillator_threshold', -10, 10, step=1
    )
    volume_exit_start_candle = trial.suggest_int(
        'volume_exit_start_candle', 5, 10, step=1
    )
    stop_loss_percent = trial.suggest_float(
        'stop_loss_percent', 0.005, 0.01, step=0.001
    )
    take_profit_percent = trial.suggest_float(
        'take_profit_percent', 0.01, 0.02, step=0.001
    )
    
    # Create optimized config
    optimized_config = settings.STRATEGY_CONFIG.copy()
    optimized_config['fisher_long_threshold'] = fisher_long_threshold
    optimized_config['fisher_short_threshold'] = fisher_short_threshold
    optimized_config['fisher_1h_long_threshold'] = fisher_1h_long_threshold
    optimized_config['fisher_1h_short_threshold'] = fisher_1h_short_threshold
    optimized_config['atr_multiplier'] = atr_multiplier
    optimized_config['volume_oscillator_threshold'] = volume_oscillator_threshold
    optimized_config['volume_exit_start_candle'] = volume_exit_start_candle
    optimized_config['stop_loss_percent'] = stop_loss_percent
    optimized_config['take_profit_percent'] = take_profit_percent
    
    # Run backtest with optimized parameters
    # Create engine and update strategy config directly
    engine = BacktestEngine()
    engine.strategy.config = optimized_config
    start_date = BACKTEST_CONFIG['start_date']
    end_date = BACKTEST_CONFIG['end_date']
    
    try:
        # Suppress print statements and chart creation during optimization
        # Monkey-patch the chart creation method to disable it
        original_create_chart = engine.create_equity_curve_chart
        
        def no_op_chart(*args, **kwargs):
            """No-op function to disable chart creation"""
            pass
        
        engine.create_equity_curve_chart = no_op_chart
        
        # Capture stdout to suppress print statements
        f = io.StringIO()
        with contextlib.redirect_stdout(f):
            results = engine.run_backtest(start_date, end_date)
        
        # Restore original chart method
        engine.create_equity_curve_chart = original_create_chart
        
        # Check if backtest was successful
        if not results or 'error' in results:
            return -1000.0  # Return a very low score for failed backtests
        
        # Get performance metrics
        total_return = results.get('total_return_pct', 0)
        max_drawdown = abs(results.get('max_drawdown_pct', 0))
        win_rate = results.get('win_rate_pct', 0)
        total_trades = results.get('total_trades', 0)
        
        # Penalize if no trades or very few trades
        if total_trades < 500:
            return -500.0
        
        # Check monthly profitability
        monthly_profitability_score, unprofitable_months = check_monthly_profitability(results)
        
        # Normalize number of trades (reward more trades up to a reasonable limit)
        # Use a sigmoid-like function: more trades = better, but with diminishing returns
        # Normalize to 0-100 scale: trades_score = min(100, (total_trades / 50) * 100)
        # Cap at 100 for trades >= 50
        trades_score = min(100, (total_trades / 50.0) * 100) if total_trades > 0 else 0
        
        return_component = total_return * 0.40
        monthly_profitability_component = monthly_profitability_score * 0.30
        win_rate_component = win_rate * 0.10
        drawdown_component = -max_drawdown * 0.10  # Negative because lower drawdown is better
        trades_component = trades_score * 0.10
        
        # Composite score
        score = return_component + win_rate_component + drawdown_component + trades_component + monthly_profitability_component
        
        # Report intermediate values for monitoring
        trial.set_user_attr('total_return', total_return)
        trial.set_user_attr('max_drawdown', max_drawdown)
        trial.set_user_attr('win_rate', win_rate)
        trial.set_user_attr('total_trades', total_trades)
        trial.set_user_attr('unprofitable_months', unprofitable_months)
        trial.set_user_attr('score_breakdown', {
            'return': return_component,
            'win_rate': win_rate_component,
            'drawdown': drawdown_component,
            'trades': trades_component,
            'monthly_profitability': monthly_profitability_component
        })
        
        return score
        
    except Exception as e:
        # Only print errors occasionally to avoid spam
        if trial.number % 10 == 0:
            print(f"Error in trial {trial.number}: {str(e)}")
        return -1000.0

def check_monthly_profitability(results: Dict) -> Tuple[float, int]:
    """
    Check if all months are profitable (ending balance >= starting balance for each month)
    
    Args:
        results: Backtest results dictionary containing equity_curve
        
    Returns:
        Tuple of (score, unprofitable_months_count):
        - score: 100 if all months profitable, 0 if any month unprofitable, with penalty
        - unprofitable_months_count: Number of months with negative returns
    """
    equity_curve = results.get('equity_curve', [])
    
    if not equity_curve:
        return 0.0, 0
    
    # Convert equity curve to DataFrame
    equity_df = pd.DataFrame(equity_curve)
    equity_df['timestamp'] = pd.to_datetime(equity_df['timestamp'])
    
    # Extract year-month for grouping
    equity_df['year_month'] = equity_df['timestamp'].dt.to_period('M')
    
    # Group by month and get first and last balance for each month
    monthly_stats = equity_df.groupby('year_month').agg({
        'balance': ['first', 'last'],
        'timestamp': ['first', 'last']
    }).reset_index()
    
    # Flatten column names
    monthly_stats.columns = ['year_month', 'start_balance', 'end_balance', 'start_time', 'end_time']
    
    # Calculate monthly return
    monthly_stats['monthly_return_pct'] = ((monthly_stats['end_balance'] - monthly_stats['start_balance']) / monthly_stats['start_balance']) * 100
    
    # Count unprofitable months (ending balance < starting balance)
    unprofitable_months = monthly_stats[monthly_stats['end_balance'] < monthly_stats['start_balance']]
    unprofitable_count = len(unprofitable_months)
    
    # Calculate score: 100 if all months profitable, 0 if any month unprofitable
    # Apply heavy penalty for unprofitable months
    if unprofitable_count == 0:
        # All months are profitable - give full score
        score = 100.0
    else:
        # Penalize based on number of unprofitable months and their severity
        # Base penalty: -100 per unprofitable month
        # Additional penalty based on average loss of unprofitable months
        base_penalty = unprofitable_count * 100
        
        # Calculate average loss percentage for unprofitable months
        if len(unprofitable_months) > 0:
            avg_loss_pct = abs(unprofitable_months['monthly_return_pct'].mean())
            loss_penalty = avg_loss_pct * 10  # Multiply by 10 for severity
        else:
            loss_penalty = 0
        
        # Total penalty
        total_penalty = base_penalty + loss_penalty
        
        # Score starts at 0 and goes negative with penalties
        score = -total_penalty
    
    return score, unprofitable_count

def optimize_parameters(max_trials: int = 3000):
    """
    Optimize strategy parameters using Optuna
    Continues until parameters with all months profitable are found, or max_trials is reached
    
    Args:
        max_trials: Maximum number of optimization trials to run (safety limit)
    """
    print("="*60)
    print("PARAMETER OPTIMIZATION WITH OPTUNA")
    print("="*60)
    print(f"Optimizing until all months are profitable (max {max_trials} trials)...")
    print(f"Backtest period: {BACKTEST_CONFIG['start_date']} to {BACKTEST_CONFIG['end_date']}")
    print("="*60)
    
    # Create study with pruning for early stopping
    study = optuna.create_study(
        direction='maximize',
        study_name='strategy_optimization',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    
    # Track if we found parameters with all months profitable
    found_all_profitable = False
    best_profitable_trial = None
    
    # Run optimization trial by trial until we find all-months-profitable parameters
    for trial_num in range(1, max_trials + 1):
        # Run one trial
        study.optimize(objective, n_trials=1, show_progress_bar=False)
        
        # Check the latest trial
        if len(study.trials) > 0:
            latest_trial = study.trials[-1]
            unprofitable_months = latest_trial.user_attrs.get('unprofitable_months', None)
            
            # Print progress every 10 trials
            if trial_num % 10 == 0 or unprofitable_months == 0:
                total_return = latest_trial.user_attrs.get('total_return', None)
                total_return_str = f"{total_return:.2f}%" if total_return is not None else "N/A"
                print(f"Trial {trial_num}: Unprofitable months = {unprofitable_months}, "
                      f"Total Return = {total_return_str}")
            
            # Check if all months are profitable
            if unprofitable_months == 0:
                found_all_profitable = True
                best_profitable_trial = latest_trial
                print(f"\n{'='*60}")
                print(f"SUCCESS! Found parameters with all months profitable at trial {trial_num}")
                print(f"{'='*60}")
                break
    
    # Determine which trial to use for results
    if found_all_profitable:
        result_trial = best_profitable_trial
        result_params = best_profitable_trial.params
        print("\n" + "="*60)
        print("OPTIMIZATION COMPLETE - ALL MONTHS PROFITABLE FOUND")
        print("="*60)
    else:
        result_trial = study.best_trial
        result_params = study.best_params
        print("\n" + "="*60)
        print(f"OPTIMIZATION COMPLETE - MAX TRIALS REACHED ({max_trials})")
        print("No parameters found with all months profitable")
        print("="*60)
    
    # Print results
    print(f"\nBest trial:")
    print(f"  Value (score): {result_trial.value:.4f}")
    print(f"\nBest parameters:")
    for param, value in result_params.items():
        print(f"  {param}: {value}")
    
    # Print best trial attributes
    print(f"\nBest trial performance:")
    print(f"  Total Return: {result_trial.user_attrs.get('total_return', 'N/A'):.2f}%")
    print(f"  Max Drawdown: {result_trial.user_attrs.get('max_drawdown', 'N/A'):.2f}%")
    print(f"  Win Rate: {result_trial.user_attrs.get('win_rate', 'N/A'):.2f}%")
    print(f"  Total Trades: {result_trial.user_attrs.get('total_trades', 'N/A')}")
    print(f"  Unprofitable Months: {result_trial.user_attrs.get('unprofitable_months', 'N/A')}")
    
    # Print score breakdown
    score_breakdown = result_trial.user_attrs.get('score_breakdown', {})
    if score_breakdown:
        print(f"\nScore breakdown (weighted components):")
        print(f"  Return component (40%): {score_breakdown.get('return', 0):.2f}")
        print(f"  Win Rate component (10%): {score_breakdown.get('win_rate', 0):.2f}")
        print(f"  Drawdown component (10%): {score_breakdown.get('drawdown', 0):.2f}")
        print(f"  Trades component (10%): {score_breakdown.get('trades', 0):.2f}")
        print(f"  Monthly Profitability component (30%): {score_breakdown.get('monthly_profitability', 0):.2f}")
    
    print("\n" + "="*60)
    print("OPTIMIZED PARAMETERS (copy to config/settings.py):")
    print("="*60)
    print("STRATEGY_CONFIG = {")
    print("    # ... other parameters ...")
    for param, value in result_params.items():
        if isinstance(value, float):
            print(f"    '{param}': {value},")
        else:
            print(f"    '{param}': {value},")
    print("    # ... other parameters ...")
    print("}")
    print("="*60)
    
    return result_params


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Optimize strategy parameters using Optuna')
    parser.add_argument('--max-trials', type=int, default=3000,
                       help='Maximum number of optimization trials (default: 3000, continues until all months profitable)')
    
    args = parser.parse_args()
    optimize_parameters(max_trials=args.max_trials)