import requests
import hmac
import hashlib
import time
import json
import websocket
import threading
from datetime import datetime
from typing import Dict, List, Optional, Callable
from urllib.parse import urlencode
from config.settings import BINANCE_CONFIG, LIVE_CONFIG

class BinanceClient:
    
    def __init__(self):
        self.config = BINANCE_CONFIG
        self.live_config = LIVE_CONFIG
        self.base_url = self.config['testnet_url'] if self.config['testnet'] else self.config['base_url']
        self.ws_url = LIVE_CONFIG['websocket_url']
        
        # WebSocket connection for tick data
        self.ws = None
        self.ws_thread = None
        self.tick_callbacks = {}
        self.current_tick_price = None
        
        # WebSocket reconnection state
        self.ws_should_reconnect = self.live_config.get('websocket_reconnect_enabled', True)
        self.ws_reconnect_attempts = 0
        self.ws_max_reconnect_attempts = self.live_config.get('websocket_max_reconnect_attempts', 10)
        self.ws_reconnect_delay = self.live_config.get('websocket_reconnect_delay', 1)  # Start with configured delay
        self.ws_max_reconnect_delay = self.live_config.get('websocket_max_reconnect_delay', 60)  # Max configured delay
        self.ws_last_message_time = None
        self.ws_heartbeat_interval = self.live_config.get('websocket_heartbeat_interval', 30)  # Configured interval
        self.ws_connection_active = False
        self.ws_symbol = None
        self.ws_callback = None
        self.ws_health_check_thread = None
        self.ws_health_check_running = False
        
        # Reconnection lock to prevent multiple simultaneous reconnection attempts
        self.ws_reconnect_lock = threading.Lock()
        self.ws_is_reconnecting = False
        
        # Message statistics for debugging
        self.ws_message_count = 0
        self.ws_first_message_time = None
        
        # Server time synchronization
        self._last_server_time = None
        self._server_time_offset = 0
        
        # Exchange info cache
        self._exchange_info = None
        self._symbol_info = None
        
        # Retry mechanism configuration
        self.max_retries = 5
        self.base_retry_delay = 1.0
        self.max_retry_delay = 30.0
        
    def get_server_time(self) -> int:
        """
        Get server time from Binance with caching and offset calculation
        """
        current_time = int(time.time() * 1000)
        
        # If we have a cached server time and it's recent (within 5 minutes), use it with offset
        if (self._last_server_time and 
            current_time - self._last_server_time < 300000):  # 5 minutes
            return current_time + self._server_time_offset
        
        # Try multiple times to get server time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = requests.get(f"{self.base_url}/fapi/v1/time", timeout=5)
                if response.status_code == 200:
                    server_time_data = response.json()
                    server_time = server_time_data['serverTime']
                    
                    # Calculate offset between local and server time
                    self._server_time_offset = server_time - current_time
                    self._last_server_time = current_time
                    
                    print(f"Server time synchronized: offset={self._server_time_offset}ms")
                    return server_time
                else:
                    print(f"Server time request failed with status: {response.status_code}")
            except Exception as e:
                print(f"Error getting server time (attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(0.5)  # Wait before retry
        
        # If all attempts fail, use a conservative approach
        # Subtract a small buffer to ensure we don't exceed server time
        print("Warning: Using fallback timestamp with safety buffer")
        return current_time - 1000  # Subtract 1 second as safety buffer
    
    def force_sync_server_time(self) -> bool:
        """
        Force refresh server time synchronization
        Returns True if successful, False otherwise
        """
        self._last_server_time = None  # Clear cache to force refresh
        self._server_time_offset = 0
        
        try:
            server_time = self.get_server_time()
            # If we got a valid server time (not the fallback), return True
            return server_time > int(time.time() * 1000) - 2000  # Allow 2 second tolerance
        except Exception as e:
            print(f"Failed to force sync server time: {e}")
            return False
    
    def _generate_signature(self, params: Dict) -> str:
        """
        Generate signature for authenticated requests
        """
        query_string = urlencode(params)
        return hmac.new(
            self.config['api_secret'].encode('utf-8'),
            query_string.encode('utf-8'),
            hashlib.sha256
        ).hexdigest()
    
    def _make_request(self, method: str, endpoint: str, params: Dict = None, 
                     signed: bool = False) -> Dict:
        """
        Make HTTP request to Binance API with retry logic for timestamp errors
        """
        url = f"{self.base_url}{endpoint}"
        params = params or {}
        
        headers = {}
        if self.config['api_key']:
            headers['X-MBX-APIKEY'] = self.config['api_key']
        
        # Retry logic for timestamp errors with exponential backoff
        for attempt in range(self.max_retries):
            try:
                # Prepare request parameters
                request_params = params.copy()
                if signed:
                    # Only force sync server time on retry attempts (not first attempt)
                    if attempt > 0:
                        self.force_sync_server_time()
                    request_params['timestamp'] = self.get_server_time()
                    # Add recvWindow parameter to handle timestamp synchronization issues
                    request_params['recvWindow'] = 60000  # 60 seconds window
                    request_params['signature'] = self._generate_signature(request_params)
                
                if method == 'GET':
                    response = requests.get(url, params=request_params, headers=headers, timeout=10)
                elif method == 'POST':
                    response = requests.post(url, params=request_params, headers=headers, timeout=10)
                elif method == 'DELETE':
                    response = requests.delete(url, params=request_params, headers=headers, timeout=10)
                
                response.raise_for_status()
                result = response.json()
                
                # Check for timestamp error (-1021) and retry with fresh timestamp
                # Only check for error codes if result is a dictionary
                if (isinstance(result, dict) and result.get('code') == -1021 and attempt < self.max_retries - 1):
                    delay = min(self.base_retry_delay * (2 ** attempt), self.max_retry_delay)  # Exponential backoff with cap
                    print(f"Timestamp error detected, retrying with fresh server time (attempt {attempt + 1}/{self.max_retries}) after {delay:.1f}s delay")
                    time.sleep(delay)
                    continue
                
                return result
                
            except requests.exceptions.RequestException as e:
                print(f"API request error: {e}")
                if hasattr(e, 'response') and e.response is not None:
                    try:
                        error_detail = e.response.json()
                        print(f"Error details: {error_detail}")
                        
                        # If it's a timestamp error and we haven't exhausted retries, try again
                        if (isinstance(error_detail, dict) and error_detail.get('code') == -1021 and attempt < self.max_retries - 1):
                            delay = min(self.base_retry_delay * (2 ** attempt), self.max_retry_delay)  # Exponential backoff with cap
                            print(f"Timestamp error in exception, retrying with fresh server time (attempt {attempt + 1}/{self.max_retries}) after {delay:.1f}s delay")
                            time.sleep(delay)
                            continue
                    except:
                        print(f"Response text: {e.response.text}")
                
                # If this is the last attempt, return empty dict
                if attempt == self.max_retries - 1:
                    return {}
        
        return {}
    
    def _make_request_persistent(self, method: str, endpoint: str, params: Dict = None, 
                                signed: bool = False, max_persistent_retries: int = 10) -> Dict:
        """
        Make HTTP request with persistent retry until success
        Useful for critical operations like closing positions
        """
        for persistent_attempt in range(max_persistent_retries):
            result = self._make_request(method, endpoint, params, signed)
            
            # If successful, return result
            # For list responses (like klines), return immediately if not empty
            if isinstance(result, list):
                return result if result else {}
            
            # For dictionary responses, check for error codes
            if isinstance(result, dict):
                if not result.get('code'):
                    return result
                
                # If it's a timestamp error, continue retrying
                if result.get('code') == -1021:
                    print(f"Persistent retry {persistent_attempt + 1}/{max_persistent_retries} for timestamp error")
                    time.sleep(2)  # Wait 2 seconds between persistent retries
                    continue
            
            # If it's a different error, return the result
            return result
        
        # If all persistent retries failed
        print(f"Persistent retry failed after {max_persistent_retries} attempts")
        return {}
    
    def get_account_info(self) -> Dict:
        """
        Get account information
        """
        return self._make_request('GET', '/fapi/v2/account', signed=True)
    
    def get_balance(self) -> Dict:
        """
        Get account balance
        """
        account_info = self.get_account_info()
        if account_info and 'assets' in account_info:
            for asset in account_info['assets']:
                if asset['asset'] == 'USDT':
                    return {
                        'balance': float(asset['walletBalance']),
                        'available': float(asset['availableBalance'])
                    }
        
        # If we can't get account info, return None to indicate error
        # This prevents false balance protection triggers
        print("Warning: Could not retrieve account balance. API request may have failed.")
        return None
    
    def get_position_info(self, symbol: str) -> Dict:
        """
        Get position information for symbol
        """
        params = {'symbol': symbol}
        positions = self._make_request('GET', '/fapi/v2/positionRisk', params, signed=True)
        
        if positions:
            for pos in positions:
                if pos['symbol'] == symbol and float(pos['positionAmt']) != 0:
                    return {
                        'symbol': pos['symbol'],
                        'size': float(pos['positionAmt']),
                        'entry_price': float(pos['entryPrice']),
                        'mark_price': float(pos['markPrice']),
                        'side': 'long' if float(pos['positionAmt']) > 0 else 'short',
                        'update_time': int(pos['updateTime'])
                    }
        
        return {}
    
    def set_leverage(self, symbol: str, leverage: int) -> Dict:
        """
        Set leverage for symbol
        """
        params = {
            'symbol': symbol,
            'leverage': leverage
        }
        return self._make_request('POST', '/fapi/v1/leverage', params, signed=True)
    
    def get_current_leverage(self, symbol: str) -> Optional[int]:
        """
        Get current leverage for symbol using positionRisk endpoint
        Works even when no positions exist
        """
        try:
            params = {'symbol': symbol}
            position_info = self._make_request('GET', '/fapi/v2/positionRisk', params, signed=True)
            
            if position_info and len(position_info) > 0:
                for position in position_info:
                    if position['symbol'] == symbol:
                        return int(position.get('leverage', 0))
            return None
        except Exception as e:
            print(f"Error getting current leverage: {e}")
            return None
    
    def get_position_mode(self) -> Dict:
        """
        Get current position mode (One-way or Hedge mode)
        """
        return self._make_request('GET', '/fapi/v1/positionSide/dual', signed=True)
    
    def set_position_mode(self, dual_side_position: bool = False) -> Dict:
        """
        Set position mode
        dual_side_position: False for One-way Mode, True for Hedge Mode
        """
        params = {
            'dualSidePosition': dual_side_position
        }
        return self._make_request('POST', '/fapi/v1/positionSide/dual', params, signed=True)
    
    def place_order(self, symbol: str, side: str, order_type: str, 
                   quantity: float, price: float = None, 
                   stop_price: float = None) -> Dict:
        """
        Place an order
        """
        # Format quantity according to symbol precision requirements
        formatted_quantity = self.format_quantity(quantity, symbol)
        
        params = {
            'symbol': symbol,
            'side': side.upper(),
            'type': order_type.upper(),
            'quantity': formatted_quantity,
        }
        
        if price:
            params['price'] = price
        if stop_price:
            params['stopPrice'] = stop_price
                
        return self._make_request('POST', '/fapi/v1/order', params, signed=True)
    
    def cancel_order(self, symbol: str, order_id: int) -> Dict:
        """
        Cancel an order
        """
        params = {
            'symbol': symbol,
            'orderId': order_id
        }
        return self._make_request('DELETE', '/fapi/v1/order', params, signed=True)
    
    def get_klines(self, symbol: str, interval: str, limit: int = 30, include_current: bool = False) -> List:
        """
        Get kline/candlestick data via RESTful API
        """
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        
        # For indicator calculations, we want only closed candles
        if not include_current:
            # Get one extra candle and remove the last one (current incomplete candle)
            params['limit'] = limit + 1
            klines = self._make_request('GET', '/fapi/v1/klines', params)
            # Remove the last candle (current incomplete candle)
            return klines[:-1] if klines else []
        
        return self._make_request('GET', '/fapi/v1/klines', params)
    
    def get_1h_klines(self, symbol: str, limit: int = 30) -> List:
        """
        Get 1-hour kline data specifically for indicator calculations
        Only returns closed candles (excludes current incomplete candle)
        """
        return self.get_klines(symbol, '1h', limit, include_current=False)
    
    def get_exchange_info(self) -> Dict:
        """
        Get exchange information including symbol precision
        """
        if self._exchange_info is None:
            self._exchange_info = self._make_request('GET', '/fapi/v1/exchangeInfo')
        return self._exchange_info
    
    def get_symbol_info(self, symbol: str) -> Dict:
        """
        Get symbol information including quantity precision
        """
        if self._symbol_info is None:
            exchange_info = self.get_exchange_info()
            if exchange_info and 'symbols' in exchange_info:
                for sym_info in exchange_info['symbols']:
                    if sym_info['symbol'] == symbol:
                        self._symbol_info = sym_info
                        break
        
        return self._symbol_info or {}
    
    def format_quantity(self, quantity: float, symbol: str) -> float:
        """
        Format quantity according to symbol precision requirements
        """
        symbol_info = self.get_symbol_info(symbol)
        if not symbol_info:
            # Default to 3 decimal places for BTCUSDT if we can't get symbol info
            return round(quantity, 3)
        
        # Get quantity precision from symbol info
        quantity_precision = 3  # Default for BTCUSDT
        if 'filters' in symbol_info:
            for filter_info in symbol_info['filters']:
                if filter_info['filterType'] == 'LOT_SIZE':
                    step_size = float(filter_info['stepSize'])
                    # Calculate precision based on step size
                    precision = 0
                    while step_size < 1:
                        step_size *= 10
                        precision += 1
                    quantity_precision = precision
                    break
        
        return round(quantity, quantity_precision)

    def start_tick_websocket(self, symbol: str, callback: Callable):
        """
        Start WebSocket connection for real-time tick data with automatic reconnection
        """
        # Clean up any existing connection first
        self.stop_websocket()
        
        self.ws_symbol = symbol
        self.ws_callback = callback
        self.ws_should_reconnect = True
        self.ws_reconnect_attempts = 0
        self.ws_reconnect_delay = 1
        self.ws_is_reconnecting = False
        
        # Start the websocket connection
        self._connect_websocket()
        
        # Start health check monitoring
        self._start_health_check()
    
    def _cleanup_websocket(self):
        """
        Clean up existing WebSocket connection before creating a new one
        Note: This should be called while holding ws_reconnect_lock
        """
        if self.ws:
            try:
                self.ws.close()
            except:
                pass
            self.ws = None
        
        # Wait for the old thread to finish (with timeout)
        if self.ws_thread and self.ws_thread.is_alive():
            self.ws_thread.join(timeout=2)
        self.ws_thread = None
        
        self.ws_connection_active = False
    
    def _connect_websocket(self):
        """
        Internal method to establish WebSocket connection
        """
        # Prevent multiple simultaneous connection attempts
        if not self.ws_reconnect_lock.acquire(blocking=False):
            print("WebSocket reconnection already in progress, skipping...")
            return
        
        try:
            # Clean up any existing connection first
            self._cleanup_websocket()
            
            # Create WebSocket URL for tick stream
            stream_name = f"{self.ws_symbol.lower()}@aggTrade"
            ws_url = f"{self.ws_url}{stream_name}"
            
            def on_message(ws, message):
                try:
                    self.ws_last_message_time = time.time()
                    self.ws_message_count += 1
                    
                    if self.ws_first_message_time is None:
                        self.ws_first_message_time = time.time()
                        time_to_first_message = self.ws_first_message_time - (self.ws_last_message_time - 0.1)  # Approximate
                        print(f"✅ First WebSocket message received! (took ~{time_to_first_message:.1f}s)")
                    
                    data = json.loads(message)
                    if 'p' in data:  # Price field in aggTrade stream
                        tick_price = float(data['p'])
                        self.current_tick_price = tick_price
                        if self.ws_callback:
                            self.ws_callback(tick_price)
                    else:
                        # Log unexpected message format for debugging
                        print(f"⚠️ WebSocket message missing 'p' field: {str(data)[:100]}")
                except Exception as e:
                    print(f"WebSocket tick message error: {e}")
                    print(f"Message content: {str(message)[:200]}")
            
            def on_error(ws, error):
                # Print all errors for debugging
                timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
                print(f"[{timestamp}] WebSocket tick error: {error}")
                self.ws_connection_active = False
            
            def on_close(ws, close_status_code, close_msg):
                was_connected = self.ws_connection_active
                
                if was_connected:
                    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
                    print(f"[{timestamp}] ⚠️ WebSocket connection DROPPED. Code: {close_status_code}, Message: {close_msg}")
                
                self.ws_connection_active = False
                
                # Don't schedule reconnection here - let the run_forever loop handle it
                # This prevents duplicate reconnection attempts
            
            def on_open(ws):
                timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
                print(f"[{timestamp}] ✅ WebSocket connection OPENED/RECONNECTED successfully")
                self.ws_connection_active = True
                self.ws_reconnect_attempts = 0  # Reset attempts on successful connection
                self.ws_reconnect_delay = 1  # Reset delay on successful connection
                self.ws_last_message_time = None  # Reset to None - will be set when first message arrives
                self.ws_message_count = 0  # Reset message counter
                self.ws_first_message_time = None  # Reset first message time
                self.ws_connection_open_time = time.time()  # Track when connection opened
                print(f"Waiting for first message from WebSocket stream: {ws_url}")
            
            print(f"Connecting to WebSocket: {ws_url}")
            
            self.ws = websocket.WebSocketApp(
                ws_url,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
                on_open=on_open
            )
            
            # Start WebSocket in separate thread
            self.ws_thread = threading.Thread(target=self._run_websocket_forever, name="WebSocketThread")
            self.ws_thread.daemon = True
            self.ws_thread.start()
            
        finally:
            self.ws_reconnect_lock.release()
    
    def _run_websocket_forever(self):
        """
        Run WebSocket with automatic reconnection
        """
        while self.ws_should_reconnect:
            try:
                if not self.ws:
                    break
                
                # Run WebSocket without ping/pong (rely on health check and Binance's keepalive)
                self.ws.run_forever()
                
                # If run_forever returns, connection closed
                # Check if we should reconnect
                if self.ws_should_reconnect and self.ws_reconnect_attempts < self.ws_max_reconnect_attempts:
                    # Small delay before reconnecting
                    time.sleep(1)
                    if self.ws_should_reconnect:
                        self._schedule_reconnection()
                    break
                else:
                    break
                    
            except Exception as e:
                print(f"WebSocket run_forever error: {e}")
                self.ws_connection_active = False
                
                if self.ws_should_reconnect and self.ws_reconnect_attempts < self.ws_max_reconnect_attempts:
                    time.sleep(1)
                    if self.ws_should_reconnect:
                        self._schedule_reconnection()
                    break
                else:
                    break
    
    def _schedule_reconnection(self):
        """
        Schedule a reconnection attempt with exponential backoff
        Prevents multiple simultaneous reconnection attempts
        """
        # Use lock to prevent multiple simultaneous reconnection attempts
        if not self.ws_reconnect_lock.acquire(blocking=False):
            # Reconnection already in progress
            return
        
        try:
            if self.ws_is_reconnecting:
                return  # Already reconnecting
            
            self.ws_is_reconnecting = True
            self.ws_reconnect_attempts += 1
            
            if self.ws_reconnect_attempts > self.ws_max_reconnect_attempts:
                print(f"Max reconnection attempts ({self.ws_max_reconnect_attempts}) reached. Stopping reconnection.")
                self.ws_should_reconnect = False
                self.ws_is_reconnecting = False
                return
            
            timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
            print(f"[{timestamp}] 🔄 Attempting to reconnect in {self.ws_reconnect_delay} seconds... (Attempt {self.ws_reconnect_attempts}/{self.ws_max_reconnect_attempts})")
            
            # Schedule reconnection in a separate thread to avoid blocking
            def delayed_reconnect():
                time.sleep(self.ws_reconnect_delay)
                # Release the lock before calling _connect_websocket (which will acquire it)
                self.ws_reconnect_lock.release()
                if self.ws_should_reconnect:
                    self._connect_websocket()
                self.ws_is_reconnecting = False
            
            reconnect_thread = threading.Thread(target=delayed_reconnect, name="ReconnectThread")
            reconnect_thread.daemon = True
            reconnect_thread.start()
            
            # Exponential backoff: double the delay, but cap at max delay
            self.ws_reconnect_delay = min(self.ws_reconnect_delay * 2, self.ws_max_reconnect_delay)
            
        except Exception as e:
            print(f"Error scheduling reconnection: {e}")
            self.ws_is_reconnecting = False
            self.ws_reconnect_lock.release()
    
    def get_current_tick_price(self) -> Optional[float]:
        """
        Get the most recent tick price from WebSocket
        """
        return self.current_tick_price
    
    def stop_websocket(self):
        """
        Stop WebSocket connection and disable reconnection
        """
        print("Stopping WebSocket connection...")
        self.ws_should_reconnect = False
        self.ws_connection_active = False
        self.ws_health_check_running = False
        self.ws_is_reconnecting = False
        
        # Acquire lock to ensure clean shutdown
        if self.ws_reconnect_lock.acquire(blocking=True, timeout=5):
            try:
                if self.ws:
                    try:
                        self.ws.close()
                    except:
                        pass
                    self.ws = None
                
                if self.ws_thread:
                    self.ws_thread.join(timeout=5)  # Wait up to 5 seconds for thread to finish
                if self.ws_health_check_thread:
                    self.ws_health_check_thread.join(timeout=2)  # Wait up to 2 seconds for health check thread
            finally:
                self.ws_reconnect_lock.release()
        else:
            print("Warning: Could not acquire lock to stop WebSocket cleanly")
    
    def _start_health_check(self):
        """
        Start health check monitoring for WebSocket connection
        """
        if self.ws_health_check_thread and self.ws_health_check_thread.is_alive():
            return  # Health check already running
        
        self.ws_health_check_running = True
        self.ws_health_check_thread = threading.Thread(target=self._health_check_loop)
        self.ws_health_check_thread.daemon = True
        self.ws_health_check_thread.start()
    
    def _health_check_loop(self):
        """
        Health check loop to monitor WebSocket connection
        """
        while self.ws_health_check_running and self.ws_should_reconnect:
            try:
                time.sleep(self.ws_heartbeat_interval)
                
                if not self.ws_health_check_running:
                    break
                
                # Check if connection is marked as active but no messages received
                if self.ws_connection_active:
                    if self.ws_last_message_time is None:
                        # Connection opened but no messages yet - check how long it's been
                        # Wait up to 60 seconds for first message before considering it failed
                        if hasattr(self, 'ws_connection_open_time'):
                            time_since_open = time.time() - self.ws_connection_open_time
                            if time_since_open > 60:
                                timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
                                print(f"[{timestamp}] ⚠️ WebSocket opened {time_since_open:.1f} seconds ago but no messages received yet")
                                print(f"WebSocket URL: {self.ws_url}{self.ws_symbol.lower() if self.ws_symbol else 'N/A'}@aggTrade")
                                self.ws_connection_active = False
                                if (self.ws_should_reconnect and 
                                    self.ws_reconnect_attempts < self.ws_max_reconnect_attempts and
                                    not self.ws_is_reconnecting):
                                    print(f"[{timestamp}] 🔄 Forcing WebSocket reconnection due to no initial messages...")
                                    if self.ws:
                                        try:
                                            self.ws.close()
                                        except:
                                            pass
                                    self._schedule_reconnection()
                        else:
                            # Track when connection was opened
                            self.ws_connection_open_time = time.time()
                        continue
                    
                    time_since_last_message = time.time() - self.ws_last_message_time
                    
                    # If no message received for more than heartbeat interval, consider connection dead
                    if time_since_last_message > (self.ws_heartbeat_interval):
                        timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")
                        print(f"[{timestamp}] ⚠️ WebSocket health check failed: No message received for {time_since_last_message:.1f} seconds")
                        print(f"Connection active: {self.ws_connection_active}, WebSocket object: {self.ws is not None}")
                        print(f"Total messages received: {self.ws_message_count}")
                        self.ws_connection_active = False
                        
                        # Force reconnection only if not already reconnecting
                        if (self.ws_should_reconnect and 
                            self.ws_reconnect_attempts < self.ws_max_reconnect_attempts and
                            not self.ws_is_reconnecting):
                            print(f"[{timestamp}] 🔄 Forcing WebSocket reconnection due to health check failure...")
                            if self.ws:
                                try:
                                    self.ws.close()  # This will cause run_forever to exit and trigger reconnection
                                except:
                                    pass
                            # Also directly schedule reconnection as backup
                            self._schedule_reconnection()
                        else:
                            if self.ws_is_reconnecting:
                                print("Reconnection already in progress, skipping health check reconnection")
                            else:
                                print("Max reconnection attempts reached or reconnection disabled")
                                break
                
            except Exception as e:
                print(f"Health check error: {e}")
                time.sleep(5)  # Wait 5 seconds before next check
    
    def is_websocket_connected(self) -> bool:
        """
        Check if WebSocket is currently connected and healthy
        """
        if not self.ws_connection_active:
            return False
        
        if self.ws_last_message_time is None:
            return False
        
        # Check if we've received a message recently
        time_since_last_message = time.time() - self.ws_last_message_time
        return time_since_last_message <= (self.ws_heartbeat_interval)
    
    def get_websocket_status(self) -> Dict:
        """
        Get detailed WebSocket connection status
        """
        return {
            'connected': self.is_websocket_connected(),
            'active': self.ws_connection_active,
            'should_reconnect': self.ws_should_reconnect,
            'reconnect_attempts': self.ws_reconnect_attempts,
            'max_reconnect_attempts': self.ws_max_reconnect_attempts,
            'last_message_time': self.ws_last_message_time,
            'time_since_last_message': time.time() - self.ws_last_message_time if self.ws_last_message_time else None,
            'symbol': self.ws_symbol
        }