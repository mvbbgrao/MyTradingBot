# import asyncio
# import logging
# import threading
# import time
# from datetime import datetime, timedelta
# from concurrent.futures import ThreadPoolExecutor
# from typing import Optional, Dict, Any
# import pytz
# import signal
# import sys
# from contextlib import asynccontextmanager
#
# import aiohttp
# from flask import Flask, render_template, request, jsonify, g
# from werkzeug.exceptions import BadRequest, InternalServerError
#
# from services.alpaca_service import AlpacaService
# from services.trade_monitor import TradeMonitor
# from services.scanner_service import ScannerService
# from services.order_execution_service import OrderExecutionService
# from services.candlestick_bars_service import CandleStickBarService
# from data.models import TradeDirection, ExitReason
# from data.position_respository import TradePositionRepository
#
# from config.settings import (
#     DATABASE_PATH, API_KEY, API_SECRET, DEFAULT_SYMBOL, BASE_URL,
#     LOG_LEVEL, TRADERPOST_URL, DEBUG, HOST, PORT, TICKERS_FILE
# )
#
# # Configure logging
# logging.basicConfig(
#     level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
#     format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
# )
# logger = logging.getLogger(__name__)
#
# # Flask app configuration
# app = Flask(__name__)
# # app.config.update(
# #     SECRET_KEY='your-secret-key-here',  # Change this in production
# #     JSON_SORT_KEYS=False,
# #     JSONIFY_PRETTYPRINT_REGULAR=False
# # )
#
#
# class TradingApplication:
#     """Main application class managing all services."""
#
#     def __init__(self):
#         self.executor = ThreadPoolExecutor(max_workers=6, thread_name_prefix='trading-')
#         self.loop = None
#         self.loop_thread = None
#         self.shutdown_event = threading.Event()
#
#         # Initialize services
#         self._initialize_services()
#
#         # Background task handles
#         self.monitor_task = None
#         self.scanner_task = None
#
#     def _initialize_services(self):
#         """Initialize all trading services."""
#         try:
#             # Core services
#             self.alpaca_service = AlpacaService(API_KEY, API_SECRET, BASE_URL)
#             self.position_repo = TradePositionRepository(DATABASE_PATH)
#             self.candlestick_service = CandleStickBarService(DATABASE_PATH)
#             self.order_execution_service = OrderExecutionService(webhook_url=TRADERPOST_URL)
#
#             # Advanced services
#             self.trade_monitor = TradeMonitor(
#                 db_path=DATABASE_PATH,
#                 alpaca_service=self.alpaca_service,
#                 order_service=self.order_execution_service,
#                 logger=logger,
#                 config={
#                     'check_interval': 10,
#                     'max_concurrent_checks': 50,
#                     'retry_attempts': 3,
#                     'circuit_breaker_threshold': 5
#                 }
#             )
#
#             self.scanner_service = ScannerService(
#                 ticker_file_path=TICKERS_FILE,
#                 candlestick_service=self.candlestick_service,
#                 order_execution_service=self.order_execution_service
#             )
#
#             logger.info("All services initialized successfully")
#
#         except Exception as e:
#             logger.error(f"Failed to initialize services: {e}")
#             raise
#
#     def start_event_loop(self):
#         """Start dedicated event loop in separate thread."""
#
#         def run_loop():
#             self.loop = asyncio.new_event_loop()
#             asyncio.set_event_loop(self.loop)
#
#             try:
#                 self.loop.run_forever()
#             except Exception as e:
#                 logger.error(f"Event loop error: {e}")
#             finally:
#                 self.loop.close()
#                 logger.info("Event loop closed")
#
#         self.loop_thread = threading.Thread(target=run_loop, daemon=True, name='event-loop')
#         self.loop_thread.start()
#
#         # Wait for loop to be ready
#         while self.loop is None:
#             time.sleep(0.1)
#
#         logger.info("Event loop started")
#
#     def stop_event_loop(self):
#         """Stop the event loop."""
#         if self.loop and not self.loop.is_closed():
#             self.loop.call_soon_threadsafe(self.loop.stop)
#
#     async def start_background_services(self):
#         """Start all background services."""
#         try:
#             # Start trade monitor
#             await self.trade_monitor.start_monitoring()
#             logger.info("Trade monitor started")
#
#             # Start scanner task
#             self.scanner_task = asyncio.create_task(self._scanner_loop())
#             logger.info("Scanner service started")
#
#         except Exception as e:
#             logger.error(f"Failed to start background services: {e}")
#             raise
#
#     async def stop_background_services(self):
#         """Stop all background services gracefully."""
#         try:
#             # Stop trade monitor
#             await self.trade_monitor.stop_monitoring()
#             logger.info("Trade monitor stopped")
#
#             # Stop scanner
#             if self.scanner_task and not self.scanner_task.done():
#                 self.scanner_task.cancel()
#                 try:
#                     await self.scanner_task
#                 except asyncio.CancelledError:
#                     pass
#             logger.info("Scanner service stopped")
#
#         except Exception as e:
#             logger.error(f"Error stopping background services: {e}")
#
#     def run_async(self, coro):
#         """Run coroutine in the background event loop."""
#         if not self.loop or self.loop.is_closed():
#             raise RuntimeError("Event loop is not running")
#
#         future = asyncio.run_coroutine_threadsafe(coro, self.loop)
#         return future.result(timeout=30)
#
#     async def _scanner_loop(self):
#         """Background scanner loop."""
#         logger.info("Scanner loop started")
#
#         while not self.shutdown_event.is_set():
#             try:
#                 next_scan_time = self._get_next_scan_time()
#                 now = datetime.now(pytz.timezone('US/Pacific'))
#
#                 if next_scan_time > now:
#                     sleep_seconds = (next_scan_time - now).total_seconds()
#                     logger.info(f"Next scan at {next_scan_time}, sleeping {sleep_seconds:.1f}s")
#
#                     # Interruptible sleep
#                     for _ in range(int(sleep_seconds)):
#                         if self.shutdown_event.is_set():
#                             return
#                         await asyncio.sleep(1)
#
#                 if self._should_run_scan():
#                     logger.info("Starting ticker scan...")
#                     await self.scanner_service.scan_all_tickers()
#                     logger.info("Ticker scan completed")
#                 else:
#                     await asyncio.sleep(60)  # Check again in 1 minute
#
#             except asyncio.CancelledError:
#                 logger.info("Scanner loop cancelled")
#                 break
#             except Exception as e:
#                 logger.error(f"Error in scanner loop: {e}")
#                 await asyncio.sleep(60)  # Wait before retrying
#
#     def _get_next_scan_time(self) -> datetime:
#         """Calculate the next exact scan time (every 15 minutes)."""
#         pst = pytz.timezone('US/Pacific')
#         now = datetime.now(pst)
#
#         # Create base time for today at 6:45:02
#         base_time = now.replace(hour=6, minute=45, second=2, microsecond=0)
#
#         # If we're past 12:05 PM today, move to next day
#         end_time = now.replace(hour=12, minute=5, second=0, microsecond=0)
#         if now > end_time:
#             base_time += timedelta(days=1)
#
#         # Find the next 15-minute interval from base_time
#         current_minutes = now.hour * 60 + now.minute
#         base_minutes = base_time.hour * 60 + base_time.minute
#
#         # Calculate minutes since base time
#         minutes_since_base = current_minutes - base_minutes
#
#         if minutes_since_base < 0:
#             # We're before the start time today
#             return base_time
#
#         # Calculate next 15-minute interval
#         intervals_passed = minutes_since_base // 15
#         next_interval_minutes = base_minutes + (intervals_passed + 1) * 15
#
#         # Convert back to hours and minutes
#         next_hour = next_interval_minutes // 60
#         next_minute = next_interval_minutes % 60
#
#         next_scan_time = now.replace(hour=next_hour, minute=next_minute, second=5, microsecond=0)
#
#         # If next scan time is past 12:05 PM, move to next day
#         if next_scan_time > end_time:
#             next_scan_time = base_time + timedelta(days=1)
#
#         # Skip weekends
#         while next_scan_time.weekday() > 4:  # Saturday = 5, Sunday = 6
#             next_scan_time += timedelta(days=1)
#             next_scan_time = next_scan_time.replace(hour=6, minute=45, second=2, microsecond=0)
#
#         return next_scan_time
#
#     def _should_run_scan(self) -> bool:
#         """Check if scanner should run based on time."""
#         pst = pytz.timezone('US/Pacific')
#         now = datetime.now(pst)
#         current_time = now.time()
#         current_weekday = now.weekday()  # 0 = Monday, 6 = Sunday
#
#         # Only run on weekdays (Monday = 0 to Friday = 4)
#         if current_weekday > 4:
#             return False
#
#         start_time = time(6, 45, 2)  # 6:45:02 AM
#         end_time = time(12, 5, 0)  # 12:05:00 PM
#
#         return start_time <= current_time <= end_time
#
#     def shutdown(self):
#         """Shutdown the application gracefully."""
#         logger.info("Shutting down application...")
#         self.shutdown_event.set()
#
#         try:
#             # Stop background services
#             self.run_async(self.stop_background_services())
#         except Exception as e:
#             logger.error(f"Error stopping background services: {e}")
#
#         # Stop event loop
#         self.stop_event_loop()
#
#         # Shutdown executor
#         self.executor.shutdown(wait=True, timeout=10)
#
#         logger.info("Application shutdown complete")
#
#     async def _get_position_quote(self, symbol: str) -> Optional[Dict[str, Any]]:
#         """Get quote for a position symbol."""
#         try:
#             async with aiohttp.ClientSession() as session:
#                 return await self.alpaca_service.get_last_quote_async(session, symbol)
#         except Exception as e:
#             logger.error(f"Error getting quote for {symbol}: {e}")
#             return None
#
# # Global application instance
# trading_app: Optional[TradingApplication] = None
#
#
#
# def get_trading_app() -> TradingApplication:
#     """Get or create the trading application instance."""
#     global trading_app
#     if trading_app is None:
#         trading_app = TradingApplication()
#         trading_app.start_event_loop()
#     return trading_app
#
#
# # Error handlers
# @app.errorhandler(400)
# def bad_request(error):
#     return jsonify({'status': 'error', 'message': 'Bad request', 'error': str(error)}), 400
#
#
# @app.errorhandler(500)
# def internal_error(error):
#     logger.error(f"Internal server error: {error}")
#     return jsonify({'status': 'error', 'message': 'Internal server error'}), 500
#
#
# @app.errorhandler(Exception)
# def handle_exception(e):
#     logger.error(f"Unhandled exception: {e}", exc_info=True)
#     return jsonify({'status': 'error', 'message': 'An unexpected error occurred'}), 500
#
#
# # API Routes
# @app.route('/api/health')
# def health_check():
#     """Health check endpoint."""
#     try:
#         app_instance = get_trading_app()
#         health_status = app_instance.run_async(app_instance.trade_monitor.health_check())
#         return jsonify(health_status)
#     except Exception as e:
#         logger.error(f"Health check failed: {e}")
#         return jsonify({
#             'status': 'unhealthy',
#             'error': str(e),
#             'timestamp': datetime.now().isoformat()
#         }), 500
#
#
# @app.route('/api/status')
# def get_status():
#     """Get application status."""
#     try:
#         app_instance = get_trading_app()
#         monitor_status = app_instance.trade_monitor.get_status()
#
#         return jsonify({
#             'application': {
#                 'status': 'running',
#                 'shutdown_event_set': app_instance.shutdown_event.is_set(),
#                 'event_loop_running': app_instance.loop and not app_instance.loop.is_closed()
#             },
#             'monitor': monitor_status,
#             'timestamp': datetime.now().isoformat()
#         })
#     except Exception as e:
#         logger.error(f"Status check failed: {e}")
#         return jsonify({'status': 'error', 'message': str(e)}), 500
#
#
# @app.route('/api/positions')
# def get_positions():
#     """Get all trade positions with latest quotes."""
#     try:
#         app_instance = get_trading_app()
#         positions = app_instance.position_repo.get_all_positions()
#         positions_data = []
#
#         for position in positions:
#             if position.is_active:
#                 try:
#                     # Fetch latest quote from Alpaca service
#                     quote_data = app_instance.run_async(
#                         app_instance._get_position_quote(position.symbol)
#                     )
#
#                     if quote_data and 'price' in quote_data:
#                         position.current_price = float(quote_data['price'])
#                     else:
#                         # Fallback to entry price if quote fetch fails
#                         position.current_price = position.entry_price
#
#                 except Exception as e:
#                     print(f"Error fetching quote for {position.symbol}: {e}")
#                     position.current_price = position.entry_price
#
#                 # Calculate PnL with updated current price
#                 position.pnl = (position.current_price - position.entry_price) * position.quantity \
#                     if position.direction == TradeDirection.LONG else (
#                                                                                   position.entry_price - position.current_price) * position.quantity
#
#             positions_data.append({
#                 'id': position.id,
#                 'request_id': position.request_id,
#                 'symbol': position.symbol,
#                 'entry_price': position.entry_price,
#                 'current_price': position.current_price,
#                 'quantity': position.quantity,
#                 'direction': position.direction.value,
#                 'stop_loss': position.stop_loss,
#                 'target': position.target,
#                 'pnl': position.pnl,
#                 'is_active': position.is_active,
#                 'entry_time': position.entry_time.isoformat(),
#                 'exit_reason': position.exit_reason.value if position.exit_reason else None
#                 # 'trailing_stop_price': position.trailing_stop_price
#             })
#
#         return jsonify(positions_data)
#
#     except Exception as e:
#         logger.error(f"Error getting positions: {e}")
#         return jsonify({'status': 'error', 'message': str(e)}), 500
#
#
# @app.route('/api/positions/active')
# def get_active_positions():
#     """Get only active positions."""
#     try:
#         app_instance = get_trading_app()
#         positions = app_instance.run_async(app_instance.trade_monitor.get_active_positions())
#
#         positions_data = []
#         for position in positions:
#             positions_data.append({
#                 'id': getattr(position, 'id', None),
#                 'request_id': position.request_id,
#                 'symbol': position.symbol,
#                 'entry_price': float(position.entry_price),
#                 'current_price': float(getattr(position, 'current_price', position.entry_price)),
#                 'quantity': position.quantity,
#                 'direction': position.direction.value,
#                 'stop_loss': float(position.stop_loss) if position.stop_loss else None,
#                 'target': float(position.target) if position.target else None,
#                 'entry_time': position.entry_time.isoformat(),
#             })
#
#         return jsonify({
#             'status': 'success',
#             'positions': positions_data,
#             'count': len(positions_data)
#         })
#
#     except Exception as e:
#         logger.error(f"Error getting active positions: {e}")
#         return jsonify({'status': 'error', 'message': str(e)}), 500
#
#
# @app.route('/api/close-position', methods=['POST'])
# def close_position():
#     """Close a position manually."""
#     try:
#         if not request.is_json:
#             raise BadRequest("Request must be JSON")
#
#         data = request.get_json()
#         if not data:
#             raise BadRequest("No JSON data provided")
#
#         symbol = data.get('symbol')
#         request_id = data.get('request_id')
#
#         if not symbol or not request_id:
#             raise BadRequest("Both 'symbol' and 'request_id' are required")
#
#         app_instance = get_trading_app()
#
#         # Get position from database
#         position = app_instance.position_repo.get_position_by_request_id(request_id)
#
#         if not position:
#             return jsonify({
#                 'status': 'error',
#                 'message': f'No position found with request_id: {request_id}'
#             }), 404
#
#         if not position.is_active:
#             return jsonify({
#                 'status': 'error',
#                 'message': f'Position {symbol} is already closed'
#             }), 400
#
#         if position.symbol != symbol:
#             return jsonify({
#                 'status': 'error',
#                 'message': f'Symbol mismatch: expected {position.symbol}, got {symbol}'
#             }), 400
#
#         # Get current price for exit
#         try:
#             quote_data = app_instance.run_async(
#                 app_instance.alpaca_service.get_latest_quote(symbol)
#             )
#             exit_price = float(quote_data['price']) if quote_data and 'price' in quote_data else position.entry_price
#         except Exception as e:
#             logger.warning(f"Could not get current price for {symbol}, using entry price: {e}")
#             exit_price = position.entry_price
#
#         # Calculate PnL
#         if position.direction == TradeDirection.LONG:
#             pnl = (exit_price - position.entry_price) * position.quantity
#         else:
#             pnl = (position.entry_price - exit_price) * position.quantity
#
#         # Close position in database
#         success = app_instance.position_repo.close_position(
#             request_id=request_id,
#             exit_price=exit_price,
#             exit_reason=ExitReason.MANUAL_EXIT,
#             pnl=pnl
#         )
#
#         if not success:
#             return jsonify({
#                 'status': 'error',
#                 'message': 'Failed to close position in database'
#             }), 500
#
#         # Execute exit order (best effort)
#         try:
#             app_instance.run_async(
#                 app_instance.order_execution_service.exit(symbol, exit_price, position.quantity)
#             )
#         except Exception as e:
#             logger.error(f"Failed to execute exit order for {symbol}: {e}")
#             # Position is already closed in DB, so we don't fail the request
#
#         logger.info(f"Position {symbol} closed manually at ${exit_price:.2f}, PnL: ${pnl:.2f}")
#
#         return jsonify({
#             'status': 'success',
#             'message': f'Position {symbol} closed successfully',
#             'exit_price': exit_price,
#             'pnl': pnl
#         })
#
#     except BadRequest as e:
#         return jsonify({'status': 'error', 'message': str(e)}), 400
#     except Exception as e:
#         logger.error(f"Error closing position: {e}")
#         return jsonify({'status': 'error', 'message': f'Internal error: {str(e)}'}), 500
#
#
# @app.route('/api/force-check', methods=['POST'])
# def force_position_check():
#     """Force immediate position check."""
#     try:
#         data = request.get_json() or {}
#         symbol = data.get('symbol')
#
#         app_instance = get_trading_app()
#         result = app_instance.run_async(
#             app_instance.trade_monitor.force_position_check(symbol)
#         )
#
#         return jsonify({
#             'status': 'success',
#             'result': result
#         })
#
#     except Exception as e:
#         logger.error(f"Error forcing position check: {e}")
#         return jsonify({'status': 'error', 'message': str(e)}), 500
#
#
# @app.route('/api/statistics')
# def get_statistics():
#     """Get trading statistics."""
#     try:
#         app_instance = get_trading_app()
#         stats = app_instance.position_repo.get_position_statistics()
#
#         return jsonify({
#             'status': 'success',
#             'statistics': stats,
#             'timestamp': datetime.now().isoformat()
#         })
#
#     except Exception as e:
#         logger.error(f"Error getting statistics: {e}")
#         return jsonify({'status': 'error', 'message': str(e)}), 500
#
#
# # Web Routes
# @app.route('/')
# def index():
#     """Main dashboard page."""
#     try:
#         app_instance = get_trading_app()
#         positions = app_instance.position_repo.get_all_positions(limit=100)  # Limit for performance
#
#         return render_template('index.html', positions=positions, datetime=datetime)
#     except Exception as e:
#         logger.error(f"Error rendering index: {e}")
#         return f"Error loading dashboard: {str(e)}", 500
#
#
# def create_app():
#     """Application factory."""
#     app_instance = get_trading_app()
#
#     # Add a startup hook that runs after Flask is ready
#     @app.before_request
#     def startup_background_services():
#         def delayed_startup():
#             time.sleep(3)  # Ensure Flask and event loop are ready
#             try:
#                 logger.info("Starting background services...")
#                 app_instance.run_async(app_instance.start_background_services())
#                 logger.info("Background services started successfully")
#             except Exception as e:
#                 logger.error(f"Failed to start background services: {e}")
#
#         startup_thread = threading.Thread(target=delayed_startup, daemon=True)
#         startup_thread.start()
#
#     return app
#
#
# def shutdown_handler(signum, frame):
#     """Handle shutdown signals."""
#     logger.info(f"Received signal {signum}, shutting down...")
#     if trading_app:
#         trading_app.shutdown()
#     sys.exit(0)
#
#
#
#
# if __name__ == '__main__':
#     # Setup signal handlers
#     signal.signal(signal.SIGTERM, shutdown_handler)
#     signal.signal(signal.SIGINT, shutdown_handler)
#
#     try:
#         # Create and configure app
#         create_app()
#
#         logger.info(f"Starting Flask application on {HOST}:{PORT}")
#         app.run(debug=DEBUG, host=HOST, port=PORT, threaded=True)
#
#     except KeyboardInterrupt:
#         logger.info("Application interrupted by user")
#     except Exception as e:
#         logger.error(f"Application startup failed: {e}")
#         sys.exit(1)
#     finally:
#         if trading_app:
#             trading_app.shutdown()
#
#
#
# #
# # import asyncio
# # from datetime import datetime, timedelta
# # import threading
# # import time
# # import aiohttp
# # from concurrent.futures import ThreadPoolExecutor
# # from services.alpaca_service import AlpacaService
# # from flask import Flask, render_template, request, jsonify
# # from services.trade_monitor import TradeMonitor
# # import pytz
# # from services.scanner_service import ScannerService
# # from services.order_execution_service import OrderExecutionService
# # from services.candlestick_bars_service import CandleStickBarService
# # from data.models import TradeDirection, ExitReason
# # from config.settings import DATABASE_PATH, API_KEY, API_SECRET, DEFAULT_SYMBOL, BASE_URL, LOG_LEVEL, TRADERPOST_URL, DEBUG, HOST, PORT, TICKERS_FILE
# # app = Flask(__name__)
# # # Global services
# # executor = ThreadPoolExecutor(max_workers=6)
# # current_data = []
# # # data_lock = threading.Lock()
# # alpaca_service = AlpacaService(API_KEY, API_SECRET, BASE_URL)
# # # Initialize services for scanner
# # candlestick_service = CandleStickBarService(DATABASE_PATH)  # Replace with your actual service
# # order_execution_service = OrderExecutionService(
# #     webhook_url=TRADERPOST_URL,  # Add to your config
# # )
# # trade_monitor = TradeMonitor(DATABASE_PATH, alpaca_service, order_execution_service)
# # @app.route('/api/positions')
# # def get_positions():
# #     """Get all trade positions with latest quotes"""
# #     positions_data = []
# #     f = executor.submit(asyncio.run, trade_monitor.get_all_positions())
# #     positions = f.result(timeout=10)
# #
# #     for position in positions:
# #         if position.is_active:
# #             try:
# #                 # Fetch latest quote from Alpaca service
# #                 future = executor.submit(asyncio.run, alpaca_service.get_latest_quote(position.symbol))
# #                 quote_data = future.result(timeout=10)
# #
# #                 if quote_data and 'price' in quote_data:
# #                     position.current_price = float(quote_data['price'])
# #                 else:
# #                     # Fallback to entry price if quote fetch fails
# #                     position.current_price = position.entry_price
# #
# #             except Exception as e:
# #                 print(f"Error fetching quote for {position.symbol}: {e}")
# #                 position.current_price = position.entry_price
# #
# #             # Calculate PnL with updated current price
# #             position.pnl = (position.current_price - position.entry_price) * position.quantity \
# #                 if position.direction == TradeDirection.LONG else (position.entry_price - position.current_price) * position.quantity
# #
# #         positions_data.append({
# #             'id': position.id,
# #             'request_id': position.request_id,
# #             'symbol': position.symbol,
# #             'entry_price': position.entry_price,
# #             'current_price': position.current_price,
# #             'quantity': position.quantity,
# #             'direction': position.direction.value,
# #             'stop_loss': position.stop_loss,
# #             'target': position.target,
# #             'pnl': position.pnl,
# #             'is_active': position.is_active,
# #             'entry_time': position.entry_time.isoformat(),
# #             'exit_reason': position.exit_reason.value if position.exit_reason else None
# #             # 'trailing_stop_price': position.trailing_stop_price
# #         })
# #
# #     return jsonify(positions_data)
# # @app.route('/api/close-position', methods=['POST'])
# # def api_close_position():
# #     try:
# #         data = request.json
# #         symbol = data.get('symbol')
# #         request_id = data.get('request_id')
# #
# #         for position in trade_monitor.get_active_positions():
# #             if position.symbol == symbol and position.request_id == request_id :
# #                 exit_price = position.current_price or position.entry_price
# #                 future = executor.submit(asyncio.run, trade_monitor._exit_position(position, ExitReason.MANUAL_EXIT, exit_price))
# #                 future.result(timeout=10)
# #                 return jsonify({'status': 'success', 'message': f'Position {symbol} closed manually'})
# #
# #         return jsonify({'status': 'error', 'message': f'No active position found for {symbol}'}), 400
# #
# #     except Exception as e:
# #         return jsonify({'status': 'error', 'message': f'Error closing position: {str(e)}'}), 500
# #
# #
# #
# # scanner_service = ScannerService(
# #     ticker_file_path=TICKERS_FILE,  # Path to your ticker file
# #     candlestick_service=candlestick_service,
# #     order_execution_service=order_execution_service
# # )
# #
# # @app.route('/')
# # def index():
# #     positions = trade_monitor.get_all_positions()
# #     return render_template('index.html', positions=positions, datetime=datetime)
# #
# # def get_next_scan_time():
# #     """Calculate the next exact scan time (every 15 minutes)"""
# #     pst = pytz.timezone('US/Pacific')
# #     now = datetime.now(pst)
# #
# #     # Create base time for today at 6:45:02
# #     base_time = now.replace(hour=6, minute=45, second=2, microsecond=0)
# #
# #     # If we're past 12:05 PM today, move to next day
# #     end_time = now.replace(hour=12, minute=5, second=0, microsecond=0)
# #     if now > end_time:
# #         base_time += timedelta(days=1)
# #
# #     # Find the next 15-minute interval from base_time
# #     current_minutes = now.hour * 60 + now.minute
# #     base_minutes = base_time.hour * 60 + base_time.minute
# #
# #     # Calculate minutes since base time
# #     minutes_since_base = current_minutes - base_minutes
# #
# #     if minutes_since_base < 0:
# #         # We're before the start time today
# #         return base_time
# #
# #     # Calculate next 15-minute interval
# #     intervals_passed = minutes_since_base // 15
# #     next_interval_minutes = base_minutes + (intervals_passed + 1) * 15
# #
# #     # Convert back to hours and minutes
# #     next_hour = next_interval_minutes // 60
# #     next_minute = next_interval_minutes % 60
# #
# #     next_scan_time = now.replace(hour=next_hour, minute=next_minute, second=5, microsecond=0)
# #
# #     # If next scan time is past 12:05 PM, move to next day
# #     if next_scan_time > end_time:
# #         next_scan_time = base_time + timedelta(days=1)
# #
# #     return next_scan_time
# # def should_run_scan():
# #         """Check if scanner should run based on time"""
# #         pst = pytz.timezone('US/Pacific')
# #         now = datetime.now(pst)
# #         current_time = now.time()
# #         current_weekday = now.weekday()  # 0 = Monday, 6 = Sunday
# #
# #         # Only run on weekdays (Monday = 0 to Friday = 4)
# #         if current_weekday > 4:
# #             return False
# #
# #         start_time = time(6, 45, 2)  # 6:40:05 AM
# #         end_time = time(12, 5, 0)  # 11:00:00 AM
# #
# #         return start_time <= current_time <= end_time
# # def wait_for_next_scan():
# #     """Wait until the next exact scan time"""
# #     next_scan_time = get_next_scan_time()
# #     pst = pytz.timezone('US/Pacific')
# #     now = datetime.now(pst)
# #
# #     # Skip weekends
# #     while next_scan_time.weekday() > 4:  # Saturday = 5, Sunday = 6
# #         next_scan_time += timedelta(days=1)
# #         next_scan_time = next_scan_time.replace(hour=6, minute=40, second=5, microsecond=0)
# #
# #     sleep_seconds = (next_scan_time - now).total_seconds()
# #
# #     if sleep_seconds > 0:
# #         # logger.info(f"Next scan scheduled for: {next_scan_time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
# #         # logger.info(f"Waiting {sleep_seconds:.1f} seconds...")
# #         time.sleep(sleep_seconds)
# #
# #
# # # Background Services
# # def scheule_scan():
# #     while True:
# #         try:
# #             # Wait for the next exact scan time
# #             wait_for_next_scan()
# #
# #             # Check if we should run (should always be true after waiting, but double-check)
# #             if should_run_scan():
# #                 print("Starting ticker scan...")
# #                 asyncio.run(scanner_service.scan_all_tickers())
# #                 print("Ticker scan completed")
# #             else:
# #                 print("Outside trading hours after wait - this shouldn't happen")
# #
# #         except KeyboardInterrupt:
# #             print("Scanner stopped by user")
# #             break
# #         except Exception as e:
# #             print(f"Error in scanner loop: {e}")
# #             # On error, wait a bit before trying to calculate next scan time
# #             time.sleep(60)
# #
# #
# # def start_scheduler():
# #     scheduler_thread = threading.Thread(target=scheule_scan, daemon=True)
# #     scheduler_thread.start()
# #
# #
# # def start_trade_monitoring():
# #
# #     def monitor_loop():
# #         asyncio.run(trade_monitor.start_monitoring())
# #
# #     monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
# #     monitor_thread.start()
# #
# # def start_background_services():
# #     start_scheduler()
# #     start_trade_monitoring()
# #     pass
# #
# # if __name__ == '__main__':
# #     start_background_services()
# #     app.run(debug=DEBUG, host=HOST, port=PORT)