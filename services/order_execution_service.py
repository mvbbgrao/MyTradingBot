# import asyncio
# import logging
# import time
# from contextlib import asynccontextmanager
# from datetime import datetime, timedelta
# from decimal import Decimal, ROUND_HALF_UP
# from enum import Enum
# from typing import Dict, Any, Optional, Union, List
# from dataclasses import dataclass, field
# import json
#
# import aiohttp
# import httpx
# from aiohttp import ClientTimeout, ClientError
#
#
# class OrderType(Enum):
#     """Order types supported by the service."""
#     MARKET = "market"
#     LIMIT = "limit"
#     STOP = "stop"
#     STOP_LIMIT = "stop_limit"
#
#
# class OrderAction(Enum):
#     """Order actions supported by the service."""
#     BUY = "buy"
#     SELL = "sell"
#     EXIT = "exit"
#
#
# class OrderSentiment(Enum):
#     """Order sentiments for position management."""
#     LONG = "long"
#     SHORT = "short"
#     FLAT = "flat"
#
#
# @dataclass
# class OrderRequest:
#     """Standardized order request structure."""
#     symbol: str
#     action: OrderAction
#     quantity: int
#     order_type: OrderType = OrderType.MARKET
#     sentiment: Optional[OrderSentiment] = None
#     price: Optional[float] = None
#     stop_price: Optional[float] = None
#     test_mode: bool = False
#     cancel_existing: bool = False
#     timeout_seconds: int = 30
#     metadata: Dict[str, Any] = field(default_factory=dict)
#
#     def to_webhook_payload(self) -> Dict[str, Any]:
#         """Convert to webhook payload format."""
#         payload = {
#             "ticker": self.symbol.upper(),
#             "action": self.action.value,
#             "quantity": str(self.quantity),
#             "orderType": self.order_type.value,
#             "test": self.test_mode
#         }
#
#         if self.sentiment:
#             payload["sentiment"] = self.sentiment.value
#
#         if self.price is not None:
#             payload["price"] = f"{self.price:.2f}"
#
#         if self.stop_price is not None:
#             payload["stopPrice"] = f"{self.stop_price:.2f}"
#
#         if self.cancel_existing:
#             payload["cancel"] = True
#
#         if self.metadata:
#             payload.update(self.metadata)
#
#         return payload
#
#
# @dataclass
# class OrderResponse:
#     """Standardized order response structure."""
#     success: bool
#     order_id: Optional[str] = None
#     message: str = ""
#     symbol: str = ""
#     quantity: int = 0
#     price: Optional[float] = None
#     timestamp: datetime = field(default_factory=datetime.now)
#     execution_time_ms: int = 0
#     error_code: Optional[str] = None
#     raw_response: Dict[str, Any] = field(default_factory=dict)
#
#
# @dataclass
# class ServiceMetrics:
#     """Metrics for order execution monitoring."""
#     total_orders: int = 0
#     successful_orders: int = 0
#     failed_orders: int = 0
#     buy_orders: int = 0
#     sell_orders: int = 0
#     exit_orders: int = 0
#     average_execution_time: float = 0.0
#     circuit_breaker_trips: int = 0
#     last_order_time: Optional[datetime] = None
#     retry_attempts: int = 0
#
#     @property
#     def success_rate(self) -> float:
#         """Calculate success rate percentage."""
#         return (self.successful_orders / max(self.total_orders, 1)) * 100
#
#     @property
#     def failure_rate(self) -> float:
#         """Calculate failure rate percentage."""
#         return (self.failed_orders / max(self.total_orders, 1)) * 100
#
#
# class OrderExecutionError(Exception):
#     """Base exception for order execution errors."""
#     pass
#
#
# class WebhookConnectionError(OrderExecutionError):
#     """Raised when webhook connection fails."""
#     pass
#
#
# class OrderRejectedError(OrderExecutionError):
#     """Raised when order is rejected by the broker."""
#     pass
#
#
# class OrderTimeoutError(OrderExecutionError):
#     """Raised when order execution times out."""
#     pass
#
#
# class CircuitBreakerOpenError(OrderExecutionError):
#     """Raised when circuit breaker is open."""
#     pass
#
#
# class OrderExecutionService:
#     """
#     Production-grade order execution service with comprehensive error handling,
#     monitoring, circuit breaker pattern, and retry logic.
#     """
#
#     def __init__(
#             self,
#             webhook_url: str,
#             client: Optional[Union[httpx.AsyncClient, aiohttp.ClientSession]] = None,
#             logger: Optional[logging.Logger] = None,
#             config: Optional[Dict[str, Any]] = None
#     ):
#         """
#         Initialize the order execution service.
#
#         Args:
#             webhook_url: URL for webhook order execution
#             client: Optional external HTTP client
#             logger: Optional logger instance
#             config: Optional configuration dictionary
#         """
#         self.webhook_url = webhook_url
#         self.logger = logger or self._setup_default_logger()
#
#         # Configuration with defaults
#         self.config = {
#             'timeout_seconds': 30,
#             'max_retries': 3,
#             'retry_delay': 1.0,
#             'circuit_breaker_threshold': 5,
#             'circuit_breaker_timeout': 300,  # 5 minutes
#             'rate_limit_per_second': 10,
#             'max_concurrent_orders': 20,
#             'price_precision': 2,
#             'validate_orders': True,
#             'log_raw_responses': False
#         }
#         if config:
#             self.config.update(config)
#
#         # Client management
#         self._external_client = client is not None
#         self._client = client
#         self._client_type = type(client).__name__ if client else None
#
#         # State management
#         self._circuit_breaker_failures = 0
#         self._circuit_breaker_reset_time: Optional[datetime] = None
#         self._last_request_times: List[datetime] = []
#         self._concurrent_orders = 0
#         self._semaphore = asyncio.Semaphore(self.config['max_concurrent_orders'])
#
#         # Metrics
#         self.metrics = ServiceMetrics()
#
#         self.logger.info(f"OrderExecutionService initialized with webhook: {webhook_url}")
#
#     def _setup_default_logger(self) -> logging.Logger:
#         """Set up default logger."""
#         logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
#         if not logger.handlers:
#             handler = logging.StreamHandler()
#             formatter = logging.Formatter(
#                 '%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s'
#             )
#             handler.setFormatter(formatter)
#             logger.addHandler(handler)
#             logger.setLevel(logging.INFO)
#         return logger
#
#     @asynccontextmanager
#     async def _get_client(self):
#         """Context manager for HTTP client."""
#         if self._client and not self._is_client_closed():
#             yield self._client
#             return
#
#         # Create temporary client
#         timeout = ClientTimeout(total=self.config['timeout_seconds'])
#         async with aiohttp.ClientSession(timeout=timeout) as session:
#             yield session
#
#     def _is_client_closed(self) -> bool:
#         """Check if client is closed."""
#         if isinstance(self._client, aiohttp.ClientSession):
#             return self._client.closed
#         elif isinstance(self._client, httpx.AsyncClient):
#             return self._client.is_closed
#         return True
#
#     def _is_circuit_breaker_open(self) -> bool:
#         """Check if circuit breaker is open."""
#         if self._circuit_breaker_reset_time is None:
#             return False
#
#         if datetime.now() >= self._circuit_breaker_reset_time:
#             self._circuit_breaker_failures = 0
#             self._circuit_breaker_reset_time = None
#             self.logger.info("Order execution circuit breaker reset")
#             return False
#
#         return True
#
#     def _increment_circuit_breaker(self):
#         """Increment circuit breaker failure count."""
#         self._circuit_breaker_failures += 1
#         if self._circuit_breaker_failures >= self.config['circuit_breaker_threshold']:
#             timeout_seconds = self.config['circuit_breaker_timeout']
#             self._circuit_breaker_reset_time = datetime.now() + timedelta(seconds=timeout_seconds)
#             self.metrics.circuit_breaker_trips += 1
#             self.logger.warning(
#                 f"Order execution circuit breaker opened for {timeout_seconds} seconds "
#                 f"after {self._circuit_breaker_failures} failures"
#             )
#
#     async def _check_rate_limit(self):
#         """Check and enforce rate limiting."""
#         now = datetime.now()
#         # Remove requests older than 1 second
#         self._last_request_times = [
#             req_time for req_time in self._last_request_times
#             if now - req_time < timedelta(seconds=1)
#         ]
#
#         if len(self._last_request_times) >= self.config['rate_limit_per_second']:
#             sleep_time = 1.0 - (now - self._last_request_times[0]).total_seconds()
#             if sleep_time > 0:
#                 self.logger.warning(f"Rate limit reached, sleeping {sleep_time:.2f}s")
#                 await asyncio.sleep(sleep_time)
#
#         self._last_request_times.append(now)
#
#     def _validate_order_request(self, order_request: OrderRequest) -> None:
#         """Validate order request parameters."""
#         if not self.config['validate_orders']:
#             return
#
#         if not order_request.symbol or not order_request.symbol.strip():
#             raise OrderExecutionError("Symbol cannot be empty")
#
#         if order_request.quantity <= 0:
#             raise OrderExecutionError("Quantity must be positive")
#
#         if order_request.price is not None and order_request.price <= 0:
#             raise OrderExecutionError("Price must be positive")
#
#         if order_request.stop_price is not None and order_request.stop_price <= 0:
#             raise OrderExecutionError("Stop price must be positive")
#
#         if order_request.order_type == OrderType.LIMIT and order_request.price is None:
#             raise OrderExecutionError("Limit orders require a price")
#
#         if order_request.order_type in [OrderType.STOP, OrderType.STOP_LIMIT] and order_request.stop_price is None:
#             raise OrderExecutionError("Stop orders require a stop price")
#
#     def _round_price(self, price: float) -> float:
#         """Round price to configured precision."""
#         precision = self.config['price_precision']
#         decimal_price = Decimal(str(price))
#         rounded = decimal_price.quantize(
#             Decimal('0.' + '0' * precision),
#             rounding=ROUND_HALF_UP
#         )
#         return float(rounded)
#
#     async def _execute_with_retry(self, order_request: OrderRequest) -> OrderResponse:
#         """Execute order with retry logic."""
#         last_exception = None
#
#         for attempt in range(self.config['max_retries'] + 1):
#             try:
#                 return await self._execute_single_order(order_request)
#
#             except (aiohttp.ClientError, httpx.RequestError, asyncio.TimeoutError) as e:
#                 last_exception = e
#                 self.metrics.retry_attempts += 1
#
#                 if attempt < self.config['max_retries']:
#                     delay = self.config['retry_delay'] * (2 ** attempt)  # Exponential backoff
#                     self.logger.warning(
#                         f"Order execution attempt {attempt + 1} failed for {order_request.symbol}, "
#                         f"retrying in {delay}s: {e}"
#                     )
#                     await asyncio.sleep(delay)
#                 else:
#                     self.logger.error(
#                         f"All {self.config['max_retries'] + 1} attempts failed for {order_request.symbol}: {e}"
#                     )
#
#             except OrderRejectedError as e:
#                 # Don't retry rejected orders
#                 self.logger.error(f"Order rejected for {order_request.symbol}: {e}")
#                 raise
#
#         # If we get here, all retries failed
#         self._increment_circuit_breaker()
#         raise OrderExecutionError(
#             f"Order execution failed after {self.config['max_retries'] + 1} attempts") from last_exception
#
#     async def _execute_single_order(self, order_request: OrderRequest) -> OrderResponse:
#         """Execute a single order request."""
#         start_time = time.time()
#
#         try:
#             payload = order_request.to_webhook_payload()
#
#             self.logger.info(
#                 f"Executing {order_request.action.value} order: {order_request.symbol} "
#                 f"qty={order_request.quantity} type={order_request.order_type.value}"
#             )
#
#             if self.config['log_raw_responses']:
#                 self.logger.debug(f"Order payload: {json.dumps(payload, indent=2)}")
#
#             async with self._get_client() as client:
#                 if isinstance(client, aiohttp.ClientSession):
#                     async with client.post(self.webhook_url, json=payload) as response:
#                         response_data = await self._handle_aiohttp_response(response)
#                 else:  # httpx client
#                     response = await client.post(self.webhook_url, json=payload)
#                     response_data = await self._handle_httpx_response(response)
#
#             execution_time = int((time.time() - start_time) * 1000)
#
#             # Parse response
#             order_response = self._parse_order_response(
#                 response_data, order_request, execution_time
#             )
#
#             # Update metrics
#             self._update_metrics(order_request, order_response, execution_time)
#
#             if order_response.success:
#                 self.logger.info(
#                     f"Order executed successfully: {order_request.symbol} "
#                     f"ID={order_response.order_id} time={execution_time}ms"
#                 )
#             else:
#                 self.logger.error(
#                     f"Order execution failed: {order_request.symbol} "
#                     f"error={order_response.message}"
#                 )
#                 self._increment_circuit_breaker()
#
#             return order_response
#
#         except Exception as e:
#             execution_time = int((time.time() - start_time) * 1000)
#             self.logger.error(f"Order execution error for {order_request.symbol}: {e}")
#
#             error_response = OrderResponse(
#                 success=False,
#                 message=str(e),
#                 symbol=order_request.symbol,
#                 quantity=order_request.quantity,
#                 execution_time_ms=execution_time,
#                 error_code=type(e).__name__
#             )
#
#             self._update_metrics(order_request, error_response, execution_time)
#             raise
#
#     async def _handle_aiohttp_response(self, response: aiohttp.ClientResponse) -> Dict[str, Any]:
#         """Handle aiohttp response."""
#         if response.status >= 400:
#             error_text = await response.text()
#             if response.status >= 500:
#                 raise WebhookConnectionError(f"Server error {response.status}: {error_text}")
#             else:
#                 raise OrderRejectedError(f"Client error {response.status}: {error_text}")
#
#         try:
#             return await response.json()
#         except Exception as e:
#             text = await response.text()
#             raise OrderExecutionError(f"Invalid JSON response: {text}") from e
#
#     async def _handle_httpx_response(self, response: httpx.Response) -> Dict[str, Any]:
#         """Handle httpx response."""
#         if response.status_code >= 400:
#             if response.status_code >= 500:
#                 raise WebhookConnectionError(f"Server error {response.status_code}: {response.text}")
#             else:
#                 raise OrderRejectedError(f"Client error {response.status_code}: {response.text}")
#
#         try:
#             return response.json()
#         except Exception as e:
#             raise OrderExecutionError(f"Invalid JSON response: {response.text}") from e
#
#     def _parse_order_response(
#             self,
#             response_data: Dict[str, Any],
#             order_request: OrderRequest,
#             execution_time: int
#     ) -> OrderResponse:
#         """Parse webhook response into OrderResponse."""
#         if self.config['log_raw_responses']:
#             self.logger.debug(f"Raw response: {json.dumps(response_data, indent=2)}")
#
#         # Handle different response formats
#         success = response_data.get('success', True)
#         if 'error' in response_data and response_data['error']:
#             success = False
#
#         return OrderResponse(
#             success=success,
#             order_id=response_data.get('id') or response_data.get('orderId'),
#             message=response_data.get('message', 'Order executed'),
#             symbol=order_request.symbol,
#             quantity=order_request.quantity,
#             price=order_request.price,
#             execution_time_ms=execution_time,
#             error_code=response_data.get('errorCode'),
#             raw_response=response_data
#         )
#
#     def _update_metrics(self, order_request: OrderRequest, response: OrderResponse, execution_time: int):
#         """Update service metrics."""
#         self.metrics.total_orders += 1
#         self.metrics.last_order_time = datetime.now()
#
#         if response.success:
#             self.metrics.successful_orders += 1
#         else:
#             self.metrics.failed_orders += 1
#
#         # Update action-specific metrics
#         if order_request.action == OrderAction.BUY:
#             self.metrics.buy_orders += 1
#         elif order_request.action == OrderAction.SELL:
#             self.metrics.sell_orders += 1
#         elif order_request.action == OrderAction.EXIT:
#             self.metrics.exit_orders += 1
#
#         # Update average execution time
#         total_time = self.metrics.average_execution_time * (self.metrics.total_orders - 1)
#         self.metrics.average_execution_time = (total_time + execution_time) / self.metrics.total_orders
#
#     async def execute_order(self, order_request: OrderRequest) -> OrderResponse:
#         """
#         Execute an order with full error handling and monitoring.
#
#         Args:
#             order_request: OrderRequest object with order details
#
#         Returns:
#             OrderResponse: Result of order execution
#
#         Raises:
#             CircuitBreakerOpenError: If circuit breaker is open
#             OrderExecutionError: If order execution fails
#         """
#         # Check circuit breaker
#         if self._is_circuit_breaker_open():
#             raise CircuitBreakerOpenError("Order execution circuit breaker is open")
#
#         # Validate request
#         self._validate_order_request(order_request)
#
#         # Round prices if needed
#         if order_request.price is not None:
#             order_request.price = self._round_price(order_request.price)
#         if order_request.stop_price is not None:
#             order_request.stop_price = self._round_price(order_request.stop_price)
#
#         # Rate limiting and concurrency control
#         async with self._semaphore:
#             await self._check_rate_limit()
#
#             try:
#                 self._concurrent_orders += 1
#                 return await self._execute_with_retry(order_request)
#             finally:
#                 self._concurrent_orders -= 1
#
#     async def buy(
#             self,
#             symbol: str,
#             quantity: int,
#             order_type: OrderType = OrderType.MARKET,
#             price: Optional[float] = None,
#             test_mode: bool = False
#     ) -> OrderResponse:
#         """
#         Execute a buy order.
#
#         Args:
#             symbol: Trading symbol
#             quantity: Number of shares
#             order_type: Type of order
#             price: Limit price (required for limit orders)
#             test_mode: Whether to execute in test mode
#
#         Returns:
#             OrderResponse: Result of buy order execution
#         """
#         order_request = OrderRequest(
#             symbol=symbol,
#             action=OrderAction.BUY,
#             quantity=quantity,
#             order_type=order_type,
#             sentiment=OrderSentiment.LONG,
#             price=price,
#             test_mode=test_mode
#         )
#
#         return await self.execute_order(order_request)
#
#     async def sell(
#             self,
#             symbol: str,
#             quantity: int,
#             order_type: OrderType = OrderType.MARKET,
#             price: Optional[float] = None,
#             test_mode: bool = False
#     ) -> OrderResponse:
#         """
#         Execute a sell order.
#
#         Args:
#             symbol: Trading symbol
#             quantity: Number of shares
#             order_type: Type of order
#             price: Limit price (required for limit orders)
#             test_mode: Whether to execute in test mode
#
#         Returns:
#             OrderResponse: Result of sell order execution
#         """
#         order_request = OrderRequest(
#             symbol=symbol,
#             action=OrderAction.SELL,
#             quantity=quantity,
#             order_type=order_type,
#             sentiment=OrderSentiment.FLAT,
#             price=price,
#             test_mode=test_mode
#         )
#
#         return await self.execute_order(order_request)
#
#     async def exit(
#             self,
#             symbol: str,
#             exit_price: Optional[float] = None,
#             quantity: Optional[int] = None,
#             test_mode: bool = False
#     ) -> OrderResponse:
#         """
#         Execute an exit order to close all positions in a symbol.
#
#         Args:
#             symbol: Trading symbol to exit
#             exit_price: Optional exit price for logging/reference
#             quantity: Optional quantity for logging/reference
#             test_mode: Whether to execute in test mode
#
#         Returns:
#             OrderResponse: Result of exit order execution
#         """
#         # For exit orders, we typically don't need quantity as it closes all positions
#         order_request = OrderRequest(
#             symbol=symbol,
#             action=OrderAction.EXIT,
#             quantity=quantity or 1,  # Placeholder quantity for exit orders
#             order_type=OrderType.MARKET,
#             price=exit_price,
#             test_mode=test_mode,
#             cancel_existing=True,
#             metadata={"exit_price": exit_price} if exit_price else {}
#         )
#
#         self.logger.info(
#             f"EXIT action called: Symbol={symbol}, Quantity={quantity}, Quote={exit_price}"
#         )
#
#         try:
#             response = await self.execute_order(order_request)
#
#             if response.success:
#                 self.logger.info(
#                     f"EXIT order successful for {symbol} - "
#                     f"Quantity: {quantity}, Quote: {exit_price}"
#                 )
#                 response.message = f"EXIT order placed for {symbol} - Quantity: {quantity}, Quote: {exit_price}"
#             else:
#                 self.logger.error(f"EXIT order failed for {symbol}: {response.message}")
#
#             return response
#
#         except Exception as e:
#             self.logger.error(f"EXIT action error for {symbol}: {e}")
#             return OrderResponse(
#                 success=False,
#                 message=f"EXIT order failed for {symbol}: {str(e)}",
#                 symbol=symbol,
#                 quantity=quantity or 0,
#                 price=exit_price,
#                 error_code=type(e).__name__
#             )
#
#     def get_metrics(self) -> Dict[str, Any]:
#         """Get current service metrics."""
#         return {
#             'total_orders': self.metrics.total_orders,
#             'successful_orders': self.metrics.successful_orders,
#             'failed_orders': self.metrics.failed_orders,
#             'success_rate': round(self.metrics.success_rate, 2),
#             'failure_rate': round(self.metrics.failure_rate, 2),
#             'buy_orders': self.metrics.buy_orders,
#             'sell_orders': self.metrics.sell_orders,
#             'exit_orders': self.metrics.exit_orders,
#             'average_execution_time_ms': round(self.metrics.average_execution_time, 2),
#             'circuit_breaker_trips': self.metrics.circuit_breaker_trips,
#             'retry_attempts': self.metrics.retry_attempts,
#             'last_order_time': self.metrics.last_order_time.isoformat() if self.metrics.last_order_time else None,
#             'concurrent_orders': self._concurrent_orders,
#             'circuit_breaker_open': self._is_circuit_breaker_open(),
#             'circuit_breaker_failures': self._circuit_breaker_failures
#         }
#
#     def get_status(self) -> Dict[str, Any]:
#         """Get current service status."""
#         return {
#             'webhook_url': self.webhook_url,
#             'client_type': self._client_type,
#             'external_client': self._external_client,
#             'client_closed': self._is_client_closed() if self._client else None,
#             'circuit_breaker_open': self._is_circuit_breaker_open(),
#             'concurrent_orders': self._concurrent_orders,
#             'max_concurrent_orders': self.config['max_concurrent_orders'],
#             'rate_limit_per_second': self.config['rate_limit_per_second'],
#             'recent_requests': len(self._last_request_times),
#             'config': self.config.copy()
#         }
#
#     async def health_check(self) -> Dict[str, Any]:
#         """Perform health check."""
#         health_status = {
#             'status': 'healthy',
#             'timestamp': datetime.now().isoformat(),
#             'webhook_url': self.webhook_url
#         }
#
#         try:
#             # Test connectivity (optional - can be configured)
#             if self.config.get('health_check_ping', False):
#                 test_order = OrderRequest(
#                     symbol="TEST",
#                     action=OrderAction.BUY,
#                     quantity=1,
#                     test_mode=True
#                 )
#                 await self.execute_order(test_order)
#
#             health_status.update({
#                 'circuit_breaker_open': self._is_circuit_breaker_open(),
#                 'metrics': self.get_metrics()
#             })
#
#         except Exception as e:
#             health_status.update({
#                 'status': 'unhealthy',
#                 'error': str(e)
#             })
#
#         return health_status
#
#     async def set_client_session(self, client: Union[aiohttp.ClientSession, httpx.AsyncClient]):
#         """Set an external client session."""
#         if not self._external_client and self._client:
#             await self._close_internal_client()
#
#         self._client = client
#         self._client_type = type(client).__name__
#         self._external_client = True
#
#         self.logger.info(f"External client session set: {self._client_type}")
#
#     async def _close_internal_client(self):
#         """Close internal client if it exists."""
#         if self._client and not self._external_client:
#             try:
#                 if isinstance(self._client, aiohttp.ClientSession):
#                     await self._client.close()
#                 elif isinstance(self._client, httpx.AsyncClient):
#                     await self._client.aclose()
#                 self.logger.info("Internal client closed")
#             except Exception as e:
#                 self.logger.error(f"Error closing internal client: {e}")
#
#     async def __aenter__(self):
#         """Async context manager entry."""
#         return self
#
#     async def __aexit__(self, exc_type, exc_val, exc_tb):
#         """Async context manager exit."""
#         await self.aclose()
#
#     async def aclose(self):
#         """Close the service and cleanup resources."""
#         try:
#             await self._close_internal_client()
#             self.logger.info("OrderExecutionService closed")
#         except Exception as e:
#             self.logger.error(f"Error closing OrderExecutionService: {e}")
#
#     def __repr__(self) -> str:
#         return f"OrderExecutionService(webhook_url='{self.webhook_url}', orders={self.metrics.total_orders})"
#
import httpx
from typing import Optional
import asyncio
import aiohttp
from config.settings import (
    EXECUTION_TOLERANCE
)

class OrderExecutionService:
    def __init__(self, webhook_url: str, client: Optional[httpx.AsyncClient] = None):
        self.webhook_url = webhook_url
        self._external_client = client is not None
        self.client = client or httpx.AsyncClient()

    def set_client_session(self, client: httpx.AsyncClient):
        """Set an external client session"""
        if not self._external_client and hasattr(self, 'client'):
            asyncio.create_task(self._close_internal_client())
        self.client = client
        self._external_client = True

    async def _close_internal_client(self):
        """Helper to close internal client"""
        try:
            await self.client.aclose()
        except Exception:
            pass

    async def buy(self, symbol: str, quantity: int, close_price:float, stop_price: float, take_profit: float):
        """Send buy order webhook"""
        payload = {
            "ticker": symbol,
            "action": "buy",
            "sentiment": "long",
            "quantity": str(quantity),
            "orderType": "limit",
            "limitPrice": round(close_price + EXECUTION_TOLERANCE,2),
            "takeProfit": {"limitPrice": round(take_profit, 2)},
            "stopLoss": {"type": "stop", "stopPrice": round(stop_price, 2)},
            "test": False
        }

        try:
            response = await self.client.post(self.webhook_url, json=payload)
            response.raise_for_status()

            result = response.json()
            if not result.get('success', True):  # Default to True for backward compatibility
                raise Exception(f"Order failed: {result.get('error', 'Unknown error')}")

            return {
                'success': True,
                'order_id': result.get("id"),
                'message': f"Buy order placed for {symbol}",
                'symbol': symbol,
                'quantity': quantity
            }

        except Exception as e:
            return {
                'success': False,
                'message': f"Buy order failed for {symbol}: {str(e)}",
                'symbol': symbol,
                'quantity': quantity
            }

    # async def exit(self, symbol: str):
    #     """Send exit order webhook"""
    #     payload = {
    #         "ticker": symbol,
    #         "action": "exit",
    #         "orderType": "market",
    #         "cancel": True,
    #         "test": False
    #     }
    #     response = await self.client.post(self.webhook_url, json=payload)
    #     response.raise_for_status()
    #     return response.json()

    async def exit(self, symbol, quote, quantity):
        """Handle EXIT action asynchronously"""
        print(f"EXIT action called: Symbol={symbol}, Quantity={quantity}, Quote={quote}")

        try:

            # order_json = {
            #     "ticker": symbol,
            #     "action": "sell",
            #     "sentiment": "flat",
            #     "quantity": str(quantity),
            #     "price": f"{quote:.2f}",
            #     "test": False
            # }

            order_json = {
                "ticker": symbol,
                "action": "exit",
                "orderType": "market",
                "cancel": True,
                "test": False
            }

            # Example with error handling:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.webhook_url, json=order_json) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        raise Exception(f"Trading API error {response.status}: {error_text}")
                    result = await response.json()
                    if not result.get('success', False):
                        raise Exception(f"Order failed: {result.get('error', 'Unknown error')}")

            return {
                'success': True,
                'message': f"EXIT order placed for {symbol} - Quantity: {quantity}, Quote: {quote}",
                'position_update': True
            }

        except Exception as e:
            print(f"EXIT action error: {e}")
            return {
                'success': False,
                'message': f"EXIT order failed for {symbol}: {str(e)}"
            }

    async def __aenter__(self):
        """Async context manager entry"""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        await self.aclose()

    async def aclose(self):
        """Close the client if internally managed"""
        if not self._external_client and hasattr(self, 'client'):
            await self.client.aclose()