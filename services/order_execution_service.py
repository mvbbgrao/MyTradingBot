
import httpx
from typing import Optional
import asyncio
import aiohttp
from config.settings import (
    EXECUTION_TOLERANCE, GHOST_URL
)

class OrderExecutionService:
    def __init__(self, webhook_url: str, client: Optional[httpx.AsyncClient] = None):
        self.webhook_url = webhook_url
        self.ghost_url = GHOST_URL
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

    async def buy(self, symbol: str, quantity: int, close_price:float, stop_price: float, take_profit: float, use_ghost_url: bool = False) -> dict:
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
            url = self.ghost_url if use_ghost_url else self.webhook_url
            response = await self.client.post(url, json=payload)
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

    async def cancel_and_sell(self, symbol: str, limit_price: float, quantity: int, use_ghost_url:bool = False) -> dict:
        """Cancel any open order for symbol, then send a sell order."""
        # Step 1: Cancel order
        cancel_result = await self.cancel_order(symbol, use_ghost_url)
        if not cancel_result.get('success', False):
            return {
                'success': False,
                'message': f"Cancel order failed: {cancel_result.get('message', '')}",
                'symbol': symbol
            }

        # Step 2: Send sell order
        sell_payload = {
            "ticker": symbol,
            "action": "exit",
            "orderType": "limit",
            "limitPrice": limit_price,
            "quantity": quantity
        }
        try:
            url = self.ghost_url if use_ghost_url else self.webhook_url
            response = await self.client.post(url, json=sell_payload)
            response.raise_for_status()
            result = response.json()
            if not result.get('success', True):
                return {
                    'success': False,
                    'message': f"Sell order failed: {result.get('error', 'Unknown error')}",
                    'symbol': symbol,
                    'quantity': quantity
                }
            return {
                'success': True,
                'message': f"Sell order placed for {symbol} after cancel",
                'symbol': symbol,
                'quantity': quantity,
                'order_id': result.get("id")
            }
        except Exception as e:
            return {
                'success': False,
                'message': f"Sell order failed for {symbol}: {str(e)}",
                'symbol': symbol,
                'quantity': quantity
            }

    async def cancel_order(self, symbol: str, use_ghost_url:bool = False) -> dict:
        """Send cancel order webhook"""
        order_json = {
            "ticker": symbol,
            "action": "cancel"
        }
        try:
            url = self.ghost_url if use_ghost_url else self.webhook_url
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=order_json) as response:
                    if response.status != 200:
                        error_text = await response.text()
                        return {
                            'success': False,
                            'message': f"Cancel order failed: {error_text}",
                            'symbol': symbol
                        }
                    result = await response.json()
                    return {
                        'success': result.get('success', True),
                        'message': result.get('message', 'Cancel order sent'),
                        'symbol': symbol
                    }
        except Exception as e:
            return {
                'success': False,
                'message': f"Cancel order error: {str(e)}",
                'symbol': symbol
            }
    async def exit(self, symbol, quote, quantity, use_ghost_url: bool = False) -> dict:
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
            url = self.ghost_url if use_ghost_url else self.webhook_url
            # Example with error handling:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=order_json) as response:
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