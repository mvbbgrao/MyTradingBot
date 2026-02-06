import aiohttp
from typing import Dict, List, Optional
from datetime import datetime, timedelta, timezone as dt_timezone
from datetime import time as dt_time
import pytz
import logging

logger = logging.getLogger(__name__)


class AlpacaService:
    def __init__(self, api_key: str, api_secret: str, base_url: str):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url
        self.headers = {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.api_secret
        }

    async def get_last_quote_async(self, session: aiohttp.ClientSession, symbol: str) -> Optional[Dict]:
        url = f"{self.base_url}/stocks/{symbol}/quotes/latest"
        try:
            async with session.get(url, headers=self.headers) as response:
                response.raise_for_status()
                data = await response.json()
                return data["quote"]
        except Exception as e:
            print(f"Error fetching quote for {symbol}: {e}")
            return None

    async def get_last_trade_async(self, session: aiohttp.ClientSession, symbol: str) -> Optional[Dict]:
        url = f"{self.base_url}/stocks/{symbol}/trades/latest"
        try:
            async with session.get(url, headers=self.headers) as response:
                response.raise_for_status()
                data = await response.json()
                return data["trade"]
        except Exception as e:
            print(f"Error fetching quote for {symbol}: {e}")
            return None

    async def get_latest_quote(self, symbol: str) -> Dict:
        """Get latest quote for a symbol"""
        url = f"{self.base_url}/stocks/quotes/latest"
        params = {
            'symbols': symbol,
            'feed': 'iex'
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=self.headers, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        if symbol in data.get('quotes', {}):
                            quote = data['quotes'][symbol]
                            return {
                                'price': (float(quote['bp'])),  # Mid price
                                'bid': float(quote['bp']),
                                'ask': float(quote['ap']),
                                'timestamp': quote['t']
                            }
                    return {}
        except Exception as e:
            print(f"Error fetching quote for {symbol}: {e}")
            return {}

    async def fetch_bars(
            self,
            session: aiohttp.ClientSession,
            symbol: str,
            start_time: datetime,
            timeframe: str = "1Min",
            limit: int = 50
    ) -> Optional[List[Dict]]:
        """
        Fetch bars directly from Alpaca API starting from a specific time.

        IMPORTANT: Connection errors (aiohttp.ClientError, TimeoutError) are
        intentionally NOT caught here so that upstream retry wrappers can
        handle them with exponential backoff.

        Only non-retryable errors (e.g. JSON parsing) are caught and return None.
        HTTP 429/5xx raise so the retry wrapper can handle them.
        """
        # Ensure start_time is timezone-aware (UTC for Alpaca API)
        if start_time.tzinfo is None:
            pst = pytz.timezone("US/Pacific")
            start_time = pst.localize(start_time)

        # Convert to UTC ISO format for Alpaca
        start_utc = start_time.astimezone(pytz.UTC)
        start_str = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Alpaca bars endpoint
        url = f"{self.base_url}/stocks/{symbol}/bars"
        params = {
            "timeframe": timeframe,
            "start": start_str,
            "limit": limit,
        }

        # Let aiohttp.ClientError and TimeoutError propagate for retry
        async with session.get(url, params=params, headers=self.headers) as response:
            if response.status == 200:
                data = await response.json()
                return data.get("bars", [])
            elif response.status == 429 or response.status >= 500:
                # Raise so retry wrapper can handle with backoff
                logger.warning(f"{symbol}: Bars API returned {response.status}")
                raise aiohttp.ClientResponseError(
                    request_info=response.request_info,
                    history=response.history,
                    status=response.status,
                    message=f"Alpaca API {response.status}",
                )
            else:
                # Client error (400, 403, 404) — not retryable
                logger.error(f"{symbol}: Bars API returned status {response.status}")
                return None

    async def get_15min_bars(self, symbol: str, limit: int = 400) -> List[Dict]:
        url = f"{self.base_url}/stocks/bars"
        end_utc = datetime.now(tz=dt_timezone.utc)
        start_utc = end_utc - timedelta(days=2)
        params = {
            'symbols': symbol,
            'timeframe': '5Min',
            'start': start_utc.isoformat(),
            'end': end_utc.isoformat(),
            'adjustment': 'raw',
            'sort': 'desc'  # Get the most recent bars first
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=self.headers, params=params) as response:
                    if response.status == 200:
                        data = await response.json()

                        bars = []
                        # Define PST timezone
                        pst_tz = pytz.timezone('US/Pacific')
                        if symbol in data.get('bars', {}):

                            # return data['bars'][symbol]
                            for bar in data['bars'][symbol]:
                                # Convert UTC timestamp to PST
                                utc_time = datetime.fromisoformat(bar['t'].replace('Z', '+00:00'))
                                pst_time = utc_time.astimezone(pst_tz)

                                # Check if time is within 6:30-13:00 PST
                                time_only = pst_time.time()
                                start_time = dt_time(6, 30)
                                end_time = dt_time(13, 0)

                                if start_time <= time_only <= end_time:
                                    bars.append({
                                        'timestamp': utc_time,
                                        'open': float(bar['o']),
                                        'high': float(bar['h']),
                                        'low': float(bar['l']),
                                        'close': float(bar['c']),
                                        'volume': int(bar['v'])
                                    })

                        return bars
                    else:
                        print(f"Error fetching bars for {symbol}: {response.status}")
                        return []
        except Exception as e:
            print(f"Exception fetching bars for {symbol}: {e}")
            return []