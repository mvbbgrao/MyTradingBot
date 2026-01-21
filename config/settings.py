"""
Configuration settings for the Trading Day Simulator
"""# R / exit policy
PARTIAL_AT_R = 1.2
PARTIAL_FRACTION = 0.25  # 1/3
BREAK_EVEN_AT_R = 1.5    # R-based trigger
BREAK_EVEN_USE_CASH = False  # cash-risk aware switch
BREAK_EVEN_UNLOCK_FACTOR = 1.0  # >= 1.0 * initial_risk_amount
BREAK_EVEN_OFFSET_R = 0.0      # stop = entry ± (offset_r * risk_per_share)
TRAIL_AT_R = 2.0
DO_PARTIAL_TP = True
DO_BREAK_EVEN = True
# settings.py (or leave missing; defaults are in-code)
DO_TRAIL = False
TRAIL_USE_EMA8 = False
TRAIL_USE_ATR = False
TRAIL_USE_SWING = False        # keep your previous swing(low/high) trail too
EMA_PERIOD = 8
EMA_BUFFER_ATR = 0.20         # place stop ~0.2×ATR beyond EMA for breathing room
ATR_LENGTH = 8
ATR_MULT = 1.5                # your requested 1.5×ATR trail
TRAIL_CHOOSE = "tightest"     # "tightest" (max for longs / min for shorts) or "ema8_only" / "atr_only" / "swing_only"

USE_LEGACY_TRAIL_LOGIC = True  # to keep old behavior for comparison

TICKERS_FILE = 'data/tickers.txt'
TRADE_CONFIG_FILE = 'data/trade_config.json'
# Alpaca API
API_KEY = "PKE2XHH1ZC07KW0TJUPA"
API_SECRET = "XwR65cNqNSdYWTfgvctAAvJJg9h1aG24PdPO3FrA"
BASE_URL = "https://data.alpaca.markets/v2"
USE_GPTED_VP_ANALYSIS = False
# Database Configuration
DATABASE_PATH = "dbname=market user=postgres password=admin host=localhost"
CANDLES_15MIN_TABLE = "candles_15min"
CANDLES_5MIN_TABLE = "candles_5min"
DB_CONNECTION_STR = "postgresql://postgres:admin@localhost:5432/market"
TRADERPOST_URL = "https://webhooks.traderspost.io/trading/webhook/85fc617c-2dd4-4a24-a703-6157ac4f18e3/a725c6f1a0b93c22f2ae63bb88b55005"
    #"https://webhooks.traderspost.io/trading/webhook/c2340c0c-e7eb-4c63-9899-c7844d988cff/6724cb3888ee3eee1558986833dc8098"
GHOST_URL = "https://webhooks.traderspost.io/trading/webhook/c2340c0c-e7eb-4c63-9899-c7844d988cff/41dcd1376249e36ba8905a5a0e711efd"
# Trading Configuration

EXECUTION_TOLERANCE = 0.02  # Up to 15 cents slippage

BREAK_EVEN_FACTOR = 1.1  # Move stop to break-even after 110% of target reached
TICK_SIZE = 0.01  # Minimum price increment
EXIT_ALL_TIME = "12:55"  # PST Time to exit all positions
LAST_TRADING_DAY = "2026-01-20"

# Position Management
POSITION_TIMEOUT = 300    # Maximum time in position (minutes)

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


