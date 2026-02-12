"""
Configuration settings for the Trading Day Simulator
"""# R / exit policy
DO_PARTIAL_TP = False
PARTIAL_AT_R = 1.2
PARTIAL_FRACTION = 0.25      # take 1/4

DO_BREAK_EVEN = True
BREAK_EVEN_AT_R = 0.9        # earlier risk compression
BREAK_EVEN_USE_CASH = False
BREAK_EVEN_OFFSET_R = -0.5  # BE - 0.1R to avoid BE wiggles

DO_TRAIL = True
TRAIL_AT_R = 1.75            # start trailing earlier than 2R

TRAIL_USE_SWING = True       # structure-first
TRAIL_USE_ATR = True         # fallback candidate
TRAIL_USE_EMA8 = False        # clamp (optional but useful)

EMA_BUFFER_ATR = 0.30
ATR_MULT = 1.5
TRAIL_CHOOSE = "loosest"     # "tightest" (max for longs / min for shorts) or "ema8_only" / "atr_only" / "swing_only"

USE_LEGACY_TRAIL_LOGIC = True  # to keep old behavior for comparison

TICKERS_FILE = 'data/tickers.txt'
INPUT_TO_SCREENER_FILE = 'data/input_to_screener.txt'
TRADE_CONFIG_FILE = 'data/trade_config.json'
# Alpaca API
API_KEY = "PKREZJZNARAABXRPAMKOJXHCLI"
API_SECRET = "H32iEjW8r2BwmRdMc5k7piNjaiGWs1BtB4GdGUJWyY3k"
BASE_URL = "https://data.alpaca.markets/v2"
USE_GPTED_VP_ANALYSIS = False
# Database Configuration
DATABASE_PATH = "dbname=market_data user=t_bot password=admin host=localhost"
CANDLES_15MIN_TABLE = "candles_15min"
CANDLES_5MIN_TABLE = "candles_5min"
DB_CONNECTION_STR = "postgresql://t_bot:admin@localhost:5432/market_data"
TRADERPOST_URL = "https://webhooks.traderspost.io/trading/webhook/85fc617c-2dd4-4a24-a703-6157ac4f18e3/a725c6f1a0b93c22f2ae63bb88b55005"
    #"https://webhooks.traderspost.io/trading/webhook/c2340c0c-e7eb-4c63-9899-c7844d988cff/6724cb3888ee3eee1558986833dc8098"
GHOST_URL = "https://webhooks.traderspost.io/trading/webhook/c2340c0c-e7eb-4c63-9899-c7844d988cff/41dcd1376249e36ba8905a5a0e711efd"
# Trading Configuration

EXECUTION_TOLERANCE = 0.02  # Up to 15 cents slippage

BREAK_EVEN_FACTOR = 1.1  # Move stop to break-even after 110% of target reached
TICK_SIZE = 0.01  # Minimum price increment
EXIT_ALL_TIME = "12:55"  # PST Time to exit all positions
LAST_TRADING_DAY = "2026-02-11"

# Position Management
POSITION_TIMEOUT = 300    # Maximum time in position (minutes)

# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


