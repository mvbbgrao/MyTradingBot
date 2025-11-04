"""
Configuration settings for the Trading Day Simulator
"""

TICKERS_FILE = 'data/tickers.txt'
TRADE_CONFIG_FILE = 'data/trade_config.json'
# Alpaca API
API_KEY = "PKE2XHH1ZC07KW0TJUPA"
API_SECRET = "XwR65cNqNSdYWTfgvctAAvJJg9h1aG24PdPO3FrA"
BASE_URL = "https://data.alpaca.markets/v2"

# Database Configuration
DATABASE_PATH = "e:/database/market_data.db"
CANDLES_15MIN_TABLE = "candles_15min"
CANDLES_5MIN_TABLE = "candles_5min"
DB_CONNECTION_STR = "postgresql://postgres:admin@localhost:5432/market"
TRADERPOST_URL = "https://webhooks.traderspost.io/trading/webhook/c2340c0c-e7eb-4c63-9899-c7844d988cff/41dcd1376249e36ba8905a5a0e711efd"
    #"https://webhooks.traderspost.io/trading/webhook/c2340c0c-e7eb-4c63-9899-c7844d988cff/6724cb3888ee3eee1558986833dc8098"

# Trading Configuration
RISK_REWARD_RATIO = 2  # 1:1 default, configurable
EXECUTION_TOLERANCE = 0.02  # Up to 15 cents slippage
DO_BREAK_EVEN = False
BREAK_EVEN_FACTOR = 1.1  # Move stop to break-even after 110% of target reached
TICK_SIZE = 0.01  # Minimum price increment
EXIT_ALL_TIME = "12:55"  # PST Time to exit all positions
# ZigZag Indicator Configuration
ZIGZAG_PERCENTAGE = 5.0  # 5% minimum price movement
ZIGZAG_LOOKBACK = 20     # Number of periods to look back
LAST_TRADING_DAY = "2025-10-30"

# Position Management
MAX_POSITION_SIZE = 1200  # Maximum shares per position
MIN_POSITION_SIZE = 280
POSITION_TIMEOUT = 300    # Maximum time in position (minutes)
RISK_AMOUNT = 200
MAX_RISK_AMOUNT = 250
# Logging Configuration
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Simulation Configuration
DEFAULT_SYMBOL = "SPY"
SIMULATION_START_TIME = "13:30:00"  # Market open
SIMULATION_END_TIME = "20:00:00"    # Market close

# Flask
DEBUG = True
HOST = '0.0.0.0'
PORT = 5000