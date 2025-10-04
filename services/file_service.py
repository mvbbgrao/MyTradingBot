import json
import os
import asyncio
import re
import math
from datetime import datetime, timedelta
from collections import defaultdict
from typing import List, Dict
from config import Config
from services.alpaca_service import AlpacaService
import aiofiles
import aiohttp

class FileService:
    def __init__(self, Config):
        self.alpaca_service = AlpacaService()
        self.config = Config

    def load_json_file(self, filename: str) -> Dict:
        try:
            if os.path.exists(filename):
                with open(filename, 'r') as f:
                    return json.loads(f.read())
            return {}
        except Exception as e:
            print(f"Error loading {filename}: {e}")
            return {}

    def save_json_file(self, filename: str, data: Dict):
        try:
            os.makedirs(os.path.dirname(filename), exist_ok=True)
            with open(filename, 'w') as f:
                f.write(json.dumps(data, indent=2))
        except Exception as e:
            print(f"Error saving {filename}: {e}")

    def load_removed_symbols(self) -> Dict:
        return self.load_json_file(self.config.REMOVED_SYMBOLS_FILE)

    def save_removed_symbols(self, removed_symbols: Dict):
        self.save_json_file(self.config.REMOVED_SYMBOLS_FILE, removed_symbols)

    def load_positions(self) -> Dict:
        return self.load_json_file(self.config.POSITIONS_FILE)

    def save_positions(self, positions: Dict):
        self.save_json_file(self.config.POSITIONS_FILE, positions)

    async def parse_line_async(self, line: str, removed_symbols: Dict) -> List[Dict]:
        stocks = []
        match = re.match(r'(\d{2}:\d{2}:\d{2})\s+(.*)', line)
        if not match:
            raise ValueError("Line format is invalid. Expected format: 'HH:MM:SS SYMBOL(QUOTE, STOP_LOSS), ...'")

        timestamp = match.group(1)
        stock_data = match.group(2)

        parts = []
        current_part = ""
        paren_count = 0

        for char in stock_data:
            if char == '(':
                paren_count += 1
            elif char == ')':
                paren_count -= 1
            elif char == ',' and paren_count == 0:
                parts.append(current_part.strip())
                current_part = ""
                continue
            current_part += char

        if current_part.strip():
            parts.append(current_part.strip())

        for part in parts:
            match = re.match(r'([A-Z]+)\(([\d\.]+),\s*([\d\.]+),\s*([\d\.]+),\s*([\d\.]+)\)', part.strip())

            if match:
                symbol = match.group(1)
                quote = float(match.group(2))
                stop_loss = float(match.group(3))
                ib_high = float(match.group(4))
                ib_low = float(match.group(5))
                if (quote - stop_loss) == 0:
                    print(f"Skipping {symbol} due to zero risk (quote: {quote}, stop_loss: {stop_loss})")
                    continue
                # print(f"Parsed {symbol}: quote={quote}, stop_loss={stop_loss}, ib_high={ib_high}, ib_low={ib_low}")
                quantity = math.floor((self.config.RISK_AMOUNT / (quote - stop_loss) / 100)) * 100
                target_price = quote + (ib_high - ib_low) - 0.02

                if symbol not in removed_symbols:
                    stocks.append({
                        'symbol': symbol,
                        'quote': quote,
                        'stop_loss': stop_loss,
                        'target_price': round(target_price, 2),
                        'quantity': quantity,
                        'risk': self.config.RISK_AMOUNT,
                        'ib_high': ib_high,
                        'ib_low': ib_low,
                        'has_position': self.get_position_state(symbol),
                        'timestamp': timestamp,
                        'created': timestamp
                    })

        return stocks

    def get_position_state(self, symbol):
        positions = self.load_positions()
        return positions.get(symbol, False)

    def update_position_state(self, symbol, has_position):
        positions = self.load_positions()
        positions[symbol] = has_position
        self.save_positions(positions)
        return positions

    # @log_time_spent_async
    async def read_file_data_async(self, removed_symbols: Dict) -> List[Dict]:
        filename = self.config.STOCK_DATA_FILE
        print(filename)
        stocks = self.load_removed_symbols()
        if not os.path.exists(filename):
            print(f"File {filename} not found. Creating sample file...")
            async with aiofiles.open(filename, 'w') as f:
                await f.write("AAPL(12.50, 10.25, 12.75, 12.25)\n")
                await f.write("TSLA(120.03, 115.50, 125.00, 118.00)\n")
            return []

        try:
            async with aiofiles.open(filename, 'r') as f:
                content = await f.read()
                lines = content.splitlines()

            tasks = []
            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if line:
                    tasks.append(self.parse_line_async(line, removed_symbols))

            results = await asyncio.gather(*tasks)

            min_timestamps = defaultdict(lambda: datetime.max)
            new_data = []

            for line_num, stocks in enumerate(results, 1):
                for stock in stocks:
                    stock['line_number'] = line_num
                    stock['has_position'] = self.get_position_state(stock['symbol'])
                new_data.extend(stocks)

            for stock in new_data:
                timestamp = datetime.strptime(stock["timestamp"], "%H:%M:%S")
                min_timestamps[stock["symbol"]] = min(min_timestamps[stock["symbol"]], timestamp)

            for stock in new_data:
                stock["created"] = min_timestamps[stock["symbol"]].strftime("%H:%M:%S")

            unique_stocks = {}
            for stock in new_data:
                unique_stocks[stock['symbol']] = stock
            new_data = list(unique_stocks.values())

            # Update with latest quotes
            async with aiohttp.ClientSession() as session:
                quote_tasks = []
                for stock in new_data:
                    quote_tasks.append(self.alpaca_service.get_last_quote_async(session, stock['symbol']))

                quotes = await asyncio.gather(*quote_tasks)

            for stock, quote_data in zip(new_data, quotes):
                if quote_data:
                    org_diff = (stock['quote'] - stock['stop_loss'])
                    min_diff = 0.004 * stock['quote']
                    quarter_of_ib_range = 0.25 * (stock['ib_high'] - stock['ib_low'])
                    diff = max(org_diff, min_diff, quarter_of_ib_range)
                    stock['quote'] = quote_data['ap']
                    stock['stop_loss'] = round(stock['quote'] - diff, 2)
                    stock['target_price'] = round(stock['quote'] + 2 * diff, 2)

                    stock['quantity'] = math.floor(
                        (Config.RISK_AMOUNT / (stock['quote'] - stock['stop_loss']) / 100)) * 100

            new_data = [stock for stock in new_data if
                        stock['quote'] <= stock['ib_high'] + (stock['ib_high'] - stock['ib_low'])]

            print(f"Updated data at {datetime.now()}: {len(new_data)} stocks loaded")
            return new_data

        except Exception as e:
            print(f"Error reading file: {e}")
            return []
