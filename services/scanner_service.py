import asyncio
import copy
import json

import talib as ta
from typing import List, Callable, Optional, Tuple
import logging
from pathlib import Path
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
from data.models import TradePosition
from data.scan_report_repository import ScanReportRepository
from services.candle_models import ZigZagSignalType, Candle
from services.candlestick_bars_service import CandleStickBarService
from services.enhanced_order_flow_analyzer import EnhancedOrderFlowAnalyzer
from services.market_correlation_analyzer import MarketCorrelationAnalyzer, RelativeStrengthSignal, CandlePattern
from services.order_execution_service import OrderExecutionService
from data.position_respository import TradePositionRepository
from data.models import TradeDirection, TradePosition
from services.daily_stats_service import DailyStatsService
from config.settings import (
    DATABASE_PATH, LAST_TRADING_DAY, TRADE_CONFIG_FILE, TICK_SIZE
)
from services.order_flow_analyzer import OrderFlowAnalyzer, SignalStrength, EntryQuality
from dataclasses import dataclass

@dataclass
class TradeConfig:
    confidence: float
    entry_quality: int
    signal_strength: int
    stop_trade: bool
    risk_reward_ratio: float
    max_position_size : int
    min_position_size: int
    risk_amount: int
    max_risk_amount: int

class ScannerService:
    def __init__(
            self,
            ticker_file_path: str,
            candlestick_service: CandleStickBarService,
            order_execution_service: OrderExecutionService
    ):
        self.ticker_file_path = Path(ticker_file_path)
        self.ticker_do_not_trade_file_path = Path("data/do_not_trade_tickers.txt")
        self.trade_config_file = Path(TRADE_CONFIG_FILE)
        self.daily_stats_service = DailyStatsService(DATABASE_PATH)
        self.trade_config: Optional[TradeConfig] = None
        self.candlestick_service = candlestick_service
        self.order_execution_service = order_execution_service
        self.position_repository = TradePositionRepository()  # Initialize the repository
        self.scan_report_repository = ScanReportRepository()
        self._repo_initialized = False
        self.logger = logging.getLogger(__name__)
        self.is_running = False
        self.logger.info(f"ScannerService initialized with ticker file: {ticker_file_path}")

    async def initialize(self):
        """Initialize the repository connections"""
        if not self._repo_initialized:
            await self.position_repository.initialize()
            await self.scan_report_repository.initialize()  # Add this line
            self._repo_initialized = True
            self.logger.info("ScannerService repositories initialized")
        self.daily_stats_service.load_stats_for_date(LAST_TRADING_DAY)

    async def close(self):
        """Close repository connections"""
        if self._repo_initialized:
            await self.position_repository.close()
            await self.scan_report_repository.close()  # Add this line
            self._repo_initialized = False
            self.logger.info("ScannerService repositories closed")
    def load_tickers(self) -> List[str]:
        """Load tickers from text file, one ticker per line"""
        self.logger.debug(f"Loading tickers from {self.ticker_file_path}")
        try:
            with open(self.ticker_file_path, 'r') as file:
                tickers = [line.strip().upper() for line in file if line.strip()]
            with open(self.trade_config_file, 'r') as config_file:
                config_data = json.load(config_file)
                self.trade_config = TradeConfig(**config_data)
            self.logger.info(f"Loaded trade config from {self.trade_config_file}")
            self.logger.info(f"Loaded {len(tickers)} tickers from {self.ticker_file_path}")
            return tickers
        except FileNotFoundError:
            self.logger.error(f"Ticker file not found: {self.ticker_file_path}")
            return []
        except Exception as e:
            self.logger.error(f"Error loading tickers: {e}")
            return []

    def load_do_not_trade_tickers(self) -> List[str]:
        """Load tickers from text file, one ticker per line"""
        self.logger.debug(f"Loading tickers from {self.ticker_file_path}")
        try:
            with open(self.ticker_do_not_trade_file_path, 'r') as file:
                tickers = [line.strip().upper() for line in file if line.strip()]

            return tickers
        except FileNotFoundError:
            self.logger.error(f"Ticker file not found: {self.ticker_do_not_trade_file_path}")
            return []
        except Exception as e:
            self.logger.error(f"Error loading tickers: {e}")
            return []

    def is_price_extended(self, candle):
        """
        Simple boolean check if price is extended from VWAP

        Returns True if price is more than threshold_percent away from VWAP
        """
        # threshold_percent = 2.2
        if not candle.vwap or candle.vwap == 0:
            return False

        if candle.vwap > candle.close - candle.atr:
            return False
        # extension_percent = abs((candle.close - candle.vwap) / candle.vwap) * 100
        # return extension_percent > threshold_percent
        return True

    async def check_entry_conditions(self, ticker: str, candles_15min, candles_5min, spy_candles_15min, report_bag: dict = None) -> bool:
        """Check if entry conditions are met for a ticker"""
        if report_bag is None:
            report_bag = {
                "ticker": ticker,
                "timestamp": datetime.now().isoformat()
            }

        if not candles_15min or len(candles_15min) < 2:
            self.logger.debug(f"{ticker}: Insufficient candles ({len(candles_15min) if candles_15min else 0})")
            return False
        current_candle = candles_15min[-1]
        if current_candle.vwap_upper is None:
            current_candle.vwap_upper =  current_candle.vwap
            current_candle.vwap_lower = current_candle.vwap
        prev_bar = candles_15min[-2]
        num_day_bars = 0
        spy_current_candle = spy_candles_15min[-1]
        if spy_current_candle.vwap_upper is None:
            spy_current_candle.vwap_upper =  spy_current_candle.vwap
            spy_current_candle.vwap_lower = spy_current_candle.vwap
        # Add comprehensive current candle data to report bag
        report_bag.update({
            "entry_candle": {
                "timestamp": current_candle.timestamp.isoformat(),
                "open": round(current_candle.open, 2),
                "high": round(current_candle.high, 2),
                "low": round(current_candle.low, 2),
                "close": round(current_candle.close, 2),
                "volume": current_candle.volume,
                "vwap": round(current_candle.vwap, 2) if current_candle.vwap else None,
                "vwap_slope": round(current_candle.vwap_slope, 4) if current_candle.vwap_slope else None,
                "ema8": round(current_candle.ema8, 2) if current_candle.ema8 else None,
                "ema20": round(current_candle.ema20, 2) if current_candle.ema20 else None,
                "ema39": round(current_candle.ema39, 2) if current_candle.ema39 else None,
                "atr": round(current_candle.atr, 4) if current_candle.atr else None,
                "supertrend": current_candle.supertrend,
                "tsl": round(current_candle.tsl, 2) if current_candle.tsl else None,
                # Computed properties
                "body_size": round(current_candle.body_size, 2),
                "range": round(current_candle.range_size, 2),
                "is_bull_bar": current_candle.is_bull_bar,
                "is_strong_bull_bar": current_candle.is_strong_bull_bar,
                "is_bear_bar": current_candle.is_bear_bar,
                "is_strong_bear_bar": current_candle.is_strong_bear_bar,
                "is_green": current_candle.is_green,
                "is_red": current_candle.is_red,
                "is_upper_wick_long": current_candle.is_upper_wick_long,
                "length_in_percentage_to_open": round(current_candle.length_in_percentage_to_open, 2),
                # ========= Order-flow proxies (OHLCV-only) =========
                # CLV in [-1,1]; delta_proxy = CLV * volume (Chaikin-style)
                "CLV": round(getattr(current_candle, 'clv', 0), ),
                "delta_proxy": round(getattr(current_candle, 'delta_proxy', 0), 0),
                # ========= Session context (for "early in session" checks) =========
                "cum_delta": round(getattr(current_candle, 'cum_delta_session', 0), 0),
                "vol_mean_session": round(getattr(current_candle, 'vol_mean_session', 0), 0),
                "vol_std_session": round(getattr(current_candle, 'vol_std_session', 0), 0),
                "vol_z_session": round(getattr(current_candle, 'vol_z_session', 0), 1),
                "Range_vs_ATR": round(getattr(current_candle, 'range_vs_atr', 0), 1),
                "atr_percent_of_price": round(getattr(current_candle, 'atr_percent_of_price', 0), 2),
                "body_frac": round(getattr(current_candle, 'body_frac', 0), 2),
                "buying_pressure": round(getattr(current_candle, 'buying_pressure', 0), 2)

            },
            # ZigZag signal data (if present)
            "zsignal": {
                "present": current_candle.zSignal is not None,
                "signal_type": current_candle.zSignal.signal_type.value if current_candle.zSignal else None,
                "uptrend": current_candle.zSignal.uptrend if current_candle.zSignal else None,
                "price": round(current_candle.zSignal.price, 2) if current_candle.zSignal else None,
                "resistance": round(current_candle.zSignal.resistance,
                                    2) if current_candle.zSignal and current_candle.zSignal.resistance else None,
                "support": round(current_candle.zSignal.support,
                                 2) if current_candle.zSignal and current_candle.zSignal.support else None,
                "timestamp": current_candle.zSignal.timestamp.isoformat() if current_candle.zSignal else None
            }
        })

        simulator = MarketCorrelationAnalyzer(
            component_weights={
                'vwap': 0.20,
                'supertrend': 0.20,
                'momentum': 0.15,
                'volume': 0.2,
                'candlestick': 0.2,
                'zones': 0.05
            }
        )
        entry_signal_on_correleation, high_confidence_entry, corr_signal, vwap_relative_strength = await simulator.check_entry_conditions(
            ticker=ticker,
            candles_15min=candles_15min,  # List of Candle objects
            spy_candles_15min=spy_candles_15min,  # List of Candle objects
            report_bag=report_bag
        )


        zsignal_found = False
        higher_high_check = False
        super_trend = False
        adx_signal = False
        if (current_candle.zSignal is not None and current_candle.zSignal.signal_type == ZigZagSignalType.BOTTOM) or current_candle.is_strong_bull_bar:
            zsignal_found = True
            highs = np.array([c.high for c in candles_15min], dtype=float)
            lows = np.array([c.low for c in candles_15min], dtype=float)
            closes = np.array([c.close for c in candles_15min], dtype=float)
            # Compute ADX and DI values (default period = 14)
            adx = ta.ADX(highs, lows, closes, timeperiod=7)
            # plus_di = ta.PLUS_DI(highs, lows, closes, timeperiod=7)
            # minus_di = ta.MINUS_DI(highs, lows, closes, timeperiod=7)
            adx_signal = adx[-1] > 23

            report_bag.update({
                "adx_value": adx[-1],
                # "plus_di": plus_di[-1],
                # "minus_di": minus_di[-1],
                "adx_signal": adx_signal
            })
            super_trend = current_candle.supertrend
            # self.logger.debug(f"{ticker}: SuperTrend is bullish lowest: {supertrend_df['Final_Lowerband'].iloc[-1]:.2f} highest: {supertrend_df['Final_Uperband'].iloc[-1]:.2f}")
            # self.logger.debug(f"{ticker}: Candle SuperTrend : {current_candle.supertrend} TSL: {current_candle.tsl}")
            support_level, is_broken, support_candle_index = self.find_last_support_and_check_broken(candles_15min, 26 + num_day_bars)

            if support_level is not None and not is_broken:
                # Replace the problematic line in check_entry_conditions with:
                if (
                        current_candle.zSignal is not None
                        and current_candle.zSignal.support is not None
                        and support_level is not None
                        and current_candle.zSignal.support > support_level
                ):
                    higher_high_check = True

            self.logger.info(f"{ticker}: ZigZag bottom signal detected")



        # if num_day_bars < 3:
        #     self.logger.debug(f"{ticker}: Not enough 15-min bars today ({num_day_bars})")
        #     return False



        prev_prev_bar = candles_15min[-3] if len(candles_15min) >= 3 else None
        all_conditions_met = True
        conditions_bag = []


        if super_trend != 1:
            conditions_bag.append(f"FAIL: SuperTrend not bullish")
            all_conditions_met = False
        if adx_signal != True:
            conditions_bag.append(f"FAIL:: ADX signal not bullish")
            all_conditions_met = False
        if vwap_relative_strength < 0:
            conditions_bag.append(f"FAIL:: Market correlation analyzer conditions not met")
            all_conditions_met = False

        # # Find 5-min candles in the next 14 minutes
        # candle_end_time = current_candle.timestamp + timedelta(minutes=14)
        # future_5min_candles = [
        #     candle for candle in candles_5min
        #     if current_candle.timestamp <= candle.timestamp <= candle_end_time
        # ]


        # Log details of found candles
        # for candle in future_5min_candles:
        #     self.logger.debug(f"  5-min candle at {candle.timestamp}: O:{candle.open}, C:{candle.close}, "
        #                  f"Bull: {candle.is_bull_bar}")

        # last_two_bulls = future_5min_candles[-2].is_bull_bar and future_5min_candles[-1].is_bull_bar
        #
        # if not last_two_bulls:
        #     conditions_bag.append(f"FAIL:: Last two 5-min candles not bullish")
        #     # all_conditions_met = False

        daily_stats = self.daily_stats_service.get_day_stats(LAST_TRADING_DAY, ticker)

        if daily_stats:
            report_bag.update({
                "daily_stats": {
                    "date": daily_stats.date,
                    "open": round(daily_stats.open, 2),
                    "high": round(daily_stats.high, 2),
                    "low": round(daily_stats.low, 2),
                    "close": round(daily_stats.close, 2),
                    "volume": daily_stats.volume,
                    "vwap": round(daily_stats.vwap, 2) if daily_stats.vwap else None,
                    "session_high": round(daily_stats.session_high, 2) if daily_stats.session_high else None,
                    "session_low": round(daily_stats.session_low, 2) if daily_stats.session_low else None,
                    "poc": round(daily_stats.poc, 2) if daily_stats.poc else None
                }
            })

        is_sitting_on_vwap = current_candle.is_sitting_on_support(current_candle.vwap)
        is_sitting_on_ema20 = current_candle.is_sitting_on_support(current_candle.ema20)
        is_sitting_on_ema39 = current_candle.is_sitting_on_support(current_candle.ema39)
        is_sitting_on_day_open = daily_stats and current_candle.is_sitting_on_support(daily_stats.open)
        is_sitting_on_ib_high = daily_stats and current_candle.is_sitting_on_support(daily_stats.session_high)
        is_sitting_on_ypoc = daily_stats and current_candle.is_sitting_on_support(daily_stats.poc)
        is_sitting_on_yhigh = daily_stats and current_candle.is_sitting_on_support(daily_stats.high)
        is_sitting_on_ysession_high = daily_stats and current_candle.is_sitting_on_support(daily_stats.session_high)
        is_sitting_on_ysession_low = daily_stats and current_candle.is_sitting_on_support(daily_stats.session_low)

        is_on_support = (is_sitting_on_vwap or is_sitting_on_ema20 or is_sitting_on_ema39 or is_sitting_on_day_open or is_sitting_on_yhigh or is_sitting_on_ib_high)
        report_bag.update({
            "a_sitting_on": {
                "vwap": is_sitting_on_vwap,
                "ema20": is_sitting_on_ema20,
                "ema39": is_sitting_on_ema39,
                "day_open": is_sitting_on_day_open,
                "ib_high": is_sitting_on_ib_high,
                "ypoc": is_sitting_on_ypoc,
                "yhigh": is_sitting_on_yhigh,
                "ysession_high": is_sitting_on_ysession_high,
                "ysession_low": is_sitting_on_ysession_low
            }
        })


        if current_candle.vwap_slope is not None and prev_bar.vwap_slope is not None:
            if current_candle.vwap_slope <= 0 and current_candle.vwap_slope <= prev_bar.vwap_slope:
                if current_candle.close < current_candle.vwap:
                    if current_candle.volume < 3 * prev_bar.volume:
                        conditions_bag.append(f"FAIL: Failed VWAP slope/volume check")
                        all_conditions_met = False

        if prev_bar.is_red and not prev_bar.is_weak_bear_bar and is_on_support == False:
            if current_candle.body_size < 2.25* prev_bar.body_size:
                conditions_bag.append(f"FAIL: Current bar body size insufficient compared to previous red bar")
                all_conditions_met = False
            elif daily_stats and current_candle.close < daily_stats.session_high and current_candle.volume < 1.1 *prev_bar.volume:
                conditions_bag.append(f"FAIL: Current close below session high after red bar")
                all_conditions_met = False

        # if not (abs(prev_bar.close - prev_bar.open) > (prev_bar.high - prev_bar.low) * 0.1):
        #     conditions_bag.append(f"FAIL: Previous bar body too small")
        #     all_conditions_met = False

        if not current_candle.is_bull_bar:
            conditions_bag.append(f"FAIL: Current candle is not bull bar")
            all_conditions_met = False

        if current_candle.is_upper_wick_long:
            conditions_bag.append(f"FAIL: Current candle has long upper wick")
            all_conditions_met = False

        # if abs(current_candle.ema20 - current_candle.ema39) < 0.01 and current_candle.close < current_candle.ema20:
        #     conditions_bag.append(f"FAIL: EMA20 and EMA39 too close")
        #     all_conditions_met = False

        if current_candle.close <= current_candle.ema39:
            conditions_bag.append(f"FAIL: Close below EMA39")
            all_conditions_met = False

        if current_candle.ema20 < current_candle.ema39 and current_candle.close <= current_candle.ema39:
            conditions_bag.append(f"FAIL: EMA20 below EMA39")
            all_conditions_met = False

        if daily_stats and current_candle.close < (daily_stats.session_low if daily_stats.poc > daily_stats.session_low + 1.1 * current_candle.atr else daily_stats.poc):
            conditions_bag.append(f"FAIL: Close below yesterday POC")
            all_conditions_met = False

        if current_candle.close <= current_candle.vwap:
            conditions_bag.append(f"FAIL: Close below max(EMA39, VWAP)")
            all_conditions_met = False


        if current_candle.range_size < 0.1:
            conditions_bag.append(f"FAIL: Range size too small ({current_candle.range_size})")
            all_conditions_met = False

        today = current_candle.timestamp.date()
        day_open = None
        ib_high = None
        ib_close = None
        ib_low = None
        is_first_bar_weak_bear = False
        first_bar_z_top = False
        market_open_time = time(13, 30)
        ib_end_time = time(13, 45)

        # self.logger.debug(f"{ticker}: Calculating day open and initial balance for {today}")

        cumulative_volume = 0
        low_of_the_day = None
        for candle in candles_15min:
            candle_date = candle.timestamp.date()
            candle_time = candle.timestamp.time()

            if candle_date == today:
                if day_open is None:# works only for 15min candles
                    day_open = candle.open
                    ib_high = candle.high
                    ib_low = candle.low
                    ib_close = candle.close
                    is_first_bar_weak_bear = candle.is_bear_bar == False
                    first_bar_z_top = (candle.zSignal is not None and candle.zSignal.signal_type == ZigZagSignalType.TOP)
                    # self.logger.debug(f"{ticker}: Day open: {day_open}, Initial IB high: {ib_high}")
                cumulative_volume += candle.volume
                num_day_bars += 1
                if low_of_the_day is None or candle.low < low_of_the_day:
                    low_of_the_day = candle.low
        is_gap_down = daily_stats and (day_open < daily_stats.close) and (
                    abs(daily_stats.close - day_open) / daily_stats.close > 0.01)
        is_gap_up = daily_stats and (day_open > daily_stats.close) and (
                    abs(day_open - daily_stats.close) / daily_stats.close > 0.02)

        # Add day metrics to report bag
        report_bag.update({
            "day_open": day_open,
            "ib_high": ib_high,
            "ib_low": ib_low,
            "ib_close": ib_close
        })
        last_z_top = None
        # Find the highest price and its timestamp (excluding current candle)
        high_of_day = None
        # Find the highest close and its timestamp (excluding current candle)
        high_close_of_day = None
        for candle in candles_15min[:-1]:  # Exclude the current candle (last one)
            candle_date = candle.timestamp.date()

            if candle_date == today:

                if high_of_day is None or candle.high > high_of_day:
                    high_of_day = candle.high

                if high_close_of_day is None or max(candle.close, candle.open) > high_close_of_day:
                    high_close_of_day = max(candle.close, candle.open)

                if candle.zSignal is not None and candle.zSignal.signal_type == ZigZagSignalType.TOP:
                    last_z_top = copy.deepcopy(candle)

                if last_z_top is not None and candle.close > last_z_top.open:
                    last_z_top = None

        is_double_top = False
        if last_z_top is not None:
            resist_low = high_close_of_day
            if current_candle.high >= resist_low and current_candle.close < resist_low:
                conditions_bag.append(
                    f"WARN: Double top Scenario - ${current_candle.high} vs resistance ${resist_low})")
                is_double_top = True

        current_time = datetime.now().time()
        morning_cutoff_time = time(6, 50)

        if cumulative_volume < num_day_bars * 75000 and current_time < morning_cutoff_time:
            conditions_bag.append(f"FAIL: Cumulative volume too low ({cumulative_volume} vs {num_day_bars * 75000})")
            all_conditions_met = False
        if daily_stats and current_candle.close < daily_stats.session_high and current_time < morning_cutoff_time:
            conditions_bag.append(f"FAIL: Close below session high in the morning cut off period")
            all_conditions_met = False

        if cumulative_volume < num_day_bars * 25000:
            conditions_bag.append(f"FAIL: Cumulative volume too low ({cumulative_volume} vs {num_day_bars * 25000})")
            all_conditions_met = False

        # Optional: Compare current candle with day high
        # if high_of_day and current_candle.high >= high_of_day:
        #     self.logger.debug(f"{ticker}: Current candle makes new day high - ${current_candle.high} vs previous ${high_of_day}")
        #     all_conditions_met = False
        # if high_of_day and current_candle.high >= high_close_of_day:
        #     self.logger.debug(f"{ticker}: Current candle makes new day high - ${current_candle.high} vs previous ${high_close_of_day}")
        #     all_conditions_met = False

        # if round(current_candle.close,2) < day_open + 0.02:
        #     if higher_high_check == False:
        #         conditions_bag.append(f"FAIL: Close less than day open ({current_candle.close} vs {day_open + 0.02})")
        #         all_conditions_met = False
        of_analysis_result = None
        # ofa = OrderFlowAnalyzer()
        ofa = EnhancedOrderFlowAnalyzer()
        of_analysis_result = ofa.analyze_order_flow_pattern(candles_15min)

        trend_slope0 = ofa.get_trend_slope(candles_15min[-min(6, num_day_bars):])
        # Calculate the comprehensive trade score
        trade_score = ofa.calculate_trade_score(candles_15min, of_analysis_result)

        if trade_score.primary_direction != "long":
            conditions_bag.append(f"FAIL: Trade score not bullish ({trade_score.primary_direction})")
            all_conditions_met = False
        if trade_score.signal_strength.value <  self.trade_config.signal_strength:
            conditions_bag.append(f"FAIL: Trade score signal strength insufficient ({str(trade_score.signal_strength)})")
            all_conditions_met = False
        if trade_score.entry_quality.value < self.trade_config.entry_quality:
            conditions_bag.append(f"FAIL: Trade score entry quality poor ({str(trade_score.entry_quality)})")
            all_conditions_met = False
        if trade_score.confidence < self.trade_config.confidence:
            conditions_bag.append(f"FAIL: Trade score confidence too low ({trade_score.confidence})")
            all_conditions_met = False
        if trade_score.entry_quality_score < 50:
            conditions_bag.append(f"FAIL: Trade score entry quality score too low ({trade_score.entry_quality_score})")
            all_conditions_met = False

        if num_day_bars > 2 and current_candle.vwap < (ib_high + ib_low )/2 and current_candle.close < current_candle.vwap_upper:
            conditions_bag.append(f"FAIL: VWAP below IB Mid and close below VWAP upper band")
            all_conditions_met = False


        outside_of_zone = False

        strong_signal = corr_signal in [RelativeStrengthSignal.BEST,
                                        RelativeStrengthSignal.BETTER] and high_confidence_entry == True and trade_score.entry_quality in [
                            EntryQuality.GOOD, EntryQuality.EXCELLENT]
        is_5pct_body_above = max(0, max(current_candle.open, current_candle.close) - max(
            min(current_candle.open, current_candle.close),
            current_candle.ema20 + 2.23 * current_candle.atr)) >= 0.05 * current_candle.body_size

        long_candle_outside_atr = current_candle.high + (
                    current_candle.atr * 0.05) >= current_candle.ema20 + 2.23 * current_candle.atr and current_candle.close >= current_candle.ema20 + 2.23 * current_candle.atr
        if is_5pct_body_above == True:
            outside_of_zone = True
        elif long_candle_outside_atr and strong_signal == False:
            # conditions_bag.append(f"FAIL:: Outside of Entry Zone"
            outside_of_zone = True
            # all_conditions_met = False


        ib1 = ib_high + (ib_high - ib_low)
        proximity_threshold = round(0.2 * current_candle.atr, 2)
        is_near_ib1 = abs(current_candle.close - ib1) <= proximity_threshold
        if current_candle.close < ib1 and is_near_ib1:
            conditions_bag.append(f"FAIL: Price action below IB1")
            all_conditions_met = False

        projected_day_high =  max(low_of_the_day + 1.45 * daily_stats.atr, low_of_the_day + 2 * (ib_high - ib_low) + current_candle.atr)
        excellent_signal = corr_signal in [RelativeStrengthSignal.BEST,
                                           RelativeStrengthSignal.BETTER] and trade_score.entry_quality == EntryQuality.EXCELLENT and (
                                   trade_score.signal_strength == SignalStrength.STRONG or high_confidence_entry == True or trade_score.confidence > 70)
        if excellent_signal and current_time < morning_cutoff_time:
            excellent_signal = False
        if daily_stats and current_candle.close > low_of_the_day + 0.4 * (projected_day_high - low_of_the_day):
            if excellent_signal == False:
                conditions_bag.append(f"FAIL: Close above 40% of projected day range")
                all_conditions_met = False
            else:
                if daily_stats and current_candle.close > low_of_the_day + 0.5 * (projected_day_high - low_of_the_day):
                    all_conditions_met = False

        # atr_ma = 0
        # atr_ma_period = 25
        # atr_values = [candle.atr for candle in candles_15min if candle.atr is not None]
        # if len(atr_values) >= atr_ma_period:
        #     atr_ma = np.mean(atr_values[-atr_ma_period:])
        # else:
        #     atr_ma = np.mean(atr_values) if atr_values else 0

        # if current_candle.atr < atr_ma:
        #     conditions_bag.append(f"FAIL: ATR below {atr_ma_period}-bar average")
        #     all_conditions_met = False
            # Add conditions summary to report bag
        relative_strength = False
        if vwap_relative_strength > 0.15:
            relative_strength = True
            # conditions_bag.append(f"{ticker}: SPY bullish conditions not met")
            # all_conditions_met = False
        if spy_current_candle.close < spy_current_candle.vwap and excellent_signal == False and current_time > morning_cutoff_time :
            conditions_bag.append(f"FAIL: SPY conditions not met for low confidence entry")
            all_conditions_met = False
        if spy_current_candle.close < spy_current_candle.vwap and daily_stats.rsi > 70 and current_time > morning_cutoff_time:
            conditions_bag.append(f"FAIL: SPY conditions not met for overbought condition")
            all_conditions_met = False

        if spy_current_candle.close < spy_current_candle.vwap and long_candle_outside_atr:
            conditions_bag.append(f"FAIL: SPY conditions not met for long candle outside ATR")
            all_conditions_met = False

        report_bag.update({
            "a_conditions_failed": conditions_bag,
            "all_conditions_met": all_conditions_met,
            "a_outside_of_zone": outside_of_zone,
            "a_relative_strength": relative_strength,
            "a_trend_slope": round(trend_slope0, 4) if trend_slope0 else None,
            "of_analysis_result": of_analysis_result.to_dict() if of_analysis_result else None,
            "recom": trade_score.to_dict() if trade_score else None
        })

        if all_conditions_met == False:
            if zsignal_found:
                self.logger.info(f"{ticker}: One or more conditions not met")
            return False
        else:
            if zsignal_found:
                # of_analysis_result = ofa.analyze_order_flow_pattern(candles_15min)
                self.logger.info(f"{ticker}: All conditions met")

        # VWAP range check (20% threshold)
        vwap_check = self.range_check(current_candle.open, current_candle.vwap, current_candle.close, above_mid_threshold= 20, below_mid_threshold=20)
        vwap_upper_check = self.range_check(current_candle.open, current_candle.vwap_upper, current_candle.close, above_mid_threshold=20, below_mid_threshold=5)

        # VWAP liberal check (0% threshold)
        vwap_check_liberal = self.range_check(current_candle.low, current_candle.vwap, current_candle.close, above_mid_threshold= 25, below_mid_threshold=0) and current_candle.is_strong_bull_bar

        # Previous bar VWAP check with strong bull bar condition
        prev_vwap_range = self.range_check(prev_bar.open, prev_bar.vwap, prev_bar.close, above_mid_threshold= 20, below_mid_threshold=20)
        previous_vwap_check = prev_vwap_range and current_candle.is_strong_bull_bar and prev_bar.is_upper_wick_long == False

        # EMA20 range check
        ema20_check = self.range_check(current_candle.open, current_candle.ema20, current_candle.close, above_mid_threshold= 20, below_mid_threshold=20)

        # EMA39 range check
        ema39_check = self.range_check(current_candle.open, current_candle.ema39, current_candle.close, above_mid_threshold= 20, below_mid_threshold=20)

        # EMA39 liberal check
        ema39_check_liberal = self.range_check(current_candle.low, current_candle.ema39, current_candle.close, above_mid_threshold= 20, below_mid_threshold=20)

        # Day open range check
        open_check = self.range_check(current_candle.open, day_open, current_candle.close, above_mid_threshold= 20, below_mid_threshold=0)

        # Initial balance high check with volume condition
        ib_range_check = self.range_check(current_candle.open, ib_high, current_candle.close, above_mid_threshold= 20, below_mid_threshold=20)
        volume_condition = current_candle.volume > 1.5 * prev_bar.volume
        ib_high_check = ib_range_check and volume_condition and prev_bar.is_green

        # VWAP/EMA8 crossover check
        ema8_above_vwap = current_candle.ema8 >= current_candle.vwap
        prev_ema8_below_vwap = prev_bar.ema8 < prev_bar.vwap
        vwap_above_ema20 = current_candle.vwap > current_candle.ema20
        vwap_ema8_cross = ema8_above_vwap and prev_ema8_below_vwap and vwap_above_ema20

        # Stop loss check
        # calculated_stop = self.stop_loss_check_long(current_candle.close)
        # stop_loss_check = calculated_stop <= current_candle.low

        # Position sizing calculation
        threshold = 0.01
        risk_amount = self.trade_config.risk_amount
        if excellent_signal:
            risk_amount = self.trade_config.risk_amount * 1.1

        pos_size = self.calculate_position_sizing(current_candle, current_candle.close, current_candle.low - 1 * TICK_SIZE, risk_amount)
        pos_size_check = pos_size >= self.trade_config.min_position_size
        if not pos_size_check:
            pos_size = self.calculate_position_sizing(current_candle, current_candle.close,
                                                      min(candles_5min[-1].low, candles_5min[-2].low) - 1 * TICK_SIZE, risk_amount)
            pos_size_check = pos_size >= self.trade_config.min_position_size
        yhod_rejection = daily_stats and daily_stats.high >= current_candle.close - threshold and daily_stats.high <= current_candle.high + threshold
        ypoc_rejection = daily_stats and daily_stats.poc >= current_candle.close - threshold and daily_stats.poc <= current_candle.high + threshold
        yvah_rejection = daily_stats and daily_stats.session_high >= current_candle.close - threshold and daily_stats.session_high <= current_candle.high + threshold
        vwap_upper_rejection = current_candle.vwap_upper >= current_candle.close - threshold and current_candle.vwap_upper <= current_candle.high + threshold
        yhod_check = daily_stats and self. range_check(current_candle.open, daily_stats.high, current_candle.close, above_mid_threshold= 20, below_mid_threshold=20)

        # Add range check results to report bag
        report_bag.update({
            "range_checks": {
                "vwap_check": vwap_check,
                "vwap_check_liberal": vwap_check_liberal,
                "previous_vwap_check": previous_vwap_check,
                "ema20_check": ema20_check,
                "ema39_check": ema39_check,
                # "stop_loss_check": stop_loss_check,

                "calculated_position_size": pos_size,
                # "calculated_stop_loss": round(calculated_stop, 2),
                "open_check": open_check,
                "ib_high_check": ib_high_check,
                "vwap_ema8_cross": vwap_ema8_cross,
                "yhod_check": yhod_check,
                "yhod_rejection": yhod_rejection,
                "ypoc_rejection": ypoc_rejection,
                "yvah_rejection": yvah_rejection,
                # "of_analysis_result": of_analysis_result.to_dict()
            }
        })

        # Higher High: {higher_high_check},
        # liberal_range = ib_high + ((ib_high - ib_low))
        # if current_time < time(16, 40) and excellent_signal:
        #     liberal_range = ib_high + 2*((ib_high - ib_low))
        # if current_time > time(18, 35):
        #     liberal_range = ib_high + 0.5 * ((ib_high - ib_low))
        ib1 = ib_high + (ib_high - ib_low)
        liberal_range = low_of_the_day + 2 * ((ib_high - ib_low)) + current_candle.atr
        ib1_check = self.range_check(current_candle.open, ib1, current_candle.close, above_mid_threshold=20, below_mid_threshold=0)
        # if current_candle.is_strong_bull_bar and current_candle.close > current_candle.vwap_upper and ib1_check:
        #     liberal_range = liberal_range + current_candle.atr
        strong_open_signal = current_candle.is_strong_bull_bar and open_check and current_candle.close < liberal_range
        strong_vwap_signal = current_candle.is_strong_bull_bar and vwap_check and current_candle.close < liberal_range
        strong_vwap_upper_signal = current_candle.is_strong_bull_bar and vwap_upper_check and current_candle.close < liberal_range
        strong_ib_signal = current_candle.is_strong_bull_bar and ib_high_check and current_candle.close < liberal_range
        strong_ib_1_signal = current_candle.is_strong_bull_bar and ib1_check and current_candle.close < liberal_range
        strong_yhod_signal = current_candle.is_strong_bull_bar and yhod_check and current_candle.close < liberal_range
        strong_ema39_signal = current_candle.is_strong_bull_bar and ema39_check and current_candle.close < liberal_range
        super_trend_breakout = current_candle.is_strong_bull_bar and current_candle.supertrend == 1 and prev_bar.supertrend == -1 and current_candle.close < liberal_range
        strong_vwap_liberal_prev_inside_bar_signal = (current_candle.is_bull_bar and vwap_check_liberal
                                                      and prev_bar.is_inside_bar(prev_prev_bar)
                                                      and prev_bar.is_green
                                                      and current_candle.close < liberal_range)
        strong_bullish = False
        if trade_score.candlestick_context and trade_score.candlestick_context.pattern_strength == CandlePattern.STRONG_BULLISH and trade_score.candlestick_context.with_volume:
            strong_bullish = True
        signal_found = ((current_candle.is_strong_bull_bar and is_on_support and current_candle.close < liberal_range)
                        or strong_vwap_liberal_prev_inside_bar_signal or strong_vwap_signal or strong_ib_signal or strong_ib_1_signal
                        or strong_yhod_signal or strong_ema39_signal or super_trend_breakout or strong_open_signal or strong_vwap_upper_signal)
        z_signal_found = (
                current_candle.zSignal is not None and current_candle.zSignal.signal_type == ZigZagSignalType.BOTTOM
                and current_candle.close < liberal_range
                and (current_candle.is_z_bull_bar or high_confidence_entry
                     or (trade_score.entry_quality == EntryQuality.EXCELLENT and trade_score.confidence > 80)
                     or (trade_score.entry_quality == EntryQuality.EXCELLENT and trade_score.confidence > 75 and strong_bullish)
                     ))

        # Add final signal analysis to report bag
        report_bag.update({
            "signals": {
                "liberal_range": (f"liberal_range - {current_candle.close} < {liberal_range}"),
                "prev_bar_is_bull": prev_bar.is_bull_bar if prev_bar else False,
                "prev_bar_is_green": prev_bar.is_green if prev_bar else False,
                "strong_vwap_liberal_prev_inside_bar_signal":strong_vwap_liberal_prev_inside_bar_signal,
                "strong_vwap_signal": strong_vwap_signal,
                "IB Positive": ((ib_close > day_open) or ( ib_close < day_open and is_first_bar_weak_bear ))
            }
        })

        if current_candle.close > ib_high or (strong_bullish and current_candle.close > ib_close):
            first_bar_z_top = False
            is_first_bar_weak_bear = True
        oz_cutoff_time = time(7, 16)
        if current_time < oz_cutoff_time :
            if outside_of_zone == True and current_candle.is_super_strong_bull_bar and self.is_price_extended(current_candle) == False :
                threshold = current_candle.ema20 + 2.23 * current_candle.atr
                body = abs(current_candle.close - current_candle.open)
                outside = max(0, current_candle.close - threshold)
                if body > 0 and (outside / body) < 0.1:
                   # 5% of body is outside the threshold
                    outside_of_zone = False
        if outside_of_zone == True and current_candle.range_vs_atr < 1.2:
            outside_of_zone = False
        entry_signal_found = ((signal_found or z_signal_found)
                              and is_double_top == False
                              and not yhod_rejection
                              and not ypoc_rejection
                              and not yvah_rejection
                              and not vwap_upper_rejection
                              and first_bar_z_top == False and outside_of_zone == False
                              and ((ib_close >= day_open) or ( ib_close < day_open and is_first_bar_weak_bear )))

        report_bag.update({
            "a_signal_found": (signal_found and (prev_bar.is_green or prev_bar.is_weak_bear_bar)),
            "a_entry_signal_found": entry_signal_found,
            "a_pos_size_check": pos_size_check,
            "a_z_signal_found": z_signal_found,
            "is_double_top": is_double_top
        })
        report_bag.update({
            "entry_signal_found": {
                "signal_found": signal_found,
                "z_signal_found": z_signal_found,
                "yhod_rejection": yhod_rejection,
                "ypoc_rejection": ypoc_rejection,
                "is_green": current_candle.is_green,
                "is_red": current_candle.is_red,
                "is_first_bar_weak_bear": is_first_bar_weak_bear
            }
        })
        if entry_signal_found:

            # if current_time < cutoff_time:
            #     return False

            if self.trade_config and self.trade_config.stop_trade:
                if pos_size_check:
                    report_bag.update({
                        "a_possible_trade": f"Possible Trade - Trade execution is currently disabled via config.",
                    })
                return False

            if (pos_size_check):
                # self.logger.info(f"Entry signal generated for {ticker} at {current_candle.timestamp} @ ${current_candle.close}")
                return True


        return False

    def stop_loss_check_long(self, price: float) -> float:
        """
        Calculate stop-loss for a given stock price.

        Piecewise model:
          - From 10 to 30: stop $ rises linearly from $0.30 (3% at 10) to $0.46
          - From 30 to 100: stop $ flattens and asymptotically approaches $0.50

        Returns:
          (stop_loss_percent, stop_loss_dollars)
        """
        # if price <= 30:
        #     stop_amt = 0.008 * price + 0.22  # linear segment
        # else:
        #     k = 0.03
        #     stop_amt = 0.5 - 0.04 * math.exp(-k * (price - 30))  # exponential flattening
        #
        if price <= 20:
            stop_amt = 0.42  # linear segment
        elif 20 < price <= 40:
            stop_amt = 0.52
        else:
            stop_amt = 0.6

        stop_pct = (stop_amt / price) * 100
        desired_stop_loss = price - stop_amt
        return  desired_stop_loss

    def find_last_support_and_check_broken(self, candles: List[Candle], lookback:int) -> Tuple[Optional[float], bool, Optional[int]]:
        """
        Finds the last support level and checks if it's broken.

        Args:
            candles: List of Candle objects, with latest candle at the end

        Returns:
            Tuple containing:
            - support_level: The support price level (None if not found)
            - is_broken: True if support is broken, False otherwise
            - support_candle_index: Index of the candle where support was found (None if not found)
        """
        if len(candles) < 2:
            return None, False, None

        # Start from second-to-last candle (ignoring the latest one)
        # and go back up to 20 candles
        start_index = len(candles) - 2
        end_index = max(0, len(candles) - lookback)  # Go back up to 20 candles

        support_level = None
        support_candle_index = None

        # Traverse backwards to find the last support
        for i in range(start_index, end_index - 1, -1):
            candle = candles[i]

            # Check if this candle has a ZigZag signal
            if (candle.zSignal and
                    candle.zSignal.signal_type == ZigZagSignalType.BOTTOM and
                    candle.zSignal.support is not None):
                support_level = candle.zSignal.support
                support_candle_index = i
                break

        # If no support found, return None
        if support_level is None:
            return None, False, None

        # Check if support is broken
        # Look at all candles after the support candle
        is_broken = False
        for i in range(support_candle_index + 1, len(candles)):
            if candles[i].close < support_level:
                is_broken = True
                break

        return support_level, is_broken, support_candle_index

    def count_15min_bars(self, start_hour : int =6, start_minute  : int =30):
        # Current time
        now = datetime.now()

        # Construct today's start time (e.g., 6:30 AM today)
        start_time = datetime.combine(now.date(), time(start_hour, start_minute))

        if now < start_time:
            return 0  # no bars yet if current time is before start

        # Time difference
        diff = now - start_time

        # Number of 15-min bars completed
        bars = diff // timedelta(minutes=15)
        return bars

    def range_check(self, low: float, mid: float, high: float, above_mid_threshold: float,
                    below_mid_threshold: float = None) -> bool:
        """
        Returns True if both:
          - Percentage above 'mid' is greater than above_mid_threshold
          - Percentage below 'mid' is greater than below_mid_threshold

        Args:
            low: Lower bound value
            mid: Middle reference value
            high: Upper bound value
            above_mid_threshold: Minimum percentage required above mid
            below_mid_threshold: Minimum percentage required below mid (defaults to above_mid_threshold if None)

        Returns:
            bool: True if both threshold conditions are met, False otherwise
        """
        # Use above_mid_threshold as default for below_mid_threshold if not provided
        if below_mid_threshold is None:
            below_mid_threshold = above_mid_threshold

        if not (low <= mid <= high):
            return False

        total_range = high - low
        if total_range == 0:
            return False

        above_mid = (high - mid) / total_range * 100
        below_mid = (mid - low) / total_range * 100

        result = (above_mid > above_mid_threshold) and (below_mid > below_mid_threshold)

        return result


    def calculate_position_sizing(self,
                                  entry_candle: Candle,
                                  entry_price: float,
                                  stop_price: float,
                                  account_risk: float = 300.0) -> int:
        """
        Calculate position size based on risk management

        Args:
            entry_price: Entry price
            stop_price: Stop loss price
            account_risk: Maximum dollar risk per trade

        Returns:
            Position size in shares
        """
        risk_per_share = abs(entry_price - stop_price)

        # if entry_candle.low - 1 * TICK_SIZE > stop_price:
        #     cal_risk_per_share = abs(entry_price - (entry_candle.low - 1 * TICK_SIZE))
        #     # Calculate percentage difference between the two risk values
        #     percentage_diff = abs(risk_per_share - cal_risk_per_share) / risk_per_share * 100
        #
        #     # Increase account risk by the percentage difference with a cap
        #     risk_increase_factor = 1 + (percentage_diff / 100)
        #     adjusted_account_risk = min(account_risk * risk_increase_factor, self.trade_config.max_risk_amount)
        #
        #     self.logger.debug(
        #         f"Risk adjustment: original_risk={risk_per_share:.4f}, calculated_risk={cal_risk_per_share:.4f}, "
        #         f"percentage_diff={percentage_diff:.2f}%, adjusted_account_risk={adjusted_account_risk:.2f}")
        #
        #     account_risk = adjusted_account_risk

        self.logger.debug(
            f"Position sizing: entry={entry_price}, stop={stop_price}, risk_per_share={risk_per_share}, account_risk={account_risk}")

        if risk_per_share <= 0:
            self.logger.warning("Risk per share is 0 or negative, returning 0 position size")
            return 0

        position_size = int(account_risk / risk_per_share)

        self.logger.debug(f"Calculated position size: {position_size}")
        return position_size

    def calculate_stop_loss(self, entry_candle: Candle) :
        """
        Calculate stop loss price - one tick below the candle low

        Args:
            entry_candle: Candle used for entry

        Returns:
            Stop loss price
        """
        candle_low_stop = entry_candle.low - 1*TICK_SIZE
        atr_stop_loss = candle_low_stop
        if entry_candle.atr and entry_candle.atr > 0.0:
            atr_stop_loss = entry_candle.close - entry_candle.atr * 1.15
        stop_loss = max(candle_low_stop, atr_stop_loss)
        initial_stop_loss = min(candle_low_stop, atr_stop_loss)
        self.logger.debug(f"Stop loss calculated: {stop_loss} (candle low: {entry_candle.low}, tick size: {TICK_SIZE})")
        return initial_stop_loss, stop_loss

    def calculate_take_profit(self, entry_candle: Candle, entry_price: float, stop_loss: float) -> float:
        """
        Calculate take profit based on risk-reward ratio

        Args:
            entry_price: Entry price
            stop_loss: Stop loss price

        Returns:
            Take profit price
        """
        # if entry_candle.low- TICK_SIZE > stop_loss:
        #     risk = abs(entry_price - (entry_candle.low- TICK_SIZE))
        #     reward = risk * self.trade_config.risk_reward_ratio
        #     take_profit = entry_price + reward
        #     return take_profit

        risk = abs(entry_price - stop_loss)
        reward = risk * self.trade_config.risk_reward_ratio
        take_profit = entry_price + reward
        return take_profit



    def calculate_break_even(self, entry_price: float,
                             stop_price: float, threashold: float = 0.1, fees: float = 0.0) -> float:
        """
        Calculate the break-even price for a position.

        Args:
            entry_price: The price at which the position was entered.
            fees: Total fees/commissions per share (default: 0.0).

        Returns:
            Break-even price.
        """
        break_even_price = entry_price + abs(entry_price - stop_price) - threashold + fees
        self.logger.debug(
            f"Break even calculated: {break_even_price} (entry: {entry_price}, stop: {stop_price}, threshold: {threashold}, fees: {fees})")

        return break_even_price

    async def scan_ticker(self, ticker: str, spy_candles_15min):
        """Scan individual ticker for entry conditions"""
        # self.logger.debug(f"Starting scan for {ticker}")
        try:
            # Check if there's already an active position for this ticker
            existing_position = await self.position_repository.has_active_position(ticker)

            # Get candles from candlestick service
            candles = await self.candlestick_service.get_15min_bars(ticker)
            candles_5min = await self.candlestick_service.get_5min_bars(ticker)
            # self.logger.debug(f"{ticker}: Retrieved {len(candles) if candles else 0} candles")
            # Initialize report bag for this scan
            report_bag = {
                "ticker": ticker,
                "timestamp": datetime.now().isoformat()
            }
            if not candles or len(candles) < 2:
                self.logger.debug(f"{ticker}: Not enough candles to evaluate")
                return
            candle = candles[-1]
            previous_candle = candles[-2]
            if candle.zSignal is None:
                candle_5min = candles_5min[-1]
                previous_candle_5min = candles_5min[-2]
                if candle_5min.zSignal is not None and candle_5min.zSignal.signal_type == ZigZagSignalType.BOTTOM:
                    candle.zSignal = candle_5min.zSignal
                elif previous_candle_5min.zSignal is not None and previous_candle_5min.zSignal.signal_type == ZigZagSignalType.BOTTOM:
                    candle.zSignal = previous_candle_5min.zSignal


            record_scan = False
            if (candle.zSignal is not None and candle.zSignal.signal_type == ZigZagSignalType.BOTTOM) or candle.is_strong_bull_bar:
                record_scan = True

            # Check entry conditions
            if await self.check_entry_conditions(ticker, candles, candles_5min, spy_candles_15min, report_bag):
                self.logger.info(f"Entry conditions met for {ticker}")

                if existing_position:
                    self.logger.debug(f"Active position already exists for {ticker}, skipping scan")
                    return

                initial_stop_loss, stop_loss = self.calculate_stop_loss(candle)
                take_profit = self.calculate_take_profit(candle, candle.close, stop_loss)
                break_even_price = self.calculate_break_even(candle.close, stop_loss)
                quantity = self.calculate_position_sizing(candle, candle.close, stop_loss, account_risk=self.trade_config.risk_amount)

                # if quantity < self.trade_config.min_position_size:
                #     self.logger.info(f"Calculated position size {quantity} is less than minimum {self.trade_config.min_position_size}, skipping trade for {ticker}")
                #     return

                position_size_rounded = round(quantity / 100) * 100
                final_size = max(self.trade_config.min_position_size, position_size_rounded) if quantity > 0 else 0

                if final_size > self.trade_config.max_position_size:
                    final_size = self.trade_config.max_position_size


                # Execute buy order
                self.logger.info(f"Executing buy order for {ticker}")
                order_result = await self.order_execution_service.buy(
                    symbol=ticker,
                    quantity=final_size,
                    close_price=candle.close,
                    stop_price=initial_stop_loss,
                    take_profit=take_profit
                )

                self.logger.info(f"Buy order executed for {ticker}: {order_result}")

                # Check if order was successful and save position to database
                if order_result.get('success'):
                    order_id = order_result.get('order_id')
                    if order_id:
                        try:
                            # Create position data
                            position = TradePosition(
                                id=None,  # Will be set by database
                                symbol=ticker,
                                entry_price=candle.close,
                                quantity=quantity,
                                direction=TradeDirection.LONG,
                                entry_time=datetime.now(),
                                request_id=order_id,
                                stop_loss=stop_loss,
                                target=take_profit,
                                initial_stop_loss=initial_stop_loss,
                                report_bag=report_bag
                            )

                            # Save to database using position repository
                            await self.position_repository.add_position(position)
                            self.logger.info(f"Position saved to database for {ticker} with order_id: {order_id}")

                        except Exception as db_error:
                            self.logger.error(f"Failed to save position for {ticker} to database: {db_error}",
                                              exc_info=True)
                    else:
                        self.logger.warning(f"Order successful for {ticker} but no order_id returned")
                else:
                    self.logger.warning(
                        f"Buy order failed for {ticker}: {order_result.get('message', 'Unknown error')}")
            else:
                self.logger.debug(f"No entry conditions met for {ticker}")
            if record_scan:
                # Save scan report to database
                try:
                    await self.scan_report_repository.add_scan_report(ticker, report_bag)
                    # self.logger.debug(f"Scan report saved for {ticker}")
                except Exception as e:
                    self.logger.error(f"Failed to save scan report for {ticker}: {e}", exc_info=True)

        except Exception as e:
            self.logger.error(f"Error scanning {ticker}: {e}", exc_info=True)

    # async def scan_ticker(self, ticker: str):
    #     """Scan individual ticker for entry conditions"""
    #     self.logger.debug(f"Starting scan for {ticker}")
    #     try:
    #         # Get candles from candlestick service
    #         candles = await self.candlestick_service.get_15min_bars(ticker)
    #         self.logger.debug(f"{ticker}: Retrieved {len(candles) if candles else 0} candles")
    #
    #         # Check entry conditions
    #         if await self.check_entry_conditions(ticker, candles):
    #             self.logger.info(f"Entry conditions met for {ticker}")
    #             candle = candles[-1]
    #             stop_loss = self.calculate_stop_loss(candle)
    #             take_profit = self.calculate_take_profit(candle.close, stop_loss)
    #             break_even_price = self.calculate_break_even(candle.close, stop_loss)
    #             quantity = self.calculate_position_sizing(candle.close, stop_loss, account_risk=RISK_AMOUNT)
    #             # Execute buy order
    #             self.logger.info(f"Executing buy order for {ticker}")
    #             order_result = await self.order_execution_service.buy(
    #                 symbol=ticker,
    #                 quantity=quantity,
    #                 stop_price=stop_loss,
    #                 take_profit=take_profit
    #             )
    #
    #
    #
    #             self.logger.info(f"Buy order executed for {ticker}: {order_result}")
    #         else:
    #             self.logger.debug(f"No entry conditions met for {ticker}")
    #
    #     except Exception as e:
    #         self.logger.error(f"Error scanning {ticker}: {e}", exc_info=True)

    async def scan_all_tickers(self):
        """Scan all tickers concurrently"""
        self.logger.info("Starting scan_all_tickers")
        if not self._repo_initialized:
            await self.initialize()
        tickers = self.load_tickers()
        if not tickers:
            self.logger.warning("No tickers to scan")
            return
        do_not_trade_tickers = self.load_do_not_trade_tickers()

        tickers = [t for t in tickers if t not in do_not_trade_tickers]
        self.logger.info(f"Starting scan for {len(tickers)} tickers")
        spy_candles_15min = await self.candlestick_service.get_15min_bars("SPY")
        # Create tasks for concurrent scanning
        tasks = [self.scan_ticker(ticker, spy_candles_15min) for ticker in tickers]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Log any exceptions that occurred during scanning
        exceptions = [r for r in results if isinstance(r, Exception)]
        if exceptions:
            self.logger.warning(f"Encountered {len(exceptions)} exceptions during scanning")
            for exc in exceptions:
                self.logger.error(f"Scan exception: {exc}")

        self.logger.info("Completed scan_all_tickers")

    async def start_continuous_scan(self, interval_seconds: int = 60):
        """Start continuous scanning at specified intervals"""
        self.is_running = True
        self.logger.info(f"Starting continuous scan with {interval_seconds}s interval")

        scan_count = 0
        while self.is_running:
            try:
                scan_count += 1
                self.logger.info(f"Starting scan iteration #{scan_count}")
                await self.scan_all_tickers()
                self.logger.info(f"Completed scan iteration #{scan_count}, sleeping for {interval_seconds}s")
                await asyncio.sleep(interval_seconds)
            except Exception as e:
                self.logger.error(f"Error in continuous scan iteration #{scan_count}: {e}", exc_info=True)
                self.logger.info(f"Continuing after error, sleeping for {interval_seconds}s")
                await asyncio.sleep(interval_seconds)

    def stop_scan(self):
        """Stop continuous scanning"""
        self.is_running = False
        self.logger.info("Stopping scanner service")

    async def __aenter__(self):
        """Async context manager entry"""
        self.logger.debug("Entering ScannerService context manager")
        await self.initialize()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit"""
        if exc_type:
            self.logger.error(f"Exiting ScannerService context manager due to exception: {exc_val}")
        else:
            self.logger.debug("Exiting ScannerService context manager normally")
        self.stop_scan()
        await self.close()

    # Usage example


async def main():
    TCIKETS = "test_tickers.txt"
    ALPACA_API_KEY = "PKE2XHH1ZC07KW0TJUPA"
    ALPACA_API_SECRET = "XwR65cNqNSdYWTfgvctAAvJJg9h1aG24PdPO3FrA"
    ALPACA_BASE_URL = "https://data.alpaca.markets/v2"
    TRADERPOST_URL = "https://webhooks.traderspost.io/trading/webhook/c2340c0c-e7eb-4c63-9899-c7844d988cff/6724cb3888ee3eee1558986833dc8098"

    # Initialize services
    order_service = OrderExecutionService(TRADERPOST_URL)
    scanner = ScannerService(
        ticker_file_path=TCIKETS,
        candlestick_service=CandleStickBarService(
            db_path="e:/database/market_data.db"
        ),
        order_execution_service=order_service
    )
    # await scanner.scan_all_tickers()
    sample_candle = Candle(
        open=68.38,
        high=42.54,
        low= 40.87,
        close=42.53,
        volume=100000,
        vwap=59.16,
        vwap_slope=0.2253,
        ema8=59.52,
        ema20=57.57,
        ema39=56.11,
        atr=0.6412,
        supertrend=True,
        tsl=58.24,
        timestamp =datetime.now()
    )
    scanner.trade_config = TradeConfig(
        risk_amount=150,
        max_risk_amount=200,
        min_position_size=200,
        max_position_size=1200,
        risk_reward_ratio=2.0,
        signal_strength=SignalStrength.MODERATE,
        entry_quality=EntryQuality.GOOD,
        confidence=50,
        stop_trade=False
    )
    # Assume scanner is an instance of ScannerService and trade_config is loaded
    entry_price = sample_candle.close
    # stop_price = sample_candle.low - 0.01  # Example stop price
    account_risk = 150  # Example risk amount
    initial_stop_loss, stop_loss = scanner.calculate_stop_loss(sample_candle)

    position_size = scanner.calculate_position_sizing(
        entry_candle=sample_candle,
        entry_price=entry_price,
        stop_price=sample_candle.low - 1 * TICK_SIZE,
        account_risk=account_risk
    )
    tp = scanner.calculate_take_profit(sample_candle, entry_price, sample_candle.low - 1 * TICK_SIZE)

    print(f"Calculated position size: {position_size}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    asyncio.run(main())