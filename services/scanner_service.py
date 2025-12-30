import asyncio
import copy
import json
import math

import talib as ta
from typing import List, Callable, Optional, Tuple, Dict
import logging
from pathlib import Path
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
from data.models import TradePosition
from data.scan_report_repository import ScanReportRepository
from services.candle_models import ZigZagSignalType, Candle
from services.candlestick_bars_service import CandleStickBarService
from services.gap_ib_analyzer import GapIBAnalyzer
from services.trend_analyzer import TrendAnalyzer, TrendRegime
from services.enhanced_order_flow_analyzer import EnhancedOrderFlowAnalyzer
from services.intraday_screener_service import IntraDayScreenerService
from services.market_correlation_analyzer import MarketCorrelationAnalyzer, RelativeStrengthSignal, CandlePattern
from services.order_execution_service import OrderExecutionService
from data.position_respository import TradePositionRepository
from data.models import TradeDirection, TradePosition
from services.daily_stats_service import DailyStatsService, DailyStats
from config.settings import (
    DATABASE_PATH, LAST_TRADING_DAY, TRADE_CONFIG_FILE, TICK_SIZE, TICKERS_FILE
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
    adx_ignore_candles: int
    ema39_vwap_bands_check: bool
    use_spy_correlation: bool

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
        self.logger = logging.getLogger(__name__)
        self.screener_service = IntraDayScreenerService(
                ticker_file_path=TICKERS_FILE,
                logger=self.logger
            )
        self._repo_initialized = False

        self.is_running = False
        self.logger.info(f"ScannerService initialized with ticker file: {ticker_file_path}")

    async def initialize(self):
        """Initialize the repository connections"""
        if not self._repo_initialized:
            await self.position_repository.initialize()
            await self.scan_report_repository.initialize()  # Add this line
            await self.screener_service.initialize()
            self._repo_initialized = True
            self.logger.info("ScannerService repositories initialized")
        self.daily_stats_service.load_stats_for_date(LAST_TRADING_DAY)

    async def close(self):
        """Close repository connections"""
        if self._repo_initialized:
            await self.position_repository.close()
            await self.scan_report_repository.close()  # Add this line
            await self.screener_service.cleanup()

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

    async def check_entry_conditions(self, ticker: str, candles_15min, candles_5min, spy_candles_15min, report_bag: dict = None) -> Tuple[bool, float, float]:
        """Check if entry conditions are met for a ticker"""
        do_trade_signal = False
        stop_loss = 0.0
        target_price = 0.0
        pst_time = datetime.now()
        if report_bag is None:
            report_bag = {
                "ticker": ticker,
                "timestamp": pst_time.isoformat()
            }

        if not candles_15min or len(candles_15min) < 2:
            self.logger.debug(f"{ticker}: Insufficient candles ({len(candles_15min) if candles_15min else 0})")
            return do_trade_signal, stop_loss, target_price
        current_candle = candles_15min[-1]
        if current_candle.vwap_upper is None:
            current_candle.vwap_upper =  current_candle.vwap
            current_candle.vwap_lower = current_candle.vwap

        await self.publiush_entry_candle_stats(current_candle, "z_entry_candle",report_bag)

        market_analyzer = MarketCorrelationAnalyzer(skip_high_corr=True, high_corr_threshold=0.90, gate_on_abs_corr=True)
        entry_signal_on_correleation, high_confidence_entry, corr_signal, vwap_relative_strength, snapshot = market_analyzer.check_entry_conditions(
            ticker=ticker,
            candles_15min=candles_15min,  # List of Candle objects
            spy_candles_15min=spy_candles_15min,  # List of Candle objects
            report_bag=report_bag
        )


        #test_date = datetime.strptime("2025-10-31", "%Y-%m-%d").date()
        todays_candles_15min = [candle for candle in candles_15min if candle.timestamp.date() == current_candle.timestamp.date()]
        today_spy_candles_15min = [candle for candle in spy_candles_15min if candle.timestamp.date() == current_candle.timestamp.date()]
        low_of_day = min(candle.low for candle in todays_candles_15min) if len(candles_15min) > 0 else None
        ib_candle = todays_candles_15min[0]
        spy_ib_candle = today_spy_candles_15min[0]
        spy_current_candle = spy_candles_15min[-1]
        await self.publiush_entry_candle_stats(ib_candle, "z_ib_candle", report_bag)
        daily_stats = self.daily_stats_service.get_day_stats(LAST_TRADING_DAY, ticker)
        spy_daily_stats = self.daily_stats_service.get_day_stats(LAST_TRADING_DAY,"SPY")
        await self.publish_daily_stats(daily_stats, report_bag)
        no_trade_due_to_spy = False
        if len(today_spy_candles_15min) > 1:
            no_trade_due_to_spy = spy_current_candle.close < spy_current_candle.ema39 and spy_current_candle.supertrend == -1 and spy_current_candle.close < spy_ib_candle.high
        else:
            no_trade_due_to_spy = spy_current_candle.close < spy_current_candle.ema39 and spy_current_candle.open < spy_current_candle.ema39 and spy_current_candle.supertrend == -1

        report_bag['a_no_trade_due_to_spy'] = no_trade_due_to_spy
        vwap_level = daily_stats.vwap

        if len(todays_candles_15min) > 4:
            vwap_level = max(current_candle.vwap_lower, daily_stats.vwap)
        ofa = EnhancedOrderFlowAnalyzer()
        of_analysis_result = ofa.analyze_order_flow_pattern(candles_15min)
        trade_score = ofa.calculate_trade_score(candles_15min, of_analysis_result)

        all_conditions_met, normalized_ib_range = self.check_prereqs(current_candle, ib_candle, vwap_level, daily_stats, todays_candles_15min, report_bag)
        desired_signal_strength = self.trade_config.signal_strength
        if len(todays_candles_15min) < 3 and current_candle.is_super_strong_bull_bar == False:
            desired_signal_strength = SignalStrength.STRONG.value
        relative_strength = False
        if vwap_relative_strength > 0.15:
            relative_strength = True

        report_bag.update({
            "all_conditions_met": all_conditions_met,
            "a_relative_strength": relative_strength,
            "z_of_analysis_result": of_analysis_result.to_dict() if of_analysis_result else None,
            "z_recom": trade_score.to_dict() if trade_score else None
        })

        yes_on_corr = True
        if corr_signal not   in (RelativeStrengthSignal.BEST, RelativeStrengthSignal.BETTER, RelativeStrengthSignal.GOOD, RelativeStrengthSignal.NEUTRAL ) and self.trade_config.use_spy_correlation:
            yes_on_corr = False
        report_bag["a_yes_on_correlation"] = yes_on_corr
        entry_signal_found = False
        signal_found = False
        if trade_score.primary_direction == "long":
            if trade_score.entry_quality.value >= self.trade_config.entry_quality and trade_score.confidence >= self.trade_config.confidence and trade_score.signal_strength.value >= desired_signal_strength:

                await self.run_gap_analysis(candles_15min, daily_stats, spy_candles_15min, spy_daily_stats, ticker, report_bag)

                self.logger.info(
                    f"{ticker}: Long Signal - {pst_time.strftime("%Y-%m-%d %H:%M:%S")}  Trade Score: {trade_score.entry_quality.name} - Confidence: {trade_score.confidence} - Signal Strength: {trade_score.signal_strength.name}")
                signal_found = True
                adx_signal = True # self.check_entry_on_15min(candles_15min)
                if len(todays_candles_15min) > self.trade_config.adx_ignore_candles:
                    adx_signal = self.check_trend_confluence(candles_15min, candles_5min, False, report_bag)
                else:
                    adx_signal = self.check_trend_confluence(candles_15min, candles_5min, True, report_bag)

                entry, stop = self.check_entry_on_5min(candles_5min, round(current_candle.atr, 2), desired_signal_strength, normalized_ib_range, report_bag)

                stop_confluence = self.check_stop_confluence(low_of_day, daily_stats.atr, ib_candle, current_candle.close, stop, report_bag)

                zone_confluence = self.check_zone_confluence(current_candle, ib_candle, current_candle.close, report_bag)

                position_confluence, pos_size = self.position_check_confluence(current_candle.close, stop, report_bag)

                time_confluence = self.time_of_day_confluence(pst_time, report_bag)

                if (entry and stop_confluence and all_conditions_met and zone_confluence and position_confluence
                        and time_confluence and adx_signal and yes_on_corr and no_trade_due_to_spy == False):
                    entry_signal_found = True
                    do_trade_signal = True
                    stop_loss = stop - 1 * TICK_SIZE
                    target_price = current_candle.close + (current_candle.close - stop_loss) * self.trade_config.risk_reward_ratio

        report_bag['a_entry_signal_found'] = entry_signal_found
        report_bag['a_signal_found'] = signal_found

        return do_trade_signal, stop_loss, target_price


    async def run_gap_analysis(self, candles_15min, daily_stats: DailyStats | None, spy_candles_15min,
                               spy_daily_stats: DailyStats | None, ticker: str, report_bag: dict = None):
        try:
            analyzer = GapIBAnalyzer(default_ib_minutes=30, atr_period=14, bar_minutes=15)

            analysis = analyzer.analyze(
                ticker=ticker,
                asset_candles=candles_15min,
                spy_candles=spy_candles_15min,
                previous_asset_close=daily_stats.close,
                previous_spy_close=spy_daily_stats.close,
                has_catalyst=False,
            )

            signals = analyzer.get_entry_signals(analysis)

            self.logger.debug(f"Ticker: {ticker}")
            self.logger.debug(f"Gap: {analysis.gap_analysis.gap_type.value} ({analysis.gap_analysis.gap_percent:.2f}%)")
            self.logger.debug(f"IB Breakout: {analysis.ib_analysis.breakout_type.value}")
            self.logger.debug(f"Pattern: {analysis.pattern.pattern_name}")
            self.logger.debug(f"Composite Score: {analysis.composite_score:.2f}")
            self.logger.debug(f"Recommendation: {analysis.trade_recommendation}")
            if report_bag is not None:
                report_bag.update({
                    "gap_analysis": {
                        "gap_type": analysis.gap_analysis.gap_type.value,
                        "gap_percent": analysis.gap_analysis.gap_percent,
                    },
                    "ib_analysis": {
                        "breakout_type": analysis.ib_analysis.breakout_type.value,
                        "ib_duration_minutes": analysis.ib_analysis.ib_duration_minutes,
                    },
                    "pattern": analysis.pattern.pattern_name,
                    "composite_score": analysis.composite_score,
                    "trade_recommendation": analysis.trade_recommendation,
                    "gap_signals": signals,
                })
            if signals["action"] == "ENTRY":
                self.logger.debug(f"ENTRY SIGNAL: {signals}")
        except Exception as e:
            self.logger.error(f"Error in run_gap_analysis for {ticker}: {e}", exc_info=True)

    def check_trend_confluence(self, candles_15min: List[Candle], candles_5min: List[Candle], minimal:bool, report_bag: dict,
                               min_trend_score: float = 30.0, max_chop_score: float = 50.0) -> bool:
        trend_analyzer = TrendAnalyzer()
        if minimal:
            return trend_analyzer.is_adx_ok(candles_15min)
        else:
            raising_adx = trend_analyzer.is_adx_rising(candles_15min)
            report_bag['raising_adx'] = raising_adx

            mtf = trend_analyzer.classify_mtf_regime_for_15m_signal(candles_15min, len(candles_15min) - 1, candles_5min)
            ltf = mtf.ltf if mtf else None

            if ltf:
                report_bag['ltf_dominant_dir'] = ltf.dominant_dir
                report_bag['ltf_regime'] = ltf.regime.name if hasattr(ltf.regime, 'name') else str(ltf.regime)
            else:
                report_bag['ltf_dominant_dir'] = None
                report_bag['ltf_regime'] = None

            if raising_adx and ltf and ltf.dominant_dir > 0 and ltf.regime == TrendRegime.TREND_UP:
                report_bag['a_trend_confluence'] = True
                report_bag['trend_confluence_reason'] = 'raising_adx_and_ltf_trend_up'
                return True
            else:
                report_bag['a_trend_confluence'] = False
                report_bag['trend_confluence_reason'] = 'adx_or_ltf_not_trending_up'
                return False
        # if mtf is None:
        #     return False  # , "No MTF regime"
        # if mtf.combined_regime != TrendRegime.TREND_UP:
        #     return False  # , f"Combined regime is {mtf.combined_regime.name}, not TREND_UP"
        # if mtf.htf.dominant_dir <= 0:
        #     return False  # , "15m DI not bullish"
        # if mtf.trend_score < min_trend_score:
        #     return False  # , f"Trend score {mtf.trend_score:.1f} < {min_trend_score}"
        # if mtf.chop_score > max_chop_score:
        #     return False  # , f"Chop score {mtf.chop_score:.1f} > {max_chop_score}"
        # return True and raising_adx  # , "MTF regime supports long"



    def check_prereqs(self, current_candle, ib_candle, vwap_level: float, daily_stats: DailyStats,
                      today_candles: List[Candle], report_bag: dict) -> bool:
        all_conditions_met = True
        no_of_today_candles = len(today_candles)
        # Check if close is above vwap_level
        close_above_vwap = current_candle.close >= vwap_level
        report_bag['close_above_vwap'] = close_above_vwap
        if not close_above_vwap:
            all_conditions_met = False
        if current_candle.is_red:
            report_bag['close_is_red'] = True
            all_conditions_met = False
        if current_candle.close > round(current_candle.vwap_upper +  2 * (current_candle.vwap_upper - current_candle.vwap),2 ) and no_of_today_candles > 4:
            all_conditions_met = False
            report_bag['close_far_above_vwap_double_upper'] = True

        # Add this inside check_prereqs after you set current_candle
        if (
                current_candle.vwap_lower is not None and
                current_candle.vwap_upper is not None and
                current_candle.ema39 is not None and
                current_candle.vwap_lower < current_candle.ema39 < current_candle.vwap_upper
        ) and self.trade_config.ema39_vwap_bands_check:
            report_bag['vwap_ema39_position'] = 'between_vwap_lower_and_upper'
            all_conditions_met = False

        if current_candle.close < daily_stats.session_high and no_of_today_candles < 5:
            report_bag['close_below_value_area_high_early'] = True
            all_conditions_met = False
        if current_candle.body_frac < 0.4 and current_candle.is_upper_wick_long:
            report_bag['small_body_frac'] = True
            all_conditions_met = False
        if current_candle.close >= round(current_candle.vwap_upper +  (current_candle.vwap_upper - current_candle.vwap),2  ) and no_of_today_candles > 12:
            report_bag['close_above_vwap_2nd_upper'] = True
            all_conditions_met = False
        cumulative_delta = 0
        for candle in today_candles:
            if candle.close >= candle.open:
                cumulative_delta += candle.volume
            elif candle.close < candle.open:
                cumulative_delta -= candle.volume
            # If doji (close == open), you may skip or handle as needed
        if cumulative_delta < 0:
            report_bag['negative_cumulative_delta'] = True
            all_conditions_met = False

        if ib_candle.is_red:
            if ib_candle.has_upper_wick_long():
                if current_candle.close < ib_candle.high:
                    all_conditions_met = False
                    report_bag['ib_red_close_below_high'] = True
            else:
                if current_candle.close < ib_candle.open:
                    all_conditions_met = False
                    report_bag['ib_red_close_below_open'] = True

        # Check EMA39 conditions
        ema39_ok = self.check_ema39_conditions(current_candle)
        report_bag['ema39_ok'] = ema39_ok
        if not ema39_ok:
            all_conditions_met = False
        normalized_ib = 0.0
        # Check daily stats and ATR-based conditions
        if daily_stats and daily_stats.atr:
            normalized_ib = (ib_candle.high - ib_candle.low) / daily_stats.atr
            normalized_ib_ok = normalized_ib <= 0.75
            report_bag['normalized_ib'] = normalized_ib
            report_bag['normalized_ib_ok'] = normalized_ib_ok
            if not normalized_ib_ok:
                all_conditions_met = False

            daily_range_vs_atr = (daily_stats.high - daily_stats.low) / daily_stats.atr
            daily_range_ok = daily_range_vs_atr <= 2.5
            report_bag['daily_range_ok'] = daily_range_ok
            if not daily_range_ok:
                all_conditions_met = False

        report_bag['all_conditions_met'] = all_conditions_met
        return all_conditions_met, normalized_ib

    def check_ema39_conditions(self, candle : Candle) -> bool:
        open_ = candle.open
        close = candle.close
        ema39 = candle.ema39

        # Condition 1: ema39 is between open and close
        if min(open_, close) < ema39 < max(open_, close):
            body_top = max(open_, close)
            body_bottom = min(open_, close)
            body_size = abs(close - open_)
            if body_size == 0:
                return False
            body_above_ema = body_top - ema39
            return (body_above_ema / body_size) >= 0.7

        # Condition 2: both open and close above ema39
        if open_ > ema39 and close > ema39:
            return True

        # Otherwise, return False
        return False

    def check_entry_on_5min(self, candles_5min: List[Candle], atr_15min,desired_signal_strength : int, normalized_ib_range:float,  report_bag: dict) -> Tuple[bool, float]:
        should_enter = False
        stop_loss = 0.0
        if len(candles_5min) < 3:
            report_bag['a_entry_on_5min'] = False
            report_bag['entry_on_5min_reason'] = 'not_enough_candles'
            return should_enter, stop_loss

        last = candles_5min[-1]
        todays_candles_5min = [candle for candle in candles_5min if candle.timestamp.date() ==  datetime.now().date()]

        # prev = candles_5min[-2]
        # if len(todays_candles_5min) <= 6:
        #     if not (last.is_z_bull_bar and prev.is_z_bull_bar):
        #         report_bag['a_entry_on_5min'] = False
        #         report_bag['entry_on_5min_reason'] = 'not_two_consecutive_bull_bars'
        #         return should_enter, stop_loss
        last_three = todays_candles_5min[-3:] if len(todays_candles_5min) >= 3 else todays_candles_5min
        has_zbottom = any(
            getattr(c, "zSignal", None) and c.zSignal.signal_type == ZigZagSignalType.BOTTOM and c.is_strong_bull_bar
            for c in last_three
        )

        has_consecutive_zbars = any(
            last_three[i].is_z_bull_bar and last_three[i - 1].is_z_bull_bar
            for i in range(1, len(last_three))
        )
        if len(todays_candles_5min) <= 6:
            if not (has_zbottom or has_consecutive_zbars):
                report_bag['a_entry_on_5min'] = False
                report_bag['entry_on_5min_reason'] = 'no_two_consecutive_bull_bars'
                return should_enter, stop_loss
        if normalized_ib_range > 0:
            rsi_10 = self.get_latest_rsi(candles_5min)
            if normalized_ib_range >= 0.375:
                if rsi_10 >= 80:
                    return should_enter, stop_loss
        ofa_5min_1 = EnhancedOrderFlowAnalyzer()
        result_minus2 = ofa_5min_1.analyze_order_flow_pattern(candles_5min[:-2])
        score_minus2 = ofa_5min_1.calculate_trade_score(candles_5min[:-2], result_minus2)

        ofa_5min_2 = EnhancedOrderFlowAnalyzer()
        result_minus1 = ofa_5min_2.analyze_order_flow_pattern(candles_5min[:-1])
        score_minus1 = ofa_5min_2.calculate_trade_score(candles_5min[:-1], result_minus1)

        ofa_5min = EnhancedOrderFlowAnalyzer()
        result_all = ofa_5min.analyze_order_flow_pattern(candles_5min)
        score_all = ofa_5min.calculate_trade_score(candles_5min, result_all)
        scores = [score_minus2, score_minus1, score_all]
        if any(
                s.entry_quality.value >= self.trade_config.entry_quality
                and s.confidence >= self.trade_config.confidence
                and s.signal_strength.value >= desired_signal_strength
                for s in scores
        ):
            should_enter = True
        if candles_5min[-1].supertrend != 1:
            should_enter = False
            report_bag['a_entry_on_5min'] = False
            report_bag['entry_on_5min_reason'] = 'super trend_is_red'
        else:
            report_bag['a_entry_on_5min'] = should_enter
            report_bag[
                'entry_on_5min_reason'] = 'entry_quality_and_signal_ok' if should_enter else 'entry_quality_or_signal_not_ok'

        if should_enter :
            last_three = candles_5min[-3:]
            low_15min = min(c.low for c in last_three)
            entry = max(c.close for c in last_three)
            if round(entry - low_15min,2)  <= round(1.06 * atr_15min,2):
                stop_loss = low_15min - 1* TICK_SIZE
                report_bag['stop_loss_rule'] = 'low_15min'
                report_bag['stop_loss_value'] = stop_loss
            else:
                stop_loss = self.get_stop_loss_from_last_three(last_three, report_bag)

        return should_enter, stop_loss

    def get_stop_loss_from_last_three(self, last_three: list, report_bag: dict) -> float:
        if len(last_three) != 3:
            report_bag['stop_loss_rule'] = 'invalid_length'
            raise ValueError(f"Expected exactly 3 candles, got {len(last_three)}")
        entry = max(c.close for c in last_three)
        for c in last_three:
            if c.zSignal and c.zSignal.signal_type == ZigZagSignalType.BOTTOM:
                report_bag['stop_loss_rule'] = 'zigzag_bottom'
                report_bag['stop_loss_value'] = c.low
                return c.low

        for c in reversed(last_three):
            if c.is_strong_bull_bar is True:
                report_bag['stop_loss_rule'] = 'strong_bull_bar'
                if entry - c.low  <= 0.5 * c.atr:
                    report_bag['stop_loss_value'] = entry - 0.5 * c.atr
                    return entry - 0.5 * c.atr
                else:
                    report_bag['stop_loss_value'] = c.low
                    return c.low



        for i in range(2, 0, -1):
            if last_three[i].is_bull_bar and last_three[i - 1].is_bull_bar:
                min_low = min(last_three[i].low, last_three[i - 1].low)
                report_bag['stop_loss_rule'] = 'two_consecutive_bull_bars'
                report_bag['stop_loss_value'] = min_low
                return min_low

        min_low = min(c.low for c in last_three)
        report_bag['stop_loss_rule'] = 'lowest_low'
        report_bag['stop_loss_value'] = min_low
        return min_low

    def check_stop_confluence(self, low_of_day: float,
                              daily_atr: float,
                              ib_candle: Candle,
                              entry: float,
                              stop_loss: float,
                              report_bag: dict,
                              F: float = 0.4,
                              k_min: int = 2,
                              k_max: int = 3,
                              atr_floor_mult: float = 1.45,
                              buffer_mode: str = "ib_frac",
                              ib_buffer_frac: float = 0.25) -> bool:

        ib_r = max(ib_candle.high - ib_candle.low, 0.0)
        if daily_atr <= 0 or ib_r <= 0:
            report_bag['a_stop_confluence'] = False
            report_bag['stop_confluence_reason'] = 'invalid_atr_or_ib_range'
            #report_bag['daily_atr'] = daily_atr
            report_bag['ib_range'] = ib_r
            return False

        ib_floor = max(ib_r, F * daily_atr)
        k_raw = daily_atr / ib_floor
        k = math.floor(k_raw + 0.25)
        k = max(k_min, min(k_max, k))
        buffer = (ib_buffer_frac * ib_floor) if buffer_mode == "ib_frac" else 0.0

        proj_high_ib = low_of_day + k * ib_floor + buffer
        proj_high_atr = low_of_day + atr_floor_mult * daily_atr
        projected_high = proj_high_ib #min(proj_high_ib, proj_high_atr)

        target = entry + 1.5 * (entry - stop_loss)

        report_bag['stop_confluence_proj_high_ib'] = proj_high_ib
        report_bag['stop_confluence_proj_high_atr'] = proj_high_atr
        report_bag['stop_confluence_projected_high'] = projected_high
        report_bag['stop_confluence_target'] = target
        # report_bag['stop_confluence_k'] = k
        # report_bag['stop_confluence_ib_floor'] = ib_floor

        if target < projected_high:
            report_bag['a_stop_confluence'] = True
            report_bag['stop_confluence_reason'] = 'target_below_projected_high'
            return True

        report_bag['a_stop_confluence'] = False
        report_bag['stop_confluence_reason'] = 'target_above_projected_high'
        return False

    def check_zone_confluence(self, current_candle, ib_candle, close, report_bag):
        ib_range = ib_candle.high - ib_candle.low
        ib_1 = ib_candle.high + ib_range
        ib_2 = ib_candle.high + 2 * ib_range
        resistance_zone_1 = ib_1 - current_candle.atr
        resistance_zone_2 = ib_2 - current_candle.atr

        if current_candle.close > ib_candle.high > current_candle.open:
            return True

        if resistance_zone_1 < close < (ib_1 + 0.1 * current_candle.atr):
            report_bag['a_zone_confluence'] = False
            report_bag['zone_confluence_reason'] = 'close_in_resistance_zone_1'
            return False
        if close > resistance_zone_2:
            report_bag['a_zone_confluence'] = False
            report_bag['zone_confluence_reason'] = 'close_above_resistance_zone_2'
            return False

        report_bag['a_zone_confluence'] = True
        return True
    def position_check_confluence(self, entry, stop, report_bag):
        position_size = self.trade_config.risk_amount / (entry - stop)
        if position_size < self.trade_config.min_position_size:
            report_bag['a_position_confluence'] = False
            report_bag['position_confluence_reason'] = 'position_size_below_minimum'
            report_bag['position_size'] = position_size
            return False, position_size
        report_bag['a_position_confluence'] = True
        report_bag['position_size'] = position_size
        return True, position_size
    def time_of_day_confluence(self, pst_time, report_bag):
        if self.trade_config.stop_trade:
            report_bag['a_time_of_day_confluence'] = False
            report_bag['time_of_day_reason'] = 'stop_trade_enabled'
            return False
        cut_off = time(12, 20)
        if pst_time.time() >= cut_off:
            report_bag['a_time_of_day_confluence'] = False
            report_bag['time_of_day_reason'] = 'after_cutoff'
            return False
        report_bag['a_time_of_day_confluence'] = True
        return True

    async def publish_daily_stats(self, daily_stats: DailyStats | None, report_bag: dict | dict[str, str]):
        if daily_stats:
            report_bag.update({
                "z_daily_stats": {
                    "date": daily_stats.date,
                    "open": round(daily_stats.open, 2),
                    "high": round(daily_stats.high, 2),
                    "low": round(daily_stats.low, 2),
                    "close": round(daily_stats.close, 2),
                    "volume": daily_stats.volume,
                    "atr": round(daily_stats.atr, 4) if daily_stats.atr else None,
                    "vwap": round(daily_stats.vwap, 2) if daily_stats.vwap else None,
                    "session_high": round(daily_stats.session_high, 2) if daily_stats.session_high else None,
                    "session_low": round(daily_stats.session_low, 2) if daily_stats.session_low else None,
                    "poc": round(daily_stats.poc, 2) if daily_stats.poc else None
                }
            })

    async def publiush_entry_candle_stats(self, current_candle, name, report_bag: dict | dict[str, str]):
        # Add comprehensive current candle data to report bag
        report_bag.update({
            name: {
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
                "buying_pressure": round(getattr(current_candle, 'buying_pressure', 0), 2),
                "zSignal_present": current_candle.zSignal is not None
            }
        })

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
            if existing_position:
                self.logger.debug(f"Active position already exists for {ticker}, skipping scan")
                return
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


            record_scan = True
            enter_into, stop_loss, target_price = await self.check_entry_conditions(ticker, candles, candles_5min, spy_candles_15min, report_bag)
            # Check entry conditions
            if enter_into:
                self.logger.info(f"Entry conditions met for {ticker}")

                initial_stop_loss = min(stop_loss, candle.low - 1 * TICK_SIZE)
                take_profit = target_price
                if stop_loss <= 0:
                    initial_stop_loss, stop_loss = self.calculate_stop_loss(candle)
                    take_profit = self.calculate_take_profit(candle, candle.close, stop_loss)
                quantity = self.calculate_position_sizing(candle, candle.close, stop_loss, account_risk=self.trade_config.risk_amount)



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
                                report_bag=report_bag,
                                initial_risk_per_share= abs(candle.close - stop_loss),
                                initial_quantity=quantity,
                                actual_stop_loss=stop_loss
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

        # await self.screener_service.check_and_run_half_past()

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


    def get_latest_rsi(self, candles: List[Candle], period: int = 10) -> Optional[float]:
        """
        Get the most recent RSI value from candles

        Returns None if insufficient data
        """
        if len(candles) < period + 1:
            return None

        typical_prices = np.array([candle.typical_price for candle in candles])
        rsi_values = ta.RSI(typical_prices, timeperiod=period)

        latest_rsi = rsi_values[-1]
        return None if np.isnan(latest_rsi) else latest_rsi



    def calculate_adx_tv(self,
            candles: List[Candle],
            length: int = 6,
            avg_length: int = 5,
            attach_to_candles: bool = False,
    ) -> List[Dict[str, Optional[float]]]:
        """
        Calculate DI+, DI-, ADX, and SMA(ADX) using Wilder-style smoothing,
        matching the given Pine Script.

        Args:
            candles: List of Candle objects in chronological order (oldest -> newest)
            length: ADX period (len in Pine)
            avg_length: SMA period for ADX (avg in Pine)
            attach_to_candles: If True, write di_plus, di_minus, adx, adx_sma back to Candle

        Returns:
            List of dicts per candle with keys: 'di_plus', 'di_minus', 'adx', 'adx_sma'
            (values may be None for early candles where not enough data)
        """
        n = len(candles)
        if n < 2:
            # Not enough data to compute anything
            return [{"di_plus": None, "di_minus": None, "adx": None, "adx_sma": None} for _ in candles]

        # Storage
        results: List[Dict[str, Optional[float]]] = []

        # Wilder smoothed values
        smoothed_tr: float = 0.0
        smoothed_dm_plus: float = 0.0
        smoothed_dm_minus: float = 0.0

        # For SMA(ADX)
        adx_values: List[float] = []  # to compute SMA over avg_length

        for i, candle in enumerate(candles):
            if i == 0:
                # First bar: can't compute TR/DM; treat as zeros
                di_plus = di_minus = adx = adx_sma = None
                results.append({
                    "di_plus": di_plus,
                    "di_minus": di_minus,
                    "adx": adx,
                    "adx_sma": adx_sma,
                })
                if attach_to_candles:
                    candle.di_plus = di_plus
                    candle.di_minus = di_minus
                    candle.adx = adx
                    candle.adx_sma = adx_sma
                continue

            prev = candles[i - 1]
            high = candle.high
            low = candle.low
            close = candle.close

            prev_high = prev.high
            prev_low = prev.low
            prev_close = prev.close

            # --- True Range (TR) ---
            tr1 = high - low
            tr2 = abs(high - prev_close)
            tr3 = abs(low - prev_close)
            true_range = max(tr1, tr2, tr3)

            # --- Directional Movements (DM+ / DM-) ---
            up_move = high - prev_high
            down_move = prev_low - low

            dm_plus = up_move if (up_move > 0 and up_move > down_move) else 0.0
            dm_minus = down_move if (down_move > 0 and down_move > up_move) else 0.0

            # --- Wilder smoothing (matching Pine's recursive formula) ---
            # Smoothed = nz(prev) - nz(prev)/length + current
            # Here nz(prev) is just prev value or 0.0, which we already satisfy by init=0.
            smoothed_tr = smoothed_tr - (smoothed_tr / length) + true_range
            smoothed_dm_plus = smoothed_dm_plus - (smoothed_dm_plus / length) + dm_plus
            smoothed_dm_minus = smoothed_dm_minus - (smoothed_dm_minus / length) + dm_minus

            # --- DI+ / DI- ---
            if smoothed_tr == 0:
                di_plus = 0.0
                di_minus = 0.0
            else:
                di_plus = (smoothed_dm_plus / smoothed_tr) * 100.0
                di_minus = (smoothed_dm_minus / smoothed_tr) * 100.0

            # --- DX ---
            sum_di = di_plus + di_minus
            if sum_di == 0:
                dx = 0.0
            else:
                dx = (abs(di_plus - di_minus) / sum_di) * 100.0

            # --- ADX = SMA(DX, length) ---
            adx_values.append(dx)
            if len(adx_values) < length:
                adx = None
            else:
                # Simple moving average of most recent `length` DX values
                window = adx_values[-length:]
                adx = sum(window) / float(length)

            # --- SMA(ADX, avg_length) ---
            # Only compute when we have enough ADX values (non-None)
            if adx is None:
                adx_sma = None
            else:
                # Collect non-None ADX values so far
                # (by construction, adx_values aligns with dx, not with 'adx',
                #  so we build a separate list of valid adx's)
                # Simpler: maintain another list as we go.
                # To avoid complexity, recompute from results.
                # (This is fine for typical candle counts; optimize later if needed.)
                valid_adx_list = [r["adx"] for r in results if r["adx"] is not None]
                valid_adx_list.append(adx)
                if len(valid_adx_list) < avg_length:
                    adx_sma = None
                else:
                    sma_window = valid_adx_list[-avg_length:]
                    adx_sma = sum(sma_window) / float(avg_length)

            result_row = {
                "di_plus": di_plus,
                "di_minus": di_minus,
                "adx": adx,
                "adx_sma": adx_sma,
            }
            results.append(result_row)

            if attach_to_candles:
                candle.di_plus = di_plus
                candle.di_minus = di_minus
                candle.adx = adx
                candle.adx_sma = adx_sma

        return results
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