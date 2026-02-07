"""
Trading Strategy Implementation
"""
import copy
import logging
import math
import sys
from dataclasses import dataclass
from zoneinfo import ZoneInfo
import json
import talib as ta
from typing import Optional, Dict, Any, List, Tuple, Literal
from datetime import datetime, time, timedelta, timezone

from database.models import Candle, TradeSignal, Position, ZigZagSignalType, DailyStats, MMR
from indicators.swings import SwingType, SwingPoint
from database.scan_report_repository import ScanReportRepository
from indicators.zigzag import ZigZagIndicator, ATRIndicator, SuperTrendIndicator, RSIIndicator
from database.connection import DailyStatsService
from config.settings import TICK_SIZE, LAST_TRADING_DAY, SIMULATION_DATE, DATABASE_PATH
import pandas as pd
import numpy as np
import pytz

from simulator.pending_setup_tracker import PendingSetupTracker, TriggerResult
from trading.order_flow_models import TradeAction
from trading.profile_width import ProfileWidth, analyze_profile_width, ProfileWidthResult
from trading.bar_analyzer_enhanced import VolumeConfirmation
from trading.global_bias_filter import GlobalBiasFilter
from trading.hybrid_adaptive_analyzer import HybridAdaptiveAnalyzer, HybridConfig, HybridAnalysisInput, \
    HybridAnalysisResult, SessionPhase
from trading.unified_order_flow_analyzer import OrderFlowAnalyzer, OFConfig, OFSScore, OFSDecision, TradeabilityConfig
from trading.composite_profile_bias import CompositeProfileService
from trading.ib_analyzer import IBAnalyzer, IBAnalysis, IBBias
from trading.cum_delta_tracker import CDTracker, CDGate, CDState, CDGateResult, VolumeSupport, CDMomentum
from trading.trader_gate_keeper import TradeGateKeeper, TradeGate, TradeGateResult
from trading.market_cycle_regime import MarketCycleRegime, IntradayRegimeEngine
from trading.market_structure_context import TradeDecision, IntegratedAnalyzer
from trading.volatility_efficiency_filter import (
    VolatilityEfficiencyFilter,
    VolatilityGate,
    VolatilityConfig,
    VolatilityFilterResult
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# File handler with UTF-8
file_handler = logging.FileHandler('logs/strategy_v16_dec16.log', encoding='utf-8')
file_handler.setLevel(logging.INFO)
file_formatter = logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s')
file_handler.setFormatter(file_formatter)

# Console handler with safe encoding
try:
    # Try to set UTF-8 mode on Windows
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except AttributeError:
    # Python < 3.7 or stdout doesn't support reconfigure
    pass

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(file_formatter)

# Prevent duplicate handlers
if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
    logger.addHandler(file_handler)
if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
    logger.addHandler(console_handler)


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
    use_spy_correlation : bool
    use_spy_filter : bool
    use_sr_levels : bool

    @staticmethod
    def from_json(path: str) -> "TradeConfig":
        with open(path, "r") as f:
            data = json.load(f)
        return TradeConfig(**data)


from dataclasses import dataclass
from enum import Enum
from typing import Optional, List, Tuple


class SetupType(Enum):
    """Setup types for pending triggers"""
    REVERSAL_LONG = "reversal_long"
    REVERSAL_SHORT = "reversal_short"
    CONTINUATION_LONG = "continuation_long"
    CONTINUATION_SHORT = "continuation_short"
    BREAKOUT_LONG = "breakout_long"
    BREAKOUT_SHORT = "breakout_short"
    UNKNOWN = "unknown"


@dataclass
class TriggerTradeDecision:
    """
    Minimal TradeDecision for pending setup triggers.

    Used when a pending setup triggers and needs to pass through
    the full gatekeeper without a complete strategy analysis.
    """
    direction: str  # "long" or "short"
    adjusted_quality: float
    setup: SetupType
    blocked_by: Optional[str] = None

    # R:R fields for R:R gate
    risk_reward: float = 0.0
    rr: float = 0.0  # Alias

    def should_execute_long(self, trigger_as_now: bool = False, stock_ofs_decision: OFSDecision = None ) -> Tuple[bool, str]:
        """Check if long execution is allowed."""
        if self.direction != "long":
            return False, "Not a long setup"
        if self.adjusted_quality < 30:
            return False, f"Long quality too low ({self.adjusted_quality:.0f} < 30)"
        return True, "Long ready - triggered setup"

    def should_execute_short(self, trigger_as_now: bool = False, stock_ofs_decision: OFSDecision = None) -> Tuple[bool, str]:
        """Check if short execution is allowed."""
        if self.direction != "short":
            return False, "Not a short setup"
        if self.adjusted_quality < 30:
            return False, f"Short quality too low ({self.adjusted_quality:.0f} < 30)"
        return True, "Short ready - triggered setup"
class TStrategy:
    def __init__(self,
                 symbol: str,
                 simulation_date: str,
                 lookback: int = 50,
                 last_trading_day: str = None):
        self.historical_5min_data = None

        self.symbol = symbol
        self.etf = None
        self.simulation_date =  datetime.strptime(simulation_date, "%Y-%m-%d").date()
        self.daily_stats_service = DailyStatsService(DATABASE_PATH)
        self.composite_profile_service = CompositeProfileService(DATABASE_PATH)
        self.previous_candle: Optional[Candle] = None
        self.historical_data_loaded = False
        self.historical_data = None
        self.spy_historical_data = None
        self.spy_historical_5min_data = None
        self.trade_config = self.trade_config = TradeConfig.from_json("config/trade_config.json")
        self.last_trading_day = last_trading_day
        self.scan_report_repository = ScanReportRepository()
        self.cfg = OFConfig.for_5min()
        self.tradeability_config_15min = TradeabilityConfig.for_15min()
        self.ib_analyzer = IBAnalyzer()
        self.ib_analysis : Optional[IBAnalysis] = None
        self.cd_tracker = CDTracker()
        self.cd_tracker_15min = CDTracker()
        self.trade_gate = TradeGate()
        self.register_wait_signal = True
        # Add pending setup tracking
        self.pending_tracker = PendingSetupTracker(
            max_bars_valid=5,  # Expire after 5 bars
            max_pending=5,
            allow_opposing=False
        )
        self.bar_idx = 0


    def update_cd_tracker(self, candle: Candle) -> None:
        """Update the Cumulative Delta Tracker with the latest candle"""
        self.cd_tracker.update(candle)

    def update_cd_tracker_15min(self, candle: Candle) -> None:
        """Update the Cumulative Delta Tracker with the latest candle"""
        self.cd_tracker_15min.update(candle)

    def get_cd_state(self) -> CDState:
        """Get the current state of the Cumulative Delta Tracker"""
        return self.cd_tracker.get_state()

    def check_cd_gate(self, setup_type:str) -> CDGateResult:
        """Check if the CD Gate conditions are met for the given candle"""
        return self.trade_gate.check_cd_only(self.get_cd_state(), "long", 70, setup_type)


    def load_historical_data(self, historical_data : List[Candle], historical_5min_data : List[Candle], spy_historical_data : List[Candle], spy_historical_5min_data : List[Candle] ) -> None:
        """Load historical data for indicator calculations"""
        self.scan_report_repository.initialize()
        if len(historical_data) > 0:
            self.historical_data = historical_data
            self.historical_5min_data = historical_5min_data
            self.spy_historical_data = spy_historical_data
            self.spy_historical_5min_data = spy_historical_5min_data
            self.historical_data_loaded = True
            logger.debug(f"Loaded historical data with {len(historical_data)} candles")

    def rolling_slope(self, series, prev_slope=None):
        y = series.values
        x = np.arange(len(y))
        if len(y) < 2:
            return np.nan, "unchanged"
        m, _ = np.polyfit(x, y, 1)
        if prev_slope is None:
            trend = "unchanged"
        elif m > prev_slope:
            trend = "increasing"
        elif m < prev_slope:
            trend = "decreasing"
        else:
            trend = "unchanged"
        return m, trend

    def _prepare_candles_and_indicators(self, candles, candles_5min=None, spy_candles=None, spy_candles_5min=None):
        """
        Prepares indicators on primary candles, optional 5-min candles, and optional SPY candles.
        Returns: (candles, candles_5min, spy_candles) or None if historical data is not loaded.
        """
        if not self.historical_data_loaded:
            logger.warning("Historical data not loaded, cannot check entry conditions")
            return None

        # --- 1) Guard clauses for inputs ---
        candles = candles or []
        candles_5min = candles_5min or []
        spy_candles = spy_candles or []
        spy_candles_5min = spy_candles_5min or []

        # --- 2) ZigZag on available series (guarded) ---
        try:
            zigzag = ZigZagIndicator()
            if candles:
                zigzag.calculate(self.symbol, candles)
            if candles_5min:
                zigzag.calculate(self.symbol, candles_5min)
        except Exception as e:
            logger.exception("ZigZagIndicator calculation failed: %s", e)

        # --- 3) SuperTrend on primary/spy (guarded) ---
        try:
            if candles:
                supertrend_indicator = SuperTrendIndicator()
                candles = supertrend_indicator.calculate(
                    candles,
                    atr_length=20,
                    factor=1,
                    ma_length=10,
                    ma_kind="ema",
                    backfill_initial=True,
                ) or candles
                candles = self.calculate_adx_tv(candles)
        except Exception as e:
            logger.exception("SuperTrend calculation on primary candles failed: %s", e)
        try:
            if candles_5min:
                super_trend_indicator = SuperTrendIndicator()
                candles_5min = super_trend_indicator.calculate(
                    candles_5min,
                    atr_length=18,
                    factor=1.25,
                    ma_length=10,
                    ma_kind="ema",
                    backfill_initial=True,
                ) or candles_5min
                candles_5min = self.calculate_adx_tv(candles_5min, 12, 10)
        except Exception as e:
            logger.exception("SuperTrend calculation on primary candles failed: %s", e)

        try:
            if spy_candles:
                spy_super_trend = SuperTrendIndicator()
                spy_candles = spy_super_trend.calculate(
                    spy_candles,
                    atr_length=20,
                    factor=1,
                    ma_length=10,
                    ma_kind="ema",
                    backfill_initial=True,
                ) or spy_candles
        except Exception as e:
            logger.exception("SuperTrend calculation on SPY candles failed: %s", e)

        # --- 4) ATR on primary (6) and 5-min (10), guarded ---
        try:
            if candles:
                atr_indicator = ATRIndicator(period=10)
                for i, c in enumerate(candles):
                    prev_c = candles[i - 1] if i > 0 else None
                    c.atr = atr_indicator.add_candle(c, prev_c)
                rsi_indicator = RSIIndicator(period=6)
                for i, c in enumerate(candles):
                    prev = candles[i - 1] if i > 0 else None
                    c.rsi = rsi_indicator.add_candle(c, prev)
        except Exception as e:
            logger.exception("ATR(6) calculation on primary candles failed: %s", e)

        try:
            if candles_5min:
                atr_10_indicator = ATRIndicator(period=12)
                for i, c5 in enumerate(candles_5min):
                    prev_c5 = candles_5min[i - 1] if i > 0 else None
                    c5.atr = atr_10_indicator.add_candle(c5, prev_c5)
                rsi = RSIIndicator(period=12)

                for i, candle in enumerate(candles_5min):
                    prev = candles_5min[i - 1] if i > 0 else None
                    candle.rsi = rsi.add_candle(candle, prev)

        except Exception as e:
            logger.exception("ATR(10) calculation on 5-min candles failed: %s", e)

        try:
            if spy_candles_5min:
                atr_10_indicator = ATRIndicator(period=12)
                for i, c5 in enumerate(spy_candles_5min):
                    prev_c5 = spy_candles_5min[i - 1] if i > 0 else None
                    c5.atr = atr_10_indicator.add_candle(c5, prev_c5)
        except Exception as e:
            logger.exception("ATR(10) calculation on 5-min candles failed: %s", e)
        # --- 5) Order Flow enrichment per session (guarded) ---
        try:
            ofa = OrderFlowAnalyzer()
            if candles:
                candles = ofa.enrich_all_sessions(candles) or candles
            if spy_candles:
                spy_candles = ofa.enrich_all_sessions(spy_candles) or spy_candles
            if candles_5min:
                candles_5min = ofa.enrich_all_sessions(candles_5min) or candles_5min
        except Exception as e:
            logger.exception("EnhancedOrderFlowAnalyzer enrichment failed: %s", e)

        # Keep historical_data for downstream logic if we have it
        if candles:
            self.historical_data = candles
            current_candle = candles[-1]
        else:
            current_candle = None

        try:
            if spy_candles and current_candle:
                today = current_candle.timestamp.date()

                cum_vol = 0
                cum_pv = 0.0  # Σ(typical * vol)
                cum_pv2 = 0.0  # Σ(typical^2 * vol)  -> enables variance: E[x^2] - (E[x])^2

                for sc in spy_candles:
                    # Only process today's candles
                    if sc.timestamp.date() != today:
                        # Optional: reset running stats when day changes if list spans multiple days
                        continue

                    typical = (sc.high + sc.low + sc.close) / 3.0
                    vol = max(int(getattr(sc, "volume", 0) or 0), 0)

                    # Update running sums
                    if vol > 0:
                        cum_vol += vol
                        cum_pv += typical * vol
                        cum_pv2 += (typical * typical) * vol

                    # Compute VWAP and bands if we have volume
                    if cum_vol > 0:
                        vwap_val = cum_pv / cum_vol
                        # Population variance for volume-weighted samples:
                        # Var = (Σ w*x^2 / Σ w) - (Σ w*x / Σ w)^2
                        variance = (cum_pv2 / cum_vol) - (vwap_val * vwap_val)
                        if variance < 0:
                            # Numerical guard
                            variance = 0.0
                        std_dev = variance ** 0.5

                        # Set fields on the SPY candle
                        sc.vwap = round(vwap_val, 4)
                        sc.vwap_upper = round(vwap_val + std_dev, 4)
                        sc.vwap_lower = round(vwap_val - std_dev, 4)

                        # Derived metrics (guard against divide by zero)
                        bw = (sc.vwap_upper - sc.vwap_lower) if (
                                    sc.vwap_upper is not None and sc.vwap_lower is not None) else None
                        sc.band_width = round(bw, 4) if bw is not None else None
                        sc.band_width_pct = round((bw / vwap_val) * 100.0, 4) if (bw is not None and vwap_val) else None
                    else:
                        # No volume yet; ensure fields exist
                        sc.vwap = getattr(sc, "vwap", None)
                        sc.vwap_upper = getattr(sc, "vwap_upper", None)
                        sc.vwap_lower = getattr(sc, "vwap_lower", None)
                        sc.band_width = getattr(sc, "band_width", None)
                        sc.band_width_pct = getattr(sc, "band_width_pct", None)
            if spy_candles_5min and current_candle:
                today = current_candle.timestamp.date()

                cum_vol = 0
                cum_pv = 0.0  # Σ(typical * vol)
                cum_pv2 = 0.0  # Σ(typical^2 * vol)  -> enables variance: E[x^2] - (E[x])^2

                for sc in spy_candles_5min:
                    # Only process today's candles
                    if sc.timestamp.date() != today:
                        # Optional: reset running stats when day changes if list spans multiple days
                        continue

                    typical = (sc.high + sc.low + sc.close) / 3.0
                    vol = max(int(getattr(sc, "volume", 0) or 0), 0)

                    # Update running sums
                    if vol > 0:
                        cum_vol += vol
                        cum_pv += typical * vol
                        cum_pv2 += (typical * typical) * vol

                    # Compute VWAP and bands if we have volume
                    if cum_vol > 0:
                        vwap_val = cum_pv / cum_vol
                        # Population variance for volume-weighted samples:
                        # Var = (Σ w*x^2 / Σ w) - (Σ w*x / Σ w)^2
                        variance = (cum_pv2 / cum_vol) - (vwap_val * vwap_val)
                        if variance < 0:
                            # Numerical guard
                            variance = 0.0
                        std_dev = variance ** 0.5

                        # Set fields on the SPY candle
                        sc.vwap = round(vwap_val, 4)
                        sc.vwap_upper = round(vwap_val + std_dev, 4)
                        sc.vwap_lower = round(vwap_val - std_dev, 4)

                        # Derived metrics (guard against divide by zero)
                        bw = (sc.vwap_upper - sc.vwap_lower) if (
                                sc.vwap_upper is not None and sc.vwap_lower is not None) else None
                        sc.band_width = round(bw, 4) if bw is not None else None
                        sc.band_width_pct = round((bw / vwap_val) * 100.0, 4) if (bw is not None and vwap_val) else None
                    else:
                        # No volume yet; ensure fields exist
                        sc.vwap = getattr(sc, "vwap", None)
                        sc.vwap_upper = getattr(sc, "vwap_upper", None)
                        sc.vwap_lower = getattr(sc, "vwap_lower", None)
                        sc.band_width = getattr(sc, "band_width", None)
                        sc.band_width_pct = getattr(sc, "band_width_pct", None)

        except Exception as e:
            logger.exception("SPY VWAP/bands calculation failed: %s", e)
        try:
            if candles and current_candle:
                today = current_candle.timestamp.date()

                can_cum_can_vol = 0
                can_cum_pv = 0.0  # Σ(can_typical * can_vol)
                can_cum_pv2 = 0.0  # Σ(can_typical^2 * can_vol)  -> enables variance: E[x^2] - (E[x])^2

                for can in candles:
                    # Only process today's candles
                    if can.timestamp.date() != today:
                        # Optional: reset running stats when day changes if list spans multiple days
                        continue

                    can_typical = (can.high + can.low + can.close) / 3.0
                    can_vol = max(int(getattr(can, "volume", 0) or 0), 0)

                    # Update running sums
                    if can_vol > 0:
                        can_cum_can_vol += can_vol
                        can_cum_pv += can_typical * can_vol
                        can_cum_pv2 += (can_typical * can_typical) * can_vol

                    # Compute VWAP and bands if we have can_volume
                    if can_cum_can_vol > 0:
                        vwap_val = can_cum_pv / can_cum_can_vol
                        # Population variance for can_volume-weighted samples:
                        # Var = (Σ w*x^2 / Σ w) - (Σ w*x / Σ w)^2
                        variance = (can_cum_pv2 / can_cum_can_vol) - (vwap_val * vwap_val)
                        if variance < 0:
                            # Numerical guard
                            variance = 0.0
                        std_dev = variance ** 0.5

                        # Set fields on the SPY candle
                        can.vwap = round(vwap_val, 4)
                        can.vwap_upper = round(vwap_val + std_dev, 4)
                        can.vwap_lower = round(vwap_val - std_dev, 4)

                        # Derived metrics (guard against divide by zero)
                        bw = (can.vwap_upper - can.vwap_lower) if (
                                can.vwap_upper is not None and can.vwap_lower is not None) else None
                        can.band_width = round(bw, 4) if bw is not None else None
                        can.band_width_pct = round((bw / vwap_val) * 100.0, 4) if (
                                    bw is not None and vwap_val) else None
                    else:
                        # No can_volume yet; ensure fields exist
                        can.vwap = getattr(can, "vwap", None)
                        can.vwap_upper = getattr(can, "vwap_upper", None)
                        can.vwap_lower = getattr(can, "vwap_lower", None)
                        can.band_width = getattr(can, "band_width", None)
                        can.band_width_pct = getattr(can, "band_width_pct", None)
        except Exception as e:
            logger.exception("Candles 15min VWAP/bands calculation failed: %s", e)
        try:
            if candles_5min and current_candle:
                today = current_candle.timestamp.date()

                can_5_cum_can_vol = 0
                can_5_cum_pv = 0.0  # Σ(can_typical * can_vol)
                can_5_cum_pv2 = 0.0  # Σ(can_typical^2 * can_vol)  -> enables variance: E[x^2] - (E[x])^2

                for can in candles_5min:
                    # Only process today's candles
                    if can.timestamp.date() != today:
                        # Optional: reset running stats when day changes if list spans multiple days
                        continue

                    can_typical = (can.high + can.low + can.close) / 3.0
                    can_vol = max(int(getattr(can, "volume", 0) or 0), 0)

                    # Update running sums
                    if can_vol > 0:
                        can_5_cum_can_vol += can_vol
                        can_5_cum_pv += can_typical * can_vol
                        can_5_cum_pv2 += (can_typical * can_typical) * can_vol

                    # Compute VWAP and bands if we have can_volume
                    if can_5_cum_can_vol > 0:
                        vwap_val = can_5_cum_pv / can_5_cum_can_vol
                        # Population variance for can_volume-weighted samples:
                        # Var = (Σ w*x^2 / Σ w) - (Σ w*x / Σ w)^2
                        variance = (can_5_cum_pv2 / can_5_cum_can_vol) - (vwap_val * vwap_val)
                        if variance < 0:
                            # Numerical guard
                            variance = 0.0
                        std_dev = variance ** 0.5

                        # Set fields on the SPY candle
                        can.vwap = round(vwap_val, 4)
                        can.vwap_upper = round(vwap_val + std_dev, 4)
                        can.vwap_lower = round(vwap_val - std_dev, 4)

                        # Derived metrics (guard against divide by zero)
                        bw = (can.vwap_upper - can.vwap_lower) if (
                                can.vwap_upper is not None and can.vwap_lower is not None) else None
                        can.band_width = round(bw, 4) if bw is not None else None
                        can.band_width_pct = round((bw / vwap_val) * 100.0, 4) if (
                                bw is not None and vwap_val) else None
                    else:
                        # No can_volume yet; ensure fields exist
                        can.vwap = getattr(can, "vwap", None)
                        can.vwap_upper = getattr(can, "vwap_upper", None)
                        can.vwap_lower = getattr(can, "vwap_lower", None)
                        can.band_width = getattr(can, "band_width", None)
                        can.band_width_pct = getattr(can, "band_width_pct", None)
        except Exception as e:
            logger.exception("Candles 5min VWAP/bands calculation failed: %s", e)

        return candles, candles_5min, spy_candles, spy_candles_5min
    def update_historical_data(self, candle: Candle, spy_candle: Candle, candle_15min:Candle, spy_candle_15min:Candle) -> None:
        if candle_15min is not None:
            self.historical_data += [candle_15min]
        candles = self.historical_data
        if spy_candle_15min is not None:
            self.spy_historical_data += [spy_candle_15min]
        self.historical_5min_data += [candle]
        self.spy_historical_5min_data += [spy_candle]

    def process(self, candles_1min: List[Candle], spy_candles_1min: List[Candle], candle: Candle, spy_candle: Candle,
                candle_15min: Optional[Candle] = None, spy_candle_15min: Optional[Candle] = None) -> Tuple[
        Optional[TradeSignal], Dict[str, Any]]:
        """
        Check if entry conditions are met for a long position.

        Entry Conditions:
        - ZigZag indicator shows uptrend on 15min candle
        - No existing position

        Args:
            candle: Current candle to evaluate

        Returns:
            TradeSignal if conditions met, None otherwise
        """
        pst_timezone = pytz.timezone('US/Pacific')
        if not self.historical_data_loaded:
            logger.warning("Historical data not loaded, cannot check entry conditions")
            return None, {}

        ticker = self.symbol
        report_bag = {
            "ticker": ticker,
            "timestamp": candle.timestamp.isoformat()
        }

        if candle_15min is not None:
            self.historical_data.append(candle_15min)
        candles = self.historical_data

        if spy_candle_15min is not None:
            self.spy_historical_data.append(spy_candle_15min)
        spy_candles = self.spy_historical_data

        self.historical_5min_data.append(candle)
        candles_5min = self.historical_5min_data

        self.spy_historical_5min_data.append(spy_candle)
        spy_candles_5min = self.spy_historical_5min_data

        candles, candles_5min, spy_candles, spy_candles_5min = self._prepare_candles_and_indicators(candles,
                                                                                                    candles_5min,
                                                                                                    spy_candles,
                                                                                                    spy_candles_5min)
        current_candle = candles_5min[-1]

        record_scan = False
        if (
                candle.zSignal is not None and candle.zSignal.signal_type == ZigZagSignalType.BOTTOM
        ) or candle.is_strong_bull_bar:
            record_scan = True

        signal = None


        ##### SPY VWAP and Bands Calculation #####
        entry_signal, stop_loss, target_price, etf, risk_multiplier, result_dict = self.check_entry_conditions(ticker, candles_1min, spy_candles_1min,
                                                                                                               candles, candles_5min,
                                                                                                               spy_candles, spy_candles_5min, report_bag)
        if entry_signal:
            signal = TradeSignal(
                        timestamp=current_candle.timestamp,
                        symbol=self.symbol,
                        sector=etf,
                        signal_type="BUY",
                        price=current_candle.close,
                        confidence=0.8,
                        indicator_values={
                            "candle_close": current_candle.close
                        },
                        stop_loss=stop_loss,
                        target_price=target_price,
                        risk_multiplier=risk_multiplier
                    )
        # ========== NEW: Register pending if it's a wait signal ==========
        if not entry_signal and result_dict and self._is_wait_signal(result_dict) and self.register_wait_signal:
            self._register_pending_setup(result_dict, candle)
        if record_scan:
            # Save scan report to database
            try:
                self.scan_report_repository.add_scan_report(ticker, report_bag)
                # self.logger.debug(f"Scan report saved for {ticker}")
            except Exception as e:
                logger.error(f"Failed to save scan report for {ticker}: {e}", exc_info=True)

        return signal, result_dict

    def _is_wait_signal(self, result_dict:Dict[str, Any]) -> bool:
        """Check if signal is a wait (pending) setup"""
        # Adapt based on your EntrySignal structure
        signal_type = result_dict["adjusted_signal"] or ''
        return 'wait_l' in signal_type.lower()

    def _register_pending_setup(self, result_dict:Dict[str, Any], candle: Candle) -> None:
        """Register a wait signal as pending setup"""
        direction = result_dict["direction"]
        if direction != "long" :
            return
        if candle.composite_delta < 0:
            return
        # if not result_dict["volatility_efficiency_allow_trade"]:
        #     return
        # msc_decision = result_dict["trade_decision"]
        # if msc_decision.range_spent_pct > 75:
        #     return
        # if result_dict["adjusted_quality"] < 75:
        #     return
        self.pending_tracker.add_pending_setup(
            setup_type=result_dict["setup"],
            direction=direction,
            trigger_price=result_dict["trigger_price"],

            stop_price=round(result_dict["stop_price"], 2),
            target_price=result_dict["target_price"],
            long_targets=result_dict["long_targets"],
            bar_idx=self.bar_idx,
            setup_quality=result_dict["adjusted_quality"],
            reason=''
        )
        logger.debug(f"Registered pending {direction} @ {result_dict["trigger_price"]}")

    def _create_entry_from_trigger(self, trigger: TriggerResult, candle: Candle, target_price: float) -> TradeSignal:
        """Convert triggered pending setup to entry signal"""
        return TradeSignal(
            timestamp=candle.timestamp,
            symbol=self.symbol,
            sector=self.etf,
            signal_type="BUY",
            price=candle.close,
            confidence=0.8,
            indicator_values={
                "candle_close": candle.close
            },
            stop_loss=trigger.setup.stop_price,
            target_price= target_price,
            risk_multiplier=1.0
        )
    def apply_etf_mmr_gate(
            self,
            etf_mmr: MMR,
            direction: str,  # "long" | "short"
            score: float,  # dominant trade score
            confidence: float,
            signal_strength: str,
    ) -> Tuple[bool, str]:
        """
        Returns (allowed, reason)
        ETF MMR is a permission layer, not a scorer.
        """

        # Strong trend ETF
        if etf_mmr == MMR.MOMENTUM_UP:
            if direction == "short":
                if score < 82 or confidence < 70 or signal_strength not in ("strong", "very_strong"):
                    return False, "ETF MOMENTUM_UP blocks weak shorts"
            return True, "ETF MOMENTUM_UP allows"

        if etf_mmr == MMR.MOMENTUM_DOWN:
            if direction == "long":
                if score < 82 or confidence < 70 or signal_strength not in ("strong", "very_strong"):
                    return False, "ETF MOMENTUM_DOWN blocks weak longs"
            return True, "ETF MOMENTUM_DOWN allows"

        # Rotation ETF
        if etf_mmr == MMR.ROTATION_OR_BALANCE:
            if score < 65 or confidence < 55:
                return False, "ETF ROTATION requires higher quality"
            return True, "ETF ROTATION allows selective trade"

        # Defensive ETF
        if etf_mmr == MMR.DEFENSIVE_CHOP_RISK:
            if score < 72 or confidence < 65 or signal_strength == "weak":
                return False, "ETF DEFENSIVE blocks low-quality trades"
            return True, "ETF DEFENSIVE allows only strong setups"

        # Exhaustion ETF
        if etf_mmr == MMR.EXHAUSTION_REVERSE_PRONE:
            # Only allow reversal-style strength
            if score < 78 or confidence < 70:
                return False, "ETF EXHAUSTION allows only clean fades"
            return True, "ETF EXHAUSTION allows reversal"

        return True, "ETF default allow"

    def sanitize_for_console(self, text: str) -> str:
        """Remove or replace non-ASCII characters for console output"""
        return text.encode('ascii', errors='replace').decode('ascii')



    def ofs_write_to(self, decision, score, notes, prefix=""):
        """
        Appends order flow decision and score details to the notes list.
        """

        notes.append(f"{prefix}-[OFS] entry_quality_score: {score.entry_quality_score:.1f}")
        notes.append(f"{prefix}-[OFS] long_score: {score.long_score:.1f}")
        notes.append(f"{prefix}-[OFS] short_score: {score.short_score:.1f}")
        notes.append(f"{prefix}-[OFS] net_score: {score.net_score:.1f}")
        notes.append(f"{prefix}-[OFS] confidence: {score.confidence:.1f}")
        notes.append(f"{prefix}-[OFS] signal_strength: {score.signal_strength.name}")
        notes.append(f"{prefix}-[OFS] entry_quality: {score.entry_quality.name}")
        notes.append(f"{prefix}-[OFS] conviction: {decision.conviction}")
        notes.append(f"{prefix}-[OFS] position_size: {decision.position_size}")
        notes.append(f"{prefix}-[OFS] effective_mmr: {decision.effective_mmr}")
        notes.append(f"{prefix}-[OFS] intraday_mmr: {decision.intraday_mmr}")
        notes.append(f"{prefix}-[OFS] flow_direction: {decision.flow_direction}")
        notes.append(f"{prefix}-[OFS] flow_energy: {round(decision.flow_energy, 2)}")
        notes.append(f"{prefix}-[OFS] exhaustion_score: {round(decision.exhaustion_score, 2)}")
        notes.append(f"{prefix}-[OFS] reasons_for: {decision.reasons_for}")
        notes.append(f"{prefix}-[OFS] reasons_against: {decision.reasons_against}")
        return notes

    def check_entry_conditions(self, ticker: str, candles_1min:List[Candle], spy_candles_1min:List[Candle], candles_15min, candles_5min, spy_candles, spy_candles_5min, report_bag: dict = None) -> Tuple[bool, float, float, str, float, Dict[str,Any]]:
        risk_multiplier = 1.0
        self.register_wait_signal = True
        result: dict = {}
        MAX_MINUTES_FROM_SESSION_START = 344 # until 12.14 PM PST
        # If your DB candles are naive UTC, make them aware
        UTC = ZoneInfo("UTC")
        for c in candles_1min:
            if c.timestamp.tzinfo is None:
                c.timestamp = c.timestamp.replace(tzinfo=UTC)
        for c in candles_5min:
            if c.timestamp.tzinfo is None:
                c.timestamp = c.timestamp.replace(tzinfo=UTC)
        for c in candles_15min:
            if c.timestamp.tzinfo is None:
                c.timestamp = c.timestamp.replace(tzinfo=UTC)
        for c in spy_candles_1min:
            if c.timestamp.tzinfo is None:
                c.timestamp = c.timestamp.replace(tzinfo=UTC)
        for c in spy_candles_5min:
            if c.timestamp.tzinfo is None:
                c.timestamp = c.timestamp.replace(tzinfo=UTC)
        for c in spy_candles:
            if c.timestamp.tzinfo is None:
                c.timestamp = c.timestamp.replace(tzinfo=UTC)

        current_candle = candles_15min[-1]
        current_candle_5min = candles_5min[-1]
        if current_candle.vwap_upper is None:
            current_candle.vwap_upper = current_candle.vwap
            current_candle.vwap_lower = current_candle.vwap
        do_trade_signal = False
        etf = "SPY"
        stop_loss = 0.0
        target_price = 0.0
        todays_candles_15min = [candle for candle in candles_15min if candle.timestamp.date() == self.simulation_date]
        today_5min_candles = [candle for candle in candles_5min if candle.timestamp.date() == self.simulation_date]
        today_spy_candles_15min = [candle for candle in spy_candles if candle.timestamp.date() == self.simulation_date]
        if len(today_5min_candles) < 3:
            return  do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result
        ib_candle:Candle = todays_candles_15min[0]
        spy_ib_candle = today_spy_candles_15min[0]

        # if ib_candle.is_red and ib_candle.close < ib_candle.ema39 and ib_candle.is_bear_bar:
        #     return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result

        minutes_elapsed = (candles_15min[-1].timestamp - ib_candle.timestamp).total_seconds() / 60  # assuming timestamps in seconds

        if minutes_elapsed >= MAX_MINUTES_FROM_SESSION_START:
            return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result
        low_of_day = min(candle.low for candle in today_5min_candles) if len(candles_5min) > 0 else None
        prev_list_of_daily_stats = self.daily_stats_service.load_last_n_days(ticker, self.last_trading_day, 3)
        daily_trend = self.analyze_daily_trend(prev_list_of_daily_stats)
        logger.info(daily_trend)
        daily_stats =  self.daily_stats_service.get_daily_stats(ticker, self.last_trading_day)
        etf = daily_stats.etf if daily_stats else "SPY"
        etf_prev_list_of_daily_stats = self.daily_stats_service.load_last_n_days(etf, self.last_trading_day, 3)


        ts_utc = candles_5min[-1].timestamp.replace(tzinfo=timezone.utc)
        pst_time = ts_utc.astimezone(ZoneInfo("America/Los_Angeles"))

        etf_ofs_result = self.get_ofs_result(etf, spy_candles, spy_candles_1min, spy_candles_5min, spy_ib_candle, etf_prev_list_of_daily_stats, True, True)
        etf_ofa_decision: OFSDecision = etf_ofs_result.decision
        etf_ofs_score = etf_ofs_result.score
        notes = []
        notes = self.ofs_write_to(etf_ofa_decision, etf_ofs_score, notes, prefix=etf)
        stk_ofs_result = self.get_ofs_result(ticker, candles_15min, candles_1min, candles_5min, ib_candle, prev_list_of_daily_stats, True)
        stk_ofa_decision: OFSDecision = stk_ofs_result.decision
        stk_ofs_score = stk_ofs_result.score
        notes = self.ofs_write_to(stk_ofa_decision, stk_ofs_score, notes, prefix=ticker)
        bias_filter = GlobalBiasFilter(
            flow_energy_min=20.0,
            net_score_min=12 if stk_ofs_result.phase == SessionPhase.MATURE else 4.0,
            exhaustion_max=50.0,
            confidence_min=50.0,
            fade_exhaustion_min=60.0
        )

        # Example ETF signal (bullish but exhausted)
        etf_signal = {
            'flow_direction': etf_ofa_decision.flow_direction,
            'flow_energy': etf_ofa_decision.flow_energy,
            'net_score': etf_ofs_score.net_score,
            'exhaustion_score': etf_ofa_decision.exhaustion_score,
            'confidence': etf_ofa_decision.confidence,
        }
        # Check ETF bias
        global_bias = bias_filter.check_etf_bias(etf_signal)


        etf_ofs_override = stk_ofa_decision.effective_mmr == "MOMENTUM_UP"  and stk_ofa_decision.intraday_mmr == "MOMENTUM_UP"

        if etf_ofs_override:
            global_bias.allow_long = True


        if self.ib_analysis is None:
            self.ib_analysis = self.ib_analyzer.analyze(ib_candle, candles_1min[:15], today_5min_candles[:3])

        # if self.ib_analysis.is_strong_bearish:
        #     return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result

        profile_result = analyze_profile_width(daily_stats)
        if profile_result.width in (ProfileWidth.WIDE, ProfileWidth.VERY_WIDE) and ib_candle.close < daily_stats.poc:
            return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result

        # ========== NEW: Check pending setups first ==========
        triggers = self.pending_tracker.process_bar(
            current_bar=candles_5min[-1],
            current_bar_idx=self.bar_idx,
            atr=candles_5min[-1].atr if candles_5min[-1].atr else 0,
        )

        if triggers:
            trigger = triggers[0]
            setup = trigger.setup

            # Check if price ran too far past trigger
            # slippage = abs(candle.close - setup.trigger_price) / setup.trigger_price
            # RR Check here
            target = setup.target_price
            if setup.target_price < current_candle_5min.close:
                long_targets = setup.long_targets
                # Sort the long_targets list
                sorted_targets = sorted(long_targets)

                # Find the first price above candle.close
                target = next((price for price in sorted_targets if price > current_candle_5min.close), None) or target

            if target <= current_candle_5min.close + 0.5 * current_candle_5min.atr:  # More than 0.5% slippage
                # Price moved too far - invalidate and re-analyze
                logger.info(f"[STR] Pending setup trigger found amd skipping due to slippage. Target: {target}, Close: {current_candle_5min.close}")
                self.pending_tracker.cancel_all()

            else:


                gate_result = self.check_trigger_gate(
                    setup=setup,
                    candle=current_candle_5min,
                    target_price=target,
                    session_open = ib_candle.open,
                    etf_ofs_score=etf_ofs_score,
                    etf_ofs_decision=etf_ofa_decision,
                    stock_ofs_score=stk_ofs_score,
                    stock_ofs_decision=stk_ofa_decision
                )
                logger.info(f"[STR] Pending setup trigger found amd gate result: {gate_result.execute}")
                gate_result.write_to(notes, "[TRIGGER GATE] ")

                range_vs_atr = (current_candle_5min.range or 0.0) / current_candle_5min.atr
                if gate_result.execute  and range_vs_atr < 2:
                    # Good trigger - use it
                    do_trade_signal = True
                    # return TradeSignal(
                    #     timestamp=candle.timestamp,
                    #     symbol=self.symbol,
                    #     sector=self.etf,
                    #     signal_type="BUY",
                    #     price=candle.close,
                    #     confidence=0.8,
                    #     indicator_values={
                    #         "candle_close": candle.close
                    #     },
                    #     stop_loss=trigger.setup.stop_price,
                    #     target_price=target_price,
                    #     risk_multiplier=1.0
                    # )
                    # entry_signal = self._create_entry_from_trigger(trigger, candles_5min[-1], target)
                    return do_trade_signal, trigger.setup.stop_price, target, self.etf, risk_multiplier, result
                else:
                    self.pending_tracker.cancel_all()

        execute = False
        reason = ""
        msc_decision:TradeDecision = None

        if len(todays_candles_15min) >= 6 and len(today_5min_candles) % 3 != 0:
            return  do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result
        vol_result = None
        block_wait_trigger = False
        if self.ib_analysis.bias in (IBBias.STRONG_BEARISH,
                                     IBBias.BEARISH) and current_candle_5min.close < daily_stats.ema20:  # < self.daily_stats.ema39:

            block_wait_trigger = True
            if ib_candle.close < ib_candle.ema39 and self.ib_analysis.bias == IBBias.STRONG_BEARISH:
                return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result

        ema39 = candles_15min[-1].ema39
        above_ema39 = current_candle_5min.vwap > ema39 or current_candle.close > ema39
        # if daily_trend["down_score"] >= 4 and not above_ema39:
        #     return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result
        #
        if daily_trend["down_score"] >= 4 and (current_candle_5min.close < ib_candle.high or self.cd_tracker.get_state().rvol_cum <= 0.84 ) :
            return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result
        if current_candle.ema39_slope < -0.05 :
            logger.info("EMA39 slope too negative")
            return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result
        if current_candle.close < ema39 and  daily_trend["down_score"] > 6:
            return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result
        if current_candle.ema39_slope < -0.02:
            block_wait_trigger = True
        band_multiplier = 4.0
        atr = candles_15min[-1].atr
        if self.ib_analysis.bias == IBBias.STRONG_BULLISH and ib_candle.open > ema39 + 2 * ib_candle.atr and ib_candle.close < ema39 + 3.5 * ib_candle.atr:
            band_multiplier = 5
        if etf_ofs_override:
            if ib_candle.close > ib_candle.ema39 + 3 * ib_candle.atr:
                band_multiplier = 6.0
            else:
                band_multiplier = 5.0
        msc_config_15min = {'allow_ib_trades': True, 'session_config': 'orb_15min', 'band_multiplier': band_multiplier}
        msc_analyzer_15min = IntegratedAnalyzer(bar_timeframe_minutes=15, config=msc_config_15min)
        execute_15min = False
        msc_analyzer_15min.set_prior_day(
            high=daily_stats.high, low=daily_stats.low, close=daily_stats.close, poc=daily_stats.poc,
            vah=daily_stats.session_high, val=daily_stats.session_low
        )

        if len(todays_candles_15min) >=6:

            cd_state = self.cd_tracker_15min.get_state()

            result = msc_analyzer_15min.analyze(todays_candles_15min, ema39, atr, daily_stats.atr, cd_momentum=cd_state.cd_momentum.value)

            msc_decision = result["trade_decision"]
            adj_quality = result.get("adjusted_quality")
            if len(todays_candles_15min) > 13 and  cd_state.volume_support ==VolumeSupport.VERY_WEAK:
                block_wait_trigger = True
            if cd_state.cd_momentum == CDMomentum.STRONG_SELLING and self.cd_tracker_15min.get_state().cd_momentum == CDMomentum.STRONG_SELLING:
                block_wait_trigger = True
            if result["structure_allows_short"] == True:
                block_wait_trigger  = True
            # if self._is_wait_signal(result):
            #     msc_config_5min = {'allow_ib_trades': True, 'band_multiplier': band_multiplier}
            #     msc_analyzer_5min = IntegratedAnalyzer(bar_timeframe_minutes=5, config=msc_config_5min)
            #
            #     msc_analyzer_5min.set_prior_day(
            #         high=daily_stats.high, low=daily_stats.low, close=daily_stats.close, poc=daily_stats.poc,
            #         vah=daily_stats.session_high, val=daily_stats.session_low
            #     )
            #     cd_state_5min = self.cd_tracker.get_state()
            #     result_5min = msc_analyzer_5min.analyze(today_5min_candles, ema39, atr, daily_stats.atr, cd_momentum=cd_state_5min.cd_momentum.value)
            #     if cd_state_5min.cd_momentum == CDMomentum.STRONG_SELLING:
            #         block_wait_trigger = True
            #     msc_decision_5min = result_5min["trade_decision"]
            #     adj_quality_5min = result_5min.get("adjusted_quality")
            #     trade_gate_result_5min = self.trade_gate.should_execute_long(msc_decision_5min, cd_state_5min,
            #                                                             self.ib_analysis, candles_5min[-1].close,
            #                                                             ib_candle.open, (adj_quality_5min > 70 and block_wait_trigger == False),
            #                                                             50, etf_ofs_score, etf_ofa_decision,
            #                                                             stk_ofs_score, stk_ofa_decision)
            #     if trade_gate_result_5min.execute:
            #         block_wait_trigger = False
            #     elif self._is_wait_signal(result_5min):
            #         block_wait_trigger = False
            #     else:
            #         block_wait_trigger = True

            trade_gate_result = self.trade_gate.should_execute_long(msc_decision, self.cd_tracker_15min.get_state(),
                                                                    self.ib_analysis, candles_15min[-1].close,
                                                                    ib_candle.open, (adj_quality > 70 and block_wait_trigger == False), 50, etf_ofs_score, etf_ofa_decision, stk_ofs_score, stk_ofa_decision)
            execute = trade_gate_result.execute #and etf_ofa_decision.allow_trade
            reason = trade_gate_result.reason


            cd_state.write_to(notes, prefix="[CD STATE] ")
            # if todays_candles_15min[-1].cum_delta_session:
            #     execute = execute and todays_candles_15min[-1].cum_delta_session > 0
            #     result["is_15min_cumulative_delta_positive"] = todays_candles_15min[-1].cum_delta_session > 0
            # =========================================================================
            # NEW: Apply Volatility/Efficiency Gate
            # =========================================================================
            volatility_filter = VolatilityEfficiencyFilter()
            vol_result = volatility_filter.evaluate(
                todays_candles_15min=todays_candles_15min,
                prev_daily_stats=prev_list_of_daily_stats,
                current_atr=todays_candles_15min[-1].atr,
                current_ib_candle=ib_candle
            )
            result["volatility_efficiency_allow_trade"] = vol_result.allow_trade
        else:
            msc_config_5min = {'allow_ib_trades': True, 'band_multiplier': band_multiplier}
            msc_analyzer_5min = IntegratedAnalyzer(bar_timeframe_minutes=5, config=msc_config_5min)

            msc_analyzer_5min.set_prior_day(
                high=daily_stats.high, low=daily_stats.low, close=daily_stats.close, poc=daily_stats.poc,
                vah=daily_stats.session_high, val=daily_stats.session_low
            )
            cd_state_5min = self.cd_tracker.get_state()
            result = msc_analyzer_5min.analyze(today_5min_candles, ema39, atr, daily_stats.atr, cd_momentum=cd_state_5min.cd_momentum.value)
            if cd_state_5min.cd_momentum == CDMomentum.STRONG_SELLING:
                block_wait_trigger = True
            msc_decision = result["trade_decision"]
            adj_quality = result.get("adjusted_quality")
            trade_gate_result = self.trade_gate.should_execute_long(msc_decision,cd_state_5min, self.ib_analysis, candles_5min[-1].close, ib_candle.open, (adj_quality > 70 and block_wait_trigger == False), 50, etf_ofs_score, etf_ofa_decision, stk_ofs_score, stk_ofa_decision )
            execute = trade_gate_result.execute
            reason = trade_gate_result.reason
            cd_state_5min.write_to(notes, prefix="[CD STATE] ")
            result["volatility_efficiency_allow_trade"] = True  # No vol/eff filter on 5min
        if current_candle_5min.vwap < ema39:
            logger.info("VWAP below EMA39, skipping long entries")
        msc_decision.compact_write_to(notes)
        trade_gate_result.write_to(notes)
        # logger.info(f"{ticker} - {pst_time.strftime('%Y-%m-%d %H:%M:%S')}")
        # logger.info("------------------------------------------------------------------------------")
        # idx = 1
        # for i, note in enumerate(notes):
        #     try:
        #         logger.info(f"{idx}: {str(note)}")
        #         idx += 1
        #     except Exception as e:
        #         print(f"{i}: <decode error> {e}")
        # logger.info("------------------------------------------------------------------------------")



        do_trade_signal = False
        if (global_bias.allow_long or global_bias.allow_fade_short) and (stk_ofa_decision.direction == "long" or (stk_ofa_decision.direction == "short" and stk_ofa_decision.action == TradeAction.FADE_SHORT )) and stk_ofa_decision.allow_trade:
            logger.info("[STR] OFS entry conditions met, evaluating structure")
            msc_decision.compact_write_to(notes)
            notes.append(f"[REASONING] stop_barrier={msc_decision.stop_barrier} | target_barrier={msc_decision.target_barrier} ")
            notes.append(f"[REASONING] execute={execute} | ofs_allow_trade={stk_ofa_decision.allow_trade} | etf_allow_trade={etf_ofa_decision.allow_trade} ")
            if vol_result is not None:
                 notes.append(f"[REASONING] Volatility/Efficiency filter allow trade {vol_result.allow_trade} | reason {vol_result.reason} ")
            if execute  :
                greater_risk_reward = msc_decision.risk_reward
                target = result["target_price"]
                stop_loss = round(result["stop_price"], 2)
                entry = result["trigger_price"]
                if stop_loss > entry:
                    entry = candles_15min[-1].close if len(todays_candles_15min) >=6 else candles_5min[-1].close

                atr_pos = candles_15min[-1].atr if len(todays_candles_15min) >=6 else candles_5min[-1].atr
                #
                # if msc_decision.volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM and msc_decision.entry_timing == "now":
                #     structure = result["structure"]
                #     nearest = structure.barrier_analysis.get_nearest_resistance_above(entry, min_distance=atr * 1.5)
                #     if nearest is not None:
                #         risk = entry - stop_loss
                #         reward = nearest.price - entry
                #         target = nearest.price
                #         greater_risk_reward = round(reward / risk, 2)

                if entry > 0.0 and stop_loss > 0.0 and target > 0.0 and entry != stop_loss :
                    position_size = self.trade_config.risk_amount / (entry - stop_loss)
                    pos_str = f"{position_size:.2f}" if position_size else "none"
                    notes.append(f"[REASONING] cal_pos_size={pos_str} atr={atr_pos:.4f}")

                    if position_size > 1000 and entry - stop_loss <= atr_pos   :
                        stop_loss = stop_loss - round(atr_pos, 2)
                        position_size = self.trade_config.risk_amount / (entry - stop_loss)

                    if 100 <= position_size < 1300:
                        # Take the trade
                         do_trade_signal = True
                    else:
                        do_trade_signal = False
                    target_price = target
            logger.info(f"{ticker} - {pst_time.strftime('%Y-%m-%d %H:%M:%S')}")
            logger.info("------------------------------------------------------------------------------")
            idx = 1
            for i, note in enumerate(notes):
                try:
                    logger.info(f"{idx}: {str(note)}")
                    idx += 1
                except Exception as e:
                    print(f"{i}: <decode error> {e}")
            logger.info("------------------------------------------------------------------------------")
            return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, result
        else:
            return do_trade_signal, stop_loss, target_price, etf, risk_multiplier, {}

    def analyze_daily_trend(self, days: List[DailyStats]) -> dict:
        """
        Analyze trend using 3 days of EMA data

        Args:
            days: [day_before_yesterday, yesterday, today] - oldest to newest

        Returns:
            dict with trend assessment
        """
        if len(days) < 3:
            return {'trend': 'insufficient_data', 'strength': 0, 'trade_bias': 'none'}

        day0, day1, day2 = days[-1], days[-2], days[-3]   # oldest to newest (day0=oldest, day2=most recent)

        # === 1. Structure Check ===
        bullish_stack = day2.ema8 > day2.ema20 > day2.ema39
        bearish_stack = day2.ema8 < day2.ema20 < day2.ema39

        # === 2. Spread Analysis (widening/narrowing) ===
        spread_0 = abs(day0.ema39 - day0.ema8) / day0.close * 100
        spread_1 = abs(day1.ema39 - day1.ema8) / day1.close * 100
        spread_2 = abs(day2.ema39 - day2.ema8) / day2.close * 100

        widening = spread_2 > spread_1 > spread_0
        narrowing = spread_2 < spread_1 < spread_0

        # === 3. EMA Slopes (all 3 days) ===
        ema8_falling = day2.ema8 < day1.ema8 < day0.ema8
        ema8_rising = day2.ema8 > day1.ema8 > day0.ema8
        ema20_falling = day2.ema20 < day1.ema20 < day0.ema20
        ema20_rising = day2.ema20 > day1.ema20 > day0.ema20

        # === 4. Price Position ===
        price_below_all = day2.close < day2.ema8 < day2.ema20 < day2.ema39
        price_above_all = day2.close > day2.ema8 > day2.ema20 > day2.ema39

        # === 5. Closes Trending ===
        closes_falling = day2.close < day1.close < day0.close
        closes_rising = day2.close > day1.close > day0.close

        # === Scoring ===
        down_score = 0
        up_score = 0

        # Structure (2 pts)
        if bearish_stack: down_score += 2
        if bullish_stack: up_score += 2

        # Spread widening (2 pts)
        if bearish_stack and widening: down_score += 2
        if bullish_stack and widening: up_score += 2

        # EMA slopes (2 pts)
        if ema8_falling and ema20_falling: down_score += 2
        if ema8_rising and ema20_rising: up_score += 2

        # Price position (1 pt)
        if price_below_all: down_score += 1
        if price_above_all: up_score += 1

        # Closes trending (1 pt)
        if closes_falling: down_score += 1
        if closes_rising: up_score += 1

        # === Determine Trend ===
        # Max score = 8

        if down_score >= 6:
            trend = 'strong_down'
            trade_bias = 'short_only'
        elif down_score >= 4:
            trend = 'down'
            trade_bias = 'prefer_short'
        elif up_score >= 6:
            trend = 'strong_up'
            trade_bias = 'long_only'
        elif up_score >= 4:
            trend = 'up'
            trade_bias = 'prefer_long'
        else:
            trend = 'mixed'
            trade_bias = 'neutral'

        # === Exhaustion Check ===
        exhaustion = False
        if bearish_stack and narrowing:
            exhaustion = True
            # trade_bias = 'avoid_short'  # Override
        if bullish_stack and narrowing:
            exhaustion = True
            # trade_bias = 'avoid_long'  # Override

        return {
            'trend': trend,
            'down_score': down_score,
            'up_score': up_score,
            'widening': widening,
            'narrowing': narrowing,
            'exhaustion': exhaustion,
            'trade_bias': trade_bias,
            'spreads': [round(spread_0, 3), round(spread_1, 3), round(spread_2, 3)]
        }
    def check_trigger_gate(
            self,
            setup,  # PendingSetup from pending_tracker
            candle,  # Current candle (Candle)
            target_price,
            session_open,
            etf_ofs_score,
            etf_ofs_decision,
            stock_ofs_score,
            stock_ofs_decision
    ) -> 'TradeGateResult':
        """
        Run full gatekeeper check for a pending setup trigger.

        This method creates a minimal TradeDecision from the pending setup
        and runs it through the full TradeGate with OFS data.

        Args:
            setup: PendingSetup that triggered
            candle: Current candle at trigger time
            target_price: Calculated target price
            etf_symbol: ETF symbol for OFS lookup (optional, uses self.etf if None)

        Returns:
            TradeGateResult with full gate analysis
        """
        from trading.trader_gate_keeper import TradeGate, TradeGateResult
        from trading.ib_analyzer import IBAnalysis

        # Get ETF symbol
        etf = self.etf

        # -----------------------------------------------------------------
        # 1. Build minimal TradeDecision from pending setup
        # -----------------------------------------------------------------

        # Parse setup type
        setup_type_str = setup.setup_type if isinstance(setup.setup_type, str) else str(setup.setup_type)
        try:
            setup_enum = SetupType(setup_type_str.lower())
        except ValueError:
            setup_enum = SetupType.UNKNOWN

        # Calculate R:R
        if setup.direction == "long":
            risk = candle.close - setup.stop_price
            reward = target_price - candle.close
        else:
            risk = setup.stop_price - candle.close
            reward = candle.close - target_price

        rr = reward / risk if risk > 0 else 0.0

        # Create minimal trade decision
        trade_decision = TriggerTradeDecision(
            direction=setup.direction,
            adjusted_quality=setup.setup_quality,
            setup=setup_enum,
            risk_reward=rr,
            rr=rr
        )

        # -----------------------------------------------------------------
        # 2. Get current CD state
        # -----------------------------------------------------------------
        cd_state = self.cd_tracker.get_state()

        # -----------------------------------------------------------------
        # 3. Get IB analysis (or use neutral if not available)
        # -----------------------------------------------------------------
        ib_analysis = getattr(self, 'ib_analysis', None)
        if ib_analysis is None:
            ib_analysis = IBAnalysis()  # Neutral

        # -----------------------------------------------------------------
        # 4. Run full gatekeeper check
        # -----------------------------------------------------------------
        result = TradeGate.should_execute(
            trade_decision=trade_decision,
            cd_state=cd_state,
            ib_analysis=ib_analysis,
            current_price=candle.close,
            session_open=session_open,
            trigger_as_now=True,
            min_quality=50,
            ofs_score=etf_ofs_score,
            ofs_decision=etf_ofs_decision,
            stock_ofs_score=stock_ofs_score,
            stock_ofs_decision=stock_ofs_decision
        )

        # -----------------------------------------------------------------
        # 7. Log the result
        # -----------------------------------------------------------------
        notes = []
        result.write_to(notes)
        for note in notes:
            logger.info(f"[TRIGGER_GATE] {note}")

        return result
    def get_ofs_result(self, ticker: str,  candles_15min, candles_1min: list[Candle], candles_5min, ib_candle,
                       prev_list_of_daily_stats: list[DailyStats], use_etf_config: bool = False, is_etf:bool = False ) -> HybridAnalysisResult:
        engine = IntradayRegimeEngine()
        previous_day_date = datetime.strptime(prev_list_of_daily_stats[0].date, "%Y-%m-%d").date()
        eod_regime_d1 = engine.run_for_equity_pst_eod(previous_day_date, candles_15min)

        comp2 = self.composite_profile_service.get_profile(ticker, SIMULATION_DATE, 2)
        comp4 = self.composite_profile_service.get_profile(ticker, SIMULATION_DATE, 4)
        stk_engine = MarketCycleRegime()
        stk_cycle = stk_engine.analyze(
            today_open=ib_candle.open,
            prev_list_of_daily_stats=prev_list_of_daily_stats,
            intraday_regime=eod_regime_d1,
            signals=None
        )

        tz = ZoneInfo("America/Los_Angeles")
        analyzer = HybridAdaptiveAnalyzer(
            config=HybridConfig()
        )

        result = analyzer.analyze(
            HybridAnalysisInput(
                candles_1min=candles_1min,
                candles_5min=candles_5min,
                candles_15min=candles_15min,
                current_time=candles_5min[-1].timestamp + timedelta(minutes=5),
                symbol=ticker,
                # Optional: pass pre-calculated IB levels
                ib_high=ib_candle.high,
                ib_low=ib_candle.low,
            ),
            daily_mmr=stk_cycle.mmr,
            is_etf=is_etf,
            tradeability_config= TradeabilityConfig.for_etfs() if use_etf_config else None,
        )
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

        if entry_candle.low - 1 * TICK_SIZE > stop_price:
            cal_risk_per_share = abs(entry_price - (entry_candle.low - 1 * TICK_SIZE))
            # Calculate percentage difference between the two risk values
            percentage_diff = abs(risk_per_share - cal_risk_per_share) / risk_per_share * 100

            # Increase account risk by the percentage difference with a cap
            risk_increase_factor = 1 + (percentage_diff / 100)
            adjusted_account_risk = min(account_risk * risk_increase_factor, self.trade_config.max_risk_amount)

            logger.debug(
                f"Risk adjustment: original_risk={risk_per_share:.4f}, calculated_risk={cal_risk_per_share:.4f}, "
                f"percentage_diff={percentage_diff:.2f}%, adjusted_account_risk={adjusted_account_risk:.2f}")

            account_risk = adjusted_account_risk

        logger.debug(
            f"Position sizing: entry={entry_price}, stop={stop_price}, risk_per_share={risk_per_share}, account_risk={account_risk}")

        if risk_per_share <= 0:
            logger.warning("Risk per share is 0 or negative, returning 0 position size")
            return 0

        position_size = int(account_risk / risk_per_share)

        # Round to nearest multiple of 100
        position_size_rounded = round(position_size / 100) * 100

        # Ensure minimum position size of 50 if calculated size is positive
        final_size = max(50, position_size_rounded) if position_size > 0 else 0

        # Honor maximum position size limit
        if final_size > self.trade_config.max_position_size:
            final_size = self.trade_config.max_position_size
            logger.debug(f"Position size capped at MAX_POSITION_SIZE: {self.trade_config.max_position_size}")

        logger.debug(f"Calculated position size: {position_size}, final size: {final_size}")

        return final_size


    def get_projected_high(self, low_of_day: float,
                              daily_atr: float,
                              ib_candle : Candle,
                              F: float = 0.4,  # ~2.5× target floor
                              k_min: int = 2,
                              k_max: int = 3,
                              atr_floor_mult: float = 1.45,
                              buffer_mode: Literal["ib_frac","none"] = "ib_frac",
                              ib_buffer_frac: float = 0.05) -> float:

        ib_r = max(ib_candle.high - ib_candle.low, 0.0)
        if daily_atr <= 0 or ib_r <= 0:
            return None

        # floor the IB to avoid tiny IB explosion
        ib_floor = max(ib_r, F * daily_atr)

        # gentle round-down bias
        k_raw = daily_atr / ib_floor
        k = math.floor(k_raw + 0.25)  # bias down near 2.5
        k = max(k_min, min(k_max, k))

        # small buffer
        buffer = (ib_buffer_frac * ib_floor) if buffer_mode == "ib_frac" else 0.0

        proj_high_ib = low_of_day + k * ib_floor + buffer
        proj_high_atr = low_of_day + atr_floor_mult * daily_atr
        projected_high = proj_high_ib

        return projected_high

    def position_check_confluence(self, entry, stop):
        if entry == stop:
            return False, 0.0
        position_size = self.trade_config.risk_amount / (entry - stop)
        if position_size < self.trade_config.min_position_size:
            return False, position_size
        return True, position_size

    def time_of_day_confluence(self, pst_time):
        if self.trade_config.stop_trade:
            return False
        cut_off = time(12, 20)
        if pst_time.time() >= cut_off:
            return False
        return True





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


    def calculate_stop_loss(self, entry_candle: Candle) -> float:
        """
        Calculate stop loss price - one tick below the candle low

        Args:
            entry_candle: Candle used for entry

        Returns:
            Stop loss price
        """
        stop_loss = entry_candle.low - 1*TICK_SIZE
        if entry_candle.atr and entry_candle.atr > 0.0:
            stop_loss = entry_candle.close - entry_candle.atr * 1.5

        stop_loss = min(entry_candle.low - 1*TICK_SIZE, stop_loss)
        logger.debug(f"Stop loss calculated: {stop_loss} (candle low: {entry_candle.low}, tick size: {TICK_SIZE})")
        return stop_loss
    
    def calculate_take_profit(self, entry_price: float, stop_loss: float) -> float:
        """
        Calculate take profit based on risk-reward ratio
        
        Args:
            entry_price: Entry price
            stop_loss: Stop loss price
            
        Returns:
            Take profit price
        """
        risk = abs(entry_price - stop_loss)
        reward = risk * self.trade_config.risk_reward_ratio
        take_profit = entry_price + reward
        
        logger.debug(f"Take profit calculated: ${take_profit:.2f} (RR: {self.trade_config.risk_reward_ratio}:1)")
        return take_profit

    def calculate_break_even(self, entry_price: float,
                                stop_price: float, threashold:float =0.1, fees: float = 0.0) -> float:
        """
        Calculate the break-even price for a position.

        Args:
            entry_price: The price at which the position was entered.
            fees: Total fees/commissions per share (default: 0.0).

        Returns:
            Break-even price.
        """
        break_even_price = entry_price + abs(entry_price-stop_price) - threashold + fees
        logger.debug(f"Break-even calculated: ${break_even_price:.2f} (entry: ${entry_price:.2f}, fees: ${fees:.2f})")
        return break_even_price
    def check_exit_conditions(self, 
                            current_candle: Candle, 
                            position: Position) -> Optional[str]:
        """
        Check if exit conditions are met
        
        Exit Conditions:
        - Inside bar pattern
        - ZigZag downtrend
        - Stop loss hit
        - Take profit hit
        
        Args:
            current_candle: Current candle
            position: Active position
            
        Returns:
            Exit reason if should exit, None otherwise
        """
        pst_timezone = pytz.timezone('US/Pacific')
        if not self.historical_data_loaded:
            logger.warning("Historical data not loaded, cannot check entry conditions")
            return None
        ticker = self.symbol
        report_bag = {
            "ticker": ticker
        }


        if current_candle.timestamp.time() >= time(20, 45):
            logger.debug("Exit due to time >= 19:45")
            return "TIMEOUT"

        # Check stop loss
        if current_candle.low <= position.stop_loss:
            logger.debug(f"Stop loss triggered: ${current_candle.low:.2f} <= ${position.stop_loss:.2f}")
            return "STOP_LOSS"
        
        # Check take profit
        if current_candle.high >= position.take_profit:
            logger.debug(f"Take profit triggered: ${current_candle.high:.2f} >= ${position.take_profit:.2f}")
            return "TAKE_PROFIT"


            # Check take profit
        # if current_candle.open >= current_candle.vwap and current_candle.close < current_candle.vwap and current_candle.is_red:
        #     logger.info(f"Crossed VWAP down: ${current_candle.close:.2f} <>=> ${current_candle.vwap:.2f}")
        #     return "TAKE_PROFIT"
        
        # Check inside bar (need previous candle)
        # if self.previous_candle and current_candle.is_inside_bar(self.previous_candle):
        #     logger.info("Inside bar pattern detected - exit signal")
        #     return "INSIDE_BAR"

        # combined_df = pd.concat([self.historical_data, prior_candles], ignore_index=True)
        # # Sort by timestamp descending
        # combined_df = combined_df.sort_values(by="timestamp", ascending=True).reset_index(drop=True)
        # pd.set_option('display.max_rows', None)
        # # print(combined_df)
        #
        # signals = self.zigzag.calculate(self.symbol, combined_df)
        #
        # latest_bar = combined_df.loc[combined_df['timestamp'].idxmax()]
        # latest_bar_time = latest_bar['timestamp']
        #
        # # Filter signals from the latest 5-minute candle (within 5 minutes of latest bar)
        # latest_signals = [
        #     s for s in signals
        #     if abs((s.timestamp - latest_bar_time).total_seconds()) <= 300  # 5 minutes = 300 seconds
        # ]
        #
        # if not latest_signals:
        #     # logger.debug("No ZigZag signals found for the latest candle")
        #     return None
        # if len(latest_signals) == 1 and latest_signals[0].signal_type == 'top_confirmation':
        #     logger.info("ZigZag downtrend detected - exit signal")
        #     return "ZIGZAG_EXIT"
        
        return None
    
    def update_indicators(self, current_candle: Candle) -> None:
        """
        Update indicators with new candle data
        
        Args:
            current_candle: New candle data
        """
        # Update ZigZag (simplified - in practice would recalculate with sliding window)
        # self.zigzag.update(current_candle)
        
        # Store previous candle for inside bar detection
        self.previous_candle = current_candle
        
        logger.debug(f"Indicators updated with candle at {current_candle.timestamp}")
    
    def get_strategy_status(self) -> Dict[str, Any]:
        """
        Get current strategy status and indicator values
        
        Returns:
            Dictionary with strategy status
        """
        return {
            "zigzag_trend": self.zigzag.get_current_trend() if self.historical_data_loaded else "UNKNOWN",
            "zigzag_points_count": len(self.zigzag.points),
            "risk_reward_ratio": self.risk_reward_ratio,
            "historical_data_loaded": self.historical_data_loaded,
            "last_candle_time": self.previous_candle.timestamp if self.previous_candle else None
        }
    def candles_to_dataframe(self, candles: List[Candle]) -> pd.DataFrame:
        """Convert list of candles to pandas DataFrame"""
        if not candles:
            return pd.DataFrame()

        data = []
        for candle in candles:
            row = {
                # Basic OHLCV data
                'timestamp': candle.timestamp,
                'open': candle.open,
                'high': candle.high,
                'low': candle.low,
                'close': candle.close,
                'volume': candle.volume,

                # Original indicators
                'vwap': candle.vwap,
                'vwap_slope': candle.vwap_slope,
                'ema8': candle.ema8,
                'ema20': candle.ema20,
                'ema39': candle.ema39,

                # # Technical calculations
                # 'hl2': candle.hl2,
                # 'hl2_ema': candle.hl2_ema,
                # 'atr': candle.atr,
                #
                # # Supertrend values
                # 'supertrend_up': candle.supertrend_up,
                # 'supertrend_down': candle.supertrend_down,
                # 'supertrend_tsl': candle.supertrend_tsl,
                # 'supertrend_trend': candle.supertrend_trend,
                # 'supertrend_signal': candle.supertrend_signal,
                #
                # # Trend as string for readability
                # 'trend_direction': 'BULLISH' if candle.supertrend_trend == 1 else 'BEARISH' if candle.supertrend_trend == -1 else 'NEUTRAL',
                #
                # # Signal flag
                # 'has_signal': candle.supertrend_signal is not None,
                #
                # # Distance from TSL
                # 'distance_from_tsl': abs(candle.close - candle.supertrend_tsl) if candle.supertrend_tsl else None,
                # 'price_above_tsl': candle.close > candle.supertrend_tsl if candle.supertrend_tsl else None
            }
            data.append(row)

        df = pd.DataFrame(data)

        # Set timestamp as index for easier time-series analysis
        df.set_index('timestamp', inplace=True)

        return df
    def Supertrend(self, df, atr_period, multiplier,ma_lenth = 8):
        """
        Calculate the Supertrend indicator.
        """
        high = df['high']
        low = df['low']
        close = df['close']

        # Calculate ATR using ewm like original code
        price_diffs = [high - low,
                       abs(high - close.shift()),
                       abs(low - close.shift())]
        true_range = pd.concat(price_diffs, axis=1)
        true_range = true_range.abs().max(axis=1)
        atr = true_range.ewm(alpha=1/atr_period, min_periods=atr_period).mean()
        # atr = true_range.ewm(atr_period, adjust=False).mean()

        hl2 = (high + low) / 2
        # hl2_lwma = hl2.ewm(ma_lenth, adjust=False).mean()
        hl2_lwma = hl2.ewm(alpha=1/ma_lenth, min_periods=ma_lenth).mean()
        final_upperband = upperband = hl2_lwma + (multiplier * atr)
        final_lowerband = lowerband = hl2_lwma - (multiplier * atr)

        # Initialize supertrend array with boolean values like original code
        supertrend = [True] * len(df)

        for i in range(1, len(df.index)):
            curr, prev = i, i - 1

            if close.iloc[curr] > final_upperband.iloc[prev]:
                supertrend[curr] = True
            elif close.iloc[curr] < final_lowerband.iloc[prev]:
                supertrend[curr] = False
            else:
                supertrend[curr] = supertrend[prev]

                if supertrend[curr] == True and final_lowerband.iloc[curr] < final_lowerband.iloc[prev]:
                    final_lowerband.iat[curr] = final_lowerband.iat[prev]
                if supertrend[curr] == False and final_upperband.iloc[curr] > final_upperband.iloc[prev]:
                    final_upperband.iat[curr] = final_upperband.iat[prev]

            if supertrend[curr] == True:
                final_upperband.iat[curr] = np.nan
            else:
                final_lowerband.iat[curr] = np.nan

        return pd.DataFrame({
            'Supertrend': supertrend,
            'Final_Lowerband': final_lowerband,
            'Final_Upperband': final_upperband
        }, index=df.index)


    def get_poc_position(self, daily_stats:DailyStats, num_levels: int = 5) -> Optional[Dict]:
        """
        Find the position of POC (Point of Control) relative to session high and low
        by dividing the range into configurable levels.

        Args:
            num_levels: Number of levels to divide the session range (default: 5)

        Returns:
            Dictionary containing POC position info or None if data unavailable
        """
        if not all([daily_stats.session_high, daily_stats.session_low, daily_stats.poc]):
            logger.debug(f"{self.symbol}: Missing data - Session High: {daily_stats.session_high}, "
                         f"Session Low: {daily_stats.session_low}, POC: {daily_stats.poc}")
            return None

        # Calculate the session range
        session_range = daily_stats.session_high - daily_stats.session_low
        if session_range <= 0:
            logger.debug(f"{self.symbol}: Invalid session range - High: {daily_stats.session_high}, Low: {daily_stats.session_low}")
            return None

        # Calculate level size
        level_size = session_range / num_levels

        # Find which level POC falls into
        poc_distance_from_low = daily_stats.poc - daily_stats.session_low
        poc_level = min(int(poc_distance_from_low / level_size), num_levels - 1)

        # Calculate percentages
        poc_percentage_from_low = (poc_distance_from_low / session_range) * 100
        poc_percentage_from_high = ((daily_stats.session_high - daily_stats.poc) / session_range) * 100

        # Level boundaries
        level_low = daily_stats.session_low + (poc_level * level_size)
        level_high = daily_stats.session_low + ((poc_level + 1) * level_size)

        result = {
            'poc_level': poc_level + 1,  # 1-based indexing for user readability
            'total_levels': num_levels,
            'poc_price': daily_stats.poc,
            'session_high': daily_stats.session_high,
            'session_low': daily_stats.session_low,
            'session_range': session_range,
            'percentage_from_low': round(poc_percentage_from_low, 2),
            'percentage_from_high': round(poc_percentage_from_high, 2),
            'level_boundaries': {
                'low': round(level_low, 2),
                'high': round(level_high, 2)
            },
            'position_description': self._get_position_description(poc_level + 1, num_levels)
        }

        logger.debug(f"{self.symbol}: POC position analysis - Level {poc_level + 1}/{num_levels} "
                     f"({poc_percentage_from_low:.1f}% from low, {poc_percentage_from_high:.1f}% from high)")

        return result


    def _get_position_description(self, level: int, total_levels: int) -> str:
        """Get descriptive text for POC position"""
        if level == 1:
            return "Bottom"
        elif level == total_levels:
            return "Top"
        elif level <= total_levels // 2:
            return "Lower Half"
        else:
            return "Upper Half"

    # def check_entry_on_15min(self, candles):
    #     entry_signal = True
    #
    #     highs = np.array([c.high for c in candles], dtype=float)
    #     lows = np.array([c.low for c in candles], dtype=float)
    #     closes = np.array([c.close for c in candles], dtype=float)
    #     ta.set_compatibility(1)
    #     # Compute ADX and DI values (default period = 14)
    #     adx = ta.ADX(highs, lows, closes, timeperiod=6)
    #     adx_1 = self.calculate_adx_tv(candles)
    #     c_adx = adx_1[-1]["adx"]
    #     c_adx_sma = adx_1[-1]["adx_sma"]
    #     entry_signal = entry_signal and (c_adx > c_adx_sma)
    #     return entry_signal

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



    def wilders_smoothing(self, values, period):
        """Implement Wilder's smoothing to match TradingView"""
        smooth = np.zeros_like(values)
        smooth[period - 1] = np.mean(values[:period])

        for i in range(period, len(values)):
            smooth[i] = (smooth[i - 1] * (period - 1) + values[i]) / period

        return smooth

    def calculate_adx(self, candles, period=14):
        """
        Calculate ADX, +DI, -DI exactly as TradingView does
        """
        if len(candles) < period + 1:
            raise ValueError(f"Need at least {period + 1} candles")

        # Extract price arrays
        high = np.array([c.high for c in candles], dtype=np.float64)
        low = np.array([c.low for c in candles], dtype=np.float64)
        close = np.array([c.close for c in candles], dtype=np.float64)

        # Calculate True Range components
        hl = high - low  # high - low

        # For previous close, we need to handle the first element
        prev_close = np.empty_like(close)
        prev_close[0] = close[0]  # First element has no previous
        prev_close[1:] = close[:-1]

        hc = np.abs(high - prev_close)  # abs(high - prev_close)
        lc = np.abs(low - prev_close)   # abs(low - prev_close)

        # True Range is the max of the three
        tr = np.maximum(hl, np.maximum(hc, lc))

        # Calculate Directional Movement
        up = high - np.roll(high, 1)
        down = np.roll(low, 1) - low

        # Set first values to 0 (no previous bar)
        up[0] = 0
        down[0] = 0

        # Plus DM and Minus DM
        plus_dm = np.where((up > down) & (up > 0), up, 0.0)
        minus_dm = np.where((down > up) & (down > 0), down, 0.0)

        # TradingView's RMA (Running Moving Average) - this is the key!
        def rma(src: np.ndarray, length: int) -> np.ndarray:
            """
            TradingView's RMA implementation
            RMA = alpha * src + (1 - alpha) * RMA[1]
            where alpha = 1/length
            """
            alpha = 1.0 / length
            rma_values = np.zeros_like(src)

            # Use SMA for the first value (TradingView's initialization)
            # Find first non-zero/valid index
            first_valid = 0
            for i in range(len(src)):
                if not np.isnan(src[i]):
                    first_valid = i
                    break

            # Calculate initial SMA
            if first_valid + length <= len(src):
                rma_values[first_valid + length - 1] = np.mean(src[first_valid:first_valid + length])

                # Continue with RMA formula
                for i in range(first_valid + length, len(src)):
                    rma_values[i] = alpha * src[i] + (1 - alpha) * rma_values[i - 1]

            # Set values before the first complete period to NaN
            rma_values[:first_valid + length - 1] = np.nan

            return rma_values

        # Apply RMA to TR, +DM, -DM
        atr = rma(tr, period)
        plus_di_smooth = rma(plus_dm, period)
        minus_di_smooth = rma(minus_dm, period)

        # Calculate +DI and -DI
        plus_di = 100 * plus_di_smooth / atr
        minus_di = 100 * minus_di_smooth / atr

        # Handle division by zero
        plus_di = np.where(np.isnan(plus_di) | np.isinf(plus_di), 0, plus_di)
        minus_di = np.where(np.isnan(minus_di) | np.isinf(minus_di), 0, minus_di)

        # Calculate DX
        di_sum = plus_di + minus_di
        di_diff = np.abs(plus_di - minus_di)
        dx = np.where(di_sum != 0, 100 * di_diff / di_sum, 0)

        # Calculate ADX (RMA of DX)
        adx = rma(dx, period)

        return adx

    def calculate_adx_tv(self,
            candles: List[Candle],
            length: int = 12,
            avg_length: int = 10
    ) -> List[Candle]:
        """
        Calculate DI+, DI-, ADX, and SMA(ADX) using Wilder-style smoothing,
        matching the given Pine Script.

        Args:
            candles: List of Candle objects in chronological order (oldest -> newest)
            length: ADX period (len in Pine)
            avg_length: SMA period for ADX (avg in Pine)

        Returns:
            List of dicts per candle with keys: 'di_plus', 'di_minus', 'adx', 'adx_sma'
            (values may be None for early candles where not enough data)
        """
        n = len(candles)
        if n < 2:
            # Not enough data to compute anything
            return candles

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
                candle.di_plus = di_plus
                candle.di_minus = di_minus
                candle.adx = adx
                candle.adx_sma = adx_sma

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

            candle.di_plus = di_plus
            candle.di_minus = di_minus
            candle.adx = adx
            candle.adx_sma = adx_sma

        return candles
    def find_last_unbroken_resistances(self,
            candles: List[Candle],
            zz_points: List[SwingPoint],
            current_idx: Optional[int] = None,
            *,
            tolerance: float = 0.0,
    ) -> List[SwingPoint]:
        """
        Find the last two unbroken resistance levels (swing highs).

        Args:
            candles     : list of Candle
            zz_points   : list of ZigZagPoint (output of ZigZagIndicator.build_zigzag)
            current_idx : index of "current" candle.
                          If None, uses len(candles) - 1.
            tolerance   : small buffer above resistance allowed (e.g. 0.01 for 1 cent).

        Returns:
            List of up to 2 ZigZagPoint objects representing the most recent
            swing highs whose price has NOT been exceeded by any candle's high
            after they formed, up to but excluding current_idx.
        """
        if not candles or not zz_points:
            return []

        if current_idx is None:
            current_idx = len(candles) - 1

        # we ignore the current candle in the check
        last_candle_idx = max(0, current_idx - 1)

        # filter swing highs that occurred before or at last_candle_idx
        swing_highs = [
            p for p in zz_points
            if p.swing_type == SwingType.HIGH and p.index <= last_candle_idx
        ]

        if not swing_highs:
            return []

        unbroken: List[SwingPoint] = []

        # iterate from most recent swing high backwards
        for swing in reversed(swing_highs):
            if len(unbroken) >= 4:
                break

            broken = False
            level = swing.price

            # check all candles AFTER the swing, up to last_candle_idx
            for i in range(swing.index + 1, last_candle_idx):
                if candles[i].close > level + tolerance:
                    broken = True
                    break

            if not broken:
                unbroken.append(swing)

        return unbroken

    def is_involed_in_last_three_resistances(self, candles, zz_points):
        """
        Check if the given candle is involved in the last three unbroken resistances.

        Args:
            candles     : list of Candle
            zz_points   : list of ZigZagPoint (output of ZigZagIndicator.build_zigzag)
        """
        # filter swing highs that occurred before or at last_candle_idx
        if not candles or not zz_points:
            return []

        current_idx = len(candles) - 1

            # we ignore the current candle in the check
        last_candle_idx = max(0, current_idx - 1)
        # filter swing highs that occurred before or at last_candle_idx
        swing_highs = [
            p for p in zz_points
            if p.swing_type == SwingType.HIGH and p.index <= last_candle_idx
        ]
        broken = False
        # iterate from most recent swing high backwards
        for swing in reversed(swing_highs):

            level = swing.price
            if candles[-1].close > candles[-1].open:
                if candles[-1].close > level > candles[-1].low:
                    broken = True
                    break
            if candles[-2].close > candles[-2].open:
                if candles[-2].close > level > candles[-2].low:
                    broken = True
                    break
            # # check all candles AFTER the swing, up to last_candle_idx
            # for i in range(last_candle_idx, last_candle_idx + 1):
            #     if candles[i].close > candles[i].open:
            #         if candles[i].close > level > candles[i].low:
            #             broken = True
            #             break

        return broken

    def is_last_swing_low_below_ema39(self,
            candles: List[Candle],
            swings: List[SwingPoint],
            current_idx: Optional[int] = None
    ) -> bool:
        """
        Returns True if the most recent swing LOW (before the current candle)
        has a price below its corresponding candle's ema39.

        Otherwise returns False.
        """

        if not candles or not swings:
            return False

        if current_idx is None:
            current_idx = len(candles) - 1

        # We ignore current candle
        cutoff = max(0, current_idx - 1)

        # Get only swing lows before the cutoff
        swing_lows = [sp for sp in swings
                      if sp.swing_type == SwingType.LOW and sp.index <= cutoff]

        if not swing_lows:
            return False

        # Most recent swing low
        last_sw = swing_lows[-1]

        # The candle where the swing occurred
        c = candles[last_sw.index]

        # Must have ema39
        if getattr(c, "ema39", None) is None:
            return False

        # Compare swing price vs ema39
        threshold = max(0.002 * c.close, 0.10)
        return last_sw.price < c.ema39 - threshold

