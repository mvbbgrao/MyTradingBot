"""
TradingSessionManager - Per-symbol session state management

Maintains daily trading session data for each symbol:
- Cached candles (IB, first hour 1-min)
- Daily context and regime analysis
- OFS results
- Pending setups and trade state
- Session statistics

Supports persistence for restart recovery.
"""

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, date, time
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
import logging
import asyncio
import pytz
from trading.trader_gate_keeper import TradeGateResult
from services.daily_stats_service import DailyStats
from services.candle_models import ZigZagSignalType, Candle
from services.candlestick_bars_service import CandleStickBarService
from services.order_execution_service import OrderExecutionService
from data.position_respository import TradePositionRepository
from config.settings import (LAST_TRADING_DAY, TRADE_CONFIG_FILE, TRADERPOST_URL)
from data.models import TradeSide, TradePosition, MarketRegimeState
from trading.bar_analyzer_enhanced import VolumeConfirmation, SetupType
from trading.candle_enricher import CandleEnricher
from trading.cum_delta_tracker import CDTracker, CDGateResult, CDState, VolumeSupport, CDMomentum
from trading.global_bias_filter import GlobalBiasFilter
from trading.hybrid_adaptive_analyzer import HybridAnalysisResult, HybridAdaptiveAnalyzer, HybridConfig, \
    HybridAnalysisInput, SessionPhase
from trading.ib_analyzer import IBAnalyzer, IBAnalysis, IBBias
from trading.market_cycle_regime import IntradayRegimeEngine, MarketCycleRegime
from trading.market_structure_context import TradeDecision
from trading.order_flow_models import TradeabilityConfig, OFSDecision, TradeAction
from trading.profile_width import analyze_profile_width, ProfileWidth
from trading.trader_gate_keeper import TradeGate
from trading.pending_setup_tracker import PendingSetupTracker, TriggerResult, PendingSetup, PendingSetupState


@dataclass
class TradeConfig:
    confidence: float
    entry_quality: int
    signal_strength: int
    mode: str
    stop_trade: bool
    risk_reward_ratio: float
    max_position_size: int
    min_position_size: int
    position_upper_bound: int
    position_lower_bound: int
    risk_amount: int
    risk_amount_multiplier:float
    max_risk_amount: int
    adx_ignore_candles: int
    ema39_vwap_bands_check: bool
    use_spy_correlation: bool
    use_spy_filter: bool
    use_sr_levels: bool
    do_intra_scan:bool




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

    def should_execute_long(self, trigger_as_now: bool = False, stock_ofs_decision: OFSDecision = None) -> Tuple[bool, str]:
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
class SymbolAgent:
    """
    Per-symbol session state for the trading day.
    """

    def __init__(self, symbol: str, session_date: date, order_execution_service: OrderExecutionService = None,
                 candlestick_service: CandleStickBarService = None, position_repository:TradePositionRepository = None):
        self.daily_trend = None
        self.trade_config = None
        self.symbol = symbol
        self.etf = None
        self.date = session_date
        self.last_trading_day = LAST_TRADING_DAY
        # Cached candles
        self.ib_candle: Optional[Candle] = None
        self.first_hour_candles: Optional[List[Candle]] = None

        # Daily context
        self.daily_stats: Optional[DailyStats] = None
        self.prev_daily_stats: Optional[List[DailyStats]] = None
        self.bar_idx_5min = 0
        self.bar_idx_15min = 0

        self.last_scan_time: Optional[datetime] = None
        self.candlestick_service = candlestick_service
        self.order_execution_service = order_execution_service
        self.position_repository = position_repository
        self._ib_analyzer = IBAnalyzer()
        self.ib_analysis: Optional[IBAnalysis] = None
        self.cd_tracker = CDTracker()
        self.cd_tracker_15min = CDTracker()
        self.trade_gate = TradeGate()

        # Add pending setup tracking
        self.pending_tracker = PendingSetupTracker(
            max_bars_valid=5,
            max_pending=3,
            allow_opposing=False
        )

        # OFS/Analysis results
        self.ofs_result: Optional[Any] = None
        self.eod_regime_d1: Optional[MarketRegimeState] = None
        self.bias: Optional[str] = None

        # Integrated analyzer (lazy initialized)
        self._integrated_analyzer: Optional[Any] = None
        self._integrated_analyzer_15min: Optional[Any] = None

        self.record_scan = True
        # Trade state
        self.has_active_position: bool = False
        self.scan_count: Optional[int] = 0
        self._repo_initialized = False
        self.logger = logging.getLogger(__name__)

    async def initialize(self):
        """Initialize the repository connections and recover caches if needed."""
        if not self._repo_initialized:
            self.order_execution_service = OrderExecutionService(webhook_url=TRADERPOST_URL)
            self._repo_initialized = True
            # self.logger.info("Symbol Agent repositories initialized")


    def get_or_create_analyzer(self, bar_timeframe_minutes: int, config: Dict = None):
        """
        Get or create IntegratedAnalyzer for this symbol.
        Lazy initialization - created on first use.
        """
        if bar_timeframe_minutes == 15:
            if self._integrated_analyzer_15min is None:
                from trading.market_structure_context import IntegratedAnalyzer
                self._integrated_analyzer_15min = IntegratedAnalyzer(
                    bar_timeframe_minutes=bar_timeframe_minutes,
                    config=config
                )
                self._integrated_analyzer_15min.set_prior_day(
                    high=self.daily_stats.high, low=self.daily_stats.low, close=self.daily_stats.close,
                    poc=self.daily_stats.poc,
                    vah=self.daily_stats.session_high, val=self.daily_stats.session_low
                )
            return self._integrated_analyzer_15min
        if self._integrated_analyzer is None:
            from trading.market_structure_context import IntegratedAnalyzer
            self._integrated_analyzer = IntegratedAnalyzer(
                bar_timeframe_minutes=bar_timeframe_minutes,
                config=config
            )
            self._integrated_analyzer.set_prior_day(
                high=self.daily_stats.high, low=self.daily_stats.low, close=self.daily_stats.close,
                poc=self.daily_stats.poc,
                vah=self.daily_stats.session_high, val=self.daily_stats.session_low)
        return self._integrated_analyzer

    def get_cd_state(self) -> CDState:
        """Get the current state of the Cumulative Delta Tracker"""
        return self.cd_tracker.get_state()

    def check_cd_gate(self, setup_type) -> CDGateResult:
        """Check if the CD Gate conditions are met for the given candle"""
        return self.trade_gate.check_cd_only(self.get_cd_state(), "long", 70, setup_type)

    def _serialize_cd_state(self, cd_state: CDState) -> Dict[str, Any]:
        """Serialize CDState to dictionary for report_bag"""
        if cd_state is None:
            return None
        return cd_state.to_dict()

    def _serialize_ib_analysis(self, ib_analysis: IBAnalysis) -> Dict[str, Any]:
        """Serialize IBAnalysis to dictionary for report_bag"""
        if ib_analysis is None:
            return None

        return ib_analysis.to_dict()



    def _serialize_ofs_decision(self, decision: OFSDecision) -> Dict[str, Any]:
        """Serialize OFSDecision to dictionary for report_bag"""
        if decision is None:
            return None
        return {
            "direction": decision.direction,
            "allow_trade": decision.allow_trade,
            "flow_direction": decision.flow_direction,
            "flow_energy": decision.flow_energy,
            "exhaustion_score": decision.exhaustion_score,
            "confidence": decision.confidence,
            "effective_mmr": decision.effective_mmr,
            "intraday_mmr": decision.intraday_mmr,
            "conviction": decision.conviction,
        }

    def _serialize_trade_decision(self, decision: TradeDecision) -> Dict[str, Any]:
        """Serialize TradeDecision to dictionary for report_bag"""
        if decision is None:
            return None
        return {
            "direction": getattr(decision, 'direction', None),
            "entry_timing": getattr(decision, 'entry_timing', None),
            "risk_reward": getattr(decision, 'risk_reward', None),
            "setup_type": getattr(decision, 'setup_type', None),
            "quality_score": getattr(decision, 'quality_score', None),
            "volume_confirmation": decision.volume_analysis.confirmation.value if decision.volume_analysis else None,
            "structure_type": getattr(decision, 'structure', None),
        }

    def _serialize_candle(self, candle: Candle) -> Dict[str, Any]:
        """Serialize Candle to dictionary for report_bag"""
        if candle is None:
            return None
        return {
            "timestamp": candle.timestamp.isoformat() if candle.timestamp else None,
            "open": candle.open,
            "high": candle.high,
            "low": candle.low,
            "close": candle.close,
            "volume": candle.volume,
            "atr": getattr(candle, 'atr', None),
            "ema39": getattr(candle, 'ema39', None),
            "ema39_slope": getattr(candle, 'ema39_slope', None),
            "vwap": getattr(candle, 'vwap', None),
            "delta": getattr(candle, 'cum_delta', None),
            "composite_delta": getattr(candle, 'composite_delta', None),
        }

    async def process(self, trade_config:TradeConfig,  etf_ofs_results: Dict[str, HybridAnalysisResult]) -> Dict[str, Any]:
        # Initialize comprehensive report_bag
        report_bag = self._initialize_report_bag()

        if self.daily_stats is None:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = "Daily stats not initialized"
            # if self.record_scan:
            #     await self._save_scan_report(report_bag)
            return report_bag
        if not self._repo_initialized:
            await self.initialize()
        self.trade_config = trade_config
        # ========== 1. Check active position ==========
        self.has_active_position = await self.position_repository.has_active_position(self.symbol)
        report_bag["session"]["has_active_position"] = self.has_active_position

        # ========== 2. Get candles ==========
        candles_15min, candles_5min,candles_1min = await asyncio.gather(
            self.candlestick_service.get_combined_bars(self.symbol, self.daily_stats, "15min"),
            self.candlestick_service.get_combined_bars(self.symbol, self.daily_stats, "5min"),
            self.candlestick_service.get_first_hour_bars(self.symbol)
        )
        if not candles_5min or not candles_15min:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = "Insufficient candle data"
            # if self.record_scan:
            #     await self._save_scan_report(report_bag)
            return report_bag
        candle_enricher = CandleEnricher()
        candle_enricher.enrich_all_sessions(candles_5min, include_eth=False)
        current_5min_candle = candles_5min[-1]
        today_5min_candles = [candle for candle in candles_5min if
                              candle.timestamp.date() == current_5min_candle.timestamp.date()]
        is_15min_boundary = len(today_5min_candles) % 3 == 0
        if is_15min_boundary:
            candle_enricher.enrich_all_sessions(candles_15min, include_eth=False)
        current_15min_candle = candles_15min[-1]
        today_15min_candles = [candle for candle in candles_15min if
                               candle.timestamp.date() == current_5min_candle.timestamp.date()]


        self.bar_idx_5min = len(today_5min_candles)
        self.bar_idx_15min = len(today_15min_candles)

        report_bag["session"]["bar_idx_5min"] = self.bar_idx_5min
        report_bag["session"]["bar_idx_15min"] = self.bar_idx_15min
        report_bag["candles"]["current_5min"] = self._serialize_candle(current_5min_candle)
        report_bag["candles"]["current_15min"] = self._serialize_candle(current_15min_candle)
        report_bag["candles"]["today_5min_count"] = len(today_5min_candles)
        report_bag["candles"]["today_15min_count"] = len(today_15min_candles)

        # ========== 3. Enrich candles and update CD trackers ==========
        if not self.cd_tracker.initialized:
            for candle in today_5min_candles[:-1]:  # Exclude last
                self.cd_tracker.update(candle)
            self.cd_tracker.initialized = True
        cd_state_5min = self.cd_tracker.get_state()
        if cd_state_5min.bar_count != self.bar_idx_5min -1:
            self.cd_tracker.reset()
            for candle in today_5min_candles[:-1]:  # Exclude last
                self.cd_tracker.update(candle)
            self.cd_tracker.initialized = True
        self.cd_tracker.update(current_5min_candle)  # Always update current

        report_bag["cd_state"]["5min"] = self._serialize_cd_state(self.cd_tracker.get_state())

        if is_15min_boundary:
            if not self.cd_tracker_15min.initialized:
                for candle in today_15min_candles[:-1]:  # Exclude last
                    self.cd_tracker_15min.update(candle)
                self.cd_tracker_15min.initialized = True
            cd_state_15min = self.cd_tracker_15min.get_state()
            if cd_state_15min.bar_count != self.bar_idx_15min - 1:
                self.cd_tracker_15min.reset()
                for candle in today_15min_candles[:-1]:  # Exclude last
                    self.cd_tracker_15min.update(candle)
                self.cd_tracker_15min.initialized = True
            self.cd_tracker_15min.update(current_15min_candle)  # Always update current
            report_bag["cd_state"]["15min"] = self._serialize_cd_state(self.cd_tracker_15min.get_state())

        # ========== 4. Early exit if position active ==========
        if self.has_active_position:
            report_bag["outcome"]["action"] = "position_active"
            report_bag["outcome"]["skip_reason"] = "Active position exists"
            report_bag["msc"]["setup"] = "position_active"
            report_bag["msc"]["adjusted_signal"] = "none"
            report_bag["c_trade_gate"]["execute"] = False
            # if self.record_scan:
            #     await self._save_scan_report(report_bag)
            return report_bag
        if self.daily_trend is None:
            self.daily_trend = self.analyze_daily_trend(self.prev_daily_stats)
        report_bag["daily_trend"] = self.daily_trend
        # ========== 5. Get IB data ==========
        # candles_1min = await self.candlestick_service.get_first_hour_bars(self.symbol)
        if self.ib_candle is None:
            self.ib_candle = today_15min_candles[0] if len(today_15min_candles) > 0 else None
        if self.ib_analysis is None and self.ib_candle is not None:
            self.ib_analysis = self._ib_analyzer.analyze(self.ib_candle, candles_1min[:15], today_5min_candles[:3])
        if self.ib_candle is None:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = "No IB candle available"
            # if self.record_scan:
            #     await self._save_scan_report(report_bag)
            return report_bag
        profile_result = analyze_profile_width(self.daily_stats)

        report_bag["profile"] = {
            "width": profile_result.width.value if hasattr(profile_result.width, 'value') else str(
                profile_result.width),
            "poc": self.daily_stats.poc,
            "close_vs_poc": "below" if self.ib_candle.close < self.daily_stats.poc else "above",
        }

        if profile_result.width in (ProfileWidth.WIDE,
                                    ProfileWidth.VERY_WIDE) and self.ib_candle.close < self.daily_stats.poc:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = (
                f"Profile width filter: {profile_result.width.value} profile with price below POC"
            )
            # if self.record_scan:
            #     await self._save_scan_report(report_bag)
            return report_bag

        report_bag["candles"]["ib_candle"] = self._serialize_candle(self.ib_candle)
        report_bag["ib_analysis"] = self._serialize_ib_analysis(self.ib_analysis)

        # ========== 6. Get ETF OFS results ==========
        etf_ofs_result = etf_ofs_results.get(self.etf)
        if etf_ofs_result is None:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = f"No ETF OFS result for {self.etf}"
            # if self.record_scan:
            #     await self._save_scan_report(report_bag)
            return report_bag
        etf_ofa_decision: OFSDecision = etf_ofs_result.decision
        etf_ofs_score = etf_ofs_result.score

        report_bag["b_ofs"]["etf"]["decision"] = self._serialize_ofs_decision(etf_ofa_decision)
        report_bag["b_ofs"]["etf"]["net_score"] = etf_ofs_score.net_score
        report_bag["b_ofs"]["etf"]["long_score"] = etf_ofs_score.long_score
        report_bag["b_ofs"]["etf"]["entry_quality_score"] = etf_ofs_score.entry_quality_score

        # ========== 7. Get Stock OFS results ==========

        if not self.prev_daily_stats:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = "No previous daily stats available"
            # if self.record_scan:
            #     await self._save_scan_report(report_bag)
            return report_bag
        stk_ofs_result = await asyncio.to_thread(
            self.get_ofs_result,
            self.symbol, candles_15min, candles_1min, candles_5min, self.ib_candle,
            self.prev_daily_stats, True if self.trade_config.mode == "aggressive" else False
        )
        stk_ofa_decision: OFSDecision = stk_ofs_result.decision
        stk_ofs_score = stk_ofs_result.score
        etf_ofs_override = stk_ofa_decision.effective_mmr == "MOMENTUM_UP" and stk_ofa_decision.intraday_mmr == "MOMENTUM_UP" and stk_ofa_decision.flow_energy > 30
        report_bag["b_ofs"]["stock"]["decision"] = self._serialize_ofs_decision(stk_ofa_decision)
        report_bag["b_ofs"]["stock"]["net_score"] = stk_ofs_score.net_score
        report_bag["b_ofs"]["stock"]["long_score"] = stk_ofs_score.long_score
        report_bag["b_ofs"]["stock"]["entry_quality_score"] = stk_ofs_score.entry_quality_score
        report_bag["b_ofs"]["stock"]["etf_ofs_override"] = etf_ofs_override

        # ========== 8. Global bias filter ==========
        global_bias_filter = GlobalBiasFilter(
            flow_energy_min=20.0,
            net_score_min=12 if stk_ofs_result.phase == SessionPhase.MATURE else 4.0,
            exhaustion_max=50.0,
            confidence_min=50.0,
            fade_exhaustion_min=60.0
        )

        etf_signal = {
            'flow_direction': etf_ofa_decision.flow_direction,
            'flow_energy': etf_ofa_decision.flow_energy,
            'net_score': etf_ofs_score.net_score,
            'exhaustion_score': etf_ofa_decision.exhaustion_score,
            'confidence': etf_ofa_decision.confidence,
        }
        global_bias = global_bias_filter.check_etf_bias(etf_signal)

        if not global_bias.allow_long and etf_ofs_override:
            global_bias.allow_long = True
            global_bias.reason = "Stock OFS momentum override"

        report_bag["global_bias"]["etf_signal"] = etf_signal
        report_bag["global_bias"]["allow_long"] = global_bias.allow_long
        report_bag["global_bias"]["allow_fade_short"] = global_bias.allow_fade_short
        report_bag["global_bias"]["filter_reason"] = getattr(global_bias, 'reason', None)

        # ========== 9. Check pending setups ==========
        # report_bag["pending_setups"]["active_count"] = len(self.pending_tracker.pending_setups)

        triggers = self.pending_tracker.process_bar(
            current_bar=current_5min_candle,
            current_bar_idx=self.bar_idx_5min,
            atr=current_5min_candle.atr if current_5min_candle.atr else 0,
        )

        report_bag["pending_setups"]["triggers_found"] = len(triggers) if triggers else 0

        if triggers:
            trigger = triggers[0]
            setup = trigger.setup

            report_bag["pending_setups"]["trigger_details"] = {
                "setup_type": setup.setup_type,
                "direction": setup.direction,
                "trigger_price": setup.trigger_price,
                "stop_price": setup.stop_price,
                "target_price": setup.target_price,
                "setup_quality": setup.setup_quality,
            }

            # Check target validity
            target = setup.target_price
            if setup.target_price < current_5min_candle.close:
                long_targets = setup.long_targets
                sorted_targets = sorted(long_targets)
                target = next((price for price in sorted_targets if price > current_5min_candle.close), None) or target

            atr_threshold = 0.5 * current_5min_candle.atr if current_5min_candle.atr else 0
            if target <= current_5min_candle.close + atr_threshold:
                # Price moved too far - invalidate
                self.pending_tracker.cancel_all()
                report_bag["pending_setups"]["trigger_outcome"] = "invalidated_price_ran"
                report_bag["outcome"]["action"] = "skipped"
                report_bag["outcome"]["skip_reason"] = f"Price ran past trigger, target {target} <= close {current_5min_candle.close} + 0.5*ATR"
            else:
                gate_result = self.check_trigger_gate(
                    setup=setup,
                    candle=current_5min_candle,
                    target_price=target,
                    session_open=self.ib_candle.open,
                    etf_ofs_score=etf_ofs_score,
                    etf_ofs_decision=etf_ofa_decision,
                    stock_ofs_score=stk_ofs_score,
                    stock_ofs_decision=stk_ofa_decision
                )

                report_bag["pending_setups"]["gate_check"] =  gate_result.to_dict()

                if gate_result.execute and current_5min_candle.range_vs_atr < 2:
                    report_bag["pending_setups"]["trigger_outcome"] = "executed"
                    report_bag["session"]["timeframe_used"] = "5min"
                    report_bag["msc"]["setup"] = setup.setup_type
                    report_bag["msc"]["adjusted_signal"] = "pending_trigger"
                    report_bag["c_trade_gate"]["execute"] = True
                    await self._create_entry_from_trigger(trigger, current_5min_candle, target, report_bag)
                    # if self.record_scan:
                    #     await self._save_scan_report(report_bag)
                    return report_bag
                else:
                    self.pending_tracker.cancel_all()
                    report_bag["pending_setups"]["trigger_outcome"] = "cd_gate_failed"
                    report_bag["outcome"]["action"] = "skipped"
                    report_bag["outcome"]["skip_reason"] = f"CD gate failed: {getattr(gate_result, 'reason', 'unknown')}"

        # ========== 10. Check timeframe skip condition ==========
        if len(today_15min_candles) >= 6 and not is_15min_boundary:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = "Not on 15min boundary (post first hour)"
            report_bag["msc"]["setup"] = "skipped"
            report_bag["msc"]["adjusted_signal"] = "none"
            report_bag["c_trade_gate"]["execute"] = False
            # if self.record_scan:
            #     await self._save_scan_report(report_bag)
            return report_bag

        # ========== 11. MSC Analysis ==========
        execute = False
        msc_decision: TradeDecision = None
        msc_result = None
        ema39 = candles_15min[-1].ema39
        atr = candles_15min[-1].atr
        band_multiplier = 4.0
        if self.ib_analysis.bias == IBBias.STRONG_BULLISH and self.ib_candle.open > self.ib_candle.ema39 + 2 * self.ib_candle.atr and self.ib_candle.close < self.ib_candle.ema39 + 3.5 * self.ib_candle.atr:
            band_multiplier = 5
        if etf_ofs_override:
            if self.ib_candle.close > self.ib_candle.ema39 + 3 * self.ib_candle.atr:
                band_multiplier = 6.0
            else:
                band_multiplier = 5.0

        block_wait_trigger = False
        if self.ib_analysis.bias in (IBBias.STRONG_BEARISH, IBBias.BEARISH) and current_5min_candle.close < self.daily_stats.ema20:# < self.daily_stats.ema39:
            report_bag["outcome"]["action"] = "Hard blocked wait trigger"
            report_bag["outcome"]["skip_reason"] = "IB bias bearish and price below Daily EMA20/39"
            block_wait_trigger = True
            if self.ib_candle.close < self.ib_candle.ema39 and self.ib_analysis.bias == IBBias.STRONG_BEARISH:
                report_bag["outcome"]["action"] = "skipped"
                report_bag["outcome"]["skip_reason"] = "15min candle close below EMA39"
                report_bag["msc"]["setup"] = "skipped"
                report_bag["msc"]["adjusted_signal"] = "none"
                report_bag["c_trade_gate"]["execute"] = False
                return report_bag

        if candles_15min[-1].ema39_slope < -0.02:
            report_bag["outcome"]["action"] = "Hard blocked wait trigger"
            report_bag["outcome"]["skip_reason"] = "15min EMA39 slope strongly negative"
            block_wait_trigger = True

        if len(today_15min_candles) >= 6:
            report_bag["session"]["timeframe_used"] = "15min"
            msc_config_15min = {'allow_ib_trades': True, 'session_config': 'orb_15min', 'band_multiplier': band_multiplier}
            report_bag["msc"]["config"] = msc_config_15min
            cd_state = self.cd_tracker_15min.get_state()
            msc_analyzer_15min = self.get_or_create_analyzer(bar_timeframe_minutes=15, config=msc_config_15min)
            msc_result = msc_analyzer_15min.analyze(today_15min_candles, ema39, atr, self.daily_stats.atr, cd_momentum=cd_state.cd_momentum.value)
            msc_decision = msc_result["trade_decision"]
            adj_quality = msc_result.get("adjusted_quality")
            report_bag["msc"]["trade_decision"] = msc_decision.to_dict()
            if len(today_15min_candles) > 13 and  cd_state.volume_support ==VolumeSupport.VERY_WEAK:
                report_bag["outcome"]["action"] = "Hard blocked wait trigger"
                report_bag["outcome"]["skip_reason"] = "15min CD volume support very weak on extended session"
                block_wait_trigger = True

            if cd_state.cd_momentum == CDMomentum.STRONG_SELLING and self.cd_tracker_15min.get_state().cd_momentum == CDMomentum.STRONG_SELLING:
                report_bag["outcome"]["action"] = "Hard blocked wait trigger"
                report_bag["outcome"]["skip_reason"] = "15min CD momentum strong selling"
                block_wait_trigger = True
            if msc_result["structure_allows_short"]:
                report_bag["outcome"]["action"] = "Hard blocked wait trigger"
                report_bag["outcome"]["skip_reason"] = "15min MSC structure allows short"
                block_wait_trigger  = True

            trade_gate_result = self.trade_gate.should_execute_long(
                msc_decision, self.cd_tracker_15min.get_state(),
                self.ib_analysis, candles_15min[-1].close,
                self.ib_candle.open, (adj_quality > 70 and block_wait_trigger == False), 50, etf_ofs_score, etf_ofa_decision, stk_ofs_score, stk_ofa_decision
            )
            execute = trade_gate_result.execute #and etf_ofa_decision.allow_trade

            report_bag["c_trade_gate"] = trade_gate_result.to_dict()
        else:
            report_bag["session"]["timeframe_used"] = "5min"
            msc_config_5min = {'allow_ib_trades': True, 'band_multiplier': band_multiplier}
            report_bag["msc"]["config"] = msc_config_5min

            msc_analyzer_5min = self.get_or_create_analyzer(bar_timeframe_minutes=5, config=msc_config_5min)
            msc_result = msc_analyzer_5min.analyze(today_5min_candles, ema39, atr, self.daily_stats.atr, cd_momentum=self.cd_tracker_15min.get_state().cd_momentum.value)
            msc_decision = msc_result["trade_decision"]
            adj_quality = msc_result.get("adjusted_quality")
            if msc_result["structure_allows_short"]:
                report_bag["outcome"]["action"] = "Hard blocked wait trigger"
                report_bag["outcome"]["skip_reason"] = "5min MSC structure allows short"
                block_wait_trigger  = True
            report_bag["msc"]["trade_decision"] = msc_decision.to_dict()
            trade_gate_result = self.trade_gate.should_execute_long(
                msc_decision, self.cd_tracker.get_state(),
                self.ib_analysis, candles_5min[-1].close,
                self.ib_candle.open, (adj_quality > 70 and block_wait_trigger == False), 50, etf_ofs_score, etf_ofa_decision, stk_ofs_score, stk_ofa_decision
            )
            execute = trade_gate_result.execute

            report_bag["c_trade_gate"] = trade_gate_result.to_dict()

        # Populate MSC results
        report_bag["msc"]["target_price"] = msc_result.get("target_price")
        report_bag["msc"]["long_targets"] = msc_result.get("long_targets")
        report_bag["msc"]["adjusted_signal"] = msc_result.get("adjusted_signal")
        report_bag["msc"]["adjusted_quality"] = msc_result.get("adjusted_quality")
        report_bag["msc"]["setup"] = msc_result.get("setup")

        self.scan_count += 1
        report_bag["scan_count"] = self.scan_count

        # ========== 12. Trade decision logic ==========
        bias_allows = global_bias.allow_long or global_bias.allow_fade_short
        stock_allows = (stk_ofa_decision.direction == "long" or (stk_ofa_decision.direction == "short" and stk_ofa_decision.action == TradeAction.FADE_SHORT )) and stk_ofa_decision.allow_trade
        report_bag["b_ofs"]["stock"]["allow_long_trade"] = stock_allows

        dl_block_trade = (current_5min_candle.close < self.ib_candle.high or self.cd_tracker.get_state().rvol_cum <= 0.84 )
        if dl_block_trade and self.ib_analysis.bias in (IBBias.STRONG_BULLISH, IBBias.BULLISH) and current_5min_candle.close > self.ib_candle.close:
            dl_block_trade = False

        if self.daily_trend["down_score"] >= 4 and dl_block_trade:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = "Daily trend strong down and price below IB high"
            report_bag["msc"]["setup"] = "skipped"
            report_bag["msc"]["adjusted_signal"] = "none"
            report_bag["c_trade_gate"]["execute"] = False
            return report_bag

        if candles_15min[-1].ema39_slope < -0.05:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = "15min EMA39 slope very strongly negative"
            report_bag["msc"]["setup"] = "skipped"
            report_bag["msc"]["adjusted_signal"] = "none"
            report_bag["c_trade_gate"]["execute"] = False
            return report_bag

        if self.daily_trend["down_score"] >= 6:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = "strong daily downtrend"
            report_bag["msc"]["setup"] = "skipped"
            report_bag["msc"]["adjusted_signal"] = "none"
            report_bag["c_trade_gate"]["execute"] = False
            return report_bag

        if len(today_15min_candles) > 6 and stk_ofa_decision.effective_mmr == "DEFENSIVE_CHOP_RISK":
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = "Stock OFS defensive chop risk on extended session"
            report_bag["msc"]["setup"] = "skipped"
            report_bag["msc"]["adjusted_signal"] = "none"
            report_bag["c_trade_gate"]["execute"] = False
            return report_bag

        if not bias_allows:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = f"Global bias filter blocked: allow_long={global_bias.allow_long}, allow_fade_short={global_bias.allow_fade_short}"
        elif not stock_allows:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = f"Stock OFS blocked: direction={stk_ofa_decision.direction}, allow_trade={stk_ofa_decision.allow_trade}"
        elif bias_allows and stock_allows:
            if execute:
                # Calculate trade parameters
                greater_risk_reward = msc_decision.risk_reward
                target = msc_result["target_price"]
                stop_loss = round(msc_result["stop_price"], 2)
                entry = msc_result["trigger_price"]

                if stop_loss > entry:
                    entry = candles_15min[-1].close if len(today_15min_candles) >= 6 else candles_5min[-1].close

                atr_pos = candles_15min[-1].atr if len(today_15min_candles) >= 6 else candles_5min[-1].atr

                # Check for strong volume confirmation and barrier analysis
                barrier_adjusted = False
                if (msc_decision.volume_analysis
                        and msc_decision.volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM
                        and msc_decision.entry_timing == "now"
                        and self.cd_tracker.get_state().rvol_cum > 1.2):
                    structure = msc_result["structure"]
                    nearest = structure.barrier_analysis.get_nearest_resistance_above(entry, min_distance=atr * 1.5)
                    if nearest is not None:
                        risk = entry - stop_loss
                        reward = nearest.price - entry
                        target = nearest.price
                        if risk > 0:
                            greater_risk_reward = round(reward / risk, 2)
                            barrier_adjusted = True

                report_bag["position"]["entry_price"] = entry
                report_bag["position"]["stop_loss"] = stop_loss
                report_bag["position"]["target_price"] = target
                report_bag["position"]["risk_reward"] = greater_risk_reward
                report_bag["position"]["barrier_adjusted"] = barrier_adjusted

                # Validate trade parameters
                valid_prices = entry > 0.0 and stop_loss > 0.0 and target > 0.0 and entry != stop_loss

                if not valid_prices:
                    report_bag["outcome"]["action"] = "skipped"
                    report_bag["outcome"]["skip_reason"] = f"Invalid prices: entry={entry}, stop={stop_loss}, target={target}"
                else:
                    # Calculate position size
                    position_size = self.trade_config.risk_amount / (entry - stop_loss)
                    report_bag["position"]["risk_per_share"] = entry - stop_loss
                    report_bag["position"]["initial_position_size"] = position_size

                    # Adjust stop if position too large
                    if position_size > self.trade_config.max_position_size and entry - stop_loss <= atr_pos and greater_risk_reward > 2:
                        stop_loss = stop_loss - round(atr_pos, 2)
                        position_size = self.trade_config.risk_amount / (entry - stop_loss)
                        report_bag["position"]["stop_adjusted"] = True
                        report_bag["position"]["adjusted_stop_loss"] = stop_loss

                    # Final size validation
                    if self.trade_config.position_lower_bound <= position_size < self.trade_config.position_upper_bound:
                        report_bag["position"]["position_size"] = position_size
                        await self.create_entry(
                            trigger_price=entry,
                            quantity=position_size,
                            stop_loss=stop_loss,
                            target_price=target,
                            atr=atr,
                            report_bag=report_bag
                        )
                        report_bag["outcome"]["action"] = "trade_taken"
                    else:
                        report_bag["outcome"]["action"] = "skipped"
                        report_bag["outcome"]["skip_reason"] = f"Position size {position_size} outside valid range [{self.trade_config.position_lower_bound}, {self.trade_config.position_upper_bound})"
            else:
                # Check for wait signal to register as pending
                if msc_result and self._is_wait_signal(msc_result):
                    self._register_pending_setup(msc_result, current_5min_candle)
                    report_bag["outcome"]["action"] = "pending_registered"
                    report_bag["outcome"]["skip_reason"] = "Wait signal - registered as pending setup"
                else:
                    report_bag["outcome"]["action"] = "skipped"
                    report_bag["outcome"]["skip_reason"] = f"Trade gate blocked execution: {getattr(trade_gate_result, 'reason', 'unknown')}"


        # ========== 13. Save scan report ==========
        if self.record_scan:
            if msc_result is not None:
                reasoning_chain = msc_result.get("reasoning_chain", [])  # Safer
                if reasoning_chain:
                    reasoning_chain.append(f"execute={execute} | ofs_allow_trade={stock_allows} | etf_allow_trade={bias_allows}")

                for i, reason in enumerate(reasoning_chain):
                    report_bag["a_chain"][chr(ord('a') + i)] = reason

            # await self._save_scan_report(report_bag)
        return report_bag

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

        day0, day1, day2 = days[-1], days[-2], days[-3]  # oldest to newest (day0=oldest, day2=most recent)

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
            trade_bias = 'avoid_short'  # Override
        if bullish_stack and narrowing:
            exhaustion = True
            trade_bias = 'avoid_long'  # Override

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

    ) -> TradeGateResult:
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
            setup_enum = SetupType.NONE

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


        return result
    def _initialize_report_bag(self) -> Dict[str, Any]:
        report_bag = {
            "ticker": self.symbol,
            "etf": self.etf,
            "timestamp": datetime.now().isoformat(),
            "scan_count": self.scan_count,
            "a_chain": {},
            # Session state
            "session": {
                "date": str(self.date),
                "bar_idx_5min": None,
                "bar_idx_15min": None,
                "timeframe_used": None,
                "has_active_position": None,
            },

            # Candle data
            "candles": {
                "current_5min": None,
                "current_15min": None,
                "ib_candle": None,
                "today_5min_count": None,
                "today_15min_count": None,
            },

            # CD Tracker state
            "cd_state": {
                "5min": None,
                "15min": None,
            },

            # IB Analysis
            "ib_analysis": None,

            # Pending setup tracking
            "pending_setups": {
                "active_count": None,
                "triggers_found": None,
                "trigger_details": None,
                "trigger_outcome": None,
                "gate_check": None,
            },

            # Global bias filter
            "global_bias": {
                "etf_signal": None,
                "allow_long": None,
                "allow_fade_short": None,
                "filter_reason": None,
            },

            # OFS Results
            "b_ofs": {
                "etf": {
                    "decision": None,
                    "net_score": None,
                },
                "stock": {
                    "decision": None,
                    "net_score": None,
                },
            },

            # MSC Analysis
            "msc": {
                "config": None,
                "trade_decision": None,
                "setup": None,
                "direction": None,
                "trigger_price": None,
                "stop_price": None,
                "target_price": None,
                "long_targets": None,
                "adjusted_signal": None,
                "adjusted_quality": None,
                "structure_type": None,
            },

            # Trade gate
            "c_trade_gate": {},

            # Final outcome
            "outcome": {
                "action": None,  # "trade_taken", "pending_registered", "skipped", "position_active"
                "skip_reason": None,
                "trade_details": None,
            },

            # Position sizing (if trade taken)
            "position": {
                "entry_price": None,
                "stop_loss": None,
                "target_price": None,
                "position_size": None,
                "risk_reward": None,
                "risk_per_share": None,
            },
            "profile": {
                "width": None,
                "poc": None,
                "close_vs_poc": None,
            },
        }
        return report_bag



    def _is_wait_signal(self, result_dict: Dict[str, Any]) -> bool:
        signal_type = result_dict.get("adjusted_signal") or ''
        return 'wait_l' in signal_type.lower()

    def _register_pending_setup(self, result_dict: Dict[str, Any], candle: Candle) -> None:
        """Register a wait signal as pending setup"""
        direction = result_dict["direction"]
        if direction != "long":
            return
        self.pending_tracker.add_pending_setup(
            setup_type=result_dict["setup"],
            direction=direction,
            trigger_price=result_dict["trigger_price"],
            stop_price=round(result_dict["stop_price"], 2),
            target_price=result_dict["target_price"],
            long_targets=result_dict["long_targets"],
            bar_idx=self.bar_idx_5min,
            setup_quality=result_dict["adjusted_quality"],
            reason=''
        )

    async def _create_entry_from_trigger(self, trigger: TriggerResult, candle: Candle, target_price: float,
                                         report_bag: Dict[str, Any]) -> None:
        """Convert triggered pending setup to entry signal"""
        risk_per_share = candle.close - trigger.setup.stop_price
        if risk_per_share <= 0:
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = f"Invalid risk per share: {risk_per_share}"
            return

        position_size = self.trade_config.risk_amount / risk_per_share
        if not (self.trade_config.position_lower_bound <= position_size < self.trade_config.position_upper_bound):
            self.pending_tracker.cancel_all()
            report_bag["outcome"]["action"] = "skipped"
            report_bag["outcome"]["skip_reason"] = f"Position size {position_size} outside valid range [{self.trade_config.position_lower_bound}, {self.trade_config.position_upper_bound})"
            return


        report_bag["outcome"]["action"] = "trade_taken"
        report_bag["outcome"]["trade_details"] = {
            "source": "pending_trigger",
            "setup_type": trigger.setup.setup_type,
        }
        report_bag["position"]["entry_price"] = trigger.setup.trigger_price
        report_bag["position"]["stop_loss"] = trigger.setup.stop_price
        report_bag["position"]["target_price"] = target_price
        report_bag["position"]["position_size"] = position_size
        report_bag["position"]["risk_per_share"] = risk_per_share

        await self.create_entry(
            trigger_price=candle.close,
            quantity=position_size,
            stop_loss=trigger.setup.stop_price,
            target_price=target_price,
            atr=candle.atr if candle.atr else 0,
            report_bag=report_bag
        )

    async def create_entry(self, trigger_price: float, quantity: float, stop_loss: float, target_price: float,
                           atr: float, report_bag: Dict[str, Any] = None) -> None:

        initial_stop_loss = stop_loss
        take_profit = target_price
        if self.trade_config.risk_amount_multiplier != 1:
            quantity = self.trade_config.risk_amount * self.trade_config.risk_amount_multiplier / (trigger_price - stop_loss)
        position_size_rounded = round(quantity / 100) * 100
        final_size = max(self.trade_config.min_position_size, position_size_rounded) if quantity > 0 else 0

        if final_size > self.trade_config.max_position_size:
            final_size = self.trade_config.max_position_size

        # Update report_bag with final position details
        if report_bag:
            report_bag["position"]["final_size"] = final_size
            report_bag["position"]["size_rounded"] = position_size_rounded

        # Execute buy order
        order_result = await self.order_execution_service.buy(
            symbol=self.symbol,
            quantity=final_size,
            close_price=trigger_price,
            stop_price=initial_stop_loss,
            take_profit=take_profit,
            use_ghost_url=self.trade_config.stop_trade
        )

        # Update report_bag with order result
        if report_bag:
            report_bag["outcome"]["order_result"] = {
                "success": order_result.get('success'),
                "order_id": order_result.get('order_id'),
                "message": order_result.get('message'),
            }

        # Check if order was successful and save position to database
        if order_result.get('success'):
            order_id = order_result.get('order_id')
            if order_id:
                try:
                    # Create position data
                    position = TradePosition(
                        id=None,
                        symbol=self.symbol,
                        entry_price=trigger_price,
                        quantity=quantity,
                        direction=TradeSide.LONG,
                        entry_time=datetime.now(),
                        request_id=order_id,
                        stop_loss=stop_loss,
                        target=take_profit,
                        initial_stop_loss=initial_stop_loss,
                        report_bag=report_bag,
                        initial_risk_per_share=abs(trigger_price - stop_loss),
                        initial_quantity=quantity,
                        actual_stop_loss=stop_loss,
                        use_ghost_url=self.trade_config.stop_trade,
                    )

                    # Save to database using position repository
                    await self.position_repository.add_position(position)

                except Exception as db_error:
                    if report_bag:
                        report_bag["outcome"]["db_error"] = str(db_error)

    def get_ofs_result(self, ticker: str, candles_15min, candles_1min: list[Candle], candles_5min, ib_candle,
                       prev_list_of_daily_stats: list[DailyStats],
                       use_etf_config: bool = False) -> HybridAnalysisResult:
        if self.eod_regime_d1 is None:
            engine = IntradayRegimeEngine()
            previous_day_date = datetime.strptime(prev_list_of_daily_stats[0].date, "%Y-%m-%d").date()
            self.eod_regime_d1 = engine.run_for_equity_pst_eod(previous_day_date, candles_15min)

        stk_engine = MarketCycleRegime()
        stk_cycle = stk_engine.analyze(
            today_open=ib_candle.open,
            prev_list_of_daily_stats=prev_list_of_daily_stats,
            intraday_regime=self.eod_regime_d1,
            signals=None
        )

        analyzer = HybridAdaptiveAnalyzer(
            config=HybridConfig()
        )

        result = analyzer.analyze(
            HybridAnalysisInput(
                candles_1min=candles_1min,
                candles_5min=candles_5min,
                candles_15min=candles_15min,
                current_time=datetime.now(pytz.timezone('US/Pacific')),
                symbol=ticker,
                ib_high=ib_candle.high,
                ib_low=ib_candle.low,
            ),
            daily_mmr=stk_cycle.mmr,
            tradeability_config=TradeabilityConfig.for_etfs() if use_etf_config else None,
        )
        return result


class TradingSessionManager:
    """
    Manages trading session state for all symbols.

    Provides:
    - Per-symbol session caching
    - Session phase tracking
    - Centralized state management
    - Daily reset handling
    """

    def __init__(self):
        self._sessions: Dict[str, SymbolAgent] = {}
        self._today: Optional[date] = None
        self.est_tz = pytz.timezone('US/Eastern')

    # -----------------------------------------------------------------------
    # Session Management
    # -----------------------------------------------------------------------

    def _check_daily_reset(self) -> None:
        """Reset all sessions if it's a new day."""
        today = datetime.now(self.est_tz).date()
        if self._today != today:
            self._sessions.clear()
            self._today = today

    def get_agent(self, symbol: str) -> SymbolAgent:
        """
        Get or create session for symbol.

        Automatically handles daily reset.
        """
        self._check_daily_reset()

        symbol = symbol.upper()
        if symbol not in self._sessions:
            return None

        return self._sessions[symbol]

    def spin_agent(self, symbol: str, order_execution_service: OrderExecutionService = None,
                   candlestick_service: CandleStickBarService = None, position_repository:TradePositionRepository = None) -> SymbolAgent:
        """
        Create a new session for symbol.

        Automatically handles daily reset.
        """
        self._check_daily_reset()

        symbol = symbol.upper()
        session = SymbolAgent(symbol, self._today, order_execution_service, candlestick_service,position_repository)
        self._sessions[symbol] = session
        return session

    def update_agent(
            self,
            symbol: str,
            daily_stats: Optional[DailyStats] = None,
            prev_daily_stats: Optional[List[DailyStats]] = None,
    ) -> SymbolAgent:
        """
        Update session data for symbol.

        Only updates fields that are provided (not None).
        """
        session = self.get_agent(symbol)
        if session is None:
            return None
        if daily_stats is not None:
            session.daily_stats = daily_stats
            session.etf = getattr(daily_stats, 'etf', None) or "SPY"
        if prev_daily_stats is not None:
            session.prev_daily_stats = prev_daily_stats

        session.last_scan_time = datetime.now(self.est_tz)


        return session

    # -----------------------------------------------------------------------
    # Bulk Operations
    # -----------------------------------------------------------------------

    def get_all_agents(self) -> Dict[str, SymbolAgent]:
        """Get all active sessions."""
        self._check_daily_reset()
        return self._sessions.copy()

# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":

    setup = PendingSetup(
        setup_id="abcd1234",
        setup_type="breakout_long",
        direction="long",
        trigger_price=100.0,
        stop_price=98.0,
        target_price=105.0,
        long_targets=[105.0, 110.0],
        created_bar_idx=42,
        setup_quality=8.5,
        reason="Test setup for demonstration",
        max_bars_valid=5,
        state=PendingSetupState.ACTIVE,
        triggered_bar_idx=None,
        triggered_price=None,
        invalidation_reason=None,
        created_at=datetime.now()
    )
    # Parse setup type
    setup_type_str = setup.setup_type if isinstance(setup.setup_type, str) else str(setup.setup_type)
    try:
        setup_enum = SetupType(setup_type_str.lower())
    except ValueError:
        setup_enum = SetupType.NONE

    print(f"Parsed setup type: {setup_enum}")