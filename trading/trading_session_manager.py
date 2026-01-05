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
from typing import Dict, List, Optional, Any
from enum import Enum
from pathlib import Path
import pytz
from services.daily_stats_service import DailyStats
from data.scan_report_repository import ScanReportRepository
from services.candle_models import ZigZagSignalType, Candle
from services.candlestick_bars_service import CandleStickBarService
from services.order_execution_service import OrderExecutionService
from data.position_respository import TradePositionRepository
from config.settings import (LAST_TRADING_DAY, TRADE_CONFIG_FILE)
from data.models import TradeSide, TradePosition, MarketRegimeState
from trading.bar_analyzer_enhanced import VolumeConfirmation
from trading.candle_enricher import CandleEnricher
from trading.cum_delta_tracker import CDTracker, CDGateResult, CDState
from trading.global_bias_filter import GlobalBiasFilter
from trading.hybrid_adaptive_analyzer import HybridAnalysisResult, HybridAdaptiveAnalyzer, HybridConfig, \
    HybridAnalysisInput
from trading.ib_analyzer import IBAnalyzer, IBAnalysis
from trading.market_cycle_regime import IntradayRegimeEngine, MarketCycleRegime
from trading.market_structure_context import TradeDecision
from trading.order_flow_models import TradeabilityConfig, OFSDecision
from trading.trader_gate_keeper import TradeGate
from trading.pending_setup_tracker import PendingSetupTracker, TriggerResult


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



class SymbolAgent:
    """
    Per-symbol session state for the trading day.
    """

    def __init__(self, symbol: str, session_date: date, order_execution_service: OrderExecutionService = None, candlestick_service: CandleStickBarService = None):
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

        self.trade_config_file = Path(TRADE_CONFIG_FILE)
        self.trade_config: Optional[TradeConfig] = None
        self.candlestick_service = candlestick_service
        self.order_execution_service = order_execution_service
        self.position_repository = TradePositionRepository()  # Initialize the repository
        self.scan_report_repository = ScanReportRepository()
        self._ib_analyzer = IBAnalyzer()
        self.ib_analysis: Optional[IBAnalysis] = None
        self.cd_tracker = CDTracker()
        self.cd_tracker_15min = CDTracker()
        self.trade_gate = TradeGate()

        # Add pending setup tracking
        self.pending_tracker = PendingSetupTracker(
            max_bars_valid=5,  # Expire after 5 bars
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
        self.scan_count : Optional[int] =0

    def is_valid(self) -> bool:
        """Check if session data is valid for today."""
        return self.date == datetime.now(pytz.timezone('US/Eastern')).date()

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
                high=self.daily_stats.high, low=self.daily_stats.low, close=self.daily_stats.close, poc=self.daily_stats.poc,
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
                vah=self.daily_stats.session_high, val=self.daily_stats.session_low )
        return self._integrated_analyzer

    def get_cd_state(self) -> CDState:
        """Get the current state of the Cumulative Delta Tracker"""
        return self.cd_tracker.get_state()
    def check_cd_gate(self) -> CDGateResult:
        """Check if the CD Gate conditions are met for the given candle"""
        return self.trade_gate.check_cd_only(self.get_cd_state(), "long", 70)

    async def process(self, etf_ofs_results: Dict[str, HybridAnalysisResult]) -> None:
        # 1. find any active positions for this symbol
        # 2. update has_active_position flag
        # 3. self.bar_idx += 1  assuming every 5min call or calculate number of 5min candles and update the index
        # 4. Get candles 1min, 5 min, and 15 min from candlestick service
        # 5. Enrich Candles with CandleEnricher for CDTracker perspective
        # 6. Update CDTracker with enriched candles
        # 7. Analyze IB candle with IBAnalyzer and Update ib_analysis if none
        # 8. if no position -> process bar with pending tracker
        # 9. Check for entry conditions if no position
        # 10 if signal found -> use order_execution_service to place order
        report_bag = {
            "ticker": self.symbol,
            "timestamp": datetime.now().isoformat()
        }
        self.has_active_position = await self.position_repository.has_active_position(self.symbol)

        candles_15min = await self.candlestick_service.get_combined_bars(self.symbol, self.daily_stats, "15min")
        candles_5min = await self.candlestick_service.get_combined_bars(self.symbol, self.daily_stats, "5min")
        current_5min_candle = candles_5min[-1]
        current_15min_candle = candles_15min[-1]
        today_15min_candles = [candle for candle in candles_15min if candle.timestamp.date() == current_5min_candle.timestamp.date()]
        today_5min_candles = [candle for candle in candles_5min if candle.timestamp.date() == current_5min_candle.timestamp.date()]

        self.bar_idx_5min = len(today_5min_candles)
        self.bar_idx_15min = len(today_15min_candles)

        candle_enricher = CandleEnricher()
        candle_enricher.enrich_geometry(current_5min_candle)
        candle_enricher.enrich_delta_calculations(current_5min_candle)
        self.cd_tracker.update(current_5min_candle)
        if len(today_5min_candles) % 3 == 0 :
            candle_enricher.enrich_geometry(current_15min_candle)
            candle_enricher.enrich_delta_calculations(current_15min_candle)
            self.cd_tracker_15min.update(current_15min_candle)

        if self.has_active_position:
            return
        candles_1min = await self.candlestick_service.get_first_hour_bars(self.symbol)
        if self.ib_candle is None:
            self.ib_candle = self.candlestick_service.get_ib_candle(self.symbol)
        if self.ib_analysis is None and self.ib_candle is not None:
            self.ib_analysis = self._ib_analyzer.analyze(self.ib_candle, candles_1min[:15], today_5min_candles[:3])

        # ========== NEW: Check pending setups first ==========
        triggers = self.pending_tracker.process_bar(
            current_bar=current_5min_candle,
            current_bar_idx=self.bar_idx_5min,
            atr=current_5min_candle.atr if current_5min_candle.atr else 0,
        )

        if triggers:
            trigger = triggers[0]
            setup = trigger.setup

            # Check if price ran too far past trigger
            # slippage = abs(candle.close - setup.trigger_price) / setup.trigger_price
            # RR Check here
            target = setup.target_price
            if setup.target_price < current_5min_candle.close:
                long_targets = setup.long_targets
                # Sort the long_targets list
                sorted_targets = sorted(long_targets)

                # Find the first price above candle.close
                target = next((price for price in sorted_targets if price > current_5min_candle.close), None) or target

            if target <= current_5min_candle.close + 0.5 * current_5min_candle.atr:  # More than 0.5% slippage
                # Price moved too far - invalidate and re-analyze
                self.pending_tracker.cancel_all()

            else:
                if self.check_cd_gate().passed:
                    # Good trigger - use it
                    await self._create_entry_from_trigger(trigger, current_5min_candle, target)
                    return
                else:
                    self.pending_tracker.cancel_all()


        if len(today_15min_candles) >= 6 and len(today_5min_candles) % 3 != 0:
            return

        etf_ofs_result =  etf_ofs_results[self.etf]
        etf_ofa_decision: OFSDecision = etf_ofs_result.decision
        etf_ofs_score = etf_ofs_result.score

        stk_ofs_result = self.get_ofs_result(self.symbol, candles_15min, candles_1min, candles_5min, self.ib_candle, self.prev_daily_stats, True)
        stk_ofa_decision: OFSDecision = stk_ofs_result.decision
        stk_ofs_score = stk_ofs_result.score

        global_bias_filter = GlobalBiasFilter(flow_energy_min=20.0,  net_score_min=4.0, exhaustion_max=50.0, confidence_min=50.0, fade_exhaustion_min=60.0 )

        # Example ETF signal (bullish but exhausted)
        etf_signal = {
            'flow_direction': etf_ofa_decision.flow_direction,
            'flow_energy': etf_ofa_decision.flow_energy,
            'net_score': etf_ofs_score.net_score,
            'exhaustion_score': etf_ofa_decision.exhaustion_score,
            'confidence': etf_ofa_decision.confidence,
        }
        # Check ETF bias
        global_bias = global_bias_filter.check_etf_bias(etf_signal)
        execute = False
        reason = ""
        msc_decision: TradeDecision = None
        ema39 = candles_15min[-1].ema39
        atr = candles_15min[-1].atr

        if len(today_15min_candles) >= 6:
            msc_config_15min = {'allow_ib_trades': True, 'session_config': 'orb_15min', 'band_multiplier': 4.0}
            msc_analyzer_15min = self.get_or_create_analyzer(bar_timeframe_minutes=15, config=msc_config_15min)

            msc_result = msc_analyzer_15min.analyze(today_15min_candles, ema39, atr, self.daily_stats.atr)

            msc_decision = msc_result["trade_decision"]
            trade_gate_result = self.trade_gate.should_execute_long(msc_decision, self.cd_tracker_15min.get_state(),
                                                                    self.ib_analysis, candles_15min[-1].close,
                                                                    self.ib_candle.open, True, 50)
            execute = trade_gate_result.execute

        else:
            msc_config_5min = {'allow_ib_trades': True, 'band_multiplier': 4.0}
            msc_analyzer_5min = self.get_or_create_analyzer(bar_timeframe_minutes=5, config=msc_config_5min)


            msc_result = msc_analyzer_5min.analyze(today_5min_candles, ema39, atr, self.daily_stats.atr)

            msc_decision = msc_result["trade_decision"]
            trade_gate_result = self.trade_gate.should_execute_long(msc_decision, self.cd_tracker.get_state(),
                                                                    self.ib_analysis, candles_5min[-1].close,
                                                                    self.ib_candle.open, True, 50)
            execute = trade_gate_result.execute
        self.scan_count += 1

        if  (global_bias.allow_long or global_bias.allow_fade_short) and  stk_ofa_decision.direction == "long" and stk_ofa_decision.allow_trade:  # and GENERATE_TEST_SIGNALS.

            if execute:
                greater_risk_reward = msc_decision.risk_reward
                target = msc_result["target_price"]
                stop_loss = round(msc_result["stop_price"], 2)
                entry = msc_result["trigger_price"]
                if stop_loss > entry:
                    entry = candles_15min[-1].close if len(today_15min_candles) >= 6 else candles_5min[-1].close

                atr_pos = candles_15min[-1].atr if len(today_15min_candles) >= 6 else candles_5min[-1].atr

                if msc_decision.volume_analysis.confirmation == VolumeConfirmation.STRONG_CONFIRM and msc_decision.entry_timing == "now":
                    structure = msc_result["structure"]
                    nearest = structure.barrier_analysis.get_nearest_resistance_above(entry, min_distance=atr * 1.5)
                    if nearest is not None:
                        risk = entry - stop_loss
                        reward = nearest.price - entry
                        target = nearest.price
                        if risk > 0:
                            greater_risk_reward = round(reward / risk, 2)


                if entry > 0.0 and stop_loss > 0.0 and target > 0.0 and entry != stop_loss and greater_risk_reward >= self.trade_config.risk_reward_ratio:
                    position_size = self.trade_config.risk_amount / (entry - stop_loss)
                    if position_size > 1000 and entry - stop_loss <= atr_pos and greater_risk_reward > 2:
                        stop_loss = stop_loss - round(atr_pos, 2)
                        position_size = self.trade_config.risk_amount / (entry - stop_loss)
                    target_price = target
                    if 200 <= position_size < 1300:
                         await self.create_entry(trigger_price=entry, quantity=position_size, stop_loss=stop_loss, target_price=target_price, atr=atr, report_bag=report_bag )
            else:
                if msc_result and self._is_wait_signal(msc_result):
                    self._register_pending_setup(msc_result, current_5min_candle)
        if self.record_scan:
            # Save scan report to database
            try:
                await self.scan_report_repository.add_scan_report(self.symbol, report_bag)
                # self.logger.debug(f"Scan report saved for {ticker}")
            except Exception as e:
                # self.logger.error(f"Failed to save scan report for {ticker}: {e}", exc_info=True)
                pass
    def _is_wait_signal(self, result_dict:Dict[str, Any]) -> bool:
        """Check if signal is a wait (pending) setup"""
        # Adapt based on your EntrySignal structure
        signal_type = result_dict["adjusted_signal"] or ''
        return 'wait' in signal_type.lower()

    def _register_pending_setup(self, result_dict:Dict[str, Any], candle: Candle) -> None:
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

    async def _create_entry_from_trigger(self, trigger: TriggerResult, candle: Candle, target_price: float) -> None:
        """Convert triggered pending setup to entry signal"""
        risk_per_share = candle.close - trigger.setup.stop_price
        if risk_per_share <= 0:
            return
        position_size = self.trade_config.risk_amount / risk_per_share
        await self.create_entry(
            trigger_price=trigger.setup.trigger_price,
            quantity=position_size,
            stop_loss=trigger.setup.stop_price,
            target_price=target_price,
            atr=candle.atr if candle.atr else 0,
            report_bag={
                "triggered_from_pending": True})

    async def create_entry(self, trigger_price:float, quantity:float, stop_loss:float, target_price: float, atr:float, report_bag : Dict[str, Any] = None) -> None:

        initial_stop_loss = stop_loss
        take_profit = target_price
        position_size_rounded = round(quantity / 100) * 100
        final_size = max(self.trade_config.min_position_size, position_size_rounded) if quantity > 0 else 0

        if final_size > self.trade_config.max_position_size:
            final_size = self.trade_config.max_position_size

        # Execute buy order
        order_result = await self.order_execution_service.buy(
            symbol=self.symbol,
            quantity=final_size,
            close_price=trigger_price,
            stop_price=initial_stop_loss,
            take_profit=take_profit
        )
        # Check if order was successful and save position to database
        if order_result.get('success'):
            order_id = order_result.get('order_id')
            if order_id:
                try:
                    # Create position data
                    position = TradePosition(
                        id=None,  # Will be set by database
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
                        actual_stop_loss=stop_loss
                    )

                    # Save to database using position repository
                    await self.position_repository.add_position(position)
                    # self.logger.info(f"Position saved to database for {ticker} with order_id: {order_id}")

                except Exception as db_error:
                    # self.logger.error(f"Failed to save position for {ticker} to database: {db_error}",
                    #                   exc_info=True)
                    pass
            else:
                # self.logger.warning(f"Order successful for {ticker} but no order_id returned")
                pass
        else:
            pass
            # self.logger.warning(
            #     f"Buy order failed for {ticker}: {order_result.get('message', 'Unknown error')}")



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
                # Optional: pass pre-calculated IB levels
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

    def spin_agent(self, symbol: str, order_execution_service: OrderExecutionService = None, candlestick_service: CandleStickBarService = None) -> SymbolAgent:
        """
        Create a new session for symbol.

        Automatically handles daily reset.
        """
        self._check_daily_reset()

        symbol = symbol.upper()
        session = SymbolAgent(symbol, self._today, order_execution_service, candlestick_service)
        self._sessions[symbol] = session
        return session

    def update_agent(
            self,
            symbol: str,
            ib_candle: Optional[Candle] = None,
            first_hour_candles: Optional[List[Candle]] = None,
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
        if ib_candle is not None:
            session.ib_candle = ib_candle
        if first_hour_candles is not None:
            session.first_hour_candles = first_hour_candles
        if daily_stats is not None:
            session.daily_stats = daily_stats
        if prev_daily_stats is not None:
            session.prev_daily_stats = prev_daily_stats

        session.last_scan_time = datetime.now(self.est_tz)
        session.scan_count += 1

        return session

    # -----------------------------------------------------------------------
    # Bulk Operations
    # -----------------------------------------------------------------------

    def get_all_agents(self) -> Dict[str, SymbolAgent]:
        """Get all active sessions."""
        self._check_daily_reset()
        return self._sessions.copy()


