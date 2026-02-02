"""
Hybrid Adaptive Order Flow Analyzer v2

Uses native timeframe candles with phase-specific configurations.
NO AGGREGATION - avoids edge cases with incomplete bars, gaps, etc.

Session Phases:
    IB (0-30 min):       1-min candles + OFConfig tuned for IB formation
    Post-IB (30-60 min): 1-min candles + OFConfig tuned for breakout detection
    Mid (60-120 min):    5-min candles + OFConfig standard
    Mature (120+ min):   15-min candles + OFConfig for noise filtering

Pattern Detection:
    Always uses 5-min candles for consistent pattern structure
    Switches to 15-min only in mature phase (120+ min)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time
from typing import List, Dict, Optional, Tuple, Any, TYPE_CHECKING
from enum import Enum
from zoneinfo import ZoneInfo

from services.candle_models import Candle, MMR
from trading.order_flow_models import (
    OFConfig, OFSScore, OFSDecision, TradeabilityConfig, OFSScore, OFSDecision, TradeAction, SignalStrength, EntryQuality
)

# ============================================================================
# SESSION PHASE
# ============================================================================

class SessionPhase(Enum):
    """Trading session phases with distinct characteristics"""
    IB = "ib"                    # 0-30 min: Initial Balance formation
    POST_IB = "post_ib"          # 30-60 min: IB breakout/failure watch
    MID_SESSION = "mid_session"  # 60-120 min: Established trend/range
    MATURE = "mature"            # 120+ min: Late session, noise filtering

    @property
    def label(self) -> str:
        labels = {
            SessionPhase.IB: "IB (0-30min)",
            SessionPhase.POST_IB: "Post-IB (30-60min)",
            SessionPhase.MID_SESSION: "Mid (60-120min)",
            SessionPhase.MATURE: "Mature (120+min)",
        }
        return labels.get(self, self.value)


# ============================================================================
# SIMPLIFIED CONFIG (timing only - OFConfig handles phase-specific params)
# ============================================================================

@dataclass
class HybridConfig:
    """
    Master configuration for HybridAdaptiveAnalyzer.

    Phase-specific analysis parameters are handled by OFConfig.for_phase().
    This class only contains session timing and minimum thresholds.
    """
    # Session timing
    exchange_tz: str = "America/Los_Angeles"
    rth_start: str = "06:30"
    rth_end: str = "13:00"
    scan_start: str = "06:45"
    scan_interval_min: int = 5

    # Phase boundaries (minutes from session start)
    ib_end: int = 15
    post_ib_end: int = 60
    mid_session_end: int = 120

    # Minimum candle requirements
    min_flow_candles: int = 5
    min_pattern_candles: int = 5


# ============================================================================
# INPUT / OUTPUT
# ============================================================================

@dataclass
class HybridAnalysisInput:
    """
    Input container for hybrid analysis.
    Provide candles at native timeframes - NO AGGREGATION.
    """
    # Native timeframe candles
    candles_1min: List[Any]      # For IB and Post-IB phases
    candles_5min: List[Any]      # For Mid-session and patterns
    candles_15min: List[Any]     # For Mature phase

    # Current time for session phase detection
    current_time: datetime

    # Symbol for logging
    symbol: str = ""

    # Optional: IB levels if pre-calculated
    ib_high: Optional[float] = None
    ib_low: Optional[float] = None


@dataclass
class HybridAnalysisResult:
    """Result from hybrid analysis"""
    # Core outputs
    decision: Any                 # OFSDecision
    score: Any                    # OFSScore

    # Phase context
    phase: SessionPhase
    phase_config: Any             # OFConfig (phase-specific)

    # Timeframes used
    flow_timeframe: int           # 1, 5, or 15
    pattern_timeframe: int        # 5 or 15

    # Candle counts
    flow_candles_used: int
    pattern_candles_used: int

    # Session context
    minutes_elapsed: float
    scan_number: int

    # IB context (if applicable)
    ib_high: Optional[float] = None
    ib_low: Optional[float] = None
    ib_range: Optional[float] = None
    price_vs_ib: Optional[str] = None  # "above", "below", "inside"

    # Diagnostic notes
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        """Human-readable summary"""
        d = self.decision
        action = getattr(d, 'action', 'unknown')
        allow = getattr(d, 'allow_trade', False)
        status = "✅" if allow else "❌"

        s = self.score
        net = getattr(s, 'net_score', 0)
        conf = getattr(s, 'confidence', 0)
        direction = getattr(s, 'primary_direction', 'none')

        ib_ctx = ""
        if self.price_vs_ib:
            ib_ctx = f" IB:{self.price_vs_ib}"

        return (
            f"{status} [{self.phase.value}|{self.flow_timeframe}m] "
            f"{action} {direction} | net={net:.1f} conf={conf:.1f}{ib_ctx} | "
            f"scan#{self.scan_number} @ {self.minutes_elapsed:.0f}min"
        )


# ============================================================================
# HYBRID ADAPTIVE ANALYZER
# ============================================================================

class HybridAdaptiveAnalyzer:
    """
    Hybrid analyzer using native timeframe candles with phase-specific configs.

    NO AGGREGATION - Uses 1-min, 5-min, or 15-min candles directly based on
    session phase. Each phase has tuned OFConfig parameters.

    Session Phases:
        IB (0-30 min):       1-min flow + 5-min patterns, IB-tuned config
        Post-IB (30-60 min): 1-min flow + 5-min patterns, breakout-tuned config
        Mid (60-120 min):    5-min flow + 5-min patterns, standard config
        Mature (120+ min):   15-min flow + 15-min patterns, noise-filtered config

    Usage:
        from database.models import Candle
        from trading.order_flow_models import TradeabilityConfig

        hybrid = HybridAdaptiveAnalyzer(candle_class=Candle)

        result = hybrid.analyze(
            HybridAnalysisInput(
                candles_1min=candles_1min,
                candles_5min=candles_5min,
                candles_15min=candles_15min,
                current_time=datetime.now(tz),
                symbol="SPY"
            ),
            daily_mmr=mmr,
            tradeability_config=TradeabilityConfig()
        )

        print(result.summary())
        if result.decision.allow_trade:
            execute_trade(result)
    """

    def __init__(
        self,
        config: HybridConfig = None,
    ):
        """
        Initialize the hybrid analyzer.

        Args:
            candle_class: The Candle class for type reference
            config: HybridConfig with phase-specific settings
        """
        self.config = config or HybridConfig()

        # Session timing
        self._tz = ZoneInfo(self.config.exchange_tz)
        hh1, mm1 = map(int, self.config.rth_start.split(":"))
        self._rth_start = time(hh1, mm1)
        hh2, mm2 = map(int, self.config.scan_start.split(":"))
        self._scan_start = time(hh2, mm2)

        # Cached analyzers per phase (lazy initialization)
        self._analyzers: Dict[SessionPhase, Any] = {}
        self._enrichers: Dict[SessionPhase, Any] = {}

    # -------------------------------------------------------------------------
    # SESSION TIMING
    # -------------------------------------------------------------------------

    def get_session_start(self, current_time: datetime) -> datetime:
        """Get RTH session start for the given time"""
        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=self._tz)
        else:
            current_time = current_time.astimezone(self._tz)

        return current_time.replace(
            hour=self._rth_start.hour,
            minute=self._rth_start.minute,
            second=0,
            microsecond=0
        )

    def get_minutes_elapsed(self, current_time: datetime) -> float:
        """Minutes since session start"""
        session_start = self.get_session_start(current_time)
        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=self._tz)
        else:
            current_time = current_time.astimezone(self._tz)
        elapsed = (current_time - session_start).total_seconds() / 60
        return max(0, elapsed)

    def get_scan_number(self, current_time: datetime) -> int:
        """Which 5-min scan is this? Scan 1 = first scan after scan_start"""
        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=self._tz)
        else:
            current_time = current_time.astimezone(self._tz)

        scan_start_dt = current_time.replace(
            hour=self._scan_start.hour,
            minute=self._scan_start.minute,
            second=0,
            microsecond=0
        )

        if current_time < scan_start_dt:
            return 0

        elapsed_from_scan = (current_time - scan_start_dt).total_seconds() / 60
        return int(elapsed_from_scan // self.config.scan_interval_min) + 1

    def get_session_phase(self, minutes_elapsed: float) -> SessionPhase:
        """Determine session phase from elapsed minutes"""
        cfg = self.config

        if minutes_elapsed < cfg.ib_end:
            return SessionPhase.IB
        elif minutes_elapsed < cfg.post_ib_end:
            return SessionPhase.POST_IB
        elif minutes_elapsed < cfg.mid_session_end:
            return SessionPhase.MID_SESSION
        else:
            return SessionPhase.MATURE

    # -------------------------------------------------------------------------
    # ANALYZER/ENRICHER MANAGEMENT
    # -------------------------------------------------------------------------

    def _get_analyzer(self, phase: SessionPhase) -> Any:
        """Get or create OrderFlowAnalyzer for phase"""
        if phase not in self._analyzers:
            from trading.unified_order_flow_analyzer import OrderFlowAnalyzer
            from trading.order_flow_models import OFConfig

            # Use OFConfig factory methods directly
            ofa_config = OFConfig.for_phase(phase.value)
            self._analyzers[phase] = OrderFlowAnalyzer(ofa_config)

        return self._analyzers[phase]

    def _get_enricher(self, phase: SessionPhase) -> Any:
        """Get or create CandleEnricher for phase"""
        if phase not in self._enrichers:
            from trading.candle_enricher import CandleEnricher
            from trading.order_flow_models import OFConfig

            # Use OFConfig factory methods directly
            ofa_config = OFConfig.for_phase(phase.value)
            self._enrichers[phase] = CandleEnricher(ofa_config)

        return self._enrichers[phase]

    def _get_phase_config(self, phase: SessionPhase) -> "OFConfig":
        """Get OFConfig for phase"""
        from trading.order_flow_models import OFConfig
        return OFConfig.for_phase(phase.value)

    # -------------------------------------------------------------------------
    # CANDLE SELECTION
    # -------------------------------------------------------------------------

    def get_flow_candles(
        self,
        ofa_config: "OFConfig",
        input_data: HybridAnalysisInput
    ) -> List[Any]:
        """Get flow candles for the phase's timeframe"""
        tf = ofa_config.timeframe
        lookback = ofa_config.confidence_lookback  # Use confidence_lookback as flow lookback

        if tf == 1:
            candles = input_data.candles_1min
        elif tf == 5:
            candles = input_data.candles_5min
        elif tf == 15:
            candles = input_data.candles_15min
        else:
            candles = input_data.candles_5min  # Fallback

        if not candles:
            return []

        return list(candles[-lookback:])

    def get_pattern_candles(
            self,
            pattern_tf: int,
            lookback: int,
            input_data: HybridAnalysisInput
    ) -> List[Any]:
        """
        Get pattern candles for the phase.

        Pattern timeframe rules:
        - IB/Post-IB (1-min flow): Use 5-min patterns for consistent structure
        - Mid-session (5-min flow): Use 5-min patterns
        - Mature (15-min flow): Use 15-min patterns
        """
        # Pattern timeframe matches flow timeframe, but 1-min flow uses 5-min patterns
        if pattern_tf == 1:
            tf = 5  # 1-min flow uses 5-min patterns
        else:
            tf = pattern_tf

        # lookback = ofa_config.confidence_lookback

        if tf == 5:
            candles = input_data.candles_5min
        elif tf == 15:
            candles = input_data.candles_15min
        else:
            candles = input_data.candles_5min  # Fallback

        if not candles:
            return []

        return list(candles[-lookback:])

    # -------------------------------------------------------------------------
    # IB CONTEXT
    # -------------------------------------------------------------------------

    def calculate_ib_context(
        self,
        input_data: HybridAnalysisInput,
        minutes_elapsed: float,
        flow_candles: List[Any]
    ) -> Dict[str, Any]:
        """
        Calculate Initial Balance context.

        Returns:
            ib_high, ib_low, ib_range, price_vs_ib
        """
        result = {
            'ib_high': None,
            'ib_low': None,
            'ib_range': None,
            'price_vs_ib': None,
        }

        # Use provided IB levels if available
        if input_data.ib_high is not None and input_data.ib_low is not None:
            result['ib_high'] = input_data.ib_high
            result['ib_low'] = input_data.ib_low
        else:
            # Calculate from 1-min candles (first 30 min)
            if input_data.candles_1min:
                ib_candles = []
                session_start = self.get_session_start(input_data.current_time)

                for c in input_data.candles_1min:
                    ts = c.timestamp
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=self._tz)
                    else:
                        ts = ts.astimezone(self._tz)

                    candle_elapsed = (ts - session_start).total_seconds() / 60
                    if 0 <= candle_elapsed < self.config.ib_end:
                        ib_candles.append(c)

                if ib_candles:
                    result['ib_high'] = max(c.high for c in ib_candles)
                    result['ib_low'] = min(c.low for c in ib_candles)

        # Calculate IB range and price position
        if result['ib_high'] is not None and result['ib_low'] is not None:
            result['ib_range'] = result['ib_high'] - result['ib_low']

            if flow_candles:
                current_price = flow_candles[-1].close
                if current_price > result['ib_high']:
                    result['price_vs_ib'] = "above"
                elif current_price < result['ib_low']:
                    result['price_vs_ib'] = "below"
                else:
                    result['price_vs_ib'] = "inside"

        return result

    # -------------------------------------------------------------------------
    # MAIN ANALYSIS
    # -------------------------------------------------------------------------

    def analyze(
        self,
        input_data: HybridAnalysisInput,
        daily_mmr: "MMR" = None,
        tradeability_config: "TradeabilityConfig" = None,
    ) -> HybridAnalysisResult:
        """
        Perform hybrid analysis with phase-specific configuration.

        Flow:
        1. Determine session phase from elapsed time
        2. Get phase-specific config
        3. Select native timeframe candles (no aggregation)
        4. Enrich flow candles
        5. Calculate trade score with flow_candles + pattern_candles
        6. Get tradeability decision
        7. Return result with full context

        Args:
            input_data: HybridAnalysisInput with 1/5/15-min candles
            daily_mmr: Previous-day MMR for regime context
            tradeability_config: TradeabilityConfig for is_tradeable()

        Returns:
            HybridAnalysisResult with decision, score, and phase context
        """
        from trading.order_flow_models import TradeabilityConfig, OFSDecision, TradeAction

        notes: List[str] = []
        current_time = input_data.current_time
        symbol = input_data.symbol or "UNKNOWN"

        # ---------------------------------------------------------------------
        # 1. SESSION CONTEXT
        # ---------------------------------------------------------------------
        minutes_elapsed = self.get_minutes_elapsed(current_time)
        scan_number = self.get_scan_number(current_time)
        phase = self.get_session_phase(minutes_elapsed)
        ofa_config = self._get_phase_config(phase)

        # Determine pattern timeframe (1-min flow uses 5-min patterns)
        pattern_tf = 5 if ofa_config.timeframe == 1 else ofa_config.timeframe
        pattern_tf = 15 if phase == SessionPhase.MATURE else pattern_tf
        notes.append(f"[HYBRID] {symbol} | {phase.label} | Scan #{scan_number}")
        notes.append(f"[HYBRID] Flow: {ofa_config.timeframe}min | Pattern: {pattern_tf}min")

        # Phase-specific flags
        if ofa_config.ib_formation:
            notes.append("[HYBRID] Mode: IB Formation")
        if ofa_config.ib_breakout_watch:
            notes.append("[HYBRID] Mode: IB Breakout Watch")
        if ofa_config.noise_filter_mode:
            notes.append("[HYBRID] Mode: Noise Filtering")

        # ---------------------------------------------------------------------
        # 2. GET CANDLES (native timeframes, no aggregation)
        # ---------------------------------------------------------------------
        flow_candles = self.get_flow_candles(ofa_config, input_data)
        pattern_candles = self.get_pattern_candles(pattern_tf, ofa_config.confidence_lookback, input_data)

        notes.append(f"[HYBRID] Flow candles: {len(flow_candles)} × {ofa_config.timeframe}min")
        notes.append(f"[HYBRID] Pattern candles: {len(pattern_candles)} × {pattern_tf}min")

        # Validate minimum candles
        if len(flow_candles) < self.config.min_flow_candles:
            notes.append(f"[HYBRID] INSUFFICIENT: flow={len(flow_candles)} < {self.config.min_flow_candles}")
            return self._insufficient_data_result(
                phase, ofa_config, minutes_elapsed, scan_number,
                len(flow_candles), len(pattern_candles), notes
            )

        if len(pattern_candles) < self.config.min_pattern_candles:
            notes.append(f"[HYBRID] INSUFFICIENT: pattern={len(pattern_candles)} < {self.config.min_pattern_candles}")
            return self._insufficient_data_result(
                phase, ofa_config, minutes_elapsed, scan_number,
                len(flow_candles), len(pattern_candles), notes
            )

        # ---------------------------------------------------------------------
        # 3. IB CONTEXT
        # ---------------------------------------------------------------------
        ib_context = self.calculate_ib_context(input_data, minutes_elapsed, flow_candles)

        if ib_context['ib_high'] is not None:
            notes.append(
                f"[HYBRID] IB: {ib_context['ib_low']:.2f}-{ib_context['ib_high']:.2f} "
                f"(range={ib_context['ib_range']:.2f}) | Price: {ib_context['price_vs_ib']}"
            )

        # ---------------------------------------------------------------------
        # 4. ENRICH FLOW CANDLES
        # ---------------------------------------------------------------------
        # if ofa_config.timeframe == 1:
        enricher = self._get_enricher(phase)

        try:
            enricher.enrich_all_sessions(flow_candles, include_eth=False)
            notes.append("[HYBRID] Enrichment: OK")
        except Exception as e:
            notes.append(f"[HYBRID] Enrichment error: {e}")
            try:
                enricher.enrich_series(flow_candles)
                notes.append("[HYBRID] Fallback series enrichment: OK")
            except Exception as e2:
                notes.append(f"[HYBRID] Series enrichment failed: {e2}")

        # ---------------------------------------------------------------------
        # 5. CALCULATE TRADE SCORE
        # ---------------------------------------------------------------------
        analyzer = self._get_analyzer(phase)

        try:
            score = analyzer.calculate_trade_score(
                flow_candles=flow_candles,
                pattern_candles=pattern_candles,
                daily_mmr=daily_mmr,
                include_patterns=True,
                delta_type="composite",
                notes=notes
            )
        except Exception as e:
            notes.append(f"[HYBRID] Score error: {e}")
            import traceback
            notes.append(f"[HYBRID] Traceback: {traceback.format_exc()}")
            return self._error_result(
                phase, ofa_config, minutes_elapsed, scan_number,
                len(flow_candles), len(pattern_candles), notes, str(e)
            )

        # Log score
        notes.append(
            f"[HYBRID] Score: L={score.long_score:.1f} S={score.short_score:.1f} "
            f"net={score.net_score:.1f} conf={score.confidence:.1f} "
            f"dir={score.primary_direction}"
        )

        # ---------------------------------------------------------------------
        # 6. TRADEABILITY DECISION
        # ---------------------------------------------------------------------
        if tradeability_config is None:
            tradeability_config = TradeabilityConfig()

        # Adjust tradeability config based on phase
        adjusted_config = self._adjust_tradeability_config(
            tradeability_config, phase, ofa_config
        )

        try:
            decision = analyzer.is_tradeable(
                last_candle=flow_candles[-1],
                trade_score=score,
                config=adjusted_config
            )
        except Exception as e:
            notes.append(f"[HYBRID] is_tradeable error: {e}")
            decision = OFSDecision(
                allow_trade=False,
                action=TradeAction.NO_TRADE,
                direction="none",
                conviction="none",
                position_size="none",
                net_score=0.0,
                confidence=0.0,
                signal_strength=SignalStrength.NO_SIGNAL,
                effective_mmr="unknown",
                intraday_mmr="unknown",
                flow_direction="none",
                flow_energy=0.0,
                exhaustion_score=0.0,
                reasons_for=[],
                reasons_against=[f"Analysis error: {e}"],
                warnings=[],
                notes=notes
            )

        # Merge notes
        if hasattr(decision, 'notes') and decision.notes is not None:
            decision.notes = notes + (decision.notes or [])

        allow = getattr(decision, 'allow_trade', False)
        action = getattr(decision, 'action', 'unknown')
        notes.append(f"[HYBRID] Decision: allow={allow} action={action}")

        # ---------------------------------------------------------------------
        # 7. RETURN RESULT
        # ---------------------------------------------------------------------
        return HybridAnalysisResult(
            decision=decision,
            score=score,
            phase=phase,
            phase_config=ofa_config,
            flow_timeframe=ofa_config.timeframe,
            pattern_timeframe=pattern_tf,
            flow_candles_used=len(flow_candles),
            pattern_candles_used=len(pattern_candles),
            minutes_elapsed=minutes_elapsed,
            scan_number=scan_number,
            ib_high=ib_context['ib_high'],
            ib_low=ib_context['ib_low'],
            ib_range=ib_context['ib_range'],
            price_vs_ib=ib_context['price_vs_ib'],
            notes=notes
        )

    # -------------------------------------------------------------------------
    # CONFIG ADJUSTMENTS
    # -------------------------------------------------------------------------

    def _adjust_tradeability_config(
        self,
        base_config: "TradeabilityConfig",
        phase: SessionPhase,
        ofa_config: "OFConfig"
    ) -> "TradeabilityConfig":
        """
        Adjust TradeabilityConfig based on phase.
        Creates a copy with phase-specific overrides.
        """
        from trading.order_flow_models import TradeabilityConfig
        import copy

        adjusted = copy.copy(base_config)

        # Phase-specific adjustments
        if phase == SessionPhase.IB:
            # During IB formation, be more conservative
            adjusted.min_confidence = max(adjusted.min_confidence, 55.0)
            adjusted.min_net_score = max(adjusted.min_net_score, 12.0)

        elif phase == SessionPhase.POST_IB:
            # Post-IB breakout watch - slightly more aggressive for breakouts
            adjusted.min_confidence = 50.0
            # Could check for IB breakout and adjust

        elif phase == SessionPhase.MATURE:
            # Late session - more conservative
            adjusted.min_confidence = max(adjusted.min_confidence, 55.0)
            adjusted.min_net_score = max(adjusted.min_net_score, 12.0)

        return adjusted

    # -------------------------------------------------------------------------
    # FALLBACK RESULTS
    # -------------------------------------------------------------------------

    def _insufficient_data_result(
        self,
        phase: SessionPhase,
        ofa_config: "OFConfig",
        minutes_elapsed: float,
        scan_number: int,
        flow_count: int,
        pattern_count: int,
        notes: List[str]
    ) -> HybridAnalysisResult:
        """Return result for insufficient data"""


        # Determine pattern timeframe
        pattern_tf = 5 if ofa_config.timeframe == 1 else ofa_config.timeframe

        score = OFSScore(
            entry_quality_score=0.0,
            long_score=0.0,
            short_score=0.0,
            net_score=0.0,
            confidence=0.0,
            components={},
            signal_strength=SignalStrength.NO_SIGNAL,
            entry_quality=EntryQuality.POOR,
            risk_reward=0.0,
            primary_direction="none",
            position_size="none",
            entry_strategy="",
            stop_strategy="",
            target_strategy=""
        )

        decision = OFSDecision(
            allow_trade=False,
            action=TradeAction.NO_TRADE,
            direction="none",
            conviction="none",
            position_size="none",
            net_score=0.0,
            confidence=0.0,
            signal_strength=SignalStrength.NO_SIGNAL,
            effective_mmr="unknown",
            intraday_mmr="unknown",
            flow_direction="none",
            flow_energy=0.0,
            exhaustion_score=0.0,
            reasons_for=[],
            reasons_against=["Insufficient candle data"],
            warnings=[],
            notes=notes
        )

        return HybridAnalysisResult(
            decision=decision,
            score=score,
            phase=phase,
            phase_config=ofa_config,
            flow_timeframe=ofa_config.timeframe,
            pattern_timeframe=pattern_tf,
            flow_candles_used=flow_count,
            pattern_candles_used=pattern_count,
            minutes_elapsed=minutes_elapsed,
            scan_number=scan_number,
            notes=notes
        )

    def _error_result(
        self,
        phase: SessionPhase,
        ofa_config: "OFConfig",
        minutes_elapsed: float,
        scan_number: int,
        flow_count: int,
        pattern_count: int,
        notes: List[str],
        error_msg: str
    ) -> HybridAnalysisResult:
        """Return result for analysis error"""
        from trading.order_flow_models import (
            OFSScore, OFSDecision, TradeAction, SignalStrength, EntryQuality
        )

        # Determine pattern timeframe
        pattern_tf = 5 if ofa_config.timeframe == 1 else ofa_config.timeframe

        score = OFSScore(
            entry_quality_score=0.0,
            long_score=0.0,
            short_score=0.0,
            net_score=0.0,
            confidence=0.0,
            components={},
            signal_strength=SignalStrength.NO_SIGNAL,
            entry_quality=EntryQuality.POOR,
            risk_reward=0.0,
            primary_direction="none",
            position_size="none",
            entry_strategy="",
            stop_strategy="",
            target_strategy=""
        )

        decision = OFSDecision(
            allow_trade=False,
            action=TradeAction.NO_TRADE,
            direction="none",
            conviction="none",
            position_size="none",
            net_score=0.0,
            confidence=0.0,
            signal_strength=SignalStrength.NO_SIGNAL,
            effective_mmr="unknown",
            intraday_mmr="unknown",
            flow_direction="none",
            flow_energy=0.0,
            exhaustion_score=0.0,
            reasons_for=[],
            reasons_against=[f"Analysis error: {error_msg}"],
            warnings=[],
            notes=notes
        )

        return HybridAnalysisResult(
            decision=decision,
            score=score,
            phase=phase,
            phase_config=ofa_config,
            flow_timeframe=ofa_config.timeframe,
            pattern_timeframe=pattern_tf,
            flow_candles_used=flow_count,
            pattern_candles_used=pattern_count,
            minutes_elapsed=minutes_elapsed,
            scan_number=scan_number,
            notes=notes
        )


# ============================================================================
# FACTORY
# ============================================================================

def create_hybrid_analyzer(
    config: HybridConfig = None
) -> HybridAdaptiveAnalyzer:
    """
    Factory function to create HybridAdaptiveAnalyzer.

    Usage:
        from database.models import Candle

        hybrid = create_hybrid_analyzer(Candle)
        result = hybrid.analyze(input_data, daily_mmr=mmr)
    """
    return HybridAdaptiveAnalyzer(
        config=config
    )


# ============================================================================
# DEMO
# ============================================================================

if __name__ == "__main__":
    from datetime import datetime

    config = HybridConfig()
    tz = ZoneInfo("America/Los_Angeles")

    print("=" * 90)
    print("HybridAdaptiveAnalyzer v2 - Phase-Specific Configs (No Aggregation)")
    print("=" * 90)

    # Show phase configurations
    print("\nPhase Configurations:")
    print("-" * 90)
    print(f"{'Phase':<20} {'Flow TF':<10} {'Pattern TF':<12} {'Lookback':<10} {'Vol Z':<8} {'Mode'}")
    print("-" * 90)

    from trading.order_flow_models import OFConfig
    for phase in SessionPhase:
        ofa_cfg = OFConfig.for_phase(phase.value)
        pattern_tf = 5 if ofa_cfg.timeframe == 1 else ofa_cfg.timeframe
        mode = []
        if ofa_cfg.ib_formation:
            mode.append("IB")
        if ofa_cfg.ib_breakout_watch:
            mode.append("Breakout")
        if ofa_cfg.noise_filter_mode:
            mode.append("Filter")
        mode_str = ", ".join(mode) if mode else "Standard"

        print(f"{phase.label:<20} {ofa_cfg.timeframe}min{'':<6} {pattern_tf}min{'':<8} "
              f"{ofa_cfg.confidence_lookback:<10} {ofa_cfg.vol_z_spike:<8} {mode_str}")

    print("\n" + "=" * 90)
    print("Session Timeline:")
    print("-" * 90)

    test_times = [
        datetime(2024, 1, 15, 6, 35, tzinfo=tz),   # 5 min
        datetime(2024, 1, 15, 6, 45, tzinfo=tz),   # 15 min
        datetime(2024, 1, 15, 6, 55, tzinfo=tz),   # 25 min
        datetime(2024, 1, 15, 7, 5, tzinfo=tz),    # 35 min
        datetime(2024, 1, 15, 7, 25, tzinfo=tz),   # 55 min
        datetime(2024, 1, 15, 7, 45, tzinfo=tz),   # 75 min
        datetime(2024, 1, 15, 8, 15, tzinfo=tz),   # 105 min
        datetime(2024, 1, 15, 8, 45, tzinfo=tz),   # 135 min
        datetime(2024, 1, 15, 10, 0, tzinfo=tz),   # 210 min
    ]

    print(f"{'Time':<8} {'Elapsed':<10} {'Scan#':<8} {'Phase':<22} {'Flow':<8} {'Pattern'}")
    print("-" * 90)

    for t in test_times:
        session_start = t.replace(hour=6, minute=30, second=0, microsecond=0)
        elapsed = (t - session_start).total_seconds() / 60

        scan_start = t.replace(hour=6, minute=45, second=0, microsecond=0)
        if t >= scan_start:
            scan = int((t - scan_start).total_seconds() / 60 // 5) + 1
        else:
            scan = 0

        # Determine phase
        if elapsed < config.ib_end:
            phase = SessionPhase.IB
        elif elapsed < config.post_ib_end:
            phase = SessionPhase.POST_IB
        elif elapsed < config.mid_session_end:
            phase = SessionPhase.MID_SESSION
        else:
            phase = SessionPhase.MATURE

        from trading.order_flow_models import OFConfig
        ofa_cfg = OFConfig.for_phase(phase.value)
        pattern_tf = 5 if ofa_cfg.timeframe == 1 else ofa_cfg.timeframe

        print(f"{t.strftime('%H:%M'):<8} {elapsed:<10.0f} {scan:<8} {phase.label:<22} "
              f"{ofa_cfg.timeframe}min{'':<4} {pattern_tf}min")

    print("\n" + "=" * 90)
    print("Benefits of Phase-Specific Configs (vs Aggregation):")
    print("-" * 90)
    print("✅ Native candles - no aggregation edge cases")
    print("✅ VWAP/delta preserved exactly as received")
    print("✅ Phase-tuned thresholds (vol_z, confidence, etc.)")
    print("✅ IB context awareness (formation vs breakout watch)")
    print("✅ Late session noise filtering")
    print("✅ Easier debugging - candles are what you see")
    print("=" * 90)