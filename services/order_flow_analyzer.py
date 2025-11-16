from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timezone
from typing import List, Dict, Optional, Tuple, Any
import statistics
import math
from enum import Enum
from zoneinfo import ZoneInfo
from services.candle_models import Candle
from config.settings import USE_GPTED_VP_ANALYSIS

# ===================== Enums & DTOs =====================

class SignalStrength(Enum):
    NO_SIGNAL = 0
    WEAK = 1
    MODERATE = 2
    STRONG = 3


class EntryQuality(Enum):
    EXCELLENT = 3
    GOOD = 2
    FAIR = 1
    POOR = 0


@dataclass
class TradeScore:
    """Comprehensive trade scoring output"""
    entry_quality_score: float  # 0-100
    long_score: float  # 0-100
    short_score: float  # 0-100
    net_score: float  # -100 to +100 (positive = long bias, negative = short bias)
    confidence: float  # 0-100

    # Component scores breakdown
    components: Dict[str, Dict[str, float]]  # pattern_type -> {'long': score, 'short': score}

    # Trade quality metrics
    signal_strength: SignalStrength  # "strong", "moderate", "weak", "no_signal"
    entry_quality: EntryQuality  # "excellent", "good", "fair", "poor"
    risk_reward: float  # Risk/reward ratio

    # Recommendations
    primary_direction: str  # "long", "short", "neutral"
    position_size: str  # "full", "half", "quarter", "none"
    entry_strategy: str  # Specific entry recommendation
    stop_strategy: str  # Stop loss recommendation
    target_strategy: str  # Target recommendation

    def to_dict(self) -> Dict[str, Any]:
        return {
            'entry_quality_score': round(self.entry_quality_score, 1),
            'long_score': round(self.long_score, 1),
            'short_score': round(self.short_score, 1),
            'net_score': round(self.net_score, 1),
            'confidence': round(self.confidence, 1),
            'signal_strength': self.signal_strength.name,  # normalized enum serialization
            'entry_quality': self.entry_quality.name,      # normalized enum serialization
            'risk_reward': round(self.risk_reward, 2),
            'primary_direction': self.primary_direction,
            'position_size': self.position_size,
            'entry_strategy': self.entry_strategy,
            'stop_strategy': self.stop_strategy,
            'target_strategy': self.target_strategy,
            'components': self.components,
        }


class OrderFlowPattern(Enum):
    INVALID = "invalid"
    MICROSTRUCTURE_BULLISH = "microstructure_bullish"
    MICROSTRUCTURE_BEARISH = "microstructure_bearish"
    BUYING_ABSORPTION = "buying_absorption"
    SELLING_ABSORPTION = "selling_absorption"
    NEUTRAL_ABSORPTION = "neutral_absorption"
    BULLISH_DIVERGENCE = "bullish_divergence"
    BEARISH_DIVERGENCE = "bearish_divergence"
    POSITIVE_DELTA = "positive_delta"
    NEGATIVE_DELTA = "negative_delta"
    NEUTRAL = "neutral"


class OrderFlowSignal(Enum):
    CONTINUATION_BULLISH = "bullish_continuation_likely"
    CONTINUATION_BEARISH = "bearish_continuation_likely"
    REVERSAL_BULLISH = "bullish_reversal_likely"
    REVERSAL_BEARISH = "bearish_reversal_likely"
    ABSORPTION_BULLISH = "potential_bullish_move_after_absorption"
    ABSORPTION_BEARISH = "potential_bearish_move_after_absorption"
    BIAS_BULLISH = "bullish_bias_maintained"
    BIAS_BEARISH = "bearish_bias_maintained"
    RANGE_BOUND = "range_bound_action"
    INSUFFICIENT_DATA = "insufficient_data"


class OrderFlowPsychology(Enum):
    BUYERS_CONTROL = "buyers_in_control"
    SELLERS_CONTROL = "sellers_in_control"
    BALANCED = "balanced_order_flow"
    ABSORPTION_BUYERS = "buyers_absorbing_selling_pressure"
    ABSORPTION_SELLERS = "sellers_absorbing_buying_pressure"
    INDECISION = "market_indecision"
    INSUFFICIENT_DATA = "insufficient_data"


class OrderFlowDirection(Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class OrderFlowStrength(Enum):
    STRONG = "Strong"
    MODERATE = "Moderate"
    WEAK = "Weak"


@dataclass
class OrderFlowAnalysisResult:
    pattern: str
    psychology: str
    signal: str
    direction: str
    strength: str
    micro_confidence: int
    absorption_type: str
    absorption_strength: int
    divergence_type: str
    divergence_strength: int
    delta_confidence: float = 0.0
    momentum_score: float = 0.0
    volume_profile: Optional[Dict[str, Any]] = None
    order_flow_imbalance: Optional[Dict[str, Any]] = None

    @classmethod
    def from_enums(
        cls,
        pattern: OrderFlowPattern,
        psychology: OrderFlowPsychology,
        signal: OrderFlowSignal,
        direction: OrderFlowDirection,
        strength: OrderFlowStrength,
        micro_confidence: int = 0,
        absorption_type: str = "none",
        absorption_strength: int = 0,
        divergence_type: str = "none",
        divergence_strength: int = 0,
        delta_confidence: float = 0.0,
        momentum_score: float = 0.0,
        volume_profile: Optional[Dict[str, Any]] = None,
        order_flow_imbalance: Optional[Dict[str, Any]] = None
    ) -> 'OrderFlowAnalysisResult':
        return cls(
            pattern=pattern.value,
            psychology=psychology.value,
            signal=signal.value,
            direction=direction.value,
            strength=strength.value,
            micro_confidence=micro_confidence,
            absorption_type=absorption_type,
            absorption_strength=absorption_strength,
            divergence_type=divergence_type,
            divergence_strength=divergence_strength,
            delta_confidence=round(delta_confidence, 2),
            momentum_score=round(momentum_score, 2),
            volume_profile=volume_profile,
            order_flow_imbalance=order_flow_imbalance
        )

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            'pattern': self.pattern,
            'psychology': self.psychology,
            'signal': self.signal,
            'direction': self.direction,
            'strength': self.strength,
            'micro_confidence': self.micro_confidence,
            'absorption_type': self.absorption_type,
            'absorption_strength': self.absorption_strength,
            'divergence_type': self.divergence_type,
            'divergence_strength': self.divergence_strength,
            'delta_confidence': round(self.delta_confidence, 1),
            'momentum_score': round(self.momentum_score, 2)
        }
        if self.volume_profile is not None:
            result['volume_profile'] = self.volume_profile
        if self.order_flow_imbalance is not None:
            result['order_flow_imbalance'] = self.order_flow_imbalance
        return result

    def get_trading_recommendation(self) -> str:
        """Generate human-readable trading recommendation"""
        if self.signal == OrderFlowSignal.INSUFFICIENT_DATA.value:
            return "Insufficient data for analysis"

        conf = float(self.delta_confidence)
        confidence_desc = "high" if conf >= 70 else "moderate" if conf >= 50 else "low"

        action = {
            OrderFlowSignal.CONTINUATION_BULLISH.value: f"Consider long positions ({confidence_desc} confidence)",
            OrderFlowSignal.CONTINUATION_BEARISH.value: f"Consider short positions ({confidence_desc} confidence)",
            OrderFlowSignal.REVERSAL_BULLISH.value: f"Potential bullish reversal - watch for long entry ({confidence_desc} confidence)",
            OrderFlowSignal.REVERSAL_BEARISH.value: f"Potential bearish reversal - watch for short entry ({confidence_desc} confidence)",
            OrderFlowSignal.ABSORPTION_BULLISH.value: f"Buyers absorbing selling - potential long setup ({confidence_desc} confidence)",
            OrderFlowSignal.ABSORPTION_BEARISH.value: f"Sellers absorbing buying - potential short setup ({confidence_desc} confidence)",
            OrderFlowSignal.BIAS_BULLISH.value: f"Bullish bias maintained - favor longs ({confidence_desc} confidence)",
            OrderFlowSignal.BIAS_BEARISH.value: f"Bearish bias maintained - favor shorts ({confidence_desc} confidence)",
            OrderFlowSignal.RANGE_BOUND.value: "Range-bound conditions - avoid directional trades"
        }.get(self.signal, "No clear signal")

        return action


# ===================== Config =====================

@dataclass
class OFConfig:
    vol_lookback: int = 8
    vol_z_spike: float = 1.0              # z-score threshold to call a "volume spike"
    small_body_frac_of_range: float = 0.3 # small progress threshold for absorption
    wick_ratio_threshold: float = 0.5     # "dominant wick" threshold
    inside_breakout_min_body: float = 0.4 # min body fraction for breakout bar
    pullback_frac_max: float = 0.5        # momentum flag: bar2 body < this * bar1 body
    breakout_confirm: bool = True         # require third bar confirm for inside-bar breakout
    divergence_lookback: int = 6
    divergence_min_slope_gap: float = 1e-6
    buying_pressure_bull: float = 0.6
    buying_pressure_bear: float = 0.4
    use_cumulative_since_start: bool = True  # kept for compatibility

    # Session awareness
    exchange_tz: str = "America/Los_Angeles"
    rth_start: str = "06:30"  # HH:MM 24h
    rth_end: str   = "13:00"

    # Explicit lookbacks/controls for clarity
    confidence_lookback: int = 6
    momentum_recent: int = 3
    momentum_earlier: int = 3
    volume_profile_lookback: int = 9
    delta_trend_lookback: int = 6

    # --- two-bar flag tuning ---
    flag_min_body_frac: float = 0.55  # A and C must have strong bodies
    flag_breakout_min_body: float = 0.45  # C must be solid body
    flag_pullback_max_retrace: float = 0.45  # B's low should not retrace >45% of A's body
    flag_pullback_max_body: float = 0.6  # B body <= 60% of A body
    flag_pullback_slope_max: float = 0.35  # max downward slope of B vs A's height (shallow)
    flag_vol_spike_z: float = 1.0  # A volume spike threshold
    flag_vol_dryup_z: float = -0.2  # B relative volume dry-up (z vs session mean)
    flag_breakout_reexpansion_z: float = 0.5  # C volume re-expansion threshold
    flag_breakout_close_pct: float = 0.2  # C must close in top 20% of its range (or bottom for bears)


# ===================== Analyzer =====================

class OrderFlowAnalyzer:
    def __init__(self, cfg: OFConfig = OFConfig()):
        self.cfg = cfg
        self._tz = ZoneInfo(self.cfg.exchange_tz)
        hh1, mm1 = map(int, self.cfg.rth_start.split(":"))
        hh2, mm2 = map(int, self.cfg.rth_end.split(":"))
        self._rth_start_t = time(hh1, mm1)
        self._rth_end_t   = time(hh2, mm2)

    # -------- utilities --------
    @staticmethod
    def _eps() -> float: return 1e-9

    @staticmethod
    def _safe_range(c: Candle) -> float:
        return max(c.high - c.low, 1e-9)

    def _clv(self, c: Candle) -> float:
        """
        Close Location Value: normalized close within range [-1, +1].
        +1 if close = high, -1 if close = low.
        """
        rng = c.high - c.low
        if rng < 1e-9:
            return 0.0
        return ((c.close - c.low) - (c.high - c.close)) / rng

    @staticmethod
    def _linreg_slope(vals: List[float]) -> float:
        n = len(vals)
        if n < 2: return 0.0
        mean_x = (n - 1) / 2.0
        mean_y = sum(vals) / n
        num = 0.0; den = 0.0
        for i, y in enumerate(vals):
            dx = i - mean_x
            num += dx * (y - mean_y)
            den += dx * dx
        return num / (den or 1e-9)

    # -------- geometry/delta/volatility enrichment --------
    def _enrich_geometry(self, c: Candle) -> None:
        rng = self._safe_range(c)
        body = abs(c.close - c.open)
        setattr(c, "range", rng)
        setattr(c, "body", body)
        setattr(c, "body_frac", body / rng)
        setattr(c, "upper_wick", c.high - max(c.open, c.close))
        setattr(c, "lower_wick", min(c.open, c.close) - c.low)
        setattr(c, "buying_pressure", max(0.0, min(1.0, (c.close - c.low) / rng)))

    def _calculate_vwap_delta(self, c: Candle) -> float:
        """
        Improved VWAP-based delta proxy.
        Measures how close the close is relative to VWAP, scaled by volume.
        Positive if close > vwap (buying pressure), negative if below.
        """
        if not c.volume:
            return 0.0
        if not hasattr(c, "vwap") or c.vwap is None:
            return 0.0
        diff = (c.close - c.vwap)
        rng = self._safe_range(c)
        # normalize distance to ±1 range (capped)
        norm = max(-1.0, min(1.0, diff / (rng or 1e-9)))
        return norm * (c.volume or 0.0)

    def _calculate_delta_confidence_bar(self, c: Candle) -> float:
        """Per-bar confidence in delta (0..1)."""
        confidence = 0.5
        dp = getattr(c, 'delta_proxy', 0.0)
        vd = getattr(c, 'vwap_delta', 0.0)
        if dp * vd > 0:  # agree on sign
            smaller = min(abs(dp), abs(vd))
            larger = max(abs(dp), abs(vd)) or 1.0
            correlation = smaller / larger
            confidence += correlation * 0.3
        if getattr(c, 'body_frac', 0.0) > 0.7:
            confidence += 0.2
        return min(1.0, confidence)

    def _enrich_delta_calculations(self, c: Candle) -> None:
        """
        Compute multiple delta proxies:
        - delta_proxy: CLV × Volume (your existing proxy)
        - vwap_delta:  (Close - VWAP) normalized × Volume  (0 if no VWAP)
        - range_delta: Close location in bar range [-1,+1] × Volume
        - composite_delta: weighted blend (stable across wick-heavy bars)
        """
        # --- CLV-based (your existing) ---
        setattr(c, "clv", self._clv(c))
        clv_delta = (c.clv or 0.0) * (c.volume or 0.0)

        # --- VWAP-based (if vwap is present) ---
        vwap_delta = self._calculate_vwap_delta(c)  # your (corrected) implementation

        # --- Range-position delta: close vs low/high, normalized to [-1, +1] ---
        rng = self._safe_range(c)
        pos = ((c.close - c.low) / rng) * 2.0 - 1.0  # [-1,+1], guards via _safe_range
        range_delta = pos * (c.volume or 0.0)

        # --- Composite: blend for robustness ---
        composite = 0.4 * clv_delta + 0.4 * vwap_delta + 0.2 * range_delta

        # Stash
        setattr(c, "delta_proxy", clv_delta)
        setattr(c, "vwap_delta", vwap_delta)
        setattr(c, "range_delta", range_delta)
        setattr(c, "composite_delta", composite)

        # Keep your bar-level confidence calc (it will now see range_delta too if you reference it)
        setattr(c, "delta_confidence", self._calculate_delta_confidence_bar(c))

    def _enrich_volume_context(self, candles: List[Candle], i: int) -> None:
        c = candles[i]
        lb_start = max(0, i - self.cfg.vol_lookback)
        window = candles[lb_start:i]
        vols = [w.volume or 0.0 for w in window] or [0.0]
        mu = statistics.mean(vols)
        sd = statistics.pstdev(vols) if len(vols) > 1 else 0.0
        setattr(c, "vol_mean", mu)
        setattr(c, "vol_std", sd)
        setattr(c, "vol_z", ((c.volume or 0.0) - mu) / (sd or 1e-9))

    def _enrich_volatility_context(self, c: Candle, candles: Optional[List[Candle]] = None) -> None:
        atr = getattr(c, 'atr', None)
        if atr is None and candles is not None:
            atr = self._calculate_simple_atr(candles)
        if atr and atr > 0:
            setattr(c, "range_vs_atr", (c.range or 0.0) / (atr or 1e-9))
            setattr(c, "atr_percent_of_price", (atr or 0.0) / (c.close or 1e-9))
        else:
            setattr(c, "range_vs_atr", None)
            setattr(c, "atr_percent_of_price", None)

    # -------- time/session helpers --------
    def _to_exchange(self, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(self._tz)

    def _session_id(self, dt: datetime) -> str:
        return self._to_exchange(dt).date().isoformat()

    def _in_rth(self, dt: datetime) -> bool:
        edt = self._to_exchange(dt)
        t = edt.time()
        return (t >= self._rth_start_t) and (t < self._rth_end_t)

    def group_sessions(self, candles: List[Candle], include_eth: bool = False) -> Dict[str, List[int]]:
        """
        Return a mapping of session_id -> indices of candles belonging to that session.
        Always sets session fields on the candle.
        """
        buckets: Dict[str, List[int]] = {}
        for i, c in enumerate(candles):
            sid = self._session_id(c.timestamp)
            in_rth = self._in_rth(c.timestamp)
            setattr(c, "session_id", sid)
            setattr(c, "in_rth", in_rth)
            if include_eth or in_rth:
                buckets.setdefault(sid, []).append(i)
        return buckets

    def find_today_session_indices(self, candles: List[Candle], now: Optional[datetime] = None) -> List[int]:
        if not candles:
            return []
        now = now or datetime.now(timezone.utc)
        today_id = self._session_id(now)
        idxs: List[int] = []
        for i, c in enumerate(candles):
            if self._session_id(c.timestamp) == today_id and self._in_rth(c.timestamp):
                idxs.append(i)
        return idxs

    # -------- session/window enrichment (DRY primitive) --------
    def _enrich_session_window(self, candles: List[Candle], idxs: List[int], vol_lookback_in_session: Optional[int] = None) -> None:
        if not idxs:
            return
        lb = vol_lookback_in_session or self.cfg.vol_lookback

        # First pass
        for j, i in enumerate(idxs):
            c = candles[i]
            self._enrich_geometry(c)
            self._enrich_delta_calculations(c)
            self._enrich_volume_context(candles, i)
            self._enrich_volatility_context(c, candles=candles)
            setattr(c, "session_index", j)

        # Rolling volume stats + session cumulative delta
        cum = 0.0
        for j, i in enumerate(idxs):
            c = candles[i]
            w_start = max(0, j - lb)
            window_idxs = idxs[w_start:j]
            if len(window_idxs) >= 3:  # Minimum bars for meaningful statistics
                vols = [(candles[k].volume or 0.0) for k in window_idxs]
                mu = statistics.mean(vols)
                sd = statistics.pstdev(vols) if len(vols) > 1 else 0.0
                vol_z = ((c.volume or 0.0) - mu) / (sd or 1e-9)

                setattr(c, "vol_mean_session", mu)
                setattr(c, "vol_std_session", sd)
                setattr(c, "vol_z_session", vol_z)
            else:
                # Not enough data - don't set vol_z_session
                setattr(c, "vol_mean_session", c.vol_mean)
                setattr(c, "vol_std_session", c.vol_std)
                setattr(c, "vol_z_session", c.vol_z)  # Explicitly None, not 0

            cum += (getattr(c, 'composite_delta', getattr(c, 'delta_proxy', 0.0)) or 0.0)

            setattr(c, "cum_delta_session", cum)
            setattr(c, "cum_delta", cum)  # generic fallback

    # -------- public enrichment APIs --------
    def enrich_all_sessions(self, candles: List[Candle], include_eth: bool = False, vol_lookback_in_session: Optional[int] = None) -> List[Candle]:
        if not candles:
            return candles
        buckets = self.group_sessions(candles, include_eth=include_eth)
        for _, idxs in buckets.items():
            self._enrich_session_window(candles, idxs, vol_lookback_in_session=vol_lookback_in_session)
        return candles

    def enrich_session_today(self, candles: List[Candle], now: Optional[datetime] = None, vol_lookback_in_session: Optional[int] = None) -> None:
        idxs = self.find_today_session_indices(candles, now=now)
        if idxs:
            self._enrich_session_window(candles, idxs, vol_lookback_in_session)

    def _enrich_last_session(self, candles: List[Candle], include_eth: bool = False, vol_lookback_in_session: Optional[int] = None) -> None:
        if not candles:
            return
        buckets = self.group_sessions(candles, include_eth=include_eth)
        sid = self._session_id(candles[-1].timestamp)
        idxs = buckets.get(sid, [])
        self._enrich_session_window(candles, idxs, vol_lookback_in_session)

    def _enrich_cum_delta(self, candles: List[Candle], i: int) -> None:
        """Per-bar cum-delta with session reset (fallback path for enrich_series)."""
        c = candles[i]
        if i == 0:
            setattr(c, "cum_delta", c.delta_proxy or 0.0)
            return
        prev = candles[i - 1]
        if self._session_id(c.timestamp) != self._session_id(prev.timestamp):
            setattr(c, "cum_delta", c.delta_proxy or 0.0)
        else:
            setattr(c, "cum_delta", (getattr(prev, "cum_delta", 0.0) or 0.0) + (c.delta_proxy or 0.0))

    def enrich_series(self, candles: List[Candle]) -> None:
        """Populate fields in-place (non-session aware volume window)."""
        if not candles:
            return
        for i in range(len(candles)):
            c = candles[i]
            self._enrich_geometry(c)
            self._enrich_delta_calculations(c)
            self._enrich_volume_context(candles, i)
            self._enrich_volatility_context(c, candles=candles)
            self._enrich_cum_delta(candles, i)
            setattr(c, "lookback_used", self.cfg.divergence_lookback)

    # -------- higher-level helpers --------
    def _get_recent_session_cumdelta_and_bp(self, candles: List[Candle], k: int = 3) -> Tuple[float, float]:
        recent = candles[-k:]
        cumdelta_recent = sum((getattr(c, 'delta_proxy', 0.0) or 0.0) for c in recent)
        avg_bp_recent = sum((getattr(c, 'buying_pressure', 0.5) or 0.5) for c in recent) / max(1, len(recent))
        return cumdelta_recent, avg_bp_recent

    # -------- detectors --------
    def detect_absorption_from_fields(self, candles: List[Candle]) -> Dict[str, Any]:
        if not candles:
            return {'type': 'none', 'strength': 0}
        c = candles[-1]
        small_progress = (getattr(c, 'body_frac', None) is not None and c.body_frac < self.cfg.small_body_frac_of_range)
        small_vs_atr = (getattr(c, 'range_vs_atr', None) is not None and (c.range_vs_atr or 0) < 0.7)
        wick_ratio = 0.0
        if getattr(c, 'range', 0.0) > 0:
            wick_ratio = max(getattr(c, 'upper_wick', 0.0) or 0.0, getattr(c, 'lower_wick', 0.0) or 0.0) / c.range

        vz = getattr(c, 'vol_z_session', getattr(c, 'vol_z', 0.0))
        if (vz or 0.0) >= self.cfg.vol_z_spike and (small_progress or small_vs_atr or wick_ratio >= self.cfg.wick_ratio_threshold):
            bp = getattr(c, 'buying_pressure', 0.5) or 0.5
            strength = int(min(100,
                               (max(0.0, vz) + 1.0) * 20
                               + max(0.0, (1.0 - (getattr(c, 'body_frac', 0.0) or 0.0))) * 30
                               + wick_ratio * 30))
            if bp > 0.7:
                return {'type': 'buying_absorption', 'strength': strength,
                        'description': 'High volume with limited downside progress (buyers absorbing)'}
            if bp < 0.3:
                return {'type': 'selling_absorption', 'strength': strength,
                        'description': 'High volume with limited upside progress (sellers absorbing)'}
            return {'type': 'neutral_absorption', 'strength': max(40, strength // 2),
                    'description': 'High volume with indecision'}
        return {'type': 'none', 'strength': 0}

    def _detect_two_bar_flag(self, candles: List[Candle]) -> Dict[str, any]:
        """
        Two bull bar continuation pattern detection.
        Looks for two consecutive strong bullish bars with good volume.
        Returns {pattern, side, confidence, description} or {'pattern':'none', 'confidence':0}.
        """
        if len(candles) < 2:
            return {'pattern': 'none', 'confidence': 0}

        # Get the last two bars
        bar1 = candles[-2]  # First bull bar
        bar2 = candles[-1]  # Second bull bar (the strong continuation)

        # Helper to get volume z-score
        get_vz = lambda x: getattr(x, 'vol_z_session', getattr(x, 'vol_z', 0.0)) or 0.0

        # Calculate body and range metrics
        bar1_body = abs(bar1.close - bar1.open)
        bar2_body = abs(bar2.close - bar2.open)
        bar1_range = max(bar1.high - bar1.low, 1e-9)
        bar2_range = max(bar2.high - bar2.low, 1e-9)

        # Body fractions (how much of the range is body)
        bar1_bf = bar1_body / bar1_range
        bar2_bf = bar2_body / bar2_range

        # Volume z-scores
        bar1_vz = get_vz(bar1)
        bar2_vz = get_vz(bar2)

        cfg = self.cfg

        # -------- Bullish two-bar continuation conditions --------

        # Both bars must be bullish
        is_bar1_bull = bar1.close > bar1.open
        is_bar2_bull = bar2.close > bar2.open

        if not (is_bar1_bull and is_bar2_bull):
            return {'pattern': 'none', 'confidence': 0}

        # Bar 2 should close above bar 1's high (continuation/breakout)
        breakout = bar2.close > bar1.high

        # Both bars should have strong bodies (>60% of range by default)
        min_body_frac = getattr(cfg, 'flag_min_body_frac', 0.6)
        strong_bodies = bar1_bf >= min_body_frac and bar2_bf >= min_body_frac

        # Bar 2 should be at least as strong as bar 1 (similar or larger body)
        bar2_strength = bar2_body >= bar1_body * 0.8  # Allow bar2 to be slightly smaller

        # Volume should be elevated on both bars, especially bar 2
        min_vol_z = getattr(cfg, 'flag_vol_spike_z', 1.0)
        good_volume = bar1_vz >= min_vol_z * 0.7 and bar2_vz >= min_vol_z

        # Bar 2 should close near its high (strong close)
        bar2_close_location = (bar2.close - bar2.low) / bar2_range
        strong_close = bar2_close_location >= 0.8  # Close in top 20% of range

        # Calculate confidence based on criteria met
        confidence = 0.0
        criteria_met = 0
        total_criteria = 5

        if breakout:
            criteria_met += 1
            confidence += 30
        if strong_bodies:
            criteria_met += 1
            confidence += 10
        if bar2_strength:
            criteria_met += 1
            confidence += 25
        if good_volume:
            criteria_met += 1
            confidence += 10
        if strong_close:
            criteria_met += 1
            confidence += 25

        # Pattern is valid if we meet at least 3 out of 5 criteria
        is_bull_flag = criteria_met >= 3

        # -------- Return results --------

        if is_bull_flag:
            return {
                'pattern': 'two_bar_bull_continuation',
                'side': 'bull',
                'confidence': confidence,
                'description': f'Two consecutive bull bars with {criteria_met}/5 criteria met'
            }

        # You can add bearish two-bar continuation here if needed
        # (similar logic but inverted for bearish bars)

        return {'pattern': 'none', 'confidence': 0}

    # def _detect_two_bar_flag(self, candles: List[Candle]) -> Dict[str, any]:
    #     """
    #     High-quality 2-bull-bar (and 2-bear-bar) flag detection on the last 3 bars:
    #     A (impulse), B (pullback), C (breakout).
    #     Returns {pattern, side, confidence, description} or {'pattern':'none', 'confidence':0}.
    #     """
    #     if len(candles) < 3:
    #         return {'pattern': 'none', 'confidence': 0}
    #
    #     A, B, C = candles[-3], candles[-2], candles[-1]
    #     # Precomputed enrich fields expected: body_frac, range, vol_z_session (or vol_z), etc.
    #     get_vz = lambda x: getattr(x, 'vol_z_session', getattr(x, 'vol_z', 0.0)) or 0.0
    #
    #     # Quick geometry
    #     A_body = abs(A.close - A.open)
    #     B_body = abs(B.close - B.open)
    #     C_body = abs(C.close - C.open)
    #     A_range = max(getattr(A, 'range', A.high - A.low), 1e-9)
    #     B_range = max(getattr(B, 'range', B.high - B.low), 1e-9)
    #     C_range = max(getattr(C, 'range', C.high - C.low), 1e-9)
    #
    #     A_bf = getattr(A, 'body_frac', A_body / A_range)
    #     B_bf = getattr(B, 'body_frac', B_body / B_range)
    #     C_bf = getattr(C, 'body_frac', C_body / C_range)
    #
    #     # Volume z-scores
    #     A_vz = get_vz(A);
    #     B_vz = get_vz(B);
    #     C_vz = get_vz(C)
    #
    #     cfg = self.cfg
    #
    #     # -------- Bullish two-bar flag conditions --------
    #     is_A_bull = A.close > A.open
    #     is_C_bull = C.close > C.open
    #
    #     bull_break = (
    #             is_A_bull and is_C_bull
    #             and A_bf >= cfg.flag_min_body_frac
    #             and C_bf >= cfg.flag_breakout_min_body
    #             and C.close > max(A.high, B.high)  # true breakout
    #     )
    #
    #     # B: shallow pullback, small body, mild down slope
    #     # retrace depth: how deep B went vs A's body (use low)
    #     if A_body > 0:
    #         retrace_depth = (A.close - B.low) / A_body  # 0..>1; larger is shallower. We want not too deep.
    #         # But above formula increases when B.low is high; invert a bit:
    #         retrace_ratio = 1.0 - min(1.0, max(0.0, (B.low - min(A.open, A.close)) / max(A_body, 1e-9)))
    #     else:
    #         retrace_ratio = 1.0
    #
    #     # slope: B close relative to A range (prefer small downward drift)
    #     pullback_slope = (B.close - A.close) / A_range  # negative is downward; we want modestly negative
    #     bull_quality = False
    #     if bull_break:
    #         bull_quality = (
    #                 B_body <= cfg.flag_pullback_max_body * A_body and
    #                 retrace_ratio <= cfg.flag_pullback_max_retrace and
    #                 pullback_slope >= -cfg.flag_pullback_slope_max  # not too steep down
    #         )
    #
    #     # Volume pattern: expand (A), dry up (B), re-expand (C)
    #     bull_volume_ok = (
    #                 A_vz >= cfg.flag_vol_spike_z and B_vz <= cfg.flag_vol_dryup_z and C_vz >= cfg.flag_breakout_reexpansion_z)
    #
    #     # Breakout close near high
    #     C_close_loc = (C.close - C.low) / C_range
    #     bull_close_ok = C_close_loc >= (1.0 - cfg.flag_breakout_close_pct)
    #
    #     is_bull_flag = bull_break and bull_quality and bull_volume_ok and bull_close_ok
    #
    #     # -------- Bearish mirror --------
    #     is_A_bear = A.close < A.open
    #     is_C_bear = C.close < C.open
    #
    #     bear_break = (
    #             is_A_bear and is_C_bear
    #             and A_bf >= cfg.flag_min_body_frac
    #             and C_bf >= cfg.flag_breakout_min_body
    #             and C.close < min(A.low, B.low)
    #     )
    #
    #     if A_body > 0:
    #         retrace_ratio_bear = 1.0 - min(1.0, max(0.0, (max(A.open, A.close) - B.high) / max(A_body, 1e-9)))
    #     else:
    #         retrace_ratio_bear = 1.0
    #
    #     pullback_slope_bear = (B.close - A.close) / A_range  # expect modestly positive (upward) slope
    #     bear_quality = False
    #     if bear_break:
    #         bear_quality = (
    #                 B_body <= cfg.flag_pullback_max_body * A_body and
    #                 retrace_ratio_bear <= cfg.flag_pullback_max_retrace and
    #                 pullback_slope_bear <= cfg.flag_pullback_slope_max
    #         )
    #
    #     C_close_loc_bear = (C.high - C.close) / C_range
    #     bear_close_ok = C_close_loc_bear >= (1.0 - cfg.flag_breakout_close_pct)
    #     bear_volume_ok = (
    #                 A_vz <= -cfg.flag_vol_spike_z and B_vz >= -cfg.flag_vol_dryup_z and C_vz <= -cfg.flag_breakout_reexpansion_z)
    #
    #     is_bear_flag = bear_break and bear_quality and bear_volume_ok and bear_close_ok
    #
    #     # -------- Confidence score (shared logic) --------
    #     def score_flag(is_flag: bool, A_bf: float, C_bf: float, B_body: float, A_body: float,
    #                    volA: float, volB: float, volC: float, close_loc_ok: bool) -> int:
    #         if not is_flag:
    #             return 0
    #         score = 0.0
    #         # body dominance
    #         score += 20.0 * min(1.0, max(0.0, (A_bf - 0.5) / 0.5))
    #         score += 25.0 * min(1.0, max(0.0, (C_bf - 0.45) / 0.55))
    #         # small pullback body
    #         if A_body > 0:
    #             score += 15.0 * min(1.0,
    #                                 max(0.0, (1.0 - (B_body / (A_body * (self.cfg.flag_pullback_max_body or 1.0))))))
    #         # volume pattern
    #         score += 20.0 * min(1.0, max(0.0, (volA - self.cfg.flag_vol_spike_z + 1.0) / 2.0))
    #         score += 10.0 * min(1.0, max(0.0, (self.cfg.flag_vol_dryup_z - volB + 1.0) / 2.0))
    #         score += 15.0 * min(1.0, max(0.0, (volC - self.cfg.flag_breakout_reexpansion_z + 1.0) / 2.0))
    #         # close location
    #         if close_loc_ok:
    #             score += 15.0
    #         # session boost
    #         if getattr(candles[-1], 'in_rth', False):
    #             score += 5.0
    #         # clamp
    #         return int(min(100.0, max(0.0, score)))
    #
    #     if is_bull_flag:
    #         conf = score_flag(True, A_bf, C_bf, B_body, A_body, A_vz, B_vz, C_vz, bull_close_ok)
    #         return {
    #             'pattern': 'two_bar_bull_flag',
    #             'side': 'bull',
    #             'confidence': max(80, conf),
    #             'description': 'Two-bar bull flag: expand → dry-up → re-expand with clean breakout'
    #         }
    #
    #     if is_bear_flag:
    #         conf = score_flag(True, A_bf, C_bf, B_body, A_body, -A_vz, -B_vz, -C_vz, bear_close_ok)
    #         return {
    #             'pattern': 'two_bar_bear_flag',
    #             'side': 'bear',
    #             'confidence': max(80, conf),
    #             'description': 'Two-bar bear flag: expand → dry-up → re-expand with clean breakdown'
    #         }
    #
    #     return {'pattern': 'none', 'confidence': 0}

    def _detect_inside_bar_with_context(self, candles: List[Candle]) -> Dict[str, Any]:
        """
        Enhanced inside bar detection with failed breakdown context
        and bullish/bearish bias assessment.
        """
        if len(candles) < 4:  # Need context before the inside bar
            return {'pattern': 'none', 'confidence': 0}

        # Check for inside bar (last bar inside previous bar)
        mother = candles[-2]
        inside = candles[-1]

        is_inside = (inside.high <= mother.high and inside.low >= mother.low)
        if not is_inside:
            return {'pattern': 'none', 'confidence': 0}

        # Check for failed breakdown/breakout context (bar before mother)
        if len(candles) >= 3:
            prior = candles[-3]

            # Failed breakdown: prior bar went below support but mother recovered
            failed_breakdown = (
                    prior.low < mother.low and  # Attempted breakdown
                    mother.close > prior.low and  # Recovery
                    mother.close > mother.open  # Bullish close on recovery
            )

            # Failed breakout: prior bar went above resistance but mother rejected
            failed_breakout = (
                    prior.high > mother.high and  # Attempted breakout
                    mother.close < prior.high and  # Rejection
                    mother.close < mother.open  # Bearish close on rejection
            )

            # Volume confirmation
            vol_spike_on_failure = getattr(prior, 'vol_z_session', 0) > 1.0
            vol_dryup_on_inside = getattr(inside, 'vol_z_session', 0) < 0.5

            if failed_breakdown and vol_spike_on_failure and vol_dryup_on_inside:
                confidence = 85
                # Boost confidence for strong recovery
                if mother.close > (mother.low + (mother.high - mother.low) * 0.66):
                    confidence += 10

                return {
                    'pattern': 'inside_bar_bullish_after_spring',
                    'confidence': min(95, confidence),
                    'description': 'Inside bar after failed breakdown (spring action) - strong bullish signal'
                }

            elif failed_breakout and vol_spike_on_failure and vol_dryup_on_inside:
                confidence = 85
                # Boost confidence for strong rejection
                if mother.close < (mother.high - (mother.high - mother.low) * 0.66):
                    confidence += 10

                return {
                    'pattern': 'inside_bar_bearish_after_upthrust',
                    'confidence': min(95, confidence),
                    'description': 'Inside bar after failed breakout (upthrust) - strong bearish signal'
                }

        # Standard inside bar without special context
        return {
            'pattern': 'inside_bar_neutral',
            'confidence': 60,
            'description': 'Inside bar consolidation - await breakout direction'
        }
    def detect_microstructure_from_fields(self, candles: List[Candle]) -> Dict[str, Any]:
        n = len(candles)
        if n < 3:
            return {'pattern': 'none', 'confidence': 0}
        patterns: List[Dict[str, Any]] = []
        inside_bar_context = self._detect_inside_bar_with_context(candles)
        if inside_bar_context.get('pattern') != 'none':
            patterns.append(inside_bar_context)
        # NEW: dedicated two-bar flag detector (higher priority than generic)
        tb = self._detect_two_bar_flag(candles)
        if tb.get('pattern') != 'none':
            # Normalize to existing return shape
            patterns.append({
                'pattern': tb['pattern'],
                'confidence': tb.get('confidence', 0),
                'description': tb.get('description', '')
            })
        # Inside-bar + breakout
        if n >= 3 and self.cfg.breakout_confirm:
            c1, c2, c3 = candles[-3], candles[-2], candles[-1]
            is_inside = (c2.high <= c1.high) and (c2.low >= c1.low)
            c3_body_frac = (getattr(c3, 'body_frac', 0.0) or 0.0)
            bull_break = c3.close > c1.high and c3_body_frac >= self.cfg.inside_breakout_min_body
            bear_break = c3.close < c1.low  and c3_body_frac >= self.cfg.inside_breakout_min_body
            if is_inside and bull_break:
                patterns.append({'pattern': 'inside_bar_bullish_breakout', 'confidence': 85,
                                 'description': 'Bullish breakout from consolidation'})
            if is_inside and bear_break:
                patterns.append({'pattern': 'inside_bar_bearish_breakout', 'confidence': 85,
                                 'description': 'Bearish breakout from consolidation'})

        # Two-bar reversals
        c1, c2 = candles[-2], candles[-1]
        bear_then_bull = (c1.close < c1.open) and (c2.close > c2.open)
        bull_then_bear = (c1.close > c1.open) and (c2.close < c2.open)
        if bear_then_bull and c2.close > c1.high :
            if (c2.volume or 0) >= (c1.volume or 0):
                patterns.append({'pattern': 'two_bar_bullish_reversal', 'confidence': 88, 'description': 'Strong bullish reversal'})
            else:
                patterns.append(
                    {'pattern': 'two_bar_bullish_reversal', 'confidence': 65, 'description': 'Strong bullish reversal'})

        if bull_then_bear and c2.close < c1.low :
            if (c2.volume or 0) >= (c1.volume or 0):
                patterns.append({'pattern': 'two_bar_bearish_reversal', 'confidence': 88, 'description': 'Strong bearish reversal'})
            else:
                patterns.append({'pattern': 'two_bar_bearish_reversal', 'confidence': 65, 'description': 'Strong bearish reversal'})

        # Momentum flags (3 bars)
        if n >= 3:
            a, b, c = candles[-3], candles[-2], candles[-1]
            rng_a = abs(a.close - a.open)
            rng_b = abs(b.close - b.open)
            if (a.close > a.open and rng_b < self.cfg.pullback_frac_max * max(rng_a, 1e-9) and c.close > b.high):
                patterns.append({'pattern': 'bull_flag', 'confidence': 80, 'description': 'Bullish flag continuation'})
            if (a.close < a.open and rng_b < self.cfg.pullback_frac_max * max(rng_a, 1e-9) and c.close < b.low):
                patterns.append({'pattern': 'bear_flag', 'confidence': 80, 'description': 'Bearish flag continuation'})

        # Failed breakout reversals (5 bars)
        if n >= 5:
            prior_highs = [x.high for x in candles[-5:-2]]
            prior_lows  = [x.low  for x in candles[-5:-2]]
            c1, c2 = candles[-2], candles[-1]
            if prior_highs and c1.high > max(prior_highs) and c2.close < c1.low :
                if (c2.volume or 0) >= (c1.volume or 0):
                    patterns.append({'pattern': 'failed_breakout_bearish_reversal', 'confidence': 80, 'description': 'Failed upside breakout with bearish reversal'})
                else:
                    patterns.append({'pattern': 'failed_breakout_bearish_reversal', 'confidence': 60, 'description': 'Failed upside breakout with bearish reversal'})
            if prior_lows  and c1.low  < min(prior_lows)  and c2.close > c1.high :
                if (c2.volume or 0) >= (c1.volume or 0):
                    patterns.append({'pattern': 'failed_breakout_bullish_reversal', 'confidence': 80, 'description': 'Failed downside breakout with bullish reversal'})
                else:
                    patterns.append({'pattern': 'failed_breakout_bullish_reversal', 'confidence': 60, 'description': 'Failed downside breakout with bullish reversal'})

        return max(patterns, key=lambda x: x['confidence']) if patterns else {'pattern': 'none', 'confidence': 0}

    def calculate_delta_divergence_from_fields(self, candles: List[Candle]) -> Dict[str, Any]:
        n = len(candles)
        look = self.cfg.divergence_lookback
        if n < max(6, look):
            return {'type': 'none', 'strength': 0}
        window = candles[-look:]
        prices = [c.close for c in window]
        deltas = [(getattr(c, 'delta_proxy', 0.0) or 0.0) for c in window]
        price_slope = self._linreg_slope(prices)
        delta_slope = self._linreg_slope(deltas)
        scale = abs(price_slope) + abs(delta_slope) + 1e-9
        strength = int(min(100, 100 * abs(price_slope - delta_slope) / (2 * scale)))
        if price_slope < -self.cfg.divergence_min_slope_gap and delta_slope > self.cfg.divergence_min_slope_gap:
            return {'type': 'bullish_divergence', 'strength': max(40, strength),
                    'description': 'Price trending down while delta proxy trends up'}
        if price_slope > self.cfg.divergence_min_slope_gap and delta_slope < -self.cfg.divergence_min_slope_gap:
            return {'type': 'bearish_divergence', 'strength': max(40, strength),
                    'description': 'Price trending up while delta proxy trends down'}
        return {'type': 'none', 'strength': 0}

    # -------- confidence components --------
    def _calculate_delta_agreement(self, c: Candle) -> float:
        dp = float(getattr(c, 'delta_proxy', 0.0) or 0.0)
        vd = float(getattr(c, 'vwap_delta', 0.0) or 0.0)
        rd = float(getattr(c, 'range_delta', dp) or 0.0)  # use range_delta, fallback to dp
        cd = float(getattr(c, 'composite_delta', 0.5 * dp + 0.5 * vd))

        def _pair_agree(a, b) -> float:
            if a == 0.0 and b == 0.0:
                return 0.5
            if a * b > 0:
                mn = min(abs(a), abs(b));
                mx = max(abs(a), abs(b)) or 1.0
                return 0.6 + 0.4 * (mn / mx)
            denom = (abs(a) + abs(b)) or 1.0
            return 0.5 if (abs(a - b) / denom) < 0.25 else 0.25

        p1 = _pair_agree(dp, vd)
        p2 = _pair_agree(dp, rd)
        p3 = _pair_agree(vd, rd)
        comp_align = _pair_agree(cd, (dp + vd + rd) / 3.0)

        score = 100.0 * (0.45 * p1 + 0.25 * p2 + 0.20 * p3 + 0.10 * comp_align)
        return max(0.0, min(100.0, score))

    def _calculate_price_action_clarity(self, c: Candle) -> float:
        score = 0.0
        bf = getattr(c, 'body_frac', 0.0) or 0.0
        if bf > 0.7: score += 40.0
        elif bf > 0.5: score += 30.0
        elif bf > 0.3: score += 20.0
        else: score += 10.0
        upper_wick_ratio = (getattr(c, 'upper_wick', 0.0) or 0.0) / (getattr(c, 'range', 0.0) or 1.0)
        lower_wick_ratio = (getattr(c, 'lower_wick', 0.0) or 0.0) / (getattr(c, 'range', 0.0) or 1.0)
        if c.close > c.open:
            if lower_wick_ratio < 0.1: score += 30.0
            elif lower_wick_ratio < 0.3: score += 20.0
            elif upper_wick_ratio > 0.5: score += 5.0
            else: score += 15.0
        elif c.close < c.open:
            if upper_wick_ratio < 0.1: score += 30.0
            elif upper_wick_ratio < 0.3: score += 20.0
            elif lower_wick_ratio > 0.5: score += 5.0
            else: score += 15.0
        else:
            score += 10.0
        close_location = (c.close - c.low) / (getattr(c, 'range', 0.0) or 1.0)
        if close_location > 0.9 or close_location < 0.1: score += 30.0
        elif close_location > 0.7 or close_location < 0.3: score += 20.0
        else: score += 10.0
        return min(100.0, score)

    def _calculate_volume_quality(self, c: Candle, prev_candles: Optional[List[Candle]] = None) -> float:
        score = 50.0
        vz = getattr(c, 'vol_z_session', getattr(c, 'vol_z', 0.0))
        if abs(vz) > 2.0: score += 25.0
        elif abs(vz) > 1.0: score += 15.0
        elif abs(vz) < 0.5: score -= 10.0

        if prev_candles and len(prev_candles) >= 3:
            recent_vols = [pc.volume or 0 for pc in prev_candles[-3:]]
            avg_recent = sum(recent_vols) / len(recent_vols)
            if (c.volume or 0) > avg_recent * 0.8 and (c.volume or 0) < avg_recent * 1.2:
                score += 15.0
            elif (c.volume or 0) > avg_recent * 2:
                score += 10.0
            elif (c.volume or 0) < avg_recent * 0.5:
                score -= 15.0

        vm = getattr(c, 'vol_mean_session', 0.0)
        if vm > 0:
            relative_vol = (c.volume or 0.0) / vm
            if relative_vol > 1.5:
                score += 10.0

        return max(0, min(100, score))

    def _identify_trend(self, candles: List[Candle]) -> str:
        if len(candles) < 3:
            return 'unknown'
        closes = [c.close for c in candles[-8:]] if len(candles) >= 8 else [c.close for c in candles]
        slope = self._linreg_slope(closes)
        avg_range = sum((getattr(c, 'range', c.high - c.low)) for c in candles) / len(candles)
        normalized_slope = slope / (avg_range or 1.0)
        if normalized_slope > 0.02: return 'up'
        elif normalized_slope < -0.02: return 'down'
        else: return 'range'

    def get_trend_slope(self, candles: List[Candle]) -> float:
        if len(candles) < 2:
            return 0.0
        closes = [c.close for c in candles]
        slope = self._linreg_slope(closes)
        avg_range = sum((getattr(c, 'range', c.high - c.low)) for c in candles) / len(candles)
        return slope / (avg_range or 1.0)

    def _identify_key_levels(self, candles: List['Candle']) -> dict:
        """
        Robust support/resistance detection:
          - find swing pivots,
          - cluster nearby levels (ATR-scaled tolerance),
          - score by touches + recency,
          - return nearest strong support below and resistance above the last close.

        Returns:
          {
            'support': float,
            'resistance': float,
            'support_strength': float,
            'resistance_strength': float,
            'method': 'pivot_cluster',
          }
        Falls back to rolling min/max if insufficient pivots.
        """
        out = {'support': 0.0, 'resistance': 0.0, 'support_strength': 0.0, 'resistance_strength': 0.0,
               'method': 'fallback'}
        n = len(candles)
        if n < 10:
            # Thin data → fallback to simple min/max excluding last bar to avoid peeking
            highs = [c.high for c in candles[:-1]] or [candles[-1].high]
            lows = [c.low for c in candles[:-1]] or [candles[-1].low]
            out['resistance'] = max(highs)
            out['support'] = min(lows)
            return out

        last = candles[-1]
        last_close = last.close
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        atr = atr or max(1e-3, (max(c.high for c in candles) - min(c.low for c in candles)) / 200.0)

        # 1) Pivots (don’t peek: the finder already enforces a right window)
        piv_hi, piv_lo = self._find_pivots(candles, left=3, right=3)

        # If still nothing, fallback
        if not piv_hi and not piv_lo:
            highs = [c.high for c in candles[:-1]] or [candles[-1].high]
            lows = [c.low for c in candles[:-1]] or [candles[-1].low]
            out['resistance'] = max(highs)
            out['support'] = min(lows)
            return out

        # 2) Seed weights:
        #    - Give each pivot a base weight of 1.0
        #    - If the bar is a wide-range bar (range > 1.25*ATR), boost slightly
        def _wrb_weight(i):
            c = candles[i]
            rng = max(c.high - c.low, 1e-9)
            return 1.2 if rng > 1.25 * atr else 1.0

        hi_levels = [(p, i, _wrb_weight(i)) for (p, i) in piv_hi]
        lo_levels = [(p, i, _wrb_weight(i)) for (p, i) in piv_lo]

        # 3) Cluster with ATR-based tolerance (tight for liquid names; relax if ATR small)
        tol = max(atr * 0.25, last_close * 0.0008)  # ~0.08% floor
        hi_clusters = self._cluster_levels(hi_levels, tol=tol)
        lo_clusters = self._cluster_levels(lo_levels, tol=tol)

        # 4) Score clusters (touch count + recency)
        hi_scored = self._score_clusters(hi_clusters, last_idx=n - 1, atr=atr, decay=0.985)
        lo_scored = self._score_clusters(lo_clusters, last_idx=n - 1, atr=atr, decay=0.985)

        # 5) Select the nearest *strong* levels around price
        #    Prefer strongest among a small band above/below last_close
        res_cands = [cl for cl in hi_scored if cl['price'] >= last_close]
        sup_cands = [cl for cl in lo_scored if cl['price'] <= last_close]

        # If none on one side, take strongest overall from that side
        best_res = res_cands[0] if res_cands else (hi_scored[0] if hi_scored else None)
        best_sup = sup_cands[-1] if sup_cands else (lo_scored[0] if lo_scored else None)

        if best_res:
            out['resistance'] = float(best_res['price'])
            out['resistance_strength'] = float(best_res['score'])
        if best_sup:
            out['support'] = float(best_sup['price'])
            out['support_strength'] = float(best_sup['score'])

        out['method'] = 'pivot_cluster'
        return out

    def _range_position_between_levels(self, price: float, support: float, resistance: float) -> float:
        """
        Map price into [-1, +1] between support and resistance.
          -1.0  => exactly at support
          +1.0  => exactly at resistance
           0.0  => mid between the two
        If levels are invalid or equal, returns 0.0 (neutral).
        """
        if support is None or resistance is None:
            return 0.0
        if resistance <= support:
            return 0.0
        return ((price - support) / (resistance - support)) * 2.0 - 1.0

    def _calculate_market_structure_score(self, c, prev_candles=None) -> float:
        """
        Returns 0..100. Higher => structure is clearer/actionable.
        Considers trend, S/R strength, proximity (in ATR), edge vs mid, and breakout state.
        """
        if not prev_candles or len(prev_candles) < 12:
            return 50.0

        candles = prev_candles
        atr = getattr(c, 'atr', None) or self._calculate_simple_atr(candles)
        atr = atr or max(1e-3, (max(x.high for x in candles) - min(x.low for x in candles)) / 200.0)

        # 1) Trend
        trend = self._identify_trend(candles[-12:])
        base = 50.0
        if trend == 'up':
            base += 12.0
        elif trend == 'down':
            base += 12.0
        else:
            base += 5.0  # range still gives some structure

        # 2) Key levels (pivot/cluster)
        levels = self._identify_key_levels(candles)  # returns support/resistance + strengths
        sup = levels.get('support')
        res = levels.get('resistance')
        sup_strength = float(levels.get('support_strength', 0.0) or 0.0)
        res_strength = float(levels.get('resistance_strength', 0.0) or 0.0)

        # 3) Proximity in ATRs
        d_sup = abs(c.low - sup) / atr if sup is not None else 9.99
        d_res = abs(c.high - res) / atr if res is not None else 9.99

        # 4) Position within the S/R range (-1=at support, +1=at resistance)
        pos = self._range_position_between_levels(c.close, sup, res) if (sup is not None and res is not None) else 0.0

        # 5) Mid-range penalty & edge bonuses
        # Mid region = within ~20% of the center of the S/R band
        mid_penalty = 0.0
        if -0.2 <= pos <= 0.2:
            # sitting in the middle of the box → structure less actionable
            mid_penalty = 8.0

        edge_bonus = 0.0
        # Near edges (within 0.5 ATR): boost because decisions are clearer
        if d_sup < 0.5:
            edge_bonus += 6.0 + min(6.0, sup_strength / 10.0)
        if d_res < 0.5:
            edge_bonus += 6.0 + min(6.0, res_strength / 10.0)

        # 6) Breakout logic (beyond a small buffer)
        breakout_bonus = 0.0
        breakout_buffer = 0.25 * atr  # tiny buffer to avoid tagging wicks
        is_breakout_up = (res is not None) and (c.close > res + breakout_buffer)
        is_breakout_dn = (sup is not None) and (c.close < sup - breakout_buffer)

        if is_breakout_up or is_breakout_dn:
            # Structure becomes clearer when the box resolves.
            breakout_bonus = 10.0
            # If the breakout aligns with trend, add a bit more clarity.
            if (trend == 'up' and is_breakout_up) or (trend == 'down' and is_breakout_dn):
                breakout_bonus += 5.0

        # 7) Directional caution: pushing into resistance on a strong bull bar is still “structured”
        # but risky; damp a little. Similarly for pushing into support on a strong bear bar.
        if d_res < 0.5 and (c.close > c.open):
            base -= 4.0
        if d_sup < 0.5 and (c.close < c.open):
            base -= 4.0

        # 8) Combine
        score = base + edge_bonus + breakout_bonus - mid_penalty

        # Clamp and persist context for debugging / audits
        score = float(min(100.0, max(0.0, score)))
        setattr(c, "market_structure_context", {
            "trend": trend,
            "support": sup,
            "resistance": res,
            "support_strength": sup_strength,
            "resistance_strength": res_strength,
            "atr": atr,
            "d_sup_atr": d_sup,
            "d_res_atr": d_res,
            "pos_between_levels": pos,
            "edge_bonus": edge_bonus,
            "mid_penalty": mid_penalty,
            "breakout_bonus": breakout_bonus,
            "base": base,
            "final_score": score,
        })
        return score

    def _calculate_session_score(self, c: Candle) -> float:
        score = 50.0
        if getattr(c, 'in_rth', False):
            score += 20.0
        if hasattr(c, 'session_index'):
            if c.session_index < 3: score -= 10.0
            elif 3 <= c.session_index < 12: score += 15.0
            elif 12 <= c.session_index < 18: score += 5.0
            elif c.session_index >= 18: score += 10.0
        if hasattr(c, 'timestamp'):
            dow = c.timestamp.weekday()
            if dow in [1, 2, 3]: score += 5.0
            elif dow == 4: score -= 5.0
            elif dow == 0: score -= 10.0
        return max(0.0, min(100.0, score))

    def calculate_delta_confidence(self, c: Candle, prev_candles: Optional[List[Candle]] = None) -> float:
        agreement_score = self._calculate_delta_agreement(c)
        clarity_score = self._calculate_price_action_clarity(c)
        volume_score = self._calculate_volume_quality(c, prev_candles)
        structure_score = self._calculate_market_structure_score(c, prev_candles)
        session_score = self._calculate_session_score(c)

        weights = {'agreement': 0.30, 'clarity': 0.25, 'volume': 0.20, 'structure': 0.15, 'session': 0.10}
        scores = [agreement_score, clarity_score, volume_score, structure_score, session_score]
        keys = list(weights.keys())
        total_weight = sum(weights.values())
        weighted = sum(s * weights[k] / total_weight for s, k in zip(scores, keys))

        setattr(c, "delta_confidence_components", {
            'agreement': agreement_score,
            'clarity': clarity_score,
            'volume': volume_score,
            'structure': structure_score,
            'session': session_score,
            'total': weighted,
        })
        return weighted

    # -------- momentum / volume profile / imbalance --------
    def calculate_momentum_score(self, candles: List[Candle]) -> float:
        """Smooth momentum in [-1,1] using tanh scaling."""
        if len(candles) < 3:
            return 0.0
        recent = candles[-self.cfg.momentum_recent:]
        if len(recent) < 2:
            return 0.0
        price_changes = [(recent[i].close - recent[i-1].close) / max(recent[i-1].close, 1e-12)
                         for i in range(1, len(recent))]
        vol_changes = [(recent[i].volume - recent[i-1].volume) / max(recent[i-1].volume, 1)
                       for i in range(1, len(recent))]
        avg_price_change = sum(price_changes) / len(price_changes)
        avg_vol_change = sum(vol_changes) / len(vol_changes)
        raw = avg_price_change * (1 + avg_vol_change) * 10.0
        return float(math.tanh(raw))

    def _calculate_momentum_acceleration(self, candles: List[Candle]) -> float:
        if len(candles) < (self.cfg.momentum_recent + self.cfg.momentum_earlier):
            return 0.0
        recent = self.calculate_momentum_score(candles[-self.cfg.momentum_recent:])
        earlier = self.calculate_momentum_score(candles[-(self.cfg.momentum_recent + self.cfg.momentum_earlier):-self.cfg.momentum_recent])
        return recent - earlier

    def _calculate_delta_trend(self, candles: List[Candle]) -> float:
        if len(candles) < 3:
            return 0.0
        deltas = []
        for c in candles:
            delta = getattr(c, 'composite_delta', None)
            if delta is None:
                delta = getattr(c, 'delta_proxy', 0.0)
            deltas.append(delta)
        return self._linreg_slope(deltas)

    def _analyze_volume_profile(self, candles: List[Candle]) -> Dict[str, Any]:
        sim_date = datetime.now().date()
        recent = [c for c in candles if c.timestamp.date() == sim_date]
        # look = self.cfg.volume_profile_lookback
        # if len(candles) < look:
        #     return {'type': 'insufficient_data'}
        # recent = candles[-look:]
        total_volume = sum((c.volume or 0) for c in recent)
        if total_volume == 0:
            return {'type': 'no_volume'}
        vwap = sum(c.close * (c.volume or 0) for c in recent) / total_volume
        above_vwap_vol = sum(c.volume or 0 for c in recent if c.close > c.vwap)
        below_vwap_vol = sum(c.volume or 0 for c in recent if c.close < c.vwap)
        ratio = above_vwap_vol / (below_vwap_vol or 1.0)
        if ratio > 1.5:
            return {'type': 'bullish', 'ratio': ratio, 'vwap': vwap}
        elif ratio < 0.67:
            return {'type': 'bearish', 'ratio': ratio, 'vwap': vwap}
        else:
            return {'type': 'balanced', 'ratio': ratio, 'vwap': vwap}

    def _analyze_volume_profile_v2(self, candles: List[Candle]) -> Dict[str, Any]:
        """
        Analyze intraday volume distribution vs the *current session VWAP*.
        Uses each candle's precalculated `c.vwap` only to obtain the latest session VWAP.
        Classification is based on comparing closes to a single baseline: the latest session VWAP.
        """
        if not candles:
            return {'type': 'insufficient_data'}

        # --- Session selection ---------------------------------------------------
        # Use the session of the last candle (same trading date). If you want "rolling N",
        # replace this with candles[-lookback:].
        last = candles[-1]
        session_date = last.timestamp.date()
        recent = [c for c in candles if c.timestamp.date() == session_date]

        session_vwap = last.vwap
        if session_vwap is None or not math.isfinite(session_vwap):
            return {'type': 'no_vwap', 'sample_size': len(recent)}

        # --- Split volume above/below the *same* VWAP baseline -------------------
        above = below = equal = 0.0
        for c in recent:
            vol = float(c.volume or 0.0)
            if vol <= 0:
                continue
            if c.close > c.vwap:
                above += vol
            elif c.close < c.vwap:
                below += vol
            else:
                equal += vol

        # Distribute exact-equals neutrally
        half = equal * 0.5
        above += half
        below += half

        total = above + below
        if total <= 0:
            return {'type': 'no_volume', 'sample_size': len(recent), 'vwap': session_vwap}

        # Metrics
        eps = 1e-8
        ratio = above / max(below, eps)  # >= 0
        imbalance = (above - below) / max(total, eps)  # [-1, 1]
        strength = min(1.0, max(0.0, abs(imbalance)))  # [0, 1]

        # Regime with neutral band around 1.0
        neutral_ratio = 1.1 if last.timeframe == 15 else 1.3
        upper, lower = neutral_ratio, 1.0 / neutral_ratio
        if ratio > upper:
            vtype = 'bullish'
        elif ratio < lower:
            vtype = 'bearish'
        else:
            vtype = 'balanced'

        return {
            'type': vtype,
            'ratio': float(ratio),
            'imbalance': float(imbalance),
            'strength': float(strength),
            'vwap': float(session_vwap),
            'sample_size': len(recent),
            'session_date': str(session_date),
        }
    def _detect_order_flow_imbalance(self, candles: List[Candle], delta_field: str) -> Optional[Dict[str, Any]]:
        if len(candles) < 3:
            return None
        recent = candles[-3:]
        deltas = [getattr(c, delta_field, 0.0) for c in recent]
        volumes = [c.volume or 0 for c in recent]
        total_volume = sum(volumes)
        if total_volume <= 0:
            return None
        total_delta = sum(deltas)
        imbalance_ratio = abs(total_delta) / total_volume
        if imbalance_ratio > 0.7:
            t = 'extreme'
        elif imbalance_ratio > 0.4:
            t = 'moderate'
        else:
            t = 'balanced'
        direction = 'buy' if total_delta > 0 else 'sell' if total_delta < 0 else 'neutral'
        return {'type': t, 'direction': direction, 'ratio': imbalance_ratio}

    # -------- main analysis --------
    def _is_enriched(self, c: Candle) -> bool:
        have_geom = (getattr(c, "range", None) is not None) and (getattr(c, "delta_proxy", None) is not None)
        have_cum = (getattr(c, "cum_delta_session", None) is not None) or (getattr(c, "cum_delta", None) is not None)
        have_volz = (getattr(c, "vol_z_session", None) is not None) or (getattr(c, "vol_z", None) is not None)
        return have_geom and have_cum and have_volz

    def _ensure_delta_calculations(self, candles: List[Candle], delta_type: str) -> None:
        span = max(self.cfg.confidence_lookback, self.cfg.divergence_lookback, self.cfg.volume_profile_lookback, 20)
        for c in candles[-span:]:
            self._enrich_delta_calculations(c)

    def _get_delta_field(self, delta_type: str) -> str:
        if delta_type == 'vwap':   return 'vwap_delta'
        if delta_type == 'proxy':  return 'delta_proxy'
        if delta_type == 'range':  return 'range_delta'  # <-- new
        return 'composite_delta'

    def analyze_order_flow_pattern(
        self,
        candles: List[Candle],
        is_simulated: bool = False,
        ensure_enriched: str = "session",
        delta_type: str = "composite",
        min_confidence: float = 50.0
    ) -> OrderFlowAnalysisResult:

        if not candles or len(candles) < 3:
            return self._insufficient_data_result()

        # sanity on last 3 bars
        for c in candles[-3:]:
            for attr in ('open', 'high', 'low', 'close', 'volume'):
                if not hasattr(c, attr):
                    return self._insufficient_data_result()

        # enrichment
        try:
            if is_simulated:
                if ensure_enriched == "all":
                    self.enrich_all_sessions(candles)
                elif ensure_enriched == "session":
                    if not self._is_enriched(candles[-1]):
                        self._enrich_last_session(candles)
                # else assume already enriched
                self._ensure_delta_calculations(candles, delta_type)
        except Exception:
            return self._insufficient_data_result()

        # confidence scoring
        lookback_for_confidence = min(self.cfg.confidence_lookback, len(candles))
        for i in range(len(candles) - lookback_for_confidence, len(candles)):
            if i > 0:
                prev = candles[:i]
                setattr(candles[i], "delta_confidence", self.calculate_delta_confidence(candles[i], prev))

        recent = candles[-3:]
        avg_confidence = sum(getattr(c, 'delta_confidence', 50.0) for c in recent) / 3.0
        if avg_confidence < min_confidence:
            return self._low_confidence_result(avg_confidence)

        # momentum
        momentum_score = self.calculate_momentum_score(candles)
        setattr(candles[-1], "momentum_score", momentum_score)

        # deltas
        delta_field = self._get_delta_field(delta_type)
        weighted_delta_recent = sum(
            getattr(c, delta_field, 0.0) * getattr(c, 'delta_confidence', 50.0) / 100.0
            for c in recent
        )
        avg_bp_recent = sum(getattr(c, 'buying_pressure', 0.5) for c in recent) / 3.0

        # detectors
        micro = self.detect_microstructure_from_fields(candles)
        absorp = self.detect_absorption_from_fields(candles)
        diver = self.calculate_delta_divergence_from_fields(candles)
        volume_profile = self._analyze_volume_profile(candles)
        order_flow_imbalance = self._detect_order_flow_imbalance(candles, delta_field)

        # attach to last
        last = candles[-1]
        setattr(last, "micro_pattern", micro.get('pattern'))
        setattr(last, "micro_confidence", micro.get('confidence', 0))
        setattr(last, "absorption_type", absorp.get('type'))
        setattr(last, "absorption_strength", absorp.get('strength', 0))
        setattr(last, "divergence_type", diver.get('type'))
        setattr(last, "divergence_strength", diver.get('strength', 0))
        setattr(last, "volume_profile", volume_profile)
        setattr(last, "order_flow_imbalance", order_flow_imbalance)

        micro_confidence = micro.get('confidence', 0)
        absorption_type = absorp.get('type', 'none')
        absorption_strength = absorp.get('strength', 0)
        divergence_type = diver.get('type', 'none')
        divergence_strength = diver.get('strength', 0)

        # Decision tree
        # 1) Microstructure
        if micro_confidence >= 80 and micro.get('pattern') != 'none':
            is_bullish = 'bull' in micro.get('pattern', '')
            momentum_confirms = (is_bullish and momentum_score > 0.2) or (not is_bullish and momentum_score < -0.2)
            momentum_neutral = abs(momentum_score) < 0.1
            momentum_contradicts = (is_bullish and momentum_score < -0.2) or (not is_bullish and momentum_score > 0.2)

            if momentum_confirms and avg_confidence >= 70:
                strength = OrderFlowStrength.STRONG
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH
            elif momentum_neutral or avg_confidence >= 60:
                strength = OrderFlowStrength.MODERATE
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH
            elif momentum_contradicts:
                strength = OrderFlowStrength.WEAK
                if abs(momentum_score) > 0.5:
                    signal = OrderFlowSignal.REVERSAL_BEARISH if is_bullish else OrderFlowSignal.REVERSAL_BULLISH
                else:
                    signal = OrderFlowSignal.RANGE_BOUND
            else:
                strength = OrderFlowStrength.MODERATE
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH

            return OrderFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.MICROSTRUCTURE_BULLISH if is_bullish else OrderFlowPattern.MICROSTRUCTURE_BEARISH,
                psychology=OrderFlowPsychology.BUYERS_CONTROL if is_bullish else OrderFlowPsychology.SELLERS_CONTROL,
                signal=signal,
                direction=OrderFlowDirection.BULLISH if is_bullish else OrderFlowDirection.BEARISH,
                strength=self._adjust_strength_by_confidence(strength, avg_confidence),
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 2) Absorption
        if absorption_type in ('buying_absorption', 'selling_absorption') and absorption_strength >= 60:
            is_buying = absorption_type == 'buying_absorption'
            momentum_opposes = (is_buying and momentum_score < -0.3) or (not is_buying and momentum_score > 0.3)

            if momentum_opposes and avg_confidence >= 65:
                signal = OrderFlowSignal.REVERSAL_BULLISH if is_buying else OrderFlowSignal.REVERSAL_BEARISH
                strength = OrderFlowStrength.STRONG
                psychology = OrderFlowPsychology.ABSORPTION_BUYERS if is_buying else OrderFlowPsychology.ABSORPTION_SELLERS
            else:
                signal = OrderFlowSignal.ABSORPTION_BULLISH if is_buying else OrderFlowSignal.ABSORPTION_BEARISH
                strength = self._determine_absorption_strength(absorption_strength, momentum_score, avg_confidence)
                psychology = OrderFlowPsychology.ABSORPTION_BUYERS if is_buying else OrderFlowPsychology.ABSORPTION_SELLERS

            if order_flow_imbalance and order_flow_imbalance['type'] == 'extreme':
                if (is_buying and order_flow_imbalance['direction'] == 'sell') or \
                   ((not is_buying) and order_flow_imbalance['direction'] == 'buy'):
                    strength = OrderFlowStrength.WEAK
                    signal = OrderFlowSignal.RANGE_BOUND

            return OrderFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.BUYING_ABSORPTION if is_buying else OrderFlowPattern.SELLING_ABSORPTION,
                psychology=psychology,
                signal=signal,
                direction=OrderFlowDirection.BULLISH if is_buying else OrderFlowDirection.BEARISH,
                strength=self._adjust_strength_by_confidence(strength, avg_confidence),
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 3) Divergence
        if divergence_type in ('bullish_divergence', 'bearish_divergence') and divergence_strength >= 50:
            is_bullish = divergence_type == 'bullish_divergence'
            momentum_turning = (is_bullish and momentum_score > -0.1) or ((not is_bullish) and momentum_score < 0.1)
            if momentum_turning and avg_confidence >= 65:
                signal = OrderFlowSignal.REVERSAL_BULLISH if is_bullish else OrderFlowSignal.REVERSAL_BEARISH
                strength = OrderFlowStrength.STRONG if divergence_strength >= 70 else OrderFlowStrength.MODERATE
            else:
                signal = OrderFlowSignal.BIAS_BULLISH if is_bullish else OrderFlowSignal.BIAS_BEARISH
                strength = OrderFlowStrength.MODERATE if divergence_strength >= 60 else OrderFlowStrength.WEAK

            return OrderFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.BULLISH_DIVERGENCE if is_bullish else OrderFlowPattern.BEARISH_DIVERGENCE,
                psychology=OrderFlowPsychology.BUYERS_CONTROL if is_bullish else OrderFlowPsychology.SELLERS_CONTROL,
                signal=signal,
                direction=OrderFlowDirection.BULLISH if is_bullish else OrderFlowDirection.BEARISH,
                strength=self._adjust_strength_by_confidence(strength, avg_confidence),
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 4) Momentum-dominant
        if abs(momentum_score) > 0.5 and avg_confidence >= 60:
            is_bullish = momentum_score > 0
            delta_aligned = (is_bullish and weighted_delta_recent > 0) or ((not is_bullish) and weighted_delta_recent < 0)
            if delta_aligned:
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH
                strength = OrderFlowStrength.STRONG
            else:
                signal = OrderFlowSignal.BIAS_BULLISH if is_bullish else OrderFlowSignal.BIAS_BEARISH
                strength = OrderFlowStrength.MODERATE

            return OrderFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.POSITIVE_DELTA if is_bullish else OrderFlowPattern.NEGATIVE_DELTA,
                psychology=OrderFlowPsychology.BUYERS_CONTROL if is_bullish else OrderFlowPsychology.SELLERS_CONTROL,
                signal=signal,
                direction=OrderFlowDirection.BULLISH if is_bullish else OrderFlowDirection.BEARISH,
                strength=self._adjust_strength_by_confidence(strength, avg_confidence),
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 5) Delta regime (fallback)
        if weighted_delta_recent > 0 and avg_bp_recent > self.cfg.buying_pressure_bull:
            strength = OrderFlowStrength.MODERATE if avg_confidence >= 60 else OrderFlowStrength.WEAK
            return OrderFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.POSITIVE_DELTA,
                psychology=OrderFlowPsychology.BUYERS_CONTROL,
                signal=OrderFlowSignal.BIAS_BULLISH,
                direction=OrderFlowDirection.BULLISH,
                strength=strength,
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )
        elif weighted_delta_recent < 0 and avg_bp_recent < self.cfg.buying_pressure_bear:
            strength = OrderFlowStrength.MODERATE if avg_confidence >= 60 else OrderFlowStrength.WEAK
            return OrderFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.NEGATIVE_DELTA,
                psychology=OrderFlowPsychology.SELLERS_CONTROL,
                signal=OrderFlowSignal.BIAS_BEARISH,
                direction=OrderFlowDirection.BEARISH,
                strength=strength,
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

        # 6) Neutral
        else:
            if volume_profile and volume_profile.get('type') == 'balanced':
                signal = OrderFlowSignal.RANGE_BOUND
                psychology = OrderFlowPsychology.BALANCED
            elif abs(momentum_score) < 0.1 and abs(weighted_delta_recent) < (candles[-1].volume or 0) * 0.1:
                signal = OrderFlowSignal.RANGE_BOUND
                psychology = OrderFlowPsychology.INDECISION
            else:
                signal = OrderFlowSignal.RANGE_BOUND
                psychology = OrderFlowPsychology.BALANCED

            return OrderFlowAnalysisResult.from_enums(
                pattern=OrderFlowPattern.NEUTRAL,
                psychology=psychology,
                signal=signal,
                direction=OrderFlowDirection.NEUTRAL,
                strength=OrderFlowStrength.WEAK,
                micro_confidence=micro_confidence,
                absorption_type=absorption_type,
                absorption_strength=absorption_strength,
                divergence_type=divergence_type,
                divergence_strength=divergence_strength,
                delta_confidence=avg_confidence,
                momentum_score=momentum_score,
                volume_profile=volume_profile,
                order_flow_imbalance=order_flow_imbalance
            )

    # -------- helpers for analysis --------
    def _insufficient_data_result(self) -> OrderFlowAnalysisResult:
        return OrderFlowAnalysisResult.from_enums(
            pattern=OrderFlowPattern.INVALID,
            psychology=OrderFlowPsychology.INSUFFICIENT_DATA,
            signal=OrderFlowSignal.INSUFFICIENT_DATA,
            direction=OrderFlowDirection.NEUTRAL,
            strength=OrderFlowStrength.WEAK,
            micro_confidence=0,
            absorption_type='none',
            absorption_strength=0,
            divergence_type='none',
            divergence_strength=0
        )

    def _low_confidence_result(self, confidence: float) -> OrderFlowAnalysisResult:
        return OrderFlowAnalysisResult.from_enums(
            pattern=OrderFlowPattern.NEUTRAL,
            psychology=OrderFlowPsychology.INDECISION,
            signal=OrderFlowSignal.INSUFFICIENT_DATA,
            direction=OrderFlowDirection.NEUTRAL,
            strength=OrderFlowStrength.WEAK,
            micro_confidence=0,
            absorption_type='low_confidence',
            absorption_strength=int(confidence),
            divergence_type='none',
            divergence_strength=0
        )

    def _determine_absorption_strength(self, absorption_strength: int, momentum_score: float, confidence: float) -> OrderFlowStrength:
        score = absorption_strength
        if abs(momentum_score) > 0.3: score += 20
        if confidence >= 70: score += 10
        if score >= 80: return OrderFlowStrength.STRONG
        elif score >= 60: return OrderFlowStrength.MODERATE
        else: return OrderFlowStrength.WEAK

    def _adjust_strength_by_confidence(self, base_strength: OrderFlowStrength, confidence: float) -> OrderFlowStrength:
        if confidence >= 75: return base_strength
        elif confidence >= 60:
            if base_strength == OrderFlowStrength.STRONG: return OrderFlowStrength.MODERATE
            return base_strength
        else:
            if base_strength == OrderFlowStrength.STRONG: return OrderFlowStrength.MODERATE
            elif base_strength == OrderFlowStrength.MODERATE: return OrderFlowStrength.WEAK
            return OrderFlowStrength.WEAK

    # -------- scoring & trade construction --------
    def _is_volume_expanding(self, candles: List[Candle], window: int = 3) -> bool:
        if len(candles) < window: return False
        recent = candles[-window:]
        volumes = [c.volume or 0 for c in recent]
        return self._linreg_slope(volumes) > 0

    def _is_price_confirming(self, candles: List[Candle], direction: str) -> bool:
        if len(candles) < 2: return False
        return (candles[-1].close > candles[-2].close) if direction == 'bullish' else (candles[-1].close < candles[-2].close)

    def _vwap_band_refs(self, c):
        """
        Returns (mid, +1σ, -1σ, +2σ, -2σ) from a candle.
        Supports either explicit band fields or a vwap_std fallback.
        """
        mid = c.vwap
        if mid is None:
            return None

        # Try explicit bands first
        u1 = getattr(c, 'vwap_upper', None)
        l1 = getattr(c, 'vwap_lower', None)

        u2 = u1 + (u1 - mid)
        l2 = l1 - (mid - l1)

        if all(x is not None for x in (u1, l1, u2, l2)):
            return mid, u1, l1, u2, l2

        return None  # no bands available

    def _classify_close_vs_vwap(self, candle) -> Dict[str, str]:
        """
        Bucket the candle close relative to VWAP bands.
        Returns:
          {
            'bucket': 'inside_1s'|'between_1s_2s_above'|'between_1s_2s_below'|
                      'above_2s'|'below_2s'|'at_vwap'|'no_bands',
            'z_hint': '0..1'|'1..2'|'>2'|'n/a'
          }
        """
        bands = self._vwap_band_refs(candle)
        if not bands:
            return {'bucket': 'no_bands', 'z_hint': 'n/a'}

        mid, u1, l1, u2, l2 = bands
        px = candle.close
        eps = 1e-8

        if abs(px - mid) <= eps:
            return {'bucket': 'at_vwap', 'z_hint': '0'}

        # Above side
        if px > mid:
            if px <= u1 + eps:
                return {'bucket': 'inside_1s', 'z_hint': '0..1'}
            elif px <= u1 + ((u2-u1)*0.75) + eps:
                return {'bucket': 'between_1s_2s_above', 'z_hint': '1..2'}
            else:
                return {'bucket': 'above_2s', 'z_hint': '>2'}

        # Below side
        if px >= l1 - eps:
            return {'bucket': 'inside_1s', 'z_hint': '0..1'}
        elif px >= l1 -((l1-l2)*0.75) - eps:
            return {'bucket': 'between_1s_2s_below', 'z_hint': '1..2'}
        else:
            return {'bucket': 'below_2s', 'z_hint': '>2'}
    def _score_microstructure_pattern(self, pattern: str, confidence: int) -> Dict[str, float]:
        conf_factor = confidence / 100.0

        # Special handling for inside bar after spring/upthrust
        if 'inside_bar_bullish_after_spring' in pattern:
            # Very high long score for this specific setup
            return {'long': 90 * conf_factor, 'short': 5}
        elif 'inside_bar_bearish_after_upthrust' in pattern:
            return {'long': 5, 'short': 90 * conf_factor}

        # Two-bar continuation patterns (strong directional signals)
        elif 'two_bar_bull_continuation' in pattern:
            # Strong bullish signal - two consecutive bull bars
            return {'long': 80 * conf_factor, 'short': 10}
        elif 'two_bar_bear_continuation' in pattern:
            # Strong bearish signal - two consecutive bear bars
            return {'long': 10, 'short': 80 * conf_factor}

        # General microstructure patterns
        elif 'microstructure_bullish' in pattern:
            return {'long': 85 * conf_factor, 'short': 10}
        elif 'microstructure_bearish' in pattern:
            return {'long': 10, 'short': 85 * conf_factor}
        else:
            return {'long': 30, 'short': 30}

    def _score_absorption_pattern(self, absorption_type: str, strength: int, candles: List[Candle]) -> Dict[str, float]:
        strength_factor = strength / 100.0
        if absorption_type == 'buying_absorption':
            vol_expanding = self._is_volume_expanding(candles)
            base = 75 if vol_expanding else 65
            return {'long': base * strength_factor, 'short': 15}
        elif absorption_type == 'selling_absorption':
            vol_expanding = self._is_volume_expanding(candles)
            base = 75 if vol_expanding else 65
            return {'long': 15, 'short': base * strength_factor}
        elif absorption_type == 'neutral_absorption':
            return {'long': 35 * strength_factor, 'short': 35 * strength_factor}
        else:
            return {'long': 25, 'short': 25}

    def _score_divergence_pattern(self, divergence_type: str, strength: int, candles: List[Candle]) -> Dict[str, float]:
        strength_factor = strength / 100.0
        if divergence_type == 'bullish_divergence':
            confirming = self._is_price_confirming(candles, 'bullish')
            base = 70 if confirming else 55
            return {'long': base * strength_factor, 'short': 20}
        elif divergence_type == 'bearish_divergence':
            confirming = self._is_price_confirming(candles, 'bearish')
            base = 70 if confirming else 55
            return {'long': 20, 'short': base * strength_factor}
        else:
            return {'long': 30, 'short': 30}

    def _score_momentum_pattern(self, momentum_score: float, candles: List[Candle]) -> Dict[str, float]:
        """
        Momentum scoring aligned to tanh-scaled momentum in [-1, 1].

        - Neutral baseline: 40/40
        - Strong momentum can push favored side up to ~95 and the other down to ~5
        - Acceleration nudges scores in the same/opposite direction as momentum
        """
        # Neutral fallback
        if momentum_score == 0.0:
            return {'long': 40.0, 'short': 40.0}

        abs_m = min(1.0, max(0.0, abs(momentum_score)))  # 0..1
        dir_sign = 1.0 if momentum_score > 0 else -1.0

        # Acceleration in [-2, 2] (difference of two tanh-scaled momenta); squash a bit
        accel = self._calculate_momentum_acceleration(candles)
        accel_effect = math.tanh(accel)  # ~[-0.96, 0.96]

        # Base mapping: push favored side from 40 -> up to 95; other side from 40 -> down to ~5
        # (linear in |momentum|; gentle but decisive)
        if dir_sign > 0:
            long_score = 40.0 + 55.0 * abs_m  # 40..95
            short_score = 40.0 - 35.0 * abs_m  # 40..5
        else:
            long_score = 40.0 - 35.0 * abs_m  # 40..5
            short_score = 40.0 + 55.0 * abs_m  # 40..95

        # Acceleration: if momentum is rising in the same direction, nudge favored side.
        # Scale by |momentum| so tiny momentum doesn't overreact to accel.
        # +/- up to ~6 points (0.12 * 50) at extremes.
        accel_nudge = 6.0 * abs_m * (
            1.0 if accel_effect * dir_sign > 0 else -1.0 if accel_effect * dir_sign < 0 else 0.0)
        if dir_sign > 0:
            long_score += accel_nudge
            short_score -= accel_nudge * 0.6  # smaller opposite-side adjustment to avoid overpunish
        else:
            short_score += accel_nudge
            long_score -= accel_nudge * 0.6

        # Clamp to sane bounds
        long_score = float(min(95.0, max(5.0, long_score)))
        short_score = float(min(95.0, max(5.0, short_score)))

        return {'long': long_score, 'short': short_score}

    def _score_delta_regime(self, candles: List[Candle]) -> Dict[str, float]:
        if len(candles) < 6:
            return {'long': 30.0, 'short': 30.0}
        last = candles[-1]
        cum_delta = getattr(last, 'cum_delta_session', getattr(last, 'cum_delta', 0.0))
        norm_delta = (cum_delta or 0.0) / max((last.volume or 1.0), 1.0)
        delta_trend = self._calculate_delta_trend(candles[-self.cfg.delta_trend_lookback:] if len(candles) >= self.cfg.delta_trend_lookback else candles)
        if (cum_delta or 0.0) > 0:
            base = min(60.0, abs(norm_delta) * 30.0)
            if delta_trend > 0: base *= 1.3
            return {'long': min(75.0, base), 'short': 15.0}
        elif (cum_delta or 0.0) < 0:  # fixed
            base = min(60.0, abs(norm_delta) * 30.0)
            if delta_trend < 0: base *= 1.3
            return {'long': 15.0, 'short': min(75.0, base)}
        else:
            return {'long': 35.0, 'short': 35.0}

    def _score_vwap_band_context(self, candles: List) -> Dict[str, float]:
        """
        Score long/short (0..100) from where the last close sits vs VWAP bands,
        with small trend-aware nudges using VWAP slope.
        """

        if not candles:
            return {'long': 30.0, 'short': 30.0}
        last = candles[-1]
        session_date = last.timestamp.date()
        recent = [c for c in candles if c.timestamp.date() == session_date]
        if len(recent) <= 5:
            return {'long': 30.0, 'short': 30.0}

        bands = self._vwap_band_refs(last)
        if not bands:
            return {'long': 30.0, 'short': 30.0}

        mid, u1, l1, u2, l2 = bands
        px = last.close
        eps = 1e-8

        # Baseline mapping by bucket
        bucket = self._classify_close_vs_vwap(last)['bucket']
        BASE = 35.0
        long_score = short_score = BASE

        if bucket == 'inside_1s' or bucket == 'at_vwap':
            long_score, short_score = 35.0, 35.0
        elif bucket == 'between_1s_2s_above':
            long_score, short_score = 45.0, 25.0
        elif bucket == 'between_1s_2s_below':
            long_score, short_score = 25.0, 45.0
        elif bucket == 'above_2s':
            # extreme: prefer fade unless strong trend
            long_score, short_score = 25.0, 50.0
        elif bucket == 'below_2s':
            long_score, short_score = 50.0, 25.0
        else:
            long_score, short_score = 30.0, 30.0

        # Trend nudge: VWAP slope from last 5 candles
        slope = None
        vwaps = [c.vwap for c in candles[-5:] if getattr(c, 'vwap', None) is not None]
        if len(vwaps) >= 2:
            slope = vwaps[-1] - vwaps[0]

        if slope is not None:
            # If slope up, boost longs and temper short fades; mirror if down
            if slope > 0:
                long_score += 5.0
                short_score -= 5.0
                # But if we're >2σ above, don't over-bull — cap the nudge
                if bucket == 'above_2s':
                    long_score -= 3.0  # still stretched
            elif slope < 0:
                long_score -= 5.0
                short_score += 5.0
                if bucket == 'below_2s':
                    short_score -= 3.0  # stretched even if trend down → expect bounces

        # Clamp
        clamp = lambda x: float(max(0.0, min(100.0, x)))
        return {'long': clamp(long_score), 'short': clamp(short_score)}
    def _score_volume_profile_pattern(self, candles: List[Candle]) -> Dict[str, float]:
        if USE_GPTED_VP_ANALYSIS :
            return self._score_volume_profile_pattern_v2(candles)
        else:
            return self._score_volume_profile_pattern_v1(candles)

    def _score_volume_profile_pattern_v1(self, candles: List[Candle]) -> Dict[str, float]:
        profile = self._analyze_volume_profile(candles)
        if not profile:
            return {'long': 30.0, 'short': 30.0}
        if profile.get('type') == 'bullish':
            ratio = profile.get('ratio', 1.0)
            score = min(60.0, ratio * 25.0)
            return {'long': score, 'short': 20.0}
        elif profile.get('type') == 'bearish':
            r = profile.get('ratio', 1.0)
            ratio = 1.0 / r if r > 0 else 1.0
            score = min(60.0, ratio * 25.0)
            return {'long': 20.0, 'short': score}
        else:
            return {'long': 35.0, 'short': 35.0}

    def _score_volume_profile_pattern_v2(self, candles: List[Candle]) -> Dict[str, float]:
        """
        Convert volume-profile analysis into long/short scores (0..100).
        Uses 'strength' (0..1) for stability; gently tilts by where price sits vs VWAP now.
        """
        prof = self._analyze_volume_profile_v2(candles)
        DEFAULT = {'long': 30.0, 'short': 30.0}

        if not prof or prof.get('type') in ('insufficient_data', 'no_volume', 'no_vwap', None):
            return DEFAULT

        vtype = prof['type']
        ratio = float(prof.get('ratio', 1.0))
        strength = float(prof.get('strength', 0.0))
        sample_sz = int(prof.get('sample_size', 0))
        vwap = prof.get('vwap', None)

        # Confidence dampener for tiny samples
        min_sample = 3 if candles[-1].timeframe == 15 else 6
        if sample_sz < min_sample:
            strength *= 0.7

        # Base mapping
        BASE = 35.0  # neutral baseline per side
        BONUS = 25.0  # max add on favored side
        PENALTY = 15.0  # max subtract on unfavored side

        if vtype == 'bullish':
            long_score = BASE + strength * BONUS
            short_score = BASE - strength * PENALTY
        elif vtype == 'bearish':
            long_score = BASE - strength * PENALTY
            short_score = BASE + strength * BONUS
        else:
            long_score = short_score = BASE

        # Decisive ratio nudge
        decisive = (ratio > 1.8) or (ratio < 1 / 1.8)
        if decisive:
            if vtype == 'bullish':
                long_score += 3.0
                short_score -= 2.0
            elif vtype == 'bearish':
                long_score -= 2.0
                short_score += 3.0

        # Micro-context tilt: where is last close vs session VWAP?
        if vwap is not None and candles:
            last_close = candles[-1].close
            if last_close > vwap:
                long_score += 2.0
                short_score -= 2.0
            elif last_close < vwap:
                long_score -= 2.0
                short_score += 2.0

        # Clamp
        clamp = lambda x: float(max(0.0, min(100.0, x)))
        return {'long': clamp(long_score), 'short': clamp(short_score)}
    def _is_at_support(self, candles: List[Candle]) -> bool:
        if len(candles) < 8:
            return False
        last = candles[-1]
        recent_lows = [c.low for c in candles[-8:-1]]
        support = min(recent_lows)
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        return bool(atr) and abs(last.low - support) < atr * 0.5

    def _is_at_resistance(self, candles: List[Candle]) -> bool:
        if len(candles) < 8:
            return False
        last = candles[-1]
        recent_highs = [c.high for c in candles[-8:-1]]
        resistance = max(recent_highs)
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        return bool(atr) and abs(last.high - resistance) < atr * 0.5

    def _score_market_structure(self, candles: List[Candle]) -> Dict[str, float]:
        if len(candles) < 10:
            return {'long': 30.0, 'short': 30.0}
        trend = self._identify_trend(candles)
        at_support = self._is_at_support(candles)
        at_resistance = self._is_at_resistance(candles)

        if trend == 'up':
            base_long, base_short = 55.0, 25.0
            if at_support: base_long += 10.0
            elif at_resistance: base_short += 10.0
        elif trend == 'down':
            base_long, base_short = 25.0, 55.0
            if at_resistance: base_short += 10.0
            elif at_support: base_long += 10.0
        else:
            base_long, base_short = 40.0, 40.0
            if at_support: base_long += 15.0
            elif at_resistance: base_short += 15.0
        return {'long': base_long, 'short': base_short}

    def _calculate_confluence_multiplier(self, components: Dict[str, Dict[str, float]]) -> Dict[str, float]:
        strong_long = sum(1 for comp in components.values() if comp['long'] > 60.0)
        strong_short = sum(1 for comp in components.values() if comp['short'] > 60.0)
        opposing_long = sum(1 for comp in components.values() if comp['short'] > comp['long'] + 20.0)
        opposing_short = sum(1 for comp in components.values() if comp['long'] > comp['short'] + 20.0)

        long_mult = 1.0
        short_mult = 1.0
        if strong_long >= 4: long_mult = 1.15
        elif strong_long >= 3: long_mult = 1.08
        if strong_short >= 4: short_mult = 1.15
        elif strong_short >= 3: short_mult = 1.08
        if opposing_long >= 2: long_mult *= 0.85
        if opposing_short >= 2: short_mult *= 0.85
        return {'long': long_mult, 'short': short_mult}

    def _calculate_session_adjustment(self, candles: List[Candle]) -> float:
        if not candles:
            return 1.0
        last = candles[-1]
        if getattr(last, 'in_rth', False) is False:
            return 0.75
        if hasattr(last, 'session_index'):
            if last.session_index < 3: return 0.85
            elif 14 <= last.session_index <= 18: return 0.8
            elif last.session_index > 18: return 0.90
        return 1.0

    def _calculate_volatility_adjustment(self, candles: List[Candle]) -> float:
        if len(candles) < 6:
            return 1.0
        last = candles[-1]
        rva = getattr(last, 'range_vs_atr', None)
        if rva is not None:
            if rva > 2.0: return 0.75
            elif rva < 0.5: return 0.85
        return 1.0

    # def _calculate_trade_confidence(self, delta_confidence: float, long_score: float, short_score: float, components: Dict[str, Dict[str, float]]) -> float:
    #     base_conf = delta_confidence
    #     diff = abs(long_score - short_score)
    #     if diff > 40: cb = 15
    #     elif diff > 25: cb = 8
    #     elif diff > 15: cb = 3
    #     else: cb = -10
    #     agreeing = sum(1 for comp in components.values()
    #                    if (long_score > short_score and comp['long'] > comp['short']) or
    #                       (short_score > long_score and comp['short'] > comp['long']))
    #     if agreeing >= 6: cb += 10
    #     elif agreeing >= 4: cb += 5
    #     return min(100.0, max(0.0, base_conf + cb))
    def _calculate_trade_confidence(self, delta_confidence: float, long_score: float,
                                    short_score: float, components: Dict[str, Dict[str, float]]) -> float:
        """
        Calculate overall trade confidence based on multiple factors:
        - Base delta confidence
        - Score differential magnitude
        - Component agreement/confluence
        - Signal clarity

        Returns confidence value between 0 and 100.
        """
        base_conf = delta_confidence

        # 1. Score Differential Bonus/Penalty
        diff = abs(long_score - short_score)
        max_score = max(long_score, short_score)

        # Consider both absolute difference and relative strength
        if diff > 50 and max_score > 70:
            diff_bonus = 20  # Very strong directional bias
        elif diff > 40 and max_score > 60:
            diff_bonus = 15  # Strong directional bias
        elif diff > 30 and max_score > 50:
            diff_bonus = 10  # Clear directional bias
        elif diff > 20:
            diff_bonus = 5  # Moderate directional bias
        elif diff > 15:
            diff_bonus = 2  # Weak but present bias
        elif diff > 10:
            diff_bonus = 0  # Minimal bias, neutral
        else:
            diff_bonus = -10  # Too close to call, penalize heavily

        # 2. Component Agreement Analysis
        primary_direction = "long" if long_score > short_score else "short"

        # Count strongly agreeing components (not just any agreement)
        strong_agreements = 0
        weak_agreements = 0
        conflicts = 0

        for name, comp in components.items():
            comp_diff = abs(comp['long'] - comp['short'])

            if comp_diff < 3:  # Component is neutral/unclear
                continue

            comp_direction = "long" if comp['long'] > comp['short'] else "short"

            if comp_direction == primary_direction:
                if comp_diff > 30:  # Strong agreement
                    strong_agreements += 1
                else:  # Weak agreement
                    weak_agreements += 1
            else:
                if comp_diff > 30:  # Strong conflict
                    conflicts += 2  # Weight conflicts more heavily
                else:  # Weak conflict
                    conflicts += 1

        # Calculate agreement bonus/penalty
        total_agreements = strong_agreements + (weak_agreements * 0.5)

        if strong_agreements >= 5:
            agreement_bonus = 15  # Exceptional confluence
        elif strong_agreements >= 3 and conflicts <= 1:
            agreement_bonus = 10  # Strong confluence
        elif total_agreements >= 4 and conflicts <= 2:
            agreement_bonus = 5  # Good confluence
        elif total_agreements >= 2.5 and conflicts <= 3:
            agreement_bonus = 0  # Mixed signals
        else:
            agreement_bonus = -10 * (1 + conflicts * 0.2)  # Penalize based on conflicts

        # 3. Signal Clarity Bonus (ratio between scores)
        if long_score > 0 and short_score > 0:
            ratio = max_score / min(long_score, short_score)
            if ratio > 5:
                clarity_bonus = 10  # Very clear signal
            elif ratio > 3:
                clarity_bonus = 5  # Clear signal
            elif ratio > 2:
                clarity_bonus = 2  # Decent clarity
            else:
                clarity_bonus = 0  # Poor clarity
        else:
            clarity_bonus = 5 if max_score > 60 else 0  # One-sided signal

        # 4. Calculate final confidence with weighted factors
        total_adjustment = (
                diff_bonus * 1.0 +  # Full weight on score differential
                agreement_bonus * 1.2 +  # Higher weight on confluence
                clarity_bonus * 0.8  # Lower weight on clarity
        )

        # Apply adjustments with dampening for extreme values
        if total_adjustment > 20:
            total_adjustment = 20 + (total_adjustment - 20) * 0.5  # Dampen large bonuses
        elif total_adjustment < -20:
            total_adjustment = -20 + (total_adjustment + 20) * 0.5  # Dampen large penalties

        final_confidence = base_conf + total_adjustment

        # Ensure reasonable bounds with some buffer
        # Don't allow confidence above 95 unless base was already very high
        if final_confidence > 95 and base_conf < 85:
            final_confidence = 95

        return min(100.0, max(0.0, final_confidence))

    def _determine_signal_strength(self, long_score: float, short_score: float, confidence: float) -> Tuple[str, str]:
        """
        Determine signal strength and direction based on scores and confidence.
        Returns (strength, direction) where strength is 'no_signal', 'weak', 'moderate', 'strong', or 'very_strong'
        and direction is 'long', 'short', or 'neutral'.
        """
        # Calculate the difference and ratio between scores
        diff = abs(long_score - short_score)
        max_score = max(long_score, short_score)
        min_score = min(long_score, short_score)

        # Avoid division by zero
        if min_score > 0:
            score_ratio = max_score / min_score
        else:
            score_ratio = float('inf') if max_score > 0 else 1.0

        # Determine if we have a signal at all
        # No signal only if: very low confidence OR very close scores OR very low absolute scores
        if (confidence < 30) or \
                (diff < 10 and confidence < 50) or \
                (diff < 5) or \
                (max_score < 35):
            return "no_signal", "neutral"

        # Determine primary direction
        primary_direction = "long" if long_score > short_score else "short"

        # Multi-factor strength determination
        # Consider both absolute difference, ratio, confidence, and absolute score values

        # Very Strong Signal Conditions
        if (diff > 50 and confidence >= 80 and score_ratio > 4.0) or \
                (diff > 40 and confidence >= 85 and max_score >= 80):
            strength = "very_strong"

        # Strong Signal Conditions
        elif (diff > 35 and confidence >= 70 and score_ratio > 3.0) or \
                (diff > 30 and confidence >= 75 and max_score >= 70) or \
                (diff > 25 and confidence >= 85):  # High confidence can compensate for smaller diff
            strength = "strong"

        # Moderate Signal Conditions
        elif (diff > 25 and confidence >= 55 and score_ratio > 2.0) or \
                (diff > 20 and confidence >= 60 and max_score >= 60) or \
                (diff > 15 and confidence >= 70):  # High confidence with reasonable diff
            strength = "moderate"

        # Weak Signal Conditions
        elif (diff >= 10 and confidence >= 50) or \
                (diff >= 15 and confidence >= 40):
            strength = "weak"

        # Very weak but still valid signal
        else:
            strength = "weak"

        # Additional check: downgrade strength if absolute scores are too low
        if max_score < 50 and strength in ["strong", "very_strong"]:
            strength = "moderate"
        elif max_score < 40 and strength == "moderate":
            strength = "weak"

        return strength, primary_direction

    def _calculate_risk_metrics_for_trade(self, candles: List[Candle], direction: str, rr_steps: Tuple[float, ...] = (1.75, 2.0, 2.5)) -> Dict[str, Any]:
        if len(candles) < 3:
            return {'risk_reward': 1.0, 'stop_atr': 1.5, 'target_atr': 2.0}
        last = candles[-1]
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        if direction == "long":
            recent_low = min(c.low for c in candles[-3:])
            stop_distance = last.close - recent_low
        elif direction == "short":
            recent_high = max(c.high for c in candles[-3:])
            stop_distance = recent_high - last.close
        else:
            stop_distance = (atr or 0.0) * 1.5
        stop_atr = stop_distance / atr if atr and atr > 0 else 1.5

        ms = getattr(last, 'momentum_score', 0.0)
        if abs(ms) > 0.75: target_multiplier = 2.5
        elif abs(ms) > 0.5: target_multiplier = 2.0
        else: target_multiplier = 1.75
        target_atr = stop_atr * target_multiplier

        return {
            'risk_reward': float(target_multiplier),
            'stop_atr': round(stop_atr, 2),
            'target_atr': round(target_atr, 2)
        }

    def _determine_position_size(self, confidence: float, signal_strength: str, risk_metrics: Dict[str, Any]) -> str:

        if signal_strength == "no_signal":
            return "none"
        if signal_strength == "strong" and confidence >= 70:
            return "full" if risk_metrics['risk_reward'] >= 2.0 else "half"
        elif signal_strength == "moderate" and confidence >= 51:
            return "half"
        elif signal_strength == "weak" or confidence < 50:
            return "quarter"
        else:
            return "quarter"

    def _generate_entry_strategy(self, analysis_result: OrderFlowAnalysisResult, direction: str, candles: List[Candle]) -> str:
        if direction == "neutral":
            return "No entry - wait for clearer signal"
        last = candles[-1]
        if 'inside_bar_bullish_after_spring' in str(analysis_result.pattern):
            mother_high = candles[-2].high
            return f"Enter on break above inside bar high {last.high:.2f} or mother bar high {mother_high:.2f}"
        elif 'inside_bar_bearish_after_upthrust' in str(analysis_result.pattern):
            mother_low = candles[-2].low
            return f"Enter on break below inside bar low {last.low:.2f} or mother bar low {mother_low:.2f}"

        if 'reversal' in analysis_result.signal:
            return f"Wait for confirmation candle in {direction} direction"
        elif 'absorption' in analysis_result.pattern:
            return f"Enter on break above {last.high:.2f}" if direction == "long" else f"Enter on break below {last.low:.2f}"
        elif analysis_result.micro_confidence >= 80:
            return f"Enter at market or limit near {last.close:.2f}"
        else:
            if direction == "long":
                support = min(c.low for c in candles[-3:])
                return f"Enter on pullback to support near {support:.2f}"
            else:
                resistance = max(c.high for c in candles[-3:])
                return f"Enter on pullback to resistance near {resistance:.2f}"

    def _generate_stop_strategy(self, direction: str, candles: List[Candle], risk_metrics: Dict[str, Any]) -> str:
        if direction == "neutral":
            return "N/A"
        last = candles[-1]
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        if direction == "long":
            recent_low = min(c.low for c in candles[-3:])
            stop_price = recent_low - (atr * 0.2 if atr else 0.0)
        else:
            recent_high = max(c.high for c in candles[-3:])
            stop_price = recent_high + (atr * 0.2 if atr else 0.0)
        return f"Initial stop at {stop_price:.2f} ({risk_metrics['stop_atr']:.1f} ATR)"

    def _generate_target_strategy(self, direction: str, candles: List[Candle], risk_metrics: Dict[str, Any]) -> str:
        if direction == "neutral":
            return "N/A"
        last = candles[-1]
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        target_distance = (atr or 0.0) * risk_metrics['target_atr']
        if direction == "long":
            t1 = last.close + (target_distance * 0.5)
            t2 = last.close + target_distance
        else:
            t1 = last.close - (target_distance * 0.5)
            t2 = last.close - target_distance
        return f"T1: {t1:.2f}, T2: {t2:.2f} ({risk_metrics['target_atr']:.1f} ATR)"

    def _assess_entry_quality(self, signal_strength: str, confidence: float, risk_reward: float) -> Tuple[float, EntryQuality]:
        score = 0.0
        if signal_strength == "no_signal":
            return score, EntryQuality.POOR
        score += 40.0 if signal_strength == "strong" else 25.0 if signal_strength == "moderate" else 10.0
        if confidence >= 70: score += 30.0
        elif confidence >= 60: score += 25.0
        elif confidence >= 50: score += 20.0
        else: score += 10.0
        if risk_reward >= 2.5: score += 30.0
        elif risk_reward >= 2.0: score += 25.0
        elif risk_reward >= 1.75: score += 20.0
        else: score += 10.0

        if score >= 80: quality = EntryQuality.EXCELLENT
        elif score >= 60: quality = EntryQuality.GOOD
        elif score >= 40: quality = EntryQuality.FAIR
        else: quality = EntryQuality.POOR
        return score, quality

    def calculate_trade_score(
            self,
            candles: List[Candle],
            analysis_result: Optional[OrderFlowAnalysisResult] = None
    ) -> TradeScore:
        """
        Calculate comprehensive trade scores using existing analysis.
        Hardened for weight normalization, per-component clamping,
        and NaN/inf safety.
        """
        import math

        def _clamp01(x: float) -> float:
            return min(100.0, max(0.0, float(x)))

        def _is_finite(x: float) -> bool:
            return not (x is None or isinstance(x, float) and (math.isnan(x) or math.isinf(x)))

        # 0) Analysis (run if not provided)
        if analysis_result is None:
            analysis_result = self.analyze_order_flow_pattern(candles, ensure_enriched="session")

        # 1) Per-component scores (clamped & finite)
        components: Dict[str, Dict[str, float]] = {
            'microstructure': self._score_microstructure_pattern(
                analysis_result.pattern, analysis_result.micro_confidence
            ),
            'absorption': self._score_absorption_pattern(
                analysis_result.absorption_type, analysis_result.absorption_strength, candles
            ),
            'divergence': self._score_divergence_pattern(
                analysis_result.divergence_type, analysis_result.divergence_strength, candles
            ),
            'momentum': self._score_momentum_pattern(
                analysis_result.momentum_score, candles
            ),
            'delta_regime': self._score_delta_regime(candles),
            'volume_profile': self._score_volume_profile_pattern(candles),
            'market_structure': self._score_market_structure(candles),
        }

        # sanitize & clamp component entries
        for k, v in components.items():
            l = v.get('long', 0.0)
            s = v.get('short', 0.0)
            l = 0.0 if not _is_finite(l) else _clamp01(l)
            s = 0.0 if not _is_finite(s) else _clamp01(s)
            components[k] = {'long': l, 'short': s}

        # 2) Weights (normalize defensively)
        weights = {
            'microstructure': 0.25,
            'absorption': 0.20,
            'divergence': 0.15,
            'momentum': 0.20,
            'delta_regime': 0.05,
            'volume_profile': 0.1,
            'market_structure': 0.05,
        }
        wsum = sum(weights.values()) or 1.0
        norm_weights = {k: v / wsum for k, v in weights.items()}

        # 3) Base composite
        long_score = sum(components[k]['long'] * norm_weights.get(k, 0.0) for k in components)
        short_score = sum(components[k]['short'] * norm_weights.get(k, 0.0) for k in components)

        # 4) Confluence multiplier (then clamp later)
        confluence_mult = self._calculate_confluence_multiplier(components)
        long_score *= confluence_mult['long']
        short_score *= confluence_mult['short']

        # 5) Session & volatility adjustments (apply to both sides)
        session_adj = self._calculate_session_adjustment(candles)
        volatility_adj = self._calculate_volatility_adjustment(candles)
        adj_factor = session_adj * volatility_adj
        long_score *= adj_factor
        short_score *= adj_factor

        # 6) Safety clamp before downstream decisions
        long_score = _clamp01(long_score)
        short_score = _clamp01(short_score)

        # 7) Confidence — align with adjusted scores; guard finite
        base_conf = analysis_result.delta_confidence if _is_finite(analysis_result.delta_confidence) else 50.0
        confidence = self._calculate_trade_confidence(base_conf, long_score, short_score, components)
        confidence = _clamp01(confidence)

        # 8) Direction & strength
        net_score = long_score - short_score
        signal_strength, primary_direction = self._determine_signal_strength(long_score, short_score, confidence)

        # 9) Risk & sizing
        risk_metrics = self._calculate_risk_metrics_for_trade(candles, primary_direction)
        position_size = self._determine_position_size(confidence, signal_strength, risk_metrics)

        # 10) Entry/exit plans
        entry_strategy = self._generate_entry_strategy(analysis_result, primary_direction, candles)
        stop_strategy = self._generate_stop_strategy(primary_direction, candles, risk_metrics)
        target_strategy = self._generate_target_strategy(primary_direction, candles, risk_metrics)

        # 11) Entry quality
        quality_score, entry_quality = self._assess_entry_quality(
            signal_strength, confidence, risk_metrics['risk_reward']
        )

        # Map strength to enum
        sig_enum = (
            SignalStrength.STRONG if signal_strength == "strong" else
            SignalStrength.MODERATE if signal_strength == "moderate" else
            SignalStrength.WEAK if signal_strength == "weak" else
            SignalStrength.NO_SIGNAL
        )

        return TradeScore(
            entry_quality_score=quality_score,
            long_score=long_score,
            short_score=short_score,
            net_score=min(100.0, max(-100.0, net_score)),
            confidence=confidence,
            components=components,
            signal_strength=sig_enum,
            entry_quality=entry_quality,
            risk_reward=float(risk_metrics['risk_reward']),
            primary_direction=primary_direction,
            position_size=position_size,
            entry_strategy=entry_strategy,
            stop_strategy=stop_strategy,
            target_strategy=target_strategy
        )

    def _find_pivots(self, candles, left: int = 3, right: int = 3):
        """
        Return lists of pivot highs and pivot lows as (price, index) tuples.
        A pivot high at i is the highest high in [i-left, i+right]; similarly for pivot low.
        We require a full right window -> avoids peeking.
        """
        piv_hi, piv_lo = [], []
        n = len(candles)
        if n < left + right + 1:
            return piv_hi, piv_lo

        # Only evaluate indices with complete windows; exclude last 'right' bars
        for i in range(left, n - right):
            win = candles[i - left: i + right + 1]
            hi = max(x.high for x in win)
            lo = min(x.low for x in win)
            if candles[i].high == hi:
                # Require strictness to avoid flat multi-bar plateaus unless we sit at the edge
                if candles[i].high > max(x.high for x in win[:left]) and candles[i].high >= max(
                        x.high for x in win[-right:]):
                    piv_hi.append((candles[i].high, i))
            if candles[i].low == lo:
                if candles[i].low < min(x.low for x in win[:left]) and candles[i].low <= min(
                        x.low for x in win[-right:]):
                    piv_lo.append((candles[i].low, i))
        return piv_hi, piv_lo

    def _cluster_levels(self, levels, tol: float):
        """
        Simple 1D clustering: sort by price, merge neighbors within 'tol'.
        levels: list[(price, index, weight)], returns list of clusters: dict{'price','idxs','weights'}
        Representative price = weighted average by 'weight'.
        """
        if not levels:
            return []
        levels = sorted(levels, key=lambda x: x[0])
        clusters = []
        cur = [levels[0]]
        for p, i, w in levels[1:]:
            cp, ci, cw = cur[-1]
            if abs(p - cp) <= tol:
                cur.append((p, i, w))
            else:
                # close current cluster
                ps = sum(x[0] * x[2] for x in cur)
                ws = sum(x[2] for x in cur) or 1.0
                clusters.append({'price': ps / ws, 'idxs': [x[1] for x in cur], 'weights': [x[2] for x in cur]})
                cur = [(p, i, w)]
        # last one
        ps = sum(x[0] * x[2] for x in cur)
        ws = sum(x[2] for x in cur) or 1.0
        clusters.append({'price': ps / ws, 'idxs': [x[1] for x in cur], 'weights': [x[2] for x in cur]})
        return clusters

    def _score_clusters(self, clusters, last_idx: int, atr: float, decay: float = 0.985):
        """
        Score each cluster by:
          - touch count (more = stronger),
          - recency (exponential decay by distance in bars),
          - compactness (sum of weights).
        Returns clusters with 'score' added.
        """
        scored = []
        for cl in clusters:
            idxs = cl['idxs']
            wsum = sum(cl['weights'])  # touches with weight
            # recency boost: newer touches weigh more
            rec = sum(decay ** max(0, last_idx - j) for j in idxs)
            # normalize by typical scale to keep scores tame
            score = 0.7 * wsum + 0.3 * rec
            out = dict(cl)
            out['score'] = float(score)
            scored.append(out)
        # Sort strongest first
        scored.sort(key=lambda x: x['score'], reverse=True)
        return scored

    # -------- ATR --------
    def _calculate_simple_atr(self, candles: List[Candle], period: int = 6) -> float:
        if len(candles) < 2:
            return 0.0
        true_ranges: List[float] = []
        start = max(1, len(candles) - period)
        for i in range(start, len(candles)):
            h = candles[i].high
            l = candles[i].low
            pc = candles[i - 1].close
            tr = max(h - l, abs(h - pc), abs(l - pc))
            true_ranges.append(tr)
        return (sum(true_ranges) / len(true_ranges)) if true_ranges else 0.0
