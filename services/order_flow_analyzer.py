from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta, timezone
from typing import List, Dict, Optional, Protocol, Tuple
import statistics
import math
from enum import Enum
from zoneinfo import ZoneInfo

from typing import List, Dict
from services.candle_models import Candle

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
    entry_quality_score : float  # 0-100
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

    def to_dict(self) -> Dict:
        return {
            'entry_quality_score': round(self.entry_quality_score, 1),
            'long_score': round(self.long_score, 1),
            'short_score': round(self.short_score, 1),
            'net_score': round(self.net_score, 1),
            'confidence': round(self.confidence, 1),
            'signal_strength': str(self.signal_strength),
            'entry_quality': str(self.entry_quality),
            'risk_reward': round(self.risk_reward, 2),
            'primary_direction': self.primary_direction,
            'position_size': self.position_size,
            'entry_strategy': self.entry_strategy,
            'stop_strategy': self.stop_strategy,
            'target_strategy': self.target_strategy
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
    delta_confidence: float = 0.0  # Added
    momentum_score: float = 0.0  # Added
    volume_profile: Dict = None  # Added
    order_flow_imbalance: Dict = None  # Added

    # Python
    @classmethod
    def from_enums(cls,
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
                   volume_profile: Dict = None,
                   order_flow_imbalance: Dict = None) -> 'OrderFlowAnalysisResult':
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

    def to_dict(self) -> Dict[str, str]:
        result = {
            'pattern': self.pattern,
            'psychology': self.psychology,
            'signal': self.signal,
            'direction': self.direction,
            'strength': self.strength,
            'micro_confidence': str(self.micro_confidence),
            'absorption_type': self.absorption_type,
            'absorption_strength': str(self.absorption_strength),
            'divergence_type': self.divergence_type,
            'divergence_strength': str(self.divergence_strength),
            'delta_confidence': f"{self.delta_confidence:.1f}",
            'momentum_score': f"{self.momentum_score:.2f}"
        }

        if self.volume_profile:
            result['volume_profile'] = str(self.volume_profile)
        if self.order_flow_imbalance:
            result['order_flow_imbalance'] = str(self.order_flow_imbalance)

        return result

    def get_trading_recommendation(self) -> str:
        """Generate human-readable trading recommendation"""
        if self.signal == OrderFlowSignal.INSUFFICIENT_DATA.value:
            return "Insufficient data for analysis"

        confidence_desc = "high" if float(self.delta_confidence) >= 70 else \
            "moderate" if float(self.delta_confidence) >= 50 else "low"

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
    use_cumulative_since_start: bool = True  # cum_delta from series start (else rolling N)

    # --- NEW: session awareness ---
    exchange_tz: str = "America/Los_Angeles"
    rth_start: str = "06:30"  # HH:MM 24h
    rth_end: str   = "13:00"

class OrderFlowAnalyzer:
    def __init__(self, cfg: OFConfig = OFConfig()):
        self.cfg = cfg
        self._tz = ZoneInfo(self.cfg.exchange_tz)
        hh1, mm1 = map(int, self.cfg.rth_start.split(":"))
        hh2, mm2 = map(int, self.cfg.rth_end.split(":"))
        self._rth_start_t = time(hh1, mm1)
        self._rth_end_t   = time(hh2, mm2)

    # ------------------------ utilities ------------------------
    @staticmethod
    def _eps() -> float:
        return 1e-9

    @staticmethod
    def _safe_range(c) -> float:
        return max(c.high - c.low, 1e-9)

    @staticmethod
    def _clv(c) -> float:
        """Enhanced CLV with doji handling"""
        rng = c.high - c.low
        if rng < 1e-9:
            return 0.0  # Doji candle

        # Standard CLV
        if c.high == c.low:
            return 0.0

        # Alternative: Use weighted CLV considering body position
        body_mid = (c.open + c.close) / 2
        return (2 * body_mid - c.high - c.low) / rng

    @staticmethod
    def _linreg_slope(vals: List[float]) -> float:
        n = len(vals)
        if n < 2:
            return 0.0
        mean_x = (n - 1) / 2
        mean_y = sum(vals) / n
        num = 0.0
        den = 0.0
        for i, y in enumerate(vals):
            dx = i - mean_x
            num += dx * (y - mean_y)
            den += dx * dx
        return num / (den or 1e-9)

    # ------------------------ enrichment ------------------------
    def _enrich_geometry(self, c) -> None:
        rng = self._safe_range(c)
        body = abs(c.close - c.open)
        c.range = rng
        c.body = body
        c.body_frac = body / rng
        c.upper_wick = c.high - max(c.open, c.close)
        c.lower_wick = min(c.open, c.close) - c.low
        # buying pressure in [0,1]
        c.buying_pressure = max(0.0, min(1.0, (c.close - c.low) / rng))

    def _enrich_delta_calculations(self, c) -> None:
        # 1. CLV-based delta (simple, always works)
        c.clv = self._clv(c)
        c.delta_proxy = c.clv * (c.volume or 0.0)

        # 2. VWAP-style delta (more sophisticated)
        c.vwap_delta = self._calculate_vwap_delta(c)

        # 3. Composite delta (weighted average)
        c.composite_delta = (c.delta_proxy * 0.4 + c.vwap_delta * 0.6)

        # 4. Delta confidence score
        c.delta_confidence = self._calculate_delta_confidence(c)

    def _calculate_delta_confidence(self, c) -> float:
        """How confident are we in our delta estimation?"""
        confidence = 0.5  # Base confidence

        # Higher confidence if deltas agree
        if c.delta_proxy * c.vwap_delta > 0:  # Same sign
            correlation = min(abs(c.delta_proxy), abs(c.vwap_delta)) / \
                          max(abs(c.delta_proxy), abs(c.vwap_delta))
            confidence += correlation * 0.3

        # Higher confidence with clear directional bars
        if c.body_frac > 0.7:  # Strong body
            confidence += 0.2

        return min(1.0, confidence)

    def _calculate_vwap_delta(self, c) -> float:
        """More accurate delta using VWAP principles"""
        if not c.volume or c.volume == 0:
            return 0.0

        # Estimate buy/sell volume distribution
        rng = self._safe_range(c)

        if c.close > c.open:  # Bullish bar
            # Assume more buying happened above midpoint
            buy_ratio = 0.5 + (c.close - c.open) / (2 * rng)
        elif c.close < c.open:  # Bearish bar
            # Assume more selling happened below midpoint
            buy_ratio = 0.5 - (c.open - c.close) / (2 * rng)
        else:  # Doji
            buy_ratio = 0.5

        buy_vol = c.volume * buy_ratio
        sell_vol = c.volume * (1 - buy_ratio)

        return buy_vol - sell_vol

    def calculate_momentum_score(self, candles: List["Candle"]) -> float:
        """Calculate momentum using price and volume"""
        if len(candles) < 3:
            return 0.0

        recent = candles[-3:]

        # Price momentum
        price_changes = [(recent[i].close - recent[i - 1].close) / recent[i - 1].close
                         for i in range(1, len(recent))]
        avg_price_change = sum(price_changes) / len(price_changes)

        # Volume momentum
        vol_changes = [(recent[i].volume - recent[i - 1].volume) / max(recent[i - 1].volume, 1)
                       for i in range(1, len(recent))]
        avg_vol_change = sum(vol_changes) / len(vol_changes)

        # Combined score (-1 to 1)
        momentum = (avg_price_change * 100) * (1 + avg_vol_change)
        return max(-1, min(1, momentum))

    def _enrich_volume_context(self, candles: List["Candle"], i: int) -> None:
        c = candles[i]
        lb_start = max(0, i - self.cfg.vol_lookback)
        window = candles[lb_start:i]  # exclude current
        vols = [w.volume or 0.0 for w in window] or [0.0]
        mu = statistics.mean(vols)
        sd = statistics.pstdev(vols) if len(vols) > 1 else 0.0
        c.vol_mean = mu
        c.vol_std = sd
        c.vol_z = ((c.volume or 0.0) - mu) / (sd or 1e-9)

    def _enrich_volatility_context(self, c) -> None:
        if c.atr and c.atr > 0:
            c.range_vs_atr = (c.range or 0.0) / (c.atr or 1e-9)
            c.atr_percent_of_price = (c.atr or 0.0) / (c.close or 1e-9)
        else:
            c.range_vs_atr = None
            c.atr_percent_of_price = None
    # ---------- time/session helpers ----------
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

    def group_sessions(
        self,
        candles: List["Candle"],
        include_eth: bool = False
    ) -> Dict[str, List[int]]:
        """
        Return a mapping of session_id -> indices of candles belonging to that session.
        If include_eth=False, only include bars inside RTH.
        """
        buckets: Dict[str, List[int]] = {}
        for i, c in enumerate(candles):
            sid = self._session_id(c.timestamp)
            in_rth = self._in_rth(c.timestamp)
            if hasattr(c, "session_id"):
                c.session_id = sid
            if hasattr(c, "in_rth"):
                c.in_rth = in_rth
            if include_eth or in_rth:
                buckets.setdefault(sid, []).append(i)
        return buckets

    def enrich_all_sessions(
        self,
        candles: List["Candle"],
        include_eth: bool = False,
        vol_lookback_in_session: Optional[int] = None
    ) -> List["Candle"]:
        """
        Enriches *every* session found in 'candles' in-place.
        - Computes geometry, CLV*volume, volatility context for each candle.
        - For each session, computes per-session rolling volume stats and cumulative delta,
          resetting cum-delta at the session start.
        """
        if not candles:
            return candles

        # First pass: per-candle geometry & order-flow proxy (cheap O(n))
        for c in candles:
            self._enrich_geometry(c)
            self._enrich_delta_calculations(c)
            self._enrich_volatility_context(c)

        # Group by session
        buckets = self.group_sessions(candles, include_eth=include_eth)
        lb_default = vol_lookback_in_session or self.cfg.vol_lookback

        # Per-session pass: rolling volume stats + cum_delta_session
        for sid, idxs in buckets.items():
            if not idxs:
                continue
            cum = 0.0
            for j, i in enumerate(idxs):
                c = candles[i]
                # session index tag
                if hasattr(c, "session_index"):
                    c.session_index = j

                # rolling volume window (exclude current)
                w_start = max(0, j - lb_default)
                window_idxs = idxs[w_start:j]
                vols = [(candles[k].volume or 0.0) for k in window_idxs] or [0.0]
                mu = statistics.mean(vols)
                sd = statistics.pstdev(vols) if len(vols) > 1 else 0.0
                vol_z = ((c.volume or 0.0) - mu) / (sd or 1e-9)

                # session cumulative delta (reset at session start)
                cum += (c.delta_proxy or 0.0)


                # write into session-specific fields if available; fallback to generic
                if hasattr(c, "cum_delta_session"):
                    c.cum_delta_session = cum
                else:
                    c.cum_delta = cum  # fallback

                if hasattr(c, "vol_mean_session"):
                    c.vol_mean_session = mu
                    c.vol_std_session = sd
                    c.vol_z_session = vol_z
                else:
                    c.vol_mean = mu
                    c.vol_std = sd
                    c.vol_z = vol_z
        return candles

    # Optional: have your main analyzer prefer session cum-delta if present
    def _get_recent_session_cumdelta_and_bp(self, candles: List["Candle"], k: int = 3) -> Tuple[float, float]:
        recent = candles[-k:]
        # prefer session cum; otherwise use per-bar delta sum
        cumdelta_recent = sum((c.delta_proxy or 0.0) for c in recent)
        avg_bp_recent = sum((c.buying_pressure or 0.5) for c in recent) / max(1, len(recent))
        return cumdelta_recent, avg_bp_recent

    def find_today_session_indices(self, candles: List["Candle"], now: Optional[datetime] = None) -> List[int]:
        """Return indices belonging to *today’s* RTH session in exchange TZ."""
        if not candles:
            return []
        now = now or datetime.now(timezone.utc)
        today_id = self._session_id(now)
        idxs = []
        for i, c in enumerate(candles):
            sid = self._session_id(c.timestamp)
            if sid == today_id and self._in_rth(c.timestamp):
                idxs.append(i)
        return idxs

    # ---------- NEW: session-scoped enrichment ----------
    def enrich_session_today(self, candles: List["Candle"], now: Optional[datetime] = None, vol_lookback_in_session: Optional[int] = None) -> None:
        """Enrich only today’s RTH candles and compute session-scoped aggregates (cum delta / vol stats)."""
        if not candles:
            return
        idxs = self.find_today_session_indices(candles, now=now)
        if not idxs:
            return

        # Session window (contiguous subset for today’s RTH)
        start_i, end_i = idxs[0], idxs[-1]
        subset = candles[start_i:end_i+1]
        lb = vol_lookback_in_session or self.cfg.vol_lookback

        # First pass: per-candle geometry & proxy
        for c in subset:
            self._enrich_geometry(c)
            self._enrich_delta_calculations(c)
            self._enrich_volatility_context(c)
            # Optional markers:
            # c.session_id = self._session_id(c.timestamp)
            # c.in_rth = True

        # Second pass: session-scoped rolling stats + cumulative delta (reset at session start)
        cum = 0.0
        for j, c in enumerate(subset):
            # volumes in-session lookback (exclude current)
            w_start = max(0, j - lb)
            vols = [(subset[k].volume or 0.0) for k in range(w_start, j)] or [0.0]
            mu = statistics.mean(vols)
            sd = statistics.pstdev(vols) if len(vols) > 1 else 0.0
            vol_z = ((c.volume or 0.0) - mu) / (sd or 1e-9)

            cum += (c.delta_proxy or 0.0)

            # write session-scoped fields
            # If you didn't add the optional fields, you can repurpose existing ones or store in notes.
            if hasattr(c, "cum_delta_session"):
                c.cum_delta_session = cum
            else:
                c.cum_delta = cum  # fallback: overload your existing cum_delta as session-cum

            if hasattr(c, "vol_mean_session"):
                c.vol_mean_session = mu
                c.vol_std_session = sd
                c.vol_z_session = vol_z
            else:
                # fallback to the generic fields, but now they reflect session context
                c.vol_mean = mu
                c.vol_std = sd
                c.vol_z = vol_z

            if hasattr(c, "session_index"):
                c.session_index = j

    # def _enrich_cum_delta(self, candles: List["Candle"], i: int) -> None:
    #     c = candles[i]
    #     if self.cfg.use_cumulative_since_start:
    #         c.cum_delta = sum((x.delta_proxy or 0.0) for x in candles[:i+1])
    #     else:
    #         lb_start = max(0, i - self.cfg.divergence_lookback + 1)
    #         c.cum_delta = sum((x.delta_proxy or 0.0) for x in candles[lb_start:i+1])
    def _enrich_cum_delta(self, candles: List["Candle"], i: int) -> None:
        """Fixed version with proper session reset"""
        c = candles[i]

        if i == 0:
            c.cum_delta = c.delta_proxy or 0.0
            return

        prev_candle = candles[i - 1]
        current_session = self._session_id(c.timestamp)
        prev_session = self._session_id(prev_candle.timestamp)

        if current_session != prev_session:
            # New session - reset
            c.cum_delta = c.delta_proxy or 0.0
        else:
            # Same session - accumulate from previous
            c.cum_delta = (prev_candle.cum_delta or 0.0) + (c.delta_proxy or 0.0)

    def enrich_series(self, candles: List["Candle"]) -> None:
        """Populate all self-sufficient fields on each candle, in-place."""
        if not candles:
            return
        for i in range(len(candles)):
            c = candles[i]
            self._enrich_geometry(c)
            self._enrich_delta_calculations(c)
            self._enrich_volume_context(candles, i)
            self._enrich_volatility_context(c)
            self._enrich_cum_delta(candles, i)
            # housekeeping
            c.lookback_used = self.cfg.divergence_lookback

    # ------------------------ detectors (use enriched fields) ------------------------
    def detect_absorption_from_fields(self, candles: List["Candle"]) -> Dict:
        if not candles:
            return {'type': 'none', 'strength': 0}
        c = candles[-1]
        small_progress = (c.body_frac is not None and c.body_frac < self.cfg.small_body_frac_of_range)
        small_vs_atr = (c.range_vs_atr is not None and c.range_vs_atr < 0.7)
        wick_ratio = 0.0
        if c.range and c.range > 0:
            wick_ratio = max(c.upper_wick or 0.0, c.lower_wick or 0.0) / c.range

        if (c.vol_z or 0.0) >= self.cfg.vol_z_spike and (small_progress or small_vs_atr or wick_ratio >= self.cfg.wick_ratio_threshold):
            bp = c.buying_pressure or 0.5
            # score components
            strength = int(min(100,
                               (max(0.0, (c.vol_z or 0.0)) + 1.0) * 20
                               + max(0.0, (1.0 - (c.body_frac or 0.0))) * 30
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

    def detect_microstructure_from_fields(self, candles: List["Candle"]) -> Dict:
        n = len(candles)
        if n < 3:
            return {'pattern': 'none', 'confidence': 0}
        patterns = []

        # Inside-bar + breakout (confirm on third bar if configured)
        if n >= 3 and self.cfg.breakout_confirm:
            c1, c2, c3 = candles[-3], candles[-2], candles[-1]
            is_inside = (c2.high <= c1.high) and (c2.low >= c1.low)
            # body fraction threshold for the breakout bar
            c3_body_frac = (c3.body_frac or 0.0)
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
        if bear_then_bull and c2.close > c1.high and (c2.volume or 0) >= (c1.volume or 0):
            patterns.append({'pattern': 'two_bar_bullish_reversal', 'confidence': 88,
                             'description': 'Strong bullish reversal'})
        if bull_then_bear and c2.close < c1.low and (c2.volume or 0) >= (c1.volume or 0):
            patterns.append({'pattern': 'two_bar_bearish_reversal', 'confidence': 88,
                             'description': 'Strong bearish reversal'})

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
            if prior_highs and c1.high > max(prior_highs) and c2.close < c1.low and (c2.volume or 0) >= (c1.volume or 0):
                patterns.append({'pattern': 'failed_breakout_bearish_reversal', 'confidence': 78,
                                 'description': 'Failed upside breakout with bearish reversal'})
            if prior_lows  and c1.low  < min(prior_lows)  and c2.close > c1.high and (c2.volume or 0) >= (c1.volume or 0):
                patterns.append({'pattern': 'failed_breakout_bullish_reversal', 'confidence': 78,
                                 'description': 'Failed downside breakout with bullish reversal'})

        return max(patterns, key=lambda x: x['confidence']) if patterns else {'pattern': 'none', 'confidence': 0}

    def calculate_delta_divergence_from_fields(self, candles: List["Candle"]) -> Dict:
        n = len(candles)
        look = self.cfg.divergence_lookback
        if n < max(6, look):
            return {'type': 'none', 'strength': 0}
        window = candles[-look:]
        prices = [c.close for c in window]
        deltas = [(c.delta_proxy or 0.0) for c in window]
        price_slope = self._linreg_slope(prices)
        delta_slope = self._linreg_slope(deltas)
        # create a relative strength measure
        scale = abs(price_slope) + abs(delta_slope) + 1e-9
        strength = int(min(100, 100 * abs(price_slope - delta_slope) / (2 * scale)))
        if price_slope < -self.cfg.divergence_min_slope_gap and delta_slope > self.cfg.divergence_min_slope_gap:
            return {'type': 'bullish_divergence', 'strength': max(40, strength),
                    'description': 'Price trending down while delta proxy trends up'}
        if price_slope > self.cfg.divergence_min_slope_gap and delta_slope < -self.cfg.divergence_min_slope_gap:
            return {'type': 'bearish_divergence', 'strength': max(40, strength),
                    'description': 'Price trending up while delta proxy trends down'}
        return {'type': 'none', 'strength': 0}

    def _is_enriched(self, c) -> bool:
        # Sentinel check on the last candle
        have_geom = (getattr(c, "range", None) is not None) and (getattr(c, "delta_proxy", None) is not None)
        have_cum = (getattr(c, "cum_delta_session", None) is not None) or (getattr(c, "cum_delta", None) is not None)
        have_volz = (getattr(c, "vol_z_session", None) is not None) or (getattr(c, "vol_z", None) is not None)
        return have_geom and have_cum and have_volz

    def _enrich_last_session(self, candles, include_eth: bool = False,
                             vol_lookback_in_session: int | None = None) -> None:
        if not candles:
            return
        # Group sessions and find the current (last) session indices
        buckets = self.group_sessions(candles, include_eth=include_eth)
        sid = self._session_id(candles[-1].timestamp)
        idxs = buckets.get(sid, [])
        if not idxs:
            return

        # Enrich only this session (idempotent; cheap)
        lb = vol_lookback_in_session or self.cfg.vol_lookback

        # geometry, of-proxy, vol context per candle (safe to recompute)
        for i in idxs:
            c = candles[i]
            self._enrich_geometry(c)
            self._enrich_delta_calculations(c)
            self._enrich_volatility_context(c)

        # session-scoped rolling stats + cumulative delta (reset at session start)
        cum = 0.0
        for j, i in enumerate(idxs):
            c = candles[i]
            if hasattr(c, "session_index"):
                c.session_index = j

            w_start = max(0, j - lb)
            vols = [(candles[k].volume or 0.0) for k in idxs[w_start:j]] or [0.0]
            mu = statistics.mean(vols)
            sd = statistics.pstdev(vols) if len(vols) > 1 else 0.0
            vol_z = ((c.volume or 0.0) - mu) / (sd or 1e-9)

            cum += (c.delta_proxy or 0.0)

            if hasattr(c, "cum_delta_session"):
                c.cum_delta_session = cum
            else:
                c.cum_delta = cum  # fallback

            if hasattr(c, "vol_mean_session"):
                c.vol_mean_session = mu
                c.vol_std_session = sd
                c.vol_z_session = vol_z
            else:
                c.vol_mean = mu
                c.vol_std = sd
                c.vol_z = vol_z


    def _calculate_delta_agreement(self, c) -> float:
        """
        Score how well different delta calculations agree
        """
        if not (hasattr(c, 'delta_proxy') and hasattr(c, 'vwap_delta')):
            return 50.0  # Neutral if we only have one type

        dp = c.delta_proxy or 0
        vd = c.vwap_delta or 0

        # Check if they agree on direction
        if dp * vd > 0:  # Same sign
            # Calculate magnitude agreement
            if abs(dp) > 0 or abs(vd) > 0:
                smaller = min(abs(dp), abs(vd))
                larger = max(abs(dp), abs(vd))
                magnitude_agreement = (smaller / larger) if larger > 0 else 0

                # Base score for directional agreement
                score = 60.0
                # Add up to 40 points for magnitude agreement
                score += magnitude_agreement * 40.0
            else:
                score = 50.0  # Both near zero
        else:
            # Disagree on direction - major confidence hit
            score = 20.0
            # Small disagreement is less bad
            if abs(dp - vd) < c.volume * 0.1:
                score = 40.0

        return score

    def _calculate_price_action_clarity(self, c) -> float:
        """
        Score based on how clear the price action is
        """
        score = 0.0

        # 1. Body to range ratio (40 points)
        if hasattr(c, 'body_frac'):
            # Strong body = clearer direction
            if c.body_frac > 0.7:
                score += 40.0
            elif c.body_frac > 0.5:
                score += 30.0
            elif c.body_frac > 0.3:
                score += 20.0
            else:
                score += 10.0  # Doji/small body

        # 2. Wick analysis (30 points)
        upper_wick_ratio = (c.upper_wick or 0) / (c.range or 1)
        lower_wick_ratio = (c.lower_wick or 0) / (c.range or 1)

        if c.close > c.open:  # Bullish bar
            if lower_wick_ratio < 0.1:  # No lower wick
                score += 30.0  # Strong buying from lows
            elif lower_wick_ratio < 0.3:
                score += 20.0
            elif upper_wick_ratio > 0.5:  # Large upper wick
                score += 5.0  # Rejection at highs
            else:
                score += 15.0
        elif c.close < c.open:  # Bearish bar
            if upper_wick_ratio < 0.1:  # No upper wick
                score += 30.0  # Strong selling from highs
            elif upper_wick_ratio < 0.3:
                score += 20.0
            elif lower_wick_ratio > 0.5:  # Large lower wick
                score += 5.0  # Rejection at lows
            else:
                score += 15.0
        else:  # Doji
            score += 10.0

        # 3. Close location (30 points)
        close_location = (c.close - c.low) / (c.range or 1)
        if close_location > 0.9 or close_location < 0.1:
            score += 30.0  # Closed at extreme
        elif close_location > 0.7 or close_location < 0.3:
            score += 20.0  # Closed near extreme
        else:
            score += 10.0  # Closed mid-range

        return min(100.0, score)

    def _calculate_volume_quality(self, c, prev_candles: List["Candle"] = None) -> float:
        """
        Score based on volume characteristics
        """
        score = 50.0  # Base score

        # 1. Volume significance (Z-score)
        if hasattr(c, 'vol_z'):
            if abs(c.vol_z_session) > 2.0:
                score += 25.0  # Significant volume
            elif abs(c.vol_z_session) > 1.0:
                score += 15.0  # Above average
            elif abs(c.vol_z_session) < 0.5:
                score -= 10.0  # Below average

        # 2. Volume consistency
        if prev_candles and len(prev_candles) >= 3:
            recent_vols = [pc.volume for pc in prev_candles[-3:]]
            avg_recent = sum(recent_vols) / len(recent_vols)

            # Consistent volume is more reliable
            if c.volume > avg_recent * 0.8 and c.volume < avg_recent * 1.2:
                score += 15.0  # Consistent
            elif c.volume > avg_recent * 2:
                score += 10.0  # Spike (can be good or bad)
            elif c.volume < avg_recent * 0.5:
                score -= 15.0  # Unusually low

        # 3. Relative volume (if in session)
        if hasattr(c, 'vol_mean_session') and c.vol_mean_session > 0:
            relative_vol = c.volume / c.vol_mean_session
            if relative_vol > 1.5:
                score += 10.0  # Above session average

        return max(0, min(100, score))

    def _calculate_market_structure_score(self, c, prev_candles: List["Candle"] = None) -> float:
        """
        Score based on market structure context
        """
        if not prev_candles or len(prev_candles) < 8:
            return 50.0  # Neutral without context

        score = 50.0

        # 1. Trend alignment (30 points)
        trend = self._identify_trend(prev_candles[-8:] if len(prev_candles) >= 8 else prev_candles)

        if trend == 'up' and c.close > c.open:
            score += 30.0  # Delta aligned with trend
        elif trend == 'down' and c.close < c.open:
            score += 30.0  # Delta aligned with trend
        elif trend == 'range':
            score += 15.0  # Range-bound (moderate confidence)
        else:
            score -= 10.0  # Counter-trend

        # 2. Support/Resistance context (20 points)
        levels = self._identify_key_levels(prev_candles)
        at_support = abs(c.low - levels['support']) < c.atr * 0.3
        at_resistance = abs(c.high - levels['resistance']) < c.atr * 0.3

        if at_support or at_resistance:
            score += 20.0  # At key level (reactions expected)

        return min(100, score)

    def _calculate_session_score(self, c) -> float:
        """
        Score based on time and session factors
        """
        score = 50.0  # Base

        # 1. RTH vs ETH
        if hasattr(c, 'in_rth') and c.in_rth:
            score += 20.0  # RTH more reliable

        # 2. Time from session open 15min candles ONLY
        if hasattr(c, 'session_index'):
            if c.session_index < 3:
                score -= 10.0  # Early session less reliable
            elif 3 <= c.session_index < 12:
                score += 15.0  # Mid-session most reliable
            elif 12 <= c.session_index < 18:
                score += 5.0
            elif c.session_index >= 18:
                score += 10.0  # Late session positioning

        # 3. Day of week (optional)
        if hasattr(c, 'timestamp'):
            dow = c.timestamp.weekday()
            if dow in [1, 2, 3]:  # Tue, Wed, Thu
                score += 5.0  # Most liquid days
            elif dow == 4:  # Friday
                score -= 5.0  # Friday positioning
            elif dow == 0:  # Monday
                score -= 10.0  # Monday uncertainty

        return max(0, min(100, score))

    def _identify_trend(self, candles: List["Candle"]) -> str:
        """Simple trend identification"""
        if len(candles) < 3:
            return 'unknown'

        closes = [c.close for c in candles]
        slope = self._linreg_slope(closes)
        avg_range = sum(c.range for c in candles) / len(candles)

        # Normalize slope by average range
        normalized_slope = slope / (avg_range or 1)

        if normalized_slope > 0.02:
            return 'up'
        elif normalized_slope < -0.02:
            return 'down'
        else:
            return 'range'

    def get_trend_slope(self, candles: List["Candle"]) -> float:
        """Simple trend identification"""
        if len(candles) < 2:
            return 0

        closes = [c.close for c in candles]
        midpoints = [(c.high + c.low) / 2 for c in candles]
        slope = self._linreg_slope(closes)
        avg_range = sum(c.range for c in candles) / len(candles)

        # Normalize slope by average range
        normalized_slope = slope / (avg_range or 1)

        return normalized_slope

    def _identify_key_levels(self, candles: List["Candle"]) -> dict:
        """Identify basic support and resistance"""
        if not candles:
            return {'support': 0, 'resistance': 0}

        highs = [c.high for c in candles]
        lows = [c.low for c in candles]

        # Simple approach: recent swing highs/lows
        resistance = max(highs[-8:]) if len(highs) >= 8 else max(highs)
        support = min(lows[-8:]) if len(lows) >= 8 else min(lows)

        return {'support': support, 'resistance': resistance}

    def calculate_delta_confidence(self, c, prev_candles: List["Candle"] = None) -> float:
        """
        Calculate confidence score for delta estimation (0-100)
        Higher score = more reliable delta reading
        """
        confidence_components = []
        weights = {}

        # 1. DELTA AGREEMENT (30% weight)
        agreement_score = self._calculate_delta_agreement(c)
        confidence_components.append(agreement_score)
        weights['agreement'] = 0.30

        # 2. PRICE ACTION CLARITY (25% weight)
        clarity_score = self._calculate_price_action_clarity(c)
        confidence_components.append(clarity_score)
        weights['clarity'] = 0.25

        # 3. VOLUME QUALITY (20% weight)
        volume_score = self._calculate_volume_quality(c, prev_candles)
        confidence_components.append(volume_score)
        weights['volume'] = 0.20

        # 4. MARKET STRUCTURE (15% weight)
        structure_score = self._calculate_market_structure_score(c, prev_candles)
        confidence_components.append(structure_score)
        weights['structure'] = 0.15

        # 5. TIME/SESSION FACTORS (10% weight)
        session_score = self._calculate_session_score(c)
        confidence_components.append(session_score)
        weights['session'] = 0.10

        # Weighted average
        total_weight = sum(weights.values())
        weighted_score = sum(score * weights[key] / total_weight
                             for score, key in zip(confidence_components, weights.keys()))

        # Store component scores for debugging
        c.delta_confidence_components = {
            'agreement': agreement_score,
            'clarity': clarity_score,
            'volume': volume_score,
            'structure': structure_score,
            'session': session_score,
            'total': weighted_score
        }

        return weighted_score
    def analyze_order_flow_pattern(self,
                                   candles: List["Candle"],
                                   is_simulated: bool = False,
                                   ensure_enriched: str = "session",
                                   delta_type: str = "composite",
                                   min_confidence: float = 50.0) -> OrderFlowAnalysisResult:
        """
        Comprehensive order flow pattern analysis with confidence scoring.

        Args:
            candles: List of candles to analyze
            ensure_enriched: "none", "session", or "all" - controls enrichment strategy
            delta_type: "proxy", "vwap", or "composite" - which delta calculation to use
            min_confidence: Minimum confidence threshold for signals (0-100)

        Returns:
            OrderFlowAnalysisResult with pattern, psychology, signal, and confidence metrics
        """

        # ============== VALIDATION ==============
        if not candles or len(candles) < 3:
            return self._insufficient_data_result()

        # Validate required fields
        for c in candles[-3:]:
            if not all(hasattr(c, attr) for attr in ['open', 'high', 'low', 'close', 'volume']):
                return self._insufficient_data_result()

        # ============== ENRICHMENT ==============
        try:
            if is_simulated:
                # Determine enrichment strategy
                if ensure_enriched == "all":
                    self.enrich_all_sessions(candles)
                elif ensure_enriched == "session":
                    if not self._is_enriched(candles[-1]):
                        self._enrich_last_session(candles)
                # else "none" - assume caller already enriched

                # Ensure delta calculations are complete
                self._ensure_delta_calculations(candles, delta_type)

        except Exception as e:
            print(f"Enrichment error: {e}")
            return self._insufficient_data_result()

        # ============== CONFIDENCE SCORING ==============
        # Calculate confidence scores for recent candles
        lookback_for_confidence = min(6, len(candles))
        for i in range(len(candles) - lookback_for_confidence, len(candles)):
            if i > 0:
                prev = candles[:i]
                confidence = self.calculate_delta_confidence(candles[i], prev)
                candles[i].delta_confidence = confidence

        # Average confidence of last 3 candles
        recent = candles[-3:]
        avg_confidence = sum(getattr(c, 'delta_confidence', 50) for c in recent) / 3

        # If confidence is too low, return weak signal
        if avg_confidence < min_confidence:
            return self._low_confidence_result(avg_confidence)

        # ============== MOMENTUM CALCULATION ==============
        momentum_score = self.calculate_momentum_score(candles)
        candles[-1].momentum_score = momentum_score

        # ============== DELTA ANALYSIS ==============
        # Select delta field based on delta_type
        delta_field = self._get_delta_field(delta_type)

        # Calculate recent delta metrics
        cumdelta_recent = sum(getattr(c, delta_field, 0) for c in recent)
        avg_bp_recent = sum(getattr(c, 'buying_pressure', 0.5) for c in recent) / 3.0

        # Weighted delta by confidence
        weighted_delta_recent = sum(
            getattr(c, delta_field, 0) * getattr(c, 'delta_confidence', 50) / 100
            for c in recent
        )

        # Get session cumulative delta if available
        session_cumdelta = getattr(candles[-1], 'cum_delta_session', None) or \
                           getattr(candles[-1], 'cum_delta', 0)

        # ============== PATTERN DETECTION ==============
        micro = self.detect_microstructure_from_fields(candles)
        absorp = self.detect_absorption_from_fields(candles)
        diver = self.calculate_delta_divergence_from_fields(candles)

        # Additional advanced patterns
        volume_profile = self._analyze_volume_profile(candles)
        order_flow_imbalance = self._detect_order_flow_imbalance(candles, delta_field)

        # Store detector outputs on last candle
        last = candles[-1]
        last.micro_pattern = micro.get('pattern')
        last.micro_confidence = micro.get('confidence', 0)
        last.absorption_type = absorp.get('type')
        last.absorption_strength = absorp.get('strength', 0)
        last.divergence_type = diver.get('type')
        last.divergence_strength = diver.get('strength', 0)
        last.volume_profile = volume_profile
        last.order_flow_imbalance = order_flow_imbalance

        # Extract values for result
        micro_confidence = micro.get('confidence', 0)
        absorption_type = absorp.get('type', 'none')
        absorption_strength = absorp.get('strength', 0)
        divergence_type = diver.get('type', 'none')
        divergence_strength = diver.get('strength', 0)

        # ============== DECISION LOGIC WITH MOMENTUM ==============

        # 1. MICROSTRUCTURE PATTERNS (Highest Priority)
        if micro_confidence >= 80 and micro.get('pattern') != 'none':
            is_bullish = 'bull' in micro.get('pattern', '')

            # Check momentum alignment
            momentum_confirms = (is_bullish and momentum_score > 0.2) or \
                                (not is_bullish and momentum_score < -0.2)
            momentum_neutral = abs(momentum_score) < 0.1
            momentum_contradicts = (is_bullish and momentum_score < -0.2) or \
                                   (not is_bullish and momentum_score > 0.2)

            # Determine strength based on momentum and confidence
            if momentum_confirms and avg_confidence >= 70:
                strength = OrderFlowStrength.STRONG
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH
            elif momentum_neutral or avg_confidence >= 60:
                strength = OrderFlowStrength.MODERATE
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH
            elif momentum_contradicts:
                strength = OrderFlowStrength.WEAK
                # Potential reversal if strong contradiction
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

        # 2. ABSORPTION PATTERNS
        if absorption_type in ('buying_absorption', 'selling_absorption') and absorption_strength >= 60:
            is_buying = absorption_type == 'buying_absorption'

            # Absorption with opposing momentum = strong reversal signal
            momentum_opposes = (is_buying and momentum_score < -0.3) or \
                               (not is_buying and momentum_score > 0.3)

            if momentum_opposes and avg_confidence >= 65:
                # Strong reversal signal
                signal = OrderFlowSignal.REVERSAL_BULLISH if is_buying else OrderFlowSignal.REVERSAL_BEARISH
                strength = OrderFlowStrength.STRONG
                psychology = OrderFlowPsychology.ABSORPTION_BUYERS if is_buying else OrderFlowPsychology.ABSORPTION_SELLERS
            else:
                # Normal absorption
                signal = OrderFlowSignal.ABSORPTION_BULLISH if is_buying else OrderFlowSignal.ABSORPTION_BEARISH
                strength = self._determine_absorption_strength(absorption_strength, momentum_score, avg_confidence)
                psychology = OrderFlowPsychology.ABSORPTION_BUYERS if is_buying else OrderFlowPsychology.ABSORPTION_SELLERS

            # Check for failed absorption
            if order_flow_imbalance and order_flow_imbalance['type'] == 'extreme':
                if (is_buying and order_flow_imbalance['direction'] == 'sell') or \
                        (not is_buying and order_flow_imbalance['direction'] == 'buy'):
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

        # 3. DIVERGENCE PATTERNS
        if divergence_type in ('bullish_divergence', 'bearish_divergence') and divergence_strength >= 50:
            is_bullish = divergence_type == 'bullish_divergence'

            # Check if momentum is starting to turn
            momentum_turning = (is_bullish and momentum_score > -0.1) or \
                               (not is_bullish and momentum_score < 0.1)

            if momentum_turning and avg_confidence >= 65:
                signal = OrderFlowSignal.REVERSAL_BULLISH if is_bullish else OrderFlowSignal.REVERSAL_BEARISH
                strength = OrderFlowStrength.STRONG if divergence_strength >= 70 else OrderFlowStrength.MODERATE
            else:
                # Early divergence warning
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

        # 4. MOMENTUM-DOMINANT SIGNALS
        if abs(momentum_score) > 0.5 and avg_confidence >= 60:
            is_bullish = momentum_score > 0

            # Check delta alignment
            delta_aligned = (is_bullish and weighted_delta_recent > 0) or \
                            (not is_bullish and weighted_delta_recent < 0)

            if delta_aligned:
                signal = OrderFlowSignal.CONTINUATION_BULLISH if is_bullish else OrderFlowSignal.CONTINUATION_BEARISH
                strength = OrderFlowStrength.STRONG
            else:
                # Momentum without delta support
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

        # 5. DELTA-BASED REGIME (Fallback)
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

        # 6. NEUTRAL/RANGE-BOUND
        else:
            # Check for range characteristics
            if volume_profile and volume_profile.get('type') == 'balanced':
                signal = OrderFlowSignal.RANGE_BOUND
                psychology = OrderFlowPsychology.BALANCED
            elif abs(momentum_score) < 0.1 and abs(weighted_delta_recent) < candles[-1].volume * 0.1:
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

    # ============== HELPER METHODS ==============

    def _insufficient_data_result(self) -> OrderFlowAnalysisResult:
        """Return standard insufficient data result"""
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
        """Return result for low confidence scenarios"""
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

    def _ensure_delta_calculations(self, candles: List["Candle"], delta_type: str) -> None:
        """Ensure all delta variants are calculated"""
        for c in candles[-20:]:  # Only recent candles for efficiency
            self._enrich_delta_calculations(c)

    def _get_delta_field(self, delta_type: str) -> str:
        """Get the appropriate delta field name"""
        if delta_type == 'vwap':
            return 'vwap_delta'
        elif delta_type == 'proxy':
            return 'delta_proxy'
        else:  # composite
            return 'composite_delta'

    def _determine_absorption_strength(self, absorption_strength: int,
                                       momentum_score: float,
                                       confidence: float) -> OrderFlowStrength:
        """Determine absorption pattern strength"""
        # Base score from absorption strength
        score = absorption_strength

        # Boost for opposing momentum (reversal setup)
        if abs(momentum_score) > 0.3:
            score += 20

        # Boost for high confidence
        if confidence >= 70:
            score += 10

        if score >= 80:
            return OrderFlowStrength.STRONG
        elif score >= 60:
            return OrderFlowStrength.MODERATE
        else:
            return OrderFlowStrength.WEAK

    def _adjust_strength_by_confidence(self, base_strength: OrderFlowStrength,
                                       confidence: float) -> OrderFlowStrength:
        """Adjust signal strength based on confidence score"""
        if confidence >= 75:
            return base_strength  # No adjustment needed
        elif confidence >= 60:
            # Possible downgrade
            if base_strength == OrderFlowStrength.STRONG:
                return OrderFlowStrength.MODERATE
            return base_strength
        else:
            # Downgrade all signals
            if base_strength == OrderFlowStrength.STRONG:
                return OrderFlowStrength.MODERATE
            elif base_strength == OrderFlowStrength.MODERATE:
                return OrderFlowStrength.WEAK
            return OrderFlowStrength.WEAK

    def _analyze_volume_profile(self, candles: List["Candle"]) -> Dict:
        """Analyze volume distribution pattern"""
        if len(candles) < 10:
            return {'type': 'insufficient_data'}

        recent = candles[-10:]
        total_volume = sum(c.volume or 0 for c in recent)

        if total_volume == 0:
            return {'type': 'no_volume'}

        # Calculate volume-weighted average price
        vwap = sum(c.close * (c.volume or 0) for c in recent) / total_volume

        # Analyze where volume occurred
        above_vwap_vol = sum(c.volume or 0 for c in recent if c.close > vwap)
        below_vwap_vol = sum(c.volume or 0 for c in recent if c.close < vwap)

        ratio = above_vwap_vol / (below_vwap_vol or 1)

        if ratio > 1.5:
            return {'type': 'bullish', 'ratio': ratio, 'vwap': vwap}
        elif ratio < 0.67:
            return {'type': 'bearish', 'ratio': ratio, 'vwap': vwap}
        else:
            return {'type': 'balanced', 'ratio': ratio, 'vwap': vwap}

    def _detect_order_flow_imbalance(self, candles: List["Candle"], delta_field: str) -> Dict:
        """Detect significant order flow imbalances"""
        if len(candles) < 3:
            return None

        recent = candles[-3:]
        deltas = [getattr(c, delta_field, 0) for c in recent]
        volumes = [c.volume or 0 for c in recent]

        if sum(volumes) == 0:
            return None

        # Calculate imbalance
        total_delta = sum(deltas)
        total_volume = sum(volumes)
        imbalance_ratio = abs(total_delta) / total_volume if total_volume > 0 else 0

        if imbalance_ratio > 0.7:
            return {
                'type': 'extreme',
                'direction': 'buy' if total_delta > 0 else 'sell',
                'ratio': imbalance_ratio
            }
        elif imbalance_ratio > 0.4:
            return {
                'type': 'moderate',
                'direction': 'buy' if total_delta > 0 else 'sell',
                'ratio': imbalance_ratio
            }
        else:
            return {
                'type': 'balanced',
                'direction': 'neutral',
                'ratio': imbalance_ratio
            }

    def calculate_trade_score(self, candles: List["Candle"],
                              analysis_result: Optional[OrderFlowAnalysisResult] = None) -> TradeScore:
        """
        Calculate comprehensive trade scores using existing analysis

        Args:
            candles: List of enriched candles
            analysis_result: Optional pre-computed analysis result

        Returns:
            TradeScore with detailed scoring for long/short trades
        """
        # Run analysis if not provided
        if analysis_result is None:
            analysis_result = self.analyze_order_flow_pattern(candles, ensure_enriched="session")

        # Initialize component scores
        components = {}

        # 1. Score Microstructure Pattern
        micro_scores = self._score_microstructure_pattern(
            analysis_result.pattern,
            analysis_result.micro_confidence
        )
        components['microstructure'] = micro_scores

        # 2. Score Absorption
        absorption_scores = self._score_absorption_pattern(
            analysis_result.absorption_type,
            analysis_result.absorption_strength,
            candles
        )
        components['absorption'] = absorption_scores

        # 3. Score Divergence
        divergence_scores = self._score_divergence_pattern(
            analysis_result.divergence_type,
            analysis_result.divergence_strength,
            candles
        )
        components['divergence'] = divergence_scores

        # 4. Score Momentum
        momentum_scores = self._score_momentum_pattern(
            analysis_result.momentum_score,
            candles
        )
        components['momentum'] = momentum_scores

        # 5. Score Delta Regime
        delta_scores = self._score_delta_regime(candles)
        components['delta_regime'] = delta_scores

        # 6. Score Volume Profile
        volume_scores = self._score_volume_profile_pattern(candles)
        components['volume_profile'] = volume_scores

        # 7. Score Market Structure
        structure_scores = self._score_market_structure(candles)
        components['market_structure'] = structure_scores

        # Calculate weighted composite scores
        weights = {
            'microstructure': 0.25,
            'absorption': 0.20,
            'divergence': 0.15,
            'momentum': 0.20,
            'delta_regime': 0.10,
            'volume_profile': 0.05,
            'market_structure': 0.05
        }

        long_score = sum(components[key]['long'] * weights[key] for key in weights)
        short_score = sum(components[key]['short'] * weights[key] for key in weights)

        # Apply confluence bonus
        confluence_mult = self._calculate_confluence_multiplier(components)
        long_score *= confluence_mult['long']
        short_score *= confluence_mult['short']

        # Apply session and volatility adjustments
        session_adj = self._calculate_session_adjustment(candles)
        volatility_adj = self._calculate_volatility_adjustment(candles)

        long_score *= session_adj * volatility_adj
        short_score *= session_adj * volatility_adj

        # Calculate confidence
        confidence = self._calculate_trade_confidence(
            analysis_result.delta_confidence,
            long_score,
            short_score,
            components
        )

        # Determine signal strength and direction
        net_score = long_score - short_score
        signal_strength, primary_direction = self._determine_signal_strength(
            long_score, short_score, confidence
        )

        # Calculate risk metrics
        risk_metrics = self._calculate_risk_metrics_for_trade(candles, primary_direction)

        # Determine position sizing
        position_size = self._determine_position_size(confidence, signal_strength, risk_metrics)

        # Generate entry/exit strategies
        entry_strategy = self._generate_entry_strategy(
            analysis_result, primary_direction, candles
        )
        stop_strategy = self._generate_stop_strategy(
            primary_direction, candles, risk_metrics
        )
        target_strategy = self._generate_target_strategy(
            primary_direction, candles, risk_metrics
        )

        # Determine entry quality
        quality_score, entry_quality = self._assess_entry_quality(
            signal_strength, confidence, risk_metrics['risk_reward']
        )
        sig_strength = SignalStrength.NO_SIGNAL
        if signal_strength == "strong":
            sig_strength = SignalStrength.STRONG
        elif signal_strength == "weak":
            sig_strength = SignalStrength.WEAK
        elif signal_strength == "moderate":
            sig_strength = SignalStrength.MODERATE

        return TradeScore(
            entry_quality_score=quality_score,
            long_score=min(100, max(0, long_score)),
            short_score=min(100, max(0, short_score)),
            net_score=min(100, max(-100, net_score)),
            confidence=confidence,
            components=components,
            signal_strength=sig_strength,
            entry_quality=entry_quality,
            risk_reward=risk_metrics['risk_reward'],
            primary_direction=primary_direction,
            position_size=position_size,
            entry_strategy=entry_strategy,
            stop_strategy=stop_strategy,
            target_strategy=target_strategy
        )

    def _score_microstructure_pattern(self, pattern: str, confidence: int) -> Dict[str, float]:
        """Score microstructure patterns for long/short bias"""
        conf_factor = confidence / 100.0

        if 'microstructure_bullish' in pattern:
            return {'long': 85 * conf_factor, 'short': 10}
        elif 'microstructure_bearish' in pattern:
            return {'long': 10, 'short': 85 * conf_factor}
        else:
            return {'long': 30, 'short': 30}

    def _score_absorption_pattern(self, absorption_type: str, strength: int,
                                  candles: List["Candle"]) -> Dict[str, float]:
        """Score absorption patterns with volume context"""
        strength_factor = strength / 100.0

        if absorption_type == 'buying_absorption':
            # Check if volume is expanding
            vol_expanding = self._is_volume_expanding(candles)
            base_score = 75 if vol_expanding else 65
            return {'long': base_score * strength_factor, 'short': 15}
        elif absorption_type == 'selling_absorption':
            vol_expanding = self._is_volume_expanding(candles)
            base_score = 75 if vol_expanding else 65
            return {'long': 15, 'short': base_score * strength_factor}
        elif absorption_type == 'neutral_absorption':
            return {'long': 35 * strength_factor, 'short': 35 * strength_factor}
        else:
            return {'long': 25, 'short': 25}

    def _score_divergence_pattern(self, divergence_type: str, strength: int,
                                  candles: List["Candle"]) -> Dict[str, float]:
        """Score divergence patterns with confirmation check"""
        strength_factor = strength / 100.0

        if divergence_type == 'bullish_divergence':
            # Check if price is starting to confirm
            confirming = self._is_price_confirming(candles, 'bullish')
            base_score = 70 if confirming else 55
            return {'long': base_score * strength_factor, 'short': 20}
        elif divergence_type == 'bearish_divergence':
            confirming = self._is_price_confirming(candles, 'bearish')
            base_score = 70 if confirming else 55
            return {'long': 20, 'short': base_score * strength_factor}
        else:
            return {'long': 30, 'short': 30}

    def _score_momentum_pattern(self, momentum_score: float, candles: List["Candle"]) -> Dict[str, float]:
        """Score based on momentum with acceleration check"""
        abs_momentum = abs(momentum_score)

        # Check momentum acceleration
        acceleration = self._calculate_momentum_acceleration(candles)

        if momentum_score > 0:
            base = min(80, abs_momentum * 100)
            if acceleration > 0:  # Accelerating
                base *= 1.2
            return {'long': min(95, base), 'short': max(5, 30 - base * 0.3)}
        elif momentum_score < 0:
            base = min(80, abs_momentum * 100)
            if acceleration < 0:  # Accelerating
                base *= 1.2
            return {'long': max(5, 30 - base * 0.3), 'short': min(95, base)}
        else:
            return {'long': 40, 'short': 40}

    def _score_delta_regime(self, candles: List["Candle"]) -> Dict[str, float]:
        """Score based on cumulative delta regime"""
        if len(candles) < 6:
            return {'long': 30, 'short': 30}

        last = candles[-1]
        cum_delta = getattr(last, 'cum_delta_session', None) or getattr(last, 'cum_delta', 0)

        # Normalize by volume
        norm_delta = (cum_delta or 0.0) / (last.volume or 1) if last.volume else 0

        # Check delta trend
        delta_trend = self._calculate_delta_trend(candles[-6:] if len(candles) >= 6 else candles)

        if (cum_delta or 0) > 0:
            base = min(60, abs(norm_delta) * 30)
            if delta_trend > 0:  # Strengthening
                base *= 1.3
            return {'long': min(75, base), 'short': 15}
        elif (cum_delta or 0) > 0:
            base = min(60, abs(norm_delta) * 30)
            if delta_trend < 0:  # Strengthening
                base *= 1.3
            return {'long': 15, 'short': min(75, base)}
        else:
            return {'long': 35, 'short': 35}

    def _score_volume_profile_pattern(self, candles: List["Candle"]) -> Dict[str, float]:
        """Score based on volume distribution"""
        profile = self._analyze_volume_profile(candles)

        if not profile:
            return {'long': 30, 'short': 30}

        if profile.get('type') == 'bullish':
            ratio = profile.get('ratio', 1.0)
            score = min(60, ratio * 25)
            return {'long': score, 'short': 20}
        elif profile.get('type') == 'bearish':
            ratio = 1 / profile.get('ratio', 1.0) if profile.get('ratio', 1.0) > 0 else 1
            score = min(60, ratio * 25)
            return {'long': 20, 'short': score}
        else:
            return {'long': 35, 'short': 35}

    def _score_market_structure(self, candles: List["Candle"]) -> Dict[str, float]:
        """Score based on market structure and trend"""
        if len(candles) < 10:
            return {'long': 30, 'short': 30}

        # Identify trend
        trend = self._identify_trend(candles)

        # Check key levels
        at_support = self._is_at_support(candles)
        at_resistance = self._is_at_resistance(candles)

        if trend == 'up':
            base_long = 55
            base_short = 25
            if at_support:
                base_long += 10  # Buying opportunity
            elif at_resistance:
                base_short += 10  # Potential reversal
        elif trend == 'down':
            base_long = 25
            base_short = 55
            if at_resistance:
                base_short += 10  # Selling opportunity
            elif at_support:
                base_long += 10  # Potential reversal
        else:  # Range
            base_long = 40
            base_short = 40
            if at_support:
                base_long += 15
            elif at_resistance:
                base_short += 15

        return {'long': base_long, 'short': base_short}

    def _calculate_confluence_multiplier(self, components: Dict) -> Dict[str, float]:
        """Calculate multiplier based on signal confluence"""
        # Count strong signals (>60 score)
        strong_long = sum(1 for comp in components.values() if comp['long'] > 60)
        strong_short = sum(1 for comp in components.values() if comp['short'] > 60)

        # Count opposing signals
        opposing_long = sum(1 for comp in components.values() if comp['short'] > comp['long'] + 20)
        opposing_short = sum(1 for comp in components.values() if comp['long'] > comp['short'] + 20)

        # Calculate multipliers
        long_mult = 1.0
        short_mult = 1.0

        # Boost for confluence
        if strong_long >= 4:
            long_mult = 1.15
        elif strong_long >= 3:
            long_mult = 1.08

        if strong_short >= 4:
            short_mult = 1.15
        elif strong_short >= 3:
            short_mult = 1.08

        # Penalty for opposing signals
        if opposing_long >= 2:
            long_mult *= 0.85
        if opposing_short >= 2:
            short_mult *= 0.85

        return {'long': long_mult, 'short': short_mult}

    def _calculate_session_adjustment(self, candles: List["Candle"]) -> float:
        """Adjust scores based on session timing"""
        if not candles:
            return 1.0

        last = candles[-1]

        # Check if in RTH
        if hasattr(last, 'in_rth') and not last.in_rth:
            return 0.75  # Reduce confidence in ETH

        # Check session position
        if hasattr(last, 'session_index'):
            if last.session_index < 3:
                return 0.85  # Early session
            elif 14 <= last.session_index <= 18:
                return 0.8
            elif last.session_index > 18:
                return 0.90  # Late session

        return 1.0

    def _calculate_volatility_adjustment(self, candles: List["Candle"]) -> float:
        """Adjust scores based on volatility"""
        if len(candles) < 6:
            return 1.0

        last = candles[-1]

        if hasattr(last, 'range_vs_atr') and last.range_vs_atr is not None:
            if last.range_vs_atr > 2.0:
                return 0.75  # Very high volatility
            elif last.range_vs_atr < 0.5:
                return 0.85  # Very low volatility

        return 1.0

    def _calculate_trade_confidence(self, delta_confidence: float, long_score: float,
                                    short_score: float, components: Dict) -> float:
        """Calculate overall trade confidence"""
        base_confidence = delta_confidence

        # Boost for clear direction
        score_diff = abs(long_score - short_score)
        if score_diff > 40:
            confidence_boost = 15
        elif score_diff > 25:
            confidence_boost = 8
        elif score_diff > 15:
            confidence_boost = 3
        else:
            confidence_boost = -10

        # Check component agreement
        agreeing = sum(1 for comp in components.values()
                       if (long_score > short_score and comp['long'] > comp['short']) or
                       (short_score > long_score and comp['short'] > comp['long']))

        if agreeing >= 6:
            confidence_boost += 10
        elif agreeing >= 4:
            confidence_boost += 5

        return min(100, max(0, base_confidence + confidence_boost))

    def _determine_signal_strength(self, long_score: float, short_score: float,
                                   confidence: float) -> Tuple[str, str]:
        """Determine signal strength and primary direction"""
        diff = abs(long_score - short_score)

        if diff < 10 or confidence < 40:
            return "no_signal", "neutral"

        primary_direction = "long" if long_score > short_score else "short"

        if diff > 35 and confidence >= 70:
            strength = "strong"
        elif diff > 20 and confidence >= 50:
            strength = "moderate"
        else:
            strength = "weak"

        return strength, primary_direction

    def _calculate_risk_metrics_for_trade(self, candles: List["Candle"],
                                          direction: str,  rr_steps: Tuple[float, ...] = (1.75, 2.0, 2.5)) -> Dict:
        """Calculate risk metrics for the trade"""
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
            stop_distance = atr * 1.5

        stop_atr = stop_distance / atr if atr > 0 else 1.5

        # Dynamic target based on momentum
        if hasattr(last, 'momentum_score'):
            if abs(last.momentum_score) > 0.75:
                target_multiplier = 2.5
            elif abs(last.momentum_score) > 0.5:
                target_multiplier = 2.0
            else:
                target_multiplier = 1.75
        else:
            target_multiplier = 2.0

        target_atr = stop_atr * target_multiplier

        return {
            'risk_reward': target_multiplier,
            'stop_atr': round(stop_atr, 2),
            'target_atr': round(target_atr, 2)
        }

    def _determine_position_size(self, confidence: float, signal_strength: str,
                                 risk_metrics: Dict) -> str:
        """Determine recommended position size"""
        if signal_strength == "no_signal":
            return "none"

        if signal_strength == "strong" and confidence >= 70:
            if risk_metrics['risk_reward'] >= 2:
                return "full"
            else:
                return "half"
        elif signal_strength == "moderate" and confidence >= 51:
            return "half"
        elif signal_strength == "weak" or confidence < 50:
            return "quarter"
        else:
            return "quarter"

    def _generate_entry_strategy(self, analysis_result: OrderFlowAnalysisResult,
                                 direction: str, candles: List["Candle"]) -> str:
        """Generate specific entry strategy"""
        if direction == "neutral":
            return "No entry - wait for clearer signal"

        last = candles[-1]

        # Based on pattern type
        if 'reversal' in analysis_result.signal:
            return f"Wait for confirmation candle in {direction} direction"
        elif 'absorption' in analysis_result.pattern:
            if direction == "long":
                return f"Enter on break above {last.high:.2f}"
            else:
                return f"Enter on break below {last.low:.2f}"
        elif analysis_result.micro_confidence >= 80:
            return f"Enter at market or limit near {last.close:.2f}"
        else:
            if direction == "long":
                support = min(c.low for c in candles[-3:])
                return f"Enter on pullback to support near {support:.2f}"
            else:
                resistance = max(c.high for c in candles[-3:])
                return f"Enter on pullback to resistance near {resistance:.2f}"

    def _generate_stop_strategy(self, direction: str, candles: List["Candle"],
                                risk_metrics: Dict) -> str:
        """Generate stop loss strategy"""
        if direction == "neutral":
            return "N/A"

        last = candles[-1]
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)

        if direction == "long":
            recent_low = min(c.low for c in candles[-3:])
            stop_price = recent_low - (atr * 0.2)
            return f"Initial stop at {stop_price:.2f} ({risk_metrics['stop_atr']:.1f} ATR)"
        else:
            recent_high = max(c.high for c in candles[-3:])
            stop_price = recent_high + (atr * 0.2)
            return f"Initial stop at {stop_price:.2f} ({risk_metrics['stop_atr']:.1f} ATR)"

    def _generate_target_strategy(self, direction: str, candles: List["Candle"],
                                  risk_metrics: Dict) -> str:
        """Generate target strategy"""
        if direction == "neutral":
            return "N/A"

        last = candles[-1]
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)

        target_distance = atr * risk_metrics['target_atr']

        if direction == "long":
            target1 = last.close + (target_distance * 0.5)
            target2 = last.close + target_distance
            return f"T1: {target1:.2f}, T2: {target2:.2f} ({risk_metrics['target_atr']:.1f} ATR)"
        else:
            target1 = last.close - (target_distance * 0.5)
            target2 = last.close - target_distance
            return f"T1: {target1:.2f}, T2: {target2:.2f} ({risk_metrics['target_atr']:.1f} ATR)"

    def _assess_entry_quality(self, signal_strength: str, confidence: float,
                              risk_reward: float) :
        """Assess overall entry quality"""
        score = 0
        if signal_strength == "no_signal":
            return score, EntryQuality.POOR



        # Signal strength scoring
        if signal_strength == "strong":
            score += 40
        elif signal_strength == "moderate":
            score += 25
        else:
            score += 10

        # Confidence scoring
        if confidence >= 70:
            score += 30
        elif confidence >= 60:
            score += 25
        elif confidence >= 50:
            score += 20
        else:
            score += 10

        # Risk/reward scoring
        if risk_reward >= 2.5:
            score += 30
        elif risk_reward >= 2:
            score += 25
        elif risk_reward >= 1.75:
            score += 20
        else:
            score += 10

        if score >= 80:
            return score, EntryQuality.EXCELLENT
        elif score >= 60:
            return score, EntryQuality.GOOD
        elif score >= 40:
            return score, EntryQuality.FAIR
        else:
            return score, EntryQuality.POOR

    # Helper methods (add to OrderFlowAnalyzer class)
    def _is_volume_expanding(self, candles: List["Candle"], window: int = 3) -> bool:
        """Check if volume is expanding"""
        if len(candles) < window:
            return False
        recent = candles[-window:]
        volumes = [c.volume or 0 for c in recent]
        return self._linreg_slope(volumes) > 0

    def _is_price_confirming(self, candles: List["Candle"], direction: str) -> bool:
        """Check if price is confirming the signal"""
        if len(candles) < 2:
            return False
        if direction == 'bullish':
            return candles[-1].close > candles[-2].close
        else:
            return candles[-1].close < candles[-2].close

    def _calculate_momentum_acceleration(self, candles: List["Candle"]) -> float:
        """Calculate momentum acceleration"""
        if len(candles) < 6:
            return 0.0

        # Compare recent momentum to earlier momentum
        recent = self.calculate_momentum_score(candles[-3:])
        earlier = self.calculate_momentum_score(candles[-6:-3])

        return recent - earlier

    def _calculate_delta_trend(self, candles: List["Candle"]) -> float:
        """Calculate trend in delta"""
        if len(candles) < 3:
            return 0.0

        deltas = []
        for c in candles:
            delta = getattr(c, 'composite_delta', None) or \
                    getattr(c, 'delta_proxy', 0)
            deltas.append(delta)

        return self._linreg_slope(deltas)

    def _is_at_support(self, candles: List["Candle"]) -> bool:
        """Check if price is at support"""
        if len(candles) < 8:
            return False

        last = candles[-1]
        recent_lows = [c.low for c in candles[-8:-1]]
        support = min(recent_lows)

        # Check if close to support (within 0.5 ATR)
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        return abs(last.low - support) < atr * 0.5

    def _is_at_resistance(self, candles: List["Candle"]) -> bool:
        """Check if price is at resistance"""
        if len(candles) < 8:
            return False

        last = candles[-1]
        recent_highs = [c.high for c in candles[-8:-1]]
        resistance = max(recent_highs)

        # Check if close to resistance (within 0.5 ATR)
        atr = getattr(last, 'atr', None) or self._calculate_simple_atr(candles)
        return abs(last.high - resistance) < atr * 0.5

    def _calculate_simple_atr(self, candles: List["Candle"], period: int = 6) -> float:
        """Calculate simple ATR if not available"""
        if len(candles) < 2:
            return 0.0

        true_ranges = []
        for i in range(1, min(len(candles), period + 1)):
            high = candles[i].high
            low = candles[i].low
            prev_close = candles[i - 1].close

            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            true_ranges.append(tr)

        return sum(true_ranges) / len(true_ranges) if true_ranges else 0.0
