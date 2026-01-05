from dataclasses import dataclass, asdict
from enum import Enum, auto
from typing import Optional, List, Dict


class BiasDirection(Enum):
    BULLISH = auto()
    BEARISH = auto()
    NEUTRAL = auto()


class DayStructure(Enum):
    TREND = auto()            # Trend / directional bias
    BALANCED = auto()         # Normal / balanced / rotational
    REVERSION = auto()        # Explicit mean-reversion / fade bias
    UNKNOWN = auto()


class StrategyMode(Enum):
    TREND_BREAKOUT = auto()   # ORB / IB break / continuation
    PULLBACK = auto()         # Pullback-to-structure entries
    MEAN_REVERSION = auto()   # Fade extremes back into value
    RANGE_FADE = auto()       # Fade VAH/VAL, yesterday H/L, etc.
    MIXED = auto()            # No strong regime


@dataclass
class DailyProfileContext:
    """
    Inputs to the daily bias classifier.
    Designed to work with your existing DailyStats / session profile.

    All prices are previous session unless otherwise stated.
    """
    symbol: str

    prev_close: float
    prev_high: float
    prev_low: float
    prev_poc: float

    # Optional value area (if you have it)
    prev_vah: Optional[float] = None
    prev_val: Optional[float] = None

    # Optional ATR for normalization (daily ATR)
    prev_atr: Optional[float] = None

    # Today / overnight context (optional, for later extension)
    today_open: Optional[float] = None
    overnight_high: Optional[float] = None
    overnight_low: Optional[float] = None

    # You can stash raw extras here (session type, profile shape, etc.)
    extras: Optional[Dict[str, float]] = None


@dataclass
class DailyBiasResult:
    symbol: str

    bias: BiasDirection
    bias_strength: float      # 0.0–1.0
    day_structure: DayStructure
    strategy_mode: StrategyMode

    # Normalized features (good for logs / ML later)
    features: Dict[str, float]

    # Human-readable reasons
    reasons: List[str]

    def to_dict(self) -> Dict:
        d = asdict(self)
        # Convert Enums to their names for logging/JSON
        d["bias"] = self.bias.name
        d["day_structure"] = self.day_structure.name
        d["strategy_mode"] = self.strategy_mode.name
        return d

class DailyBiasClassifier:
    """
    Volume-profile-aware daily bias classifier.

    The goal is NOT perfection but:
    - Stable, explainable bias & regime for pre-trade filters.
    - Lightweight, with explicit 'reasons' for logs.
    """

    def __init__(
        self,
        atr_weak: float = 0.2,
        atr_strong: float = 0.5,
        range_edge_pct: float = 0.1,
        poc_neutral_pct_of_range: float = 0.05,
    ):
        """
        atr_weak:     |PDC - POC|/ATR < atr_weak  → weak directional bias
        atr_strong:   |PDC - POC|/ATR > atr_strong → strong directional bias
        range_edge_pct:  fraction of range near H/L considered 'extreme' (e.g. 0.1 = 10%)
        poc_neutral_pct_of_range:  distance from POC considered 'inside value/neutral'
        """
        self.atr_weak = atr_weak
        self.atr_strong = atr_strong
        self.range_edge_pct = range_edge_pct
        self.poc_neutral_pct_of_range = poc_neutral_pct_of_range

    # ---------- Public API ----------

    def classify(self, ctx: DailyProfileContext) -> DailyBiasResult:
        features: Dict[str, float] = {}
        reasons: List[str] = []

        # --- Basic sanity checks ---
        price_range = max(ctx.prev_high - ctx.prev_low, 1e-6)
        features["prev_range"] = price_range

        # Normalized position of close in prior range: 0 = low, 1 = high
        norm_close_in_range = (ctx.prev_close - ctx.prev_low) / price_range
        features["norm_close_in_range"] = norm_close_in_range

        # Distance from POC in raw & normalized terms
        dist_from_poc = ctx.prev_close - ctx.prev_poc
        features["dist_from_poc"] = dist_from_poc

        atr = ctx.prev_atr if ctx.prev_atr and ctx.prev_atr > 0 else None
        if atr:
            dist_poc_atr = abs(dist_from_poc) / atr
        else:
            dist_poc_atr = abs(dist_from_poc) / price_range  # fallback
        features["dist_from_poc_norm"] = dist_poc_atr

        # Distance from value area, if available
        if ctx.prev_vah is not None and ctx.prev_val is not None:
            features["prev_vah"] = ctx.prev_vah
            features["prev_val"] = ctx.prev_val

        # ---------- 1. Bias direction & raw score ----------

        bias_score = 0.0  # positive → bullish, negative → bearish

        # 1) Close vs POC
        if ctx.prev_close > ctx.prev_poc:
            bias_score += 0.4
            reasons.append("Previous close above prior POC → bullish bias component")
        elif ctx.prev_close < ctx.prev_poc:
            bias_score -= 0.4
            reasons.append("Previous close below prior POC → bearish bias component")
        else:
            reasons.append("Previous close at POC → neutral POC component")

        # 2) Close position in range (near high/low)
        edge = self.range_edge_pct
        if norm_close_in_range >= 1.0 - edge:
            bias_score += 0.4
            reasons.append("Previous close near prior high → bullish continuation tendency")
        elif norm_close_in_range <= edge:
            bias_score -= 0.4
            reasons.append("Previous close near prior low → bearish continuation tendency")
        else:
            reasons.append("Previous close in mid-range → weaker trend conviction")

        # 3) Value area, if available
        if ctx.prev_vah is not None and ctx.prev_val is not None:
            if ctx.prev_close > ctx.prev_vah:
                bias_score += 0.4
                reasons.append("Previous close above VAH → strong bullish control")
            elif ctx.prev_close < ctx.prev_val:
                bias_score -= 0.4
                reasons.append("Previous close below VAL → strong bearish control")
            else:
                reasons.append("Previous close inside value area → balanced component")

        # Clamp and interpret
        bias_strength = min(1.0, abs(bias_score))
        if bias_score > 0.1:
            bias_dir = BiasDirection.BULLISH
        elif bias_score < -0.1:
            bias_dir = BiasDirection.BEARISH
        else:
            bias_dir = BiasDirection.NEUTRAL
            reasons.append("Overall bias score near zero → neutral directional bias")

        features["bias_score_raw"] = bias_score
        features["bias_strength"] = bias_strength

        # ---------- 2. Day structure: Trend / Balanced / Reversion ----------

        day_structure = DayStructure.UNKNOWN

        # Heuristic 1: strong distance from POC → trend potential
        strong_bias_from_poc = dist_poc_atr > self.atr_strong
        weak_bias_from_poc = dist_poc_atr < self.atr_weak

        if bias_strength > 0.6 and strong_bias_from_poc:
            day_structure = DayStructure.TREND
            reasons.append(
                f"Close far from POC (normalized distance {dist_poc_atr:.2f}) with strong bias → trend day potential"
            )
        elif bias_strength < 0.3 and weak_bias_from_poc:
            # Balanced / rotational expectation
            day_structure = DayStructure.BALANCED
            reasons.append(
                f"Close near POC (normalized distance {dist_poc_atr:.2f}) with weak bias → balanced/rotational day"
            )
        else:
            # Use value area to refine if available
            if ctx.prev_vah is not None and ctx.prev_val is not None:
                if ctx.prev_val <= ctx.prev_close <= ctx.prev_vah:
                    # Inside value, moderate bias → mean reversion
                    if bias_strength < 0.5:
                        day_structure = DayStructure.REVERSION
                        reasons.append(
                            "Previous close inside value with moderate/weak bias → mean-reversion tendency"
                        )
                    else:
                        day_structure = DayStructure.BALANCED
                        reasons.append(
                            "Previous close inside value but with directional tilt → balanced with directional bias"
                        )
                else:
                    # Outside value but not extreme → directional/transition
                    day_structure = DayStructure.TREND
                    reasons.append(
                        "Previous close outside value area with non-trivial bias → directional/transition day"
                    )
            else:
                # No VA, fallback logic
                if bias_strength > 0.5:
                    day_structure = DayStructure.TREND
                    reasons.append("Strong bias without VA info → treat as trend/directional environment")
                else:
                    day_structure = DayStructure.BALANCED
                    reasons.append("Moderate/weak bias without VA info → treat as balanced environment")

        # ---------- 3. Strategy recommendation ----------

        strategy_mode = self._choose_strategy_mode(
            bias_dir=bias_dir,
            bias_strength=bias_strength,
            day_structure=day_structure,
            norm_close_in_range=norm_close_in_range,
            ctx=ctx,
            reasons=reasons,
        )

        return DailyBiasResult(
            symbol=ctx.symbol,
            bias=bias_dir,
            bias_strength=bias_strength,
            day_structure=day_structure,
            strategy_mode=strategy_mode,
            features=features,
            reasons=reasons,
        )

    # ---------- Internal helpers ----------

    def _choose_strategy_mode(
        self,
        bias_dir: BiasDirection,
        bias_strength: float,
        day_structure: DayStructure,
        norm_close_in_range: float,
        ctx: DailyProfileContext,
        reasons: List[str],
    ) -> StrategyMode:

        # Trend regime
        if day_structure == DayStructure.TREND:
            if bias_strength > 0.7:
                reasons.append("Strong trend bias → favor trend breakout strategies (IB/VWAP breaks)")
                return StrategyMode.TREND_BREAKOUT
            else:
                reasons.append("Trend environment with moderate bias → favor pullbacks to structure")
                return StrategyMode.PULLBACK

        # Reversion regime
        if day_structure == DayStructure.REVERSION:
            reasons.append("Reversion regime → favor fading extremes back into value/POC")
            return StrategyMode.MEAN_REVERSION

        # Balanced regime
        if day_structure == DayStructure.BALANCED:
            # Mid-range + weak bias = ideal for range fades
            if 0.3 <= norm_close_in_range <= 0.7 and bias_strength < 0.4:
                reasons.append("Balanced, mid-range, weak bias → favor range fades (VAH/VAL, prior H/L)")
                return StrategyMode.RANGE_FADE
            else:
                reasons.append("Balanced but with some directional tilt → mixed regime")
                return StrategyMode.MIXED

        # Fallback
        reasons.append("Unknown or ambiguous regime → mixed strategy mode")
        return StrategyMode.MIXED
