# profile_analyzer.py
#
# Extracted from gpt_trade_context_classifier_v9.py
#
# ProfileAnalyzer encapsulates all profile/auction-based analysis:
# - Regime classification from daily sessions (TREND_UP, TREND_DOWN, BALANCED, DWD)
# - Value band determination (BELOW_VALUE_AREA, INSIDE_VALUE_AREA, ABOVE_VALUE_AREA)
# - Profile-based side constraints
# - Hard structural gates
#
# This module can be used independently for profile analysis without
# the full trade context classification logic.

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, List, Optional, Tuple

from database.models import DailyStats, TradeSide, IntradayBias
from trading.composite_profile_bias import CompositeProfile
from trading.market_cycle_regime import DailyTrend, GapType

if TYPE_CHECKING:
    # Avoid circular imports - these are only needed for type hints
    from trading.gpt_trade_context_classifier_v9 import Quadrant4, TrendBias


# =========================
# Enums
# =========================

class ProfileRegime(Enum):
    """Profile regime classification based on multi-day value area analysis."""
    TREND_UP = auto()
    TREND_DOWN = auto()
    BALANCED = auto()
    DWD = auto()  # Dwindling / Decreasing Width Days
    UNKNOWN = auto()


class ValueBand(Enum):
    """Price position relative to value area."""
    BELOW_VALUE_AREA = auto()
    INSIDE_VALUE_AREA = auto()
    ABOVE_VALUE_AREA = auto()
    UNKNOWN = auto()


# =========================
# Configuration
# =========================

@dataclass
class RegimeThresholds:
    """Configurable thresholds for regime classification."""
    balanced_max_drift_pct: float = 0.2
    trend_min_drift_pct: float = 0.4
    dwd_width_ratio: float = 0.6
    min_value_shift_pct: float = 0.1
    max_trend_overlap_ratio: float = 0.3
    min_balance_overlap_ratio: float = 0.6
    strong_trend_score: int = 3
    min_days_for_dwd: int = 3


# =========================
# Dataclasses
# =========================

@dataclass
class ProfileContext:
    """Complete profile context for an entry point."""
    regime: ProfileRegime
    prior_band: ValueBand
    composite_band: ValueBand
    poc_drift_pct: Optional[float]


# =========================
# ProfileAnalyzer
# =========================

class ProfileAnalyzer:
    """
    Encapsulates all profile/auction-based analysis.

    Responsibilities:
    - Regime classification from daily sessions
    - Value band determination
    - Profile-based side constraints
    - Hard structural gates

    This class can be used independently for profile analysis
    or as a component within TradeContextAnalyzer.
    """

    def __init__(self, thresholds: Optional[RegimeThresholds] = None):
        self.thresholds = thresholds or RegimeThresholds()

    # -------------------------
    # Public API
    # -------------------------

    def build_context(
        self,
        entry_price: float,
        prev_list_of_daily_stats: List[DailyStats],
        comp2: Optional[CompositeProfile] = None,
        comp4: Optional[CompositeProfile] = None,
    ) -> ProfileContext:
        """
        Build complete profile context for an entry.

        Args:
            entry_price: Current entry price
            prev_list_of_daily_stats: List of daily stats, D-1 first (newest first)
            comp2: 2-day composite profile (optional)
            comp4: 4-day composite profile (optional)

        Returns:
            ProfileContext with regime, prior_band, composite_band, and poc_drift_pct
        """
        if not prev_list_of_daily_stats:
            return ProfileContext(
                regime=ProfileRegime.UNKNOWN,
                prior_band=ValueBand.UNKNOWN,
                composite_band=ValueBand.UNKNOWN,
                poc_drift_pct=None,
            )

        prev_daily = prev_list_of_daily_stats[0]
        regime, poc_drift_pct = self.infer_regime(prev_list_of_daily_stats)

        prior_val = getattr(prev_daily, "session_low", None)
        prior_vah = getattr(prev_daily, "session_high", None)
        prior_band = self.get_value_band(entry_price, prior_val, prior_vah)

        if comp4 is not None:
            composite_band = self.get_value_band(entry_price, comp4.val, comp4.vah)
        else:
            composite_band = ValueBand.UNKNOWN

        return ProfileContext(
            regime=regime,
            prior_band=prior_band,
            composite_band=composite_band,
            poc_drift_pct=poc_drift_pct,
        )

    def infer_regime(
        self,
        prev_list_of_daily_stats: List[DailyStats],
    ) -> Tuple[ProfileRegime, Optional[float]]:
        """
        Infer profile regime from daily sessions.

        Analyzes POC drift, value area overlap, and close positions
        across multiple days to determine market regime.

        Args:
            prev_list_of_daily_stats: List of daily stats, newest first

        Returns:
            Tuple of (regime, poc_drift_pct_last)
        """
        if len(prev_list_of_daily_stats) < 2:
            return ProfileRegime.UNKNOWN, None

        max_days = min(4, len(prev_list_of_daily_stats))
        recent_days_newest_first = prev_list_of_daily_stats[:max_days]
        days = list(reversed(recent_days_newest_first))

        bull_score = 0
        bear_score = 0
        balance_overlap_votes = 0
        widths: List[float] = []

        for d in days:
            va = self._daily_value_area(d)
            if va is not None:
                val, vah = va
                w = vah - val
                if w > 0:
                    widths.append(w)

        avg_width = sum(widths) / len(widths) if widths else None

        last = days[-1]
        prev_last = days[-2]
        poc_drift_pct_last: Optional[float] = None
        last_poc = getattr(last, "poc", None)
        prev_last_poc = getattr(prev_last, "poc", None)
        if last_poc is not None and prev_last_poc not in (None, 0):
            poc_drift_pct_last = (
                (float(last_poc) - float(prev_last_poc)) / float(prev_last_poc) * 100.0
            )

        for prev, curr in zip(days[:-1], days[1:]):
            prev_poc = getattr(prev, "poc", None)
            curr_poc = getattr(curr, "poc", None)
            if prev_poc not in (None, 0) and curr_poc is not None:
                shift_pct = (float(curr_poc) - float(prev_poc)) / float(prev_poc) * 100.0
                if shift_pct > self.thresholds.min_value_shift_pct:
                    bull_score += 1
                elif shift_pct < -self.thresholds.min_value_shift_pct:
                    bear_score += 1

            va_prev = self._daily_value_area(prev)
            va_curr = self._daily_value_area(curr)
            if va_prev and va_curr:
                val_p, vah_p = va_prev
                val_c, vah_c = va_curr
                width_prev = vah_p - val_p
                if width_prev > 0:
                    overlap = max(0.0, min(vah_p, vah_c) - max(val_p, val_c))
                    overlap_ratio = overlap / width_prev

                    if overlap_ratio < self.thresholds.max_trend_overlap_ratio:
                        if val_c > vah_p:
                            bull_score += 2
                        elif vah_c < val_p:
                            bear_score += 2
                    elif overlap_ratio > self.thresholds.min_balance_overlap_ratio:
                        balance_overlap_votes += 1

            pos = self._close_position_in_range(curr)
            if pos == "upper":
                bull_score += 1
            elif pos == "lower":
                bear_score += 1

        net = bull_score - bear_score
        regime = ProfileRegime.UNKNOWN

        if net >= self.thresholds.strong_trend_score:
            regime = ProfileRegime.TREND_UP
        elif net <= -self.thresholds.strong_trend_score:
            regime = ProfileRegime.TREND_DOWN
        else:
            balanced_evidence = False
            if balance_overlap_votes > 0:
                balanced_evidence = True
            if bull_score > 0 and bear_score > 0:
                balanced_evidence = True
            if poc_drift_pct_last is not None and abs(poc_drift_pct_last) <= self.thresholds.balanced_max_drift_pct:
                balanced_evidence = True
            regime = ProfileRegime.BALANCED if balanced_evidence else ProfileRegime.UNKNOWN

        # DWD override
        regime = self._check_dwd_override(regime, days, avg_width, net)

        return regime, poc_drift_pct_last

    def get_value_band(
        self,
        price: float,
        val: Optional[float],
        vah: Optional[float],
    ) -> ValueBand:
        """
        Classify price position relative to value area.

        Args:
            price: Current price
            val: Value Area Low
            vah: Value Area High

        Returns:
            ValueBand classification
        """
        if val is None or vah is None:
            return ValueBand.UNKNOWN
        if price < val:
            return ValueBand.BELOW_VALUE_AREA
        if price > vah:
            return ValueBand.ABOVE_VALUE_AREA
        return ValueBand.INSIDE_VALUE_AREA

    def check_side_constraints(
        self,
        side: TradeSide,
        quadrant: "Quadrant4",
        profile_ctx: ProfileContext,
        trend_bias: "TrendBias",
        gap_type: GapType,
        ofa_confidence: float = 0.0,
        entry_price: Optional[float] = None,
        ema39_value: Optional[float] = None,
        intraday_regime: Optional[str] = None,
        intraday_bias: IntradayBias = IntradayBias.UNKNOWN,
        daily_trend: Optional[DailyTrend] = None,
    ) -> Tuple[bool, str]:
        """
        Profile regime + value band constraints on trade side.

        Args:
            side: Trade side (LONG/SHORT)
            quadrant: Quadrant4 classification
            profile_ctx: Profile context
            trend_bias: TrendBias classification
            gap_type: Gap type from MCR
            ofa_confidence: OFA confidence score
            entry_price: Entry price (optional)
            ema39_value: EMA39 value at entry (optional)
            intraday_regime: Intraday regime string (optional)
            intraday_bias: IntradayBias classification
            daily_trend: DailyTrend from MCR (optional)

        Returns:
            Tuple of (allowed, reason)
        """
        # Import here to avoid circular dependency
        from trading.gpt_trade_context_classifier_v9 import Quadrant4, TrendBias

        regime = profile_ctx.regime
        prior_band = profile_ctx.prior_band
        composite_band = profile_ctx.composite_band

        def block(msg: str) -> Tuple[bool, str]:
            return False, f"PROFILE BLOCK: {msg}"

        is_daily_bullish = daily_trend in {
            DailyTrend.STRONG_UP, DailyTrend.UP, DailyTrend.MODERATE_UP
        } if daily_trend else False

        # Gap down knife-catch block
        if (
            quadrant == Quadrant4.Q3
            and gap_type == GapType.LARGE_GAP_DOWN
            and side == TradeSide.LONG
        ):
            price_below_ema = (
                entry_price is not None
                and ema39_value is not None
                and entry_price < ema39_value
            )
            if price_below_ema:
                return block(f"{gap_type.value} + below EMA39 + Q3 = knife catch")

        # Small/moderate gap down below EMA39 block
        if (
            gap_type == GapType.SMALL_GAP_DOWN
            and side == TradeSide.LONG
            and entry_price is not None
            and ema39_value is not None
            and entry_price < ema39_value
            and not is_daily_bullish
        ):
            return block(f"{gap_type.value} below EMA39, daily not bullish")

        if regime == ProfileRegime.UNKNOWN:
            return True, "PROFILE: regime UNKNOWN → no side veto"

        # TREND_UP
        if regime == ProfileRegime.TREND_UP:
            return self._constraints_trend_up(
                side, quadrant, prior_band, Quadrant4
            )

        # TREND_DOWN
        if regime == ProfileRegime.TREND_DOWN:
            return self._constraints_trend_down(
                side, quadrant, prior_band, trend_bias,
                intraday_regime, intraday_bias, is_daily_bullish,
                Quadrant4, TrendBias
            )

        # BALANCED
        if regime == ProfileRegime.BALANCED:
            return self._constraints_balanced(
                side, quadrant, prior_band, trend_bias, intraday_bias,
                Quadrant4, TrendBias
            )

        # DWD
        if regime == ProfileRegime.DWD:
            return self._constraints_dwd(
                side, quadrant, prior_band, composite_band,
                trend_bias, ofa_confidence, Quadrant4, TrendBias
            )

        return True, "PROFILE: no side veto"

    def apply_hard_gates(
        self,
        side: TradeSide,
        price: float,
        gap_type: GapType,
        prior_band: ValueBand,
        composite_band: ValueBand,
        regime: ProfileRegime,
        notes: List[str],
    ) -> bool:
        """
        Hard structural gates - pure profile/structure vetoes.

        Args:
            side: Trade side
            price: Entry price
            gap_type: Gap type
            prior_band: Prior day value band
            composite_band: Composite value band
            regime: Profile regime
            notes: Notes list to append to

        Returns:
            True if gates pass, False if blocked
        """

        def block(msg: str) -> bool:
            notes.append(f"PROFILE: HARD_BLOCK: {msg}")
            return False

        if regime == ProfileRegime.UNKNOWN:
            notes.append("PROFILE: hard_gates: regime UNKNOWN → no veto")
            return True

        if regime == ProfileRegime.BALANCED:
            if (
                composite_band == ValueBand.INSIDE_VALUE_AREA
                and prior_band == ValueBand.INSIDE_VALUE_AREA
                and gap_type == GapType.NO_GAP
            ):
                return block("BALANCED + inside VA + FLAT gap → pure chop")

        if regime == ProfileRegime.DWD:
            if (
                composite_band == ValueBand.INSIDE_VALUE_AREA
                and prior_band == ValueBand.INSIDE_VALUE_AREA
            ):
                return block("DWD: inside micro value")

        if side == TradeSide.LONG and gap_type == GapType.LARGE_GAP_UP:
            if regime != ProfileRegime.TREND_UP:
                return block(f"LONG in {gap_type.value} while regime={regime.name}")

        if side == TradeSide.SHORT and gap_type == GapType.LARGE_GAP_DOWN:
            if regime != ProfileRegime.TREND_DOWN:
                return block(f"SHORT in {gap_type.value} while regime={regime.name}")

        notes.append("PROFILE: hard_gates: PASSED")
        return True

    # -------------------------
    # Private Helpers
    # -------------------------

    def _daily_value_area(self, d: DailyStats) -> Optional[Tuple[float, float]]:
        """Return (VAL, VAH) for a DailyStats row or None if invalid."""
        val = getattr(d, "session_low", None)
        vah = getattr(d, "session_high", None)
        if val is None or vah is None:
            return None
        if vah <= val:
            return None
        return float(val), float(vah)

    def _close_position_in_range(self, d: DailyStats) -> Optional[str]:
        """Classify close location: 'upper', 'middle', 'lower' or None."""
        va = self._daily_value_area(d)
        close = getattr(d, "close", None)
        if va is None or close is None:
            return None

        val, vah = va
        width = vah - val
        if width <= 0:
            return None

        lower_third = val + width / 3.0
        upper_third = val + 2.0 * width / 3.0
        close = float(close)

        if close >= upper_third:
            return "upper"
        if close <= lower_third:
            return "lower"
        return "middle"

    def _check_dwd_override(
        self,
        regime: ProfileRegime,
        days: List[DailyStats],
        avg_width: Optional[float],
        net: int,
    ) -> ProfileRegime:
        """Check for DWD regime override."""
        if (
            regime not in {ProfileRegime.BALANCED, ProfileRegime.UNKNOWN}
            or len(days) < self.thresholds.min_days_for_dwd
            or avg_width is None
        ):
            return regime

        recent_for_dwd = days[-3:] if len(days) >= 3 else days
        dwd_narrow = True
        dwd_overlap_votes = 0

        for d in recent_for_dwd:
            va = self._daily_value_area(d)
            if va is None:
                dwd_narrow = False
                break
            val, vah = va
            w = vah - val
            if w <= 0 or w > self.thresholds.dwd_width_ratio * avg_width:
                dwd_narrow = False
                break

        if dwd_narrow and len(recent_for_dwd) >= 2:
            for prev, curr in zip(recent_for_dwd[:-1], recent_for_dwd[1:]):
                va_prev = self._daily_value_area(prev)
                va_curr = self._daily_value_area(curr)
                if va_prev and va_curr:
                    val_p, vah_p = va_prev
                    val_c, vah_c = va_curr
                    width_prev = vah_p - val_p
                    if width_prev > 0:
                        overlap = max(0.0, min(vah_p, vah_c) - max(val_p, val_c))
                        overlap_ratio = overlap / width_prev
                        if overlap_ratio > self.thresholds.min_balance_overlap_ratio:
                            dwd_overlap_votes += 1

        if dwd_narrow and dwd_overlap_votes >= 1 and abs(net) < self.thresholds.strong_trend_score:
            return ProfileRegime.DWD

        return regime

    def _constraints_trend_up(
        self,
        side: TradeSide,
        quadrant: "Quadrant4",
        prior_band: ValueBand,
        Quadrant4,
    ) -> Tuple[bool, str]:
        """Side constraints for TREND_UP regime."""

        def block(msg: str) -> Tuple[bool, str]:
            return False, f"PROFILE BLOCK: {msg}"

        if side == TradeSide.LONG:
            if quadrant == Quadrant4.Q4:
                return block("Long Q4 under TREND_UP")
            return True, "PROFILE: long allowed in TREND_UP"
        else:  # SHORT
            if quadrant in {Quadrant4.Q1, Quadrant4.Q2}:
                return block(f"Short {quadrant.name} against TREND_UP")
            if quadrant == Quadrant4.Q3:
                if prior_band != ValueBand.ABOVE_VALUE_AREA:
                    return block("Short Q3 only from ABOVE_VA in TREND_UP")
                return True, "PROFILE: short mean reversion from ABOVE_VA in TREND_UP"
            return block(f"Short {quadrant.name} under TREND_UP")

    def _constraints_trend_down(
        self,
        side: TradeSide,
        quadrant: "Quadrant4",
        prior_band: ValueBand,
        trend_bias: "TrendBias",
        intraday_regime: Optional[str],
        intraday_bias: IntradayBias,
        is_daily_bullish: bool,
        Quadrant4,
        TrendBias,
    ) -> Tuple[bool, str]:
        """Side constraints for TREND_DOWN regime."""

        def block(msg: str) -> Tuple[bool, str]:
            return False, f"PROFILE BLOCK: {msg}"

        if side == TradeSide.SHORT:
            if quadrant == Quadrant4.Q4:
                return block("Short Q4 under TREND_DOWN")
            return True, "PROFILE: short allowed in TREND_DOWN"
        else:  # LONG
            if quadrant == Quadrant4.Q3:
                if prior_band != ValueBand.BELOW_VALUE_AREA:
                    return block("Long Q3 only from BELOW_VA in TREND_DOWN")
                return True, "PROFILE: long mean reversion from BELOW_VA in TREND_DOWN"

            if quadrant == Quadrant4.Q1:
                if prior_band == ValueBand.ABOVE_VALUE_AREA and trend_bias == TrendBias.UP:
                    return True, "PROFILE: long TREND_BREAK in TREND_DOWN (ABOVE_VA + TrendBias.UP)"

            if quadrant == Quadrant4.Q2:
                is_bull_transition = intraday_regime == "BULL_TRANSITION"
                has_trend_confirm = trend_bias == TrendBias.UP or intraday_bias == IntradayBias.BULLISH

                if has_trend_confirm and (is_bull_transition or is_daily_bullish):
                    return True, "PROFILE: long Q2 reversal in TREND_DOWN"
                return block("Long Q2 in TREND_DOWN needs trend confirmation + transition")

            return block(f"Long {quadrant.name} under TREND_DOWN")

    def _constraints_balanced(
        self,
        side: TradeSide,
        quadrant: "Quadrant4",
        prior_band: ValueBand,
        trend_bias: "TrendBias",
        intraday_bias: IntradayBias,
        Quadrant4,
        TrendBias,
    ) -> Tuple[bool, str]:
        """Side constraints for BALANCED regime."""

        def block(msg: str) -> Tuple[bool, str]:
            return False, f"PROFILE BLOCK: {msg}"

        if quadrant == Quadrant4.Q4:
            return block("Q4 blocked in BALANCED")

        if quadrant == Quadrant4.Q2:
            if side == TradeSide.LONG:
                if trend_bias in {TrendBias.UP, TrendBias.FLAT} and intraday_bias != IntradayBias.BEARISH:
                    return True, "BALANCED Q2: long with momentum confirmation"
                return block("BALANCED Q2 long needs TrendBias.UP/FLAT + not BEARISH")
            else:
                if trend_bias in {TrendBias.DOWN, TrendBias.FLAT} and intraday_bias != IntradayBias.BULLISH:
                    return True, "BALANCED Q2: short with momentum confirmation"
                return block("BALANCED Q2 short needs TrendBias.DOWN/FLAT + not BULLISH")

        if trend_bias == TrendBias.UP:
            if side == TradeSide.LONG:
                return True, "BALANCED+UP: long allowed"
            else:
                if prior_band == ValueBand.ABOVE_VALUE_AREA:
                    return True, "BALANCED+UP: short from ABOVE_VA edge"
                return block("BALANCED+UP: short needs ABOVE_VA edge")

        if trend_bias == TrendBias.DOWN:
            if side == TradeSide.SHORT:
                return True, "BALANCED+DOWN: short allowed"
            else:
                if prior_band == ValueBand.BELOW_VALUE_AREA:
                    return True, "BALANCED+DOWN: long from BELOW_VA edge"
                return block("BALANCED+DOWN: long needs BELOW_VA edge")

        if prior_band == ValueBand.INSIDE_VALUE_AREA:
            return block("BALANCED+FLAT: center blocked, need edge")
        return True, "BALANCED+FLAT: edge rotation allowed"

    def _constraints_dwd(
        self,
        side: TradeSide,
        quadrant: "Quadrant4",
        prior_band: ValueBand,
        composite_band: ValueBand,
        trend_bias: "TrendBias",
        ofa_confidence: float,
        Quadrant4,
        TrendBias,
    ) -> Tuple[bool, str]:
        """Side constraints for DWD regime."""

        def block(msg: str) -> Tuple[bool, str]:
            return False, f"PROFILE BLOCK: {msg}"

        if composite_band == ValueBand.INSIDE_VALUE_AREA and prior_band == ValueBand.INSIDE_VALUE_AREA:
            return block("Inside micro value in DWD")

        if composite_band == ValueBand.INSIDE_VALUE_AREA and prior_band == ValueBand.BELOW_VALUE_AREA:
            if side == TradeSide.SHORT:
                return block("Short near micro VAL in DWD")
            if quadrant not in {Quadrant4.Q1, Quadrant4.Q3}:
                return block("Long at micro VAL in DWD only in Q1/Q3")
            if trend_bias == TrendBias.DOWN and ofa_confidence < 0.85:
                return block("Long at micro VAL blocked by TrendBias.DOWN + low confidence")
            return True, "PROFILE: long at micro VAL in DWD"

        if composite_band == ValueBand.INSIDE_VALUE_AREA and prior_band == ValueBand.ABOVE_VALUE_AREA:
            if side == TradeSide.LONG:
                return block("Long near micro VAH in DWD")
            if quadrant not in {Quadrant4.Q1, Quadrant4.Q3}:
                return block("Short at micro VAH in DWD only in Q1/Q3")
            return True, "PROFILE: short at micro VAH in DWD"

        return True, "PROFILE: DWD outside composite VA"