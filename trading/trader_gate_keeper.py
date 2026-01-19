"""
Trade Gate Module (Stateless Version)

Integrates CD Gate, IB Analysis with TradeDecision for final execution check.

Key Design:
- TradeGate is STATELESS
- CDState and IBAnalysis passed to methods, not constructor
- Easy to test, flexible to use

Usage:
    from trade_gate import TradeGate, TradeGateResult

    # Get current state
    cd_state = cd_tracker.get_state()

    # Check gate
    result = TradeGate.should_execute(
        trade_decision=td,
        cd_state=cd_state,
        ib_analysis=ib,
        current_price=595.00,
        session_open=598.00
    )

    if result.execute:
        # Execute trade
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict, Any
from enum import Enum

# Import dependencies
from trading.cum_delta_tracker import CDGate, CDGateResult, CDState, CDSlopeBias
from trading.ib_analyzer import IBAnalyzer, IBAnalysis, IBBias, IBTradeImpact


# =============================================================================
# RESULT DATACLASS
# =============================================================================

@dataclass
class TradeGateResult:
    """
    Complete result of trade gate check.
    """
    # Core decision
    execute: bool = False
    direction: str = "none"              # "long" | "short" | "none"
    final_quality: float = 0.0
    reason: str = ""

    # What blocked (if any)
    blocked_by: str = ""                 # "TRADE_DECISION" | "CD" | "OFS" | "IB" | "QUALITY" | "RISK_REWARD" | ""
    is_hard_block: bool = False

    # Original TradeDecision result
    trade_decision_passed: bool = False
    trade_decision_reason: str = ""

    # CD Gate result
    cd_passed: bool = True
    cd_multiplier: float = 1.0
    cd_reason: str = ""
    cd_state_summary: str = ""

    # OFS Gate result
    ofs_passed: bool = True
    ofs_multiplier: float = 1.0
    ofs_reason: str = ""
    ofs_flow_aligned: bool = True
    ofs_mmr_warning: bool = False
    ofs_hard_blocked: bool = False

    # IB Gate result
    ib_multiplier: float = 1.0
    ib_reason: str = ""
    ib_bias: str = ""
    structure_flipped: bool = False

    # Price context
    price_vs_open: str = ""              # "above" | "below"
    current_price: float = 0.0
    session_open: float = 0.0

    # Risk/Reward Gate result
    risk_reward: float = 0.0
    rr_passed: bool = True
    rr_reason: str = ""

    # Quality breakdown
    base_quality: float = 0.0
    quality_after_cd: float = 0.0
    quality_after_ofs: float = 0.0
    quality_after_ib: float = 0.0
    total_multiplier: float = 1.0
    adjusted_min_quality: float = 50.0   # Track if threshold was raised

    def to_dict(self) -> Dict[str, Any]:
        """Convert all fields to dictionary for logging."""
        return {
            "execute": self.execute,
            "direction": self.direction,
            "final_quality": round(self.final_quality, 1),
            "reason": self.reason,
            "blocked_by": self.blocked_by,
            "is_hard_block": self.is_hard_block,
            "trade_decision_passed": self.trade_decision_passed,
            "trade_decision_reason": self.trade_decision_reason,
            "cd_passed": self.cd_passed,
            "cd_multiplier": round(self.cd_multiplier, 2),
            "cd_reason": self.cd_reason,
            "cd_state_summary": self.cd_state_summary,
            "ofs_passed": self.ofs_passed,
            "ofs_multiplier": round(self.ofs_multiplier, 2),
            "ofs_reason": self.ofs_reason,
            "ofs_flow_aligned": self.ofs_flow_aligned,
            "ofs_mmr_warning": self.ofs_mmr_warning,
            "ofs_hard_blocked": self.ofs_hard_blocked,
            "ib_multiplier": round(self.ib_multiplier, 2),
            "ib_reason": self.ib_reason,
            "ib_bias": self.ib_bias,
            "structure_flipped": self.structure_flipped,
            "price_vs_open": self.price_vs_open,
            "current_price": self.current_price,
            "session_open": self.session_open,
            "risk_reward": round(self.risk_reward, 2),
            "rr_passed": self.rr_passed,
            "rr_reason": self.rr_reason,
            "base_quality": round(self.base_quality, 2),
            "quality_after_cd": round(self.quality_after_cd, 2),
            "quality_after_ofs": round(self.quality_after_ofs, 2),
            "quality_after_ib": round(self.quality_after_ib, 2),
            "total_multiplier": round(self.total_multiplier, 2),
            "adjusted_min_quality": round(self.adjusted_min_quality, 2),
        }

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """
        Real, production-style gate logging (kept compatible with your previous format).
        """
        p = prefix
        status = "EXECUTE" if self.execute else "BLOCKED"
        notes.append(f"{p}[GATE_RESULT] {status} {self.direction.upper()} Q={self.final_quality:.0f}")

        # Keep your staged quality flow (informational)
        notes.append(
            f"{p}[GATE_QUALITY] base={self.base_quality:.0f} "
            f"-- cd={self.quality_after_cd:.0f} "
            f"-- ofs={self.quality_after_ofs:.0f} "
            f"-- ib={self.quality_after_ib:.0f} "
            f"-- final={self.final_quality:.0f}"
        )

        notes.append(
            f"{p}[GATE_MULTS] cd={self.cd_multiplier:.2f} "
            f"ofs={self.ofs_multiplier:.2f} "
            f"ib={self.ib_multiplier:.2f} "
            f"total={self.total_multiplier:.2f}"
        )

        if self.structure_flipped:
            notes.append(f"{p}[GATE_STRUCTURE] Flipped: price {self.price_vs_open} open")

        notes.append(f"{p}[GATE_TD] passed={self.trade_decision_passed} | {self.trade_decision_reason}")
        notes.append(f"{p}[GATE_CD] passed={self.cd_passed} | {self.cd_reason}")
        notes.append(
            f"{p}[GATE_OFS] passed={self.ofs_passed} "
            f"| flow_aligned={self.ofs_flow_aligned} "
            f"| mmr_warn={self.ofs_mmr_warning} "
            f"| {self.ofs_reason}"
        )
        notes.append(f"{p}[GATE_RR] passed={self.rr_passed} | R:R={self.risk_reward:.2f} | {self.rr_reason}")
        notes.append(f"{p}[GATE_IB] bias={self.ib_bias} | {self.ib_reason}")

        if self.adjusted_min_quality and self.adjusted_min_quality != 50:
            notes.append(f"{p}[GATE_THRESHOLD] min_quality={self.adjusted_min_quality:.0f}")

        if self.blocked_by:
            notes.append(f"{p}[GATE_BLOCK] by={self.blocked_by} hard={self.is_hard_block}")

        notes.append(f"{p}[GATE_REASON] {self.reason}")

    def to_one_liner(self) -> str:
        """Single line summary."""
        status = "EXEC" if self.execute else "BLOCK"
        return (
            f"[{status}] {self.direction.upper()} Q={self.final_quality:.0f} "
            f"(cd={self.cd_multiplier:.2f} ofs={self.ofs_multiplier:.2f} ib={self.ib_multiplier:.2f}) "
            f"| {self.reason[:80]}"
        )


# =============================================================================
# TRADE GATE (STATELESS) — ROBUST VERSION
# =============================================================================

class TradeGate:
    """
    Stateless trade gate. Public API unchanged.
    """

    # Configuration defaults
    MIN_QUALITY_THRESHOLD = 50

    # Risk/Reward Configuration
    MIN_RISK_REWARD = 1.0
    MIN_RISK_REWARD_HIGH_QUALITY = 0.8

    # OFS Configuration - Score-based thresholds
    OFS_MIN_ENTRY_QUALITY = 40
    OFS_MIN_DIRECTIONAL_SCORE = 25
    OFS_MIN_NET_SCORE = 4
    OFS_MIN_CONFIDENCE = 50
    OFS_SCORE_DIVERGENCE_THRESHOLD = 10

    # OFS multipliers (your softened values kept)
    OFS_CHOP_PENALTY = 0.85
    OFS_MOMENTUM_OPPOSE_PENALTY = 0.90
    OFS_MOMENTUM_CONFIRM_BONUS = 1.08

    OFS_FLOW_OPPOSE_PENALTY = 0.80
    OFS_FLOW_NEUTRAL_PENALTY = 0.95
    OFS_FLOW_CONFIRM_BONUS = 1.05

    OFS_WEAK_ENERGY_PENALTY = 0.92
    OFS_STRONG_ENERGY_BONUS = 1.08
    OFS_EXHAUSTION_PENALTY = 0.92

    OFS_NO_SIGNAL_PENALTY = 0.95
    OFS_STRONG_SIGNAL_BONUS = 1.05
    OFS_LOW_CONVICTION_PENALTY = 0.95
    OFS_HIGH_CONVICTION_BONUS = 1.05

    OFS_CHOP_HARD_BLOCK_QUALITY = 80

    # -------------------------------------------------------------------------
    # Robustness additions (internal only)
    # -------------------------------------------------------------------------
    CD_MULT_FLOOR,  CD_MULT_CEIL  = 0.85, 1.15
    OFS_MULT_FLOOR, OFS_MULT_CEIL = 0.80, 1.20
    IB_MULT_FLOOR,  IB_MULT_CEIL  = 0.85, 1.10

    CD_POINTS_MAX  = 25
    OFS_POINTS_MAX = 25
    IB_POINTS_MAX  = 15

    # Soft threshold bump when MMR warning active (instead of jumping to 70)
    MMR_THRESHOLD_BUMP = 8

    # COMPOUND: MMR warning + no flow confirmation = stricter threshold
    MMR_NO_FLOW_THRESHOLD_BUMP = 25  # Total: 50 + 25 = 75 minimum

    # Two-factor hard block: only hard block if low confidence too
    OFS_HARD_BLOCK_LOW_CONF = 55

    # Shared IB analyzer (lazy)
    _ib_analyzer: IBAnalyzer = None

    @classmethod
    def _get_ib_analyzer(cls) -> IBAnalyzer:
        if cls._ib_analyzer is None:
            cls._ib_analyzer = IBAnalyzer()
        return cls._ib_analyzer

    # ----------------- small helpers -----------------

    @staticmethod
    def _clamp(x: float, lo: float, hi: float) -> float:
        if x < lo:
            return lo
        if x > hi:
            return hi
        return x

    @classmethod
    def _mult_to_points(cls, mult: float, max_points: float) -> float:
        """
        Convert multiplier to bounded additive points.
        ±20% => ±max_points.
        """
        pts = (mult - 1.0) / 0.20 * max_points
        return cls._clamp(pts, -max_points, max_points)

    @classmethod
    def _compute_final_quality(cls, base_q: float, cd_mult: float, ofs_mult: float, ib_mult: float) -> float:
        cd_mult = cls._clamp(cd_mult, cls.CD_MULT_FLOOR, cls.CD_MULT_CEIL)
        ofs_mult = cls._clamp(ofs_mult, cls.OFS_MULT_FLOOR, cls.OFS_MULT_CEIL)
        ib_mult = cls._clamp(ib_mult, cls.IB_MULT_FLOOR, cls.IB_MULT_CEIL)

        cd_pts = cls._mult_to_points(cd_mult, cls.CD_POINTS_MAX)
        ofs_pts = cls._mult_to_points(ofs_mult, cls.OFS_POINTS_MAX)
        ib_pts = cls._mult_to_points(ib_mult, cls.IB_POINTS_MAX)

        return max(0.0, base_q + cd_pts + ofs_pts + ib_pts)

    @staticmethod
    def _get_setup_value(trade_decision) -> str:
        setup = getattr(trade_decision, "setup", None)
        return getattr(setup, "value", "unknown") if setup is not None else "unknown"

    @classmethod
    def _min_rr_for_setup(cls, setup: str, quality_after_ofs: float) -> float:
        """
        Setup-aware RR. Does not change signature; uses setup.value internally.
        Heuristic: any setup name containing breakout/expansion/range_break/trend_break uses 0.6.
        """
        s = (setup or "unknown").lower()
        if any(k in s for k in ("breakout", "expansion", "range_break", "trend_break")):
            return 0.6
        if quality_after_ofs > 120:
            return cls.MIN_RISK_REWARD_HIGH_QUALITY
        return cls.MIN_RISK_REWARD

    @classmethod
    def _compute_threshold(cls, base_min_q: float, mmr_warning: bool, flow_aligned: bool) -> Tuple[float, str]:
        """
        Compute effective quality threshold based on MMR warning and flow alignment.
        Returns (threshold, reason_note).
        """
        if mmr_warning and not flow_aligned:
            # COMPOUND: Double trouble - CHOP/momentum warning + no flow confirmation
            bump = cls.MMR_NO_FLOW_THRESHOLD_BUMP
            return base_min_q + bump, f" (+{bump} MMR+no_flow)"
        elif mmr_warning:
            # Single factor: MMR warning but flow confirms
            bump = cls.MMR_THRESHOLD_BUMP
            return base_min_q + bump, f" (+{bump} MMR bump)"
        else:
            return base_min_q, ""

    # =========================================================================
    # OFS GATE LOGIC (internal-only robustness upgrades)
    # =========================================================================

    @classmethod
    def _apply_ofs_gate(
        cls,
        ofs_score,
        ofs_decision,
        direction: str,
        base_quality: float,
        stock_ofs_score=None,
        stock_ofs_decision=None
    ) -> Tuple[bool, float, str, bool, bool]:
        if ofs_score is None and ofs_decision is None:
            return True, 1.0, "No OFS data", True, False

        mult = 1.0
        reasons: List[str] = []
        flow_aligned = True
        mmr_warning = False
        hard_block = False
        hard_block_reason = ""

        # Stock score defaults
        stock_entry_quality = 0.0
        stock_long_score = 0.0
        stock_short_score = 0.0
        if stock_ofs_score is not None:
            stock_entry_quality = float(getattr(stock_ofs_score, "entry_quality_score", 0) or 0)
            stock_long_score = float(getattr(stock_ofs_score, "long_score", 0) or 0)
            stock_short_score = float(getattr(stock_ofs_score, "short_score", 0) or 0)
        effective_mmr = None
        # Stock decision defaults
        stock_mmr = None
        stock_intraday_mmr = None
        stock_flow = None
        stock_flow_energy = None
        stock_exhaustion = None
        stock_conviction = None
        if stock_ofs_decision is not None:
            stock_mmr = getattr(stock_ofs_decision, "effective_mmr", None)
            stock_intraday_mmr = getattr(stock_ofs_decision, "intraday_mmr", None)
            stock_flow = getattr(stock_ofs_decision, "flow_direction", None)
            stock_flow_energy = getattr(stock_ofs_decision, "flow_energy", None)
            stock_exhaustion = getattr(stock_ofs_decision, "exhaustion_score", None)
            stock_conviction = getattr(stock_ofs_decision, "conviction", None)

        # ETF confidence (used for two-factor hard blocks)
        etf_conf = 50.0
        if ofs_score is not None:
            etf_conf = float(getattr(ofs_score, "confidence", 50) or 50)
        low_conf_for_hard = etf_conf < cls.OFS_HARD_BLOCK_LOW_CONF

        # ---------------------------------------------------------------------
        # PART A: OFSBaseScore checks (raw numbers) — relative & safer hard blocks
        # ---------------------------------------------------------------------
        if ofs_score is not None:
            # A1 Entry quality: hard block ONLY if ETF weak + stock weak + low confidence
            etf_entry_weak = float(getattr(ofs_score, "entry_quality_score", 0) or 0) < cls.OFS_MIN_ENTRY_QUALITY
            stock_entry_strong = stock_entry_quality >= 60

            if etf_entry_weak:
                if stock_entry_strong:
                    mult *= 0.90
                    reasons.append(f"weak ETF entry ({ofs_score.entry_quality_score:.0f}) but stock strong ({stock_entry_quality:.0f})")
                else:
                    if stock_entry_quality < 50 and low_conf_for_hard:
                        hard_block = True
                        hard_block_reason = (
                            f"Both ETF ({ofs_score.entry_quality_score:.0f}) and stock ({stock_entry_quality:.0f}) "
                            f"entry_quality weak + low_conf {etf_conf:.0f}"
                        )
                    else:
                        mult *= 0.92
                        reasons.append(f"ETF+stock entry weak (no hard block; conf={etf_conf:.0f})")

            # A2 Directional scores: same two-factor hard block logic
            if direction == "long":
                etf_long_weak = float(getattr(ofs_score, "long_score", 0) or 0) < cls.OFS_MIN_DIRECTIONAL_SCORE
                stock_long_strong = stock_long_score >= 45

                if etf_long_weak:
                    if stock_long_strong:
                        mult *= 0.90
                        reasons.append(f"weak ETF long ({ofs_score.long_score:.0f}) but stock OK ({stock_long_score:.0f})")
                    else:
                        if stock_long_score < 35 and low_conf_for_hard:
                            hard_block = True
                            hard_block_reason = (
                                f"Both ETF ({ofs_score.long_score:.0f}) and stock ({stock_long_score:.0f}) "
                                f"long_score weak + low_conf {etf_conf:.0f}"
                            )
                        else:
                            mult *= 0.92
                            reasons.append(f"ETF+stock long weak (no hard block; conf={etf_conf:.0f})")

                # Net score (soft)
                if float(getattr(ofs_score, "net_score", 0) or 0) < cls.OFS_MIN_NET_SCORE:
                    mult *= 0.88
                    reasons.append(f"weak net_score {ofs_score.net_score:.1f}")
                elif float(getattr(ofs_score, "net_score", 0) or 0) > 15:
                    mult *= 1.08
                    reasons.append(f"strong net_score {ofs_score.net_score:.1f}")

            elif direction == "short":
                etf_short_weak = float(getattr(ofs_score, "short_score", 0) or 0) < cls.OFS_MIN_DIRECTIONAL_SCORE
                stock_short_strong = stock_short_score >= 45

                if etf_short_weak:
                    if stock_short_strong:
                        mult *= 0.90
                        reasons.append(f"weak ETF short ({ofs_score.short_score:.0f}) but stock OK ({stock_short_score:.0f})")
                    else:
                        if stock_short_score < 35 and low_conf_for_hard:
                            hard_block = True
                            hard_block_reason = (
                                f"Both ETF ({ofs_score.short_score:.0f}) and stock ({stock_short_score:.0f}) "
                                f"short_score weak + low_conf {etf_conf:.0f}"
                            )
                        else:
                            mult *= 0.92
                            reasons.append(f"ETF+stock short weak (no hard block; conf={etf_conf:.0f})")

                # Net score (soft)
                if float(getattr(ofs_score, "net_score", 0) or 0) > -cls.OFS_MIN_NET_SCORE:
                    mult *= 0.88
                    reasons.append(f"weak net_score {ofs_score.net_score:.1f} for short")
                elif float(getattr(ofs_score, "net_score", 0) or 0) < -15:
                    mult *= 1.08
                    reasons.append(f"strong net_score {ofs_score.net_score:.1f}")

            # A3 Confidence (soft)
            if etf_conf < cls.OFS_MIN_CONFIDENCE:
                mult *= 0.90
                reasons.append(f"low ETF confidence {etf_conf:.0f}")
            elif etf_conf > 80:
                mult *= 1.04
                reasons.append(f"high ETF confidence {etf_conf:.0f}")

            # A4 Direction clarity: only penalize if spread low AND absolute scores not strong
            long_score = float(getattr(ofs_score, "long_score", 0) or 0)
            short_score = float(getattr(ofs_score, "short_score", 0) or 0)
            score_spread = abs(long_score - short_score)
            if score_spread < cls.OFS_SCORE_DIVERGENCE_THRESHOLD:
                if max(long_score, short_score) < 45:
                    mult *= 0.93
                    reasons.append(f"unclear direction (spread={score_spread:.0f})")
                else:
                    reasons.append(f"tight spread but strong scores (spread={score_spread:.0f})")

        # ---------------------------------------------------------------------
        # PART B: OFSDecision checks (regime/flow context)
        # ---------------------------------------------------------------------
        if ofs_decision is not None:
            effective_mmr = getattr(ofs_decision, "effective_mmr", None)

            # MMR regime
            if effective_mmr == "DEFENSIVE_CHOP_RISK":
                mult *= cls.OFS_CHOP_PENALTY
                reasons.append(f"CHOP_RISK ({cls.OFS_CHOP_PENALTY:.0%})")
                mmr_warning = True

                # safer hard-block: require low base AND flow not confirming
                flow = getattr(ofs_decision, "flow_direction", "neutral")
                confirming_flow = (flow == ("bull" if direction == "long" else "bear"))
                if base_quality < cls.OFS_CHOP_HARD_BLOCK_QUALITY and not confirming_flow:
                    hard_block = True
                    hard_block_reason = (
                        f"CHOP_RISK + base_quality {base_quality:.0f} < {cls.OFS_CHOP_HARD_BLOCK_QUALITY} "
                        f"+ flow={flow}"
                    )

            elif effective_mmr in ("MOMENTUM_DOWN", "TREND_DOWN") and direction == "long":
                mult *= cls.OFS_MOMENTUM_OPPOSE_PENALTY
                reasons.append(f"sector momentum ↓ vs long ({cls.OFS_MOMENTUM_OPPOSE_PENALTY:.0%})")
                mmr_warning = True

            elif effective_mmr in ("MOMENTUM_UP", "TREND_UP") and direction == "short":
                mult *= cls.OFS_MOMENTUM_OPPOSE_PENALTY
                reasons.append(f"sector momentum ↑ vs short ({cls.OFS_MOMENTUM_OPPOSE_PENALTY:.0%})")
                mmr_warning = True

            elif effective_mmr in ("MOMENTUM_UP", "TREND_UP") and direction == "long":
                mult *= cls.OFS_MOMENTUM_CONFIRM_BONUS
                reasons.append(f"sector momentum ↑ confirms (+{(cls.OFS_MOMENTUM_CONFIRM_BONUS-1)*100:.0f}%)")

            elif effective_mmr in ("MOMENTUM_DOWN", "TREND_DOWN") and direction == "short":
                mult *= cls.OFS_MOMENTUM_CONFIRM_BONUS
                reasons.append(f"sector momentum ↓ confirms (+{(cls.OFS_MOMENTUM_CONFIRM_BONUS-1)*100:.0f}%)")

            # Flow direction alignment
            flow = getattr(ofs_decision, "flow_direction", None)
            if direction == "long":
                if flow == "bear":
                    mult *= cls.OFS_FLOW_OPPOSE_PENALTY
                    reasons.append(f"flow opposes long ({cls.OFS_FLOW_OPPOSE_PENALTY:.0%})")
                    flow_aligned = False
                elif flow == "neutral":
                    mult *= cls.OFS_FLOW_NEUTRAL_PENALTY
                    reasons.append("neutral flow")
                    flow_aligned = False
                elif flow == "bull":
                    mult *= cls.OFS_FLOW_CONFIRM_BONUS
                    reasons.append("flow confirms ✓")
            else:
                if flow == "bull":
                    mult *= cls.OFS_FLOW_OPPOSE_PENALTY
                    reasons.append(f"flow opposes short ({cls.OFS_FLOW_OPPOSE_PENALTY:.0%})")
                    flow_aligned = False
                elif flow == "neutral":
                    mult *= cls.OFS_FLOW_NEUTRAL_PENALTY
                    reasons.append("neutral flow")
                    flow_aligned = False
                elif flow == "bear":
                    mult *= cls.OFS_FLOW_CONFIRM_BONUS
                    reasons.append("flow confirms ✓")

            # Flow energy
            energy = float(getattr(ofs_decision, "flow_energy", 50) or 50)
            if energy > 60:
                mult *= cls.OFS_STRONG_ENERGY_BONUS
                reasons.append(f"strong energy {energy:.0f} (+{(cls.OFS_STRONG_ENERGY_BONUS-1)*100:.0f}%)")
            elif energy < 35:
                mult *= cls.OFS_WEAK_ENERGY_PENALTY
                reasons.append(f"weak energy {energy:.0f} ({(cls.OFS_WEAK_ENERGY_PENALTY-1)*100:.0f}%)")

            # Exhaustion
            exhaustion = float(getattr(ofs_decision, "exhaustion_score", 0) or 0)
            if exhaustion > 20:
                mult *= cls.OFS_EXHAUSTION_PENALTY
                reasons.append(f"exhaustion {exhaustion:.0f} ({(cls.OFS_EXHAUSTION_PENALTY-1)*100:.0f}%)")

        # ---------------------------------------------------------------------
        # PART C: Stock OFSDecision checks (softened)
        # ---------------------------------------------------------------------
        if stock_ofs_decision is not None:
            if stock_mmr is not None:
                # Hard block: Both in CHOP + stock has no intraday momentum
                if (stock_mmr == "DEFENSIVE_CHOP_RISK" and
                        effective_mmr == "DEFENSIVE_CHOP_RISK" and
                        stock_intraday_mmr not in ("MOMENTUM_UP", "MOMENTUM_DOWN")):
                    hard_block = True
                    hard_block_reason = (
                        f"Both ETF and stock in CHOP_RISK + "
                        f"stock intraday_mmr={stock_intraday_mmr} (no clear momentum)"
                    )
                if stock_mmr == "DEFENSIVE_CHOP_RISK":
                    if mmr_warning:
                        mult *= 0.90
                        reasons.append("stock ALSO in CHOP_RISK (-10%)")
                    else:
                        mult *= 0.92
                        reasons.append("stock CHOP_RISK (-8%)")
                        mmr_warning = True

                elif stock_mmr in ("MOMENTUM_DOWN", "TREND_DOWN") and direction == "long":
                    mult *= 0.94
                    reasons.append("stock momentum ↓ vs long (-6%)")

                elif stock_mmr in ("MOMENTUM_UP", "TREND_UP") and direction == "short":
                    mult *= 0.94
                    reasons.append("stock momentum ↑ vs short (-6%)")

                elif stock_mmr in ("MOMENTUM_UP", "TREND_UP") and direction == "long":
                    mult *= 1.06 if not mmr_warning else 1.10
                    reasons.append("stock momentum ↑ confirms/offsets")

                elif stock_mmr in ("MOMENTUM_DOWN", "TREND_DOWN") and direction == "short":
                    mult *= 1.06 if not mmr_warning else 1.10
                    reasons.append("stock momentum ↓ confirms/offsets")

            # Stock flow
            if stock_flow is not None:
                etf_flow = getattr(ofs_decision, "flow_direction", None) if ofs_decision else None
                if direction == "long":
                    if stock_flow == "bear":
                        mult *= 0.94
                        reasons.append("stock flow opposes long (-6%)")
                        flow_aligned = False
                    elif stock_flow == "bull" and etf_flow != "bull":
                        mult *= 1.04
                        reasons.append("stock flow bull (leading ETF)")
                else:
                    if stock_flow == "bull":
                        mult *= 0.94
                        reasons.append("stock flow opposes short (-6%)")
                        flow_aligned = False
                    elif stock_flow == "bear" and etf_flow != "bear":
                        mult *= 1.04
                        reasons.append("stock flow bear (leading ETF)")

            # Stock energy divergence
            if stock_flow_energy is not None:
                etf_energy = float(getattr(ofs_decision, "flow_energy", 50) or 50) if ofs_decision else 50.0
                stock_energy = float(stock_flow_energy or 50)
                if stock_energy > 65 and etf_energy < 45:
                    mult *= 1.05
                    reasons.append(f"stock energy {stock_energy:.0f} >> ETF {etf_energy:.0f}")
                elif stock_energy < 30 and etf_energy > 50:
                    mult *= 0.96
                    reasons.append(f"stock energy {stock_energy:.0f} << ETF {etf_energy:.0f}")

            # Stock exhaustion
            if stock_exhaustion is not None and float(stock_exhaustion or 0) > 25:
                mult *= 0.94
                reasons.append(f"stock exhaustion {float(stock_exhaustion):.0f} (-6%)")

            # Stock conviction
            if stock_conviction is not None:
                if stock_conviction == "high":
                    mult *= 1.03
                    reasons.append("high stock conviction (+3%)")
                elif stock_conviction == "none":
                    mult *= 0.98
                    reasons.append("no stock conviction (-2%)")

        # FINAL
        if hard_block:
            return False, mult, hard_block_reason, flow_aligned, mmr_warning

        reason_str = "; ".join(reasons) if reasons else "OFS clear"
        return True, mult, reason_str, flow_aligned, mmr_warning

    # =========================================================================
    # MAIN EXECUTION CHECK (public API unchanged)
    # =========================================================================

    @classmethod
    def should_execute(
        cls,
        trade_decision,
        cd_state: CDState,
        ib_analysis: IBAnalysis,
        current_price: float,
        session_open: float,
        trigger_as_now: bool = False,
        min_quality: float = None,
        ofs_score=None,
        ofs_decision=None,
        stock_ofs_score=None,
        stock_ofs_decision=None
    ) -> TradeGateResult:
        direction = trade_decision.direction

        if direction == "long":
            return cls.should_execute_long(
                trade_decision, cd_state, ib_analysis, current_price, session_open,
                trigger_as_now, min_quality, ofs_score, ofs_decision, stock_ofs_score, stock_ofs_decision
            )
        if direction == "short":
            return cls.should_execute_short(
                trade_decision, cd_state, ib_analysis, current_price, session_open,
                trigger_as_now, min_quality, ofs_score, ofs_decision, stock_ofs_score, stock_ofs_decision
            )
        if direction == "either":
            long_result = cls.should_execute_long(
                trade_decision, cd_state, ib_analysis, current_price, session_open,
                trigger_as_now, min_quality, ofs_score, ofs_decision, stock_ofs_score, stock_ofs_decision
            )
            if long_result.execute:
                return long_result
            short_result = cls.should_execute_short(
                trade_decision, cd_state, ib_analysis, current_price, session_open,
                trigger_as_now, min_quality, ofs_score, ofs_decision, stock_ofs_score, stock_ofs_decision
            )
            if short_result.execute:
                return short_result
            return long_result if long_result.final_quality >= short_result.final_quality else short_result

        result = TradeGateResult()
        result.direction = "none"
        result.reason = getattr(trade_decision, "blocked_by", None) or "No trade direction"
        result.blocked_by = "TRADE_DECISION"
        return result

    @classmethod
    def should_execute_long(
        cls,
        trade_decision,
        cd_state: CDState,
        ib_analysis: IBAnalysis,
        current_price: float,
        session_open: float,
        trigger_as_now: bool = False,
        min_quality: float = None,
        ofs_score=None,
        ofs_decision=None,
        stock_ofs_score=None,
        stock_ofs_decision=None
    ) -> TradeGateResult:
        base_min_q = float(min_quality) if min_quality is not None else cls.MIN_QUALITY_THRESHOLD

        result = TradeGateResult()
        result.direction = "long"
        result.current_price = current_price
        result.session_open = session_open
        result.price_vs_open = "above" if current_price > session_open else "below"
        result.base_quality = float(getattr(trade_decision, "adjusted_quality", 0) or 0)

        # STEP 1: TradeDecision check
        td_execute, td_reason = trade_decision.should_execute_long(trigger_as_now)
        result.trade_decision_passed = bool(td_execute)
        result.trade_decision_reason = str(td_reason)

        if not td_execute:
            result.execute = False
            result.blocked_by = "TRADE_DECISION"
            result.reason = str(td_reason)
            result.final_quality = 0.0
            return result

        # STEP 2: CD Gate (hard)
        setup_val = cls._get_setup_value(trade_decision)
        cd_result = CDGate.check(cd_state, "long", result.base_quality, setup_val)

        result.cd_passed = bool(cd_result.passed)
        result.cd_multiplier = float(cd_result.quality_multiplier)
        result.cd_reason = str(cd_result.reason)
        result.cd_state_summary = cd_state.to_log_string() if hasattr(cd_state, "to_log_string") else ""

        if not cd_result.passed:
            result.execute = False
            result.blocked_by = "CD"
            result.is_hard_block = bool(getattr(cd_result, "is_hard_block", False))
            result.reason = f"CD blocked: {cd_result.reason}"
            result.final_quality = 0.0
            return result

        result.quality_after_cd = result.base_quality * result.cd_multiplier

        # STEP 3: OFS Gate
        ofs_passed, ofs_mult, ofs_reason, flow_aligned, mmr_warning = cls._apply_ofs_gate(
            ofs_score, ofs_decision, "long", result.base_quality, stock_ofs_score, stock_ofs_decision
        )

        result.ofs_passed = bool(ofs_passed)
        result.ofs_multiplier = float(ofs_mult)
        result.ofs_reason = str(ofs_reason)
        result.ofs_flow_aligned = bool(flow_aligned)
        result.ofs_mmr_warning = bool(mmr_warning)
        result.quality_after_ofs = result.quality_after_cd * result.ofs_multiplier

        if not ofs_passed:
            result.execute = False
            result.blocked_by = "OFS"
            result.is_hard_block = True
            result.ofs_hard_blocked = True
            result.reason = f"OFS blocked: {ofs_reason}"
            # still compute robust final quality for visibility
            result.cd_multiplier = cls._clamp(result.cd_multiplier, cls.CD_MULT_FLOOR, cls.CD_MULT_CEIL)
            result.ofs_multiplier = cls._clamp(result.ofs_multiplier, cls.OFS_MULT_FLOOR, cls.OFS_MULT_CEIL)
            result.ib_multiplier = cls._clamp(result.ib_multiplier, cls.IB_MULT_FLOOR, cls.IB_MULT_CEIL)
            result.total_multiplier = result.cd_multiplier * result.ofs_multiplier * result.ib_multiplier
            result.final_quality = cls._compute_final_quality(result.base_quality, result.cd_multiplier, result.ofs_multiplier, result.ib_multiplier)
            return result

        # STEP 4: Risk/Reward Gate (hard)
        rr = None
        if hasattr(trade_decision, "risk_reward") and trade_decision.risk_reward is not None:
            rr = trade_decision.risk_reward
        elif hasattr(trade_decision, "rr") and trade_decision.rr is not None:
            rr = trade_decision.rr

        if rr is not None:
            rr = float(rr)
            result.risk_reward = rr
            min_rr = cls._min_rr_for_setup(setup_val, result.quality_after_ofs)

            if rr < min_rr:
                result.execute = False
                result.blocked_by = "RISK_REWARD"
                result.rr_passed = False
                result.rr_reason = f"R:R {rr:.2f} below minimum {min_rr:.1f} (setup={setup_val})"
                result.reason = result.rr_reason

                # compute robust final quality (helps diagnose)
                result.cd_multiplier = cls._clamp(result.cd_multiplier, cls.CD_MULT_FLOOR, cls.CD_MULT_CEIL)
                result.ofs_multiplier = cls._clamp(result.ofs_multiplier, cls.OFS_MULT_FLOOR, cls.OFS_MULT_CEIL)
                result.ib_multiplier = cls._clamp(result.ib_multiplier, cls.IB_MULT_FLOOR, cls.IB_MULT_CEIL)
                result.total_multiplier = result.cd_multiplier * result.ofs_multiplier * result.ib_multiplier
                result.final_quality = cls._compute_final_quality(result.base_quality, result.cd_multiplier, result.ofs_multiplier, result.ib_multiplier)
                return result

            result.rr_passed = True
            result.rr_reason = f"R:R {rr:.2f} >= {min_rr:.1f} (setup={setup_val})"
        else:
            result.rr_reason = "R:R not provided"
            result.risk_reward = 0.0

        # STEP 5: IB Impact (soft)
        ib_analyzer = cls._get_ib_analyzer()
        ib_impact = ib_analyzer.get_trade_impact(ib_analysis, "long", current_price, session_open)

        result.ib_bias = ib_analysis.bias.value if hasattr(ib_analysis, "bias") and hasattr(ib_analysis.bias, "value") else str(getattr(ib_analysis, "bias", ""))
        result.structure_flipped = bool(getattr(ib_impact, "structure_flipped", False))

        if result.structure_flipped:
            result.ib_multiplier = 0.95
            result.ib_reason = "Red to green - IB penalty reduced"
        else:
            result.ib_multiplier = float(getattr(ib_impact, "quality_multiplier", 1.0))
            result.ib_reason = str(getattr(ib_impact, "reason", ""))

        result.quality_after_ib = result.quality_after_ofs * result.ib_multiplier

        # STEP 6: Final quality (ROBUST)
        # Clamp multipliers (stability)
        result.cd_multiplier = cls._clamp(result.cd_multiplier, cls.CD_MULT_FLOOR, cls.CD_MULT_CEIL)
        result.ofs_multiplier = cls._clamp(result.ofs_multiplier, cls.OFS_MULT_FLOOR, cls.OFS_MULT_CEIL)
        result.ib_multiplier = cls._clamp(result.ib_multiplier, cls.IB_MULT_FLOOR, cls.IB_MULT_CEIL)

        # Keep total multiplier for logging/inspection only
        result.total_multiplier = result.cd_multiplier * result.ofs_multiplier * result.ib_multiplier

        # Robust final quality used for decision
        result.final_quality = cls._compute_final_quality(
            result.base_quality, result.cd_multiplier, result.ofs_multiplier, result.ib_multiplier
        )

        # COMPOUND threshold logic: MMR warning + flow alignment
        min_q, bump_note = cls._compute_threshold(base_min_q, result.ofs_mmr_warning, result.ofs_flow_aligned)
        result.adjusted_min_quality = min_q

        if result.final_quality < min_q:
            result.execute = False
            result.blocked_by = "QUALITY"
            result.reason = f"Quality {result.final_quality:.0f} below threshold {min_q:.0f}{bump_note}"
            return result

        result.execute = True
        result.reason = cls._build_success_reason("LONG", result)
        return result

    @classmethod
    def should_execute_short(
        cls,
        trade_decision,
        cd_state: CDState,
        ib_analysis: IBAnalysis,
        current_price: float,
        session_open: float,
        trigger_as_now: bool = False,
        min_quality: float = None,
        ofs_score=None,
        ofs_decision=None,
        stock_ofs_score=None,
        stock_ofs_decision=None
    ) -> TradeGateResult:
        base_min_q = float(min_quality) if min_quality is not None else cls.MIN_QUALITY_THRESHOLD

        result = TradeGateResult()
        result.direction = "short"
        result.current_price = current_price
        result.session_open = session_open
        result.price_vs_open = "above" if current_price > session_open else "below"
        result.base_quality = float(getattr(trade_decision, "adjusted_quality", 0) or 0)

        # STEP 1: TradeDecision check
        td_execute, td_reason = trade_decision.should_execute_short(trigger_as_now)
        result.trade_decision_passed = bool(td_execute)
        result.trade_decision_reason = str(td_reason)

        if not td_execute:
            result.execute = False
            result.blocked_by = "TRADE_DECISION"
            result.reason = str(td_reason)
            result.final_quality = 0.0
            return result

        # STEP 2: CD Gate (hard) — now consistent with long (passes setup type)
        setup_val = cls._get_setup_value(trade_decision)
        cd_result = CDGate.check(cd_state, "short", result.base_quality, setup_val)

        result.cd_passed = bool(cd_result.passed)
        result.cd_multiplier = float(cd_result.quality_multiplier)
        result.cd_reason = str(cd_result.reason)
        result.cd_state_summary = cd_state.to_log_string() if hasattr(cd_state, "to_log_string") else ""

        if not cd_result.passed:
            result.execute = False
            result.blocked_by = "CD"
            result.is_hard_block = bool(getattr(cd_result, "is_hard_block", False))
            result.reason = f"CD blocked: {cd_result.reason}"
            result.final_quality = 0.0
            return result

        result.quality_after_cd = result.base_quality * result.cd_multiplier

        # STEP 3: OFS Gate
        ofs_passed, ofs_mult, ofs_reason, flow_aligned, mmr_warning = cls._apply_ofs_gate(
            ofs_score, ofs_decision, "short", result.base_quality, stock_ofs_score, stock_ofs_decision
        )

        result.ofs_passed = bool(ofs_passed)
        result.ofs_multiplier = float(ofs_mult)
        result.ofs_reason = str(ofs_reason)
        result.ofs_flow_aligned = bool(flow_aligned)
        result.ofs_mmr_warning = bool(mmr_warning)
        result.quality_after_ofs = result.quality_after_cd * result.ofs_multiplier

        if not ofs_passed:
            result.execute = False
            result.blocked_by = "OFS"
            result.is_hard_block = True
            result.ofs_hard_blocked = True
            result.reason = f"OFS blocked: {ofs_reason}"
            result.cd_multiplier = cls._clamp(result.cd_multiplier, cls.CD_MULT_FLOOR, cls.CD_MULT_CEIL)
            result.ofs_multiplier = cls._clamp(result.ofs_multiplier, cls.OFS_MULT_FLOOR, cls.OFS_MULT_CEIL)
            result.ib_multiplier = cls._clamp(result.ib_multiplier, cls.IB_MULT_FLOOR, cls.IB_MULT_CEIL)
            result.total_multiplier = result.cd_multiplier * result.ofs_multiplier * result.ib_multiplier
            result.final_quality = cls._compute_final_quality(result.base_quality, result.cd_multiplier, result.ofs_multiplier, result.ib_multiplier)
            return result

        # STEP 4: Risk/Reward Gate (hard)
        rr = None
        if hasattr(trade_decision, "risk_reward") and trade_decision.risk_reward is not None:
            rr = trade_decision.risk_reward
        elif hasattr(trade_decision, "rr") and trade_decision.rr is not None:
            rr = trade_decision.rr

        if rr is not None:
            rr = float(rr)
            result.risk_reward = rr
            min_rr = cls._min_rr_for_setup(setup_val, result.quality_after_ofs)

            if rr < min_rr:
                result.execute = False
                result.blocked_by = "RISK_REWARD"
                result.rr_passed = False
                result.rr_reason = f"R:R {rr:.2f} below minimum {min_rr:.1f} (setup={setup_val})"
                result.reason = result.rr_reason

                result.cd_multiplier = cls._clamp(result.cd_multiplier, cls.CD_MULT_FLOOR, cls.CD_MULT_CEIL)
                result.ofs_multiplier = cls._clamp(result.ofs_multiplier, cls.OFS_MULT_FLOOR, cls.OFS_MULT_CEIL)
                result.ib_multiplier = cls._clamp(result.ib_multiplier, cls.IB_MULT_FLOOR, cls.IB_MULT_CEIL)
                result.total_multiplier = result.cd_multiplier * result.ofs_multiplier * result.ib_multiplier
                result.final_quality = cls._compute_final_quality(result.base_quality, result.cd_multiplier, result.ofs_multiplier, result.ib_multiplier)
                return result

            result.rr_passed = True
            result.rr_reason = f"R:R {rr:.2f} >= {min_rr:.1f} (setup={setup_val})"
        else:
            result.rr_reason = "R:R not provided"
            result.risk_reward = 0.0

        # STEP 5: IB Impact (soft)
        ib_analyzer = cls._get_ib_analyzer()
        ib_impact = ib_analyzer.get_trade_impact(ib_analysis, "short", current_price, session_open)

        result.ib_bias = ib_analysis.bias.value if hasattr(ib_analysis, "bias") and hasattr(ib_analysis.bias, "value") else str(getattr(ib_analysis, "bias", ""))
        result.structure_flipped = bool(getattr(ib_impact, "structure_flipped", False))

        if result.structure_flipped:
            result.ib_multiplier = 0.95
            result.ib_reason = "Green to red - IB penalty reduced"
        else:
            result.ib_multiplier = float(getattr(ib_impact, "quality_multiplier", 1.0))
            result.ib_reason = str(getattr(ib_impact, "reason", ""))

        result.quality_after_ib = result.quality_after_ofs * result.ib_multiplier

        # STEP 6: Final quality (ROBUST)
        result.cd_multiplier = cls._clamp(result.cd_multiplier, cls.CD_MULT_FLOOR, cls.CD_MULT_CEIL)
        result.ofs_multiplier = cls._clamp(result.ofs_multiplier, cls.OFS_MULT_FLOOR, cls.OFS_MULT_CEIL)
        result.ib_multiplier = cls._clamp(result.ib_multiplier, cls.IB_MULT_FLOOR, cls.IB_MULT_CEIL)
        result.total_multiplier = result.cd_multiplier * result.ofs_multiplier * result.ib_multiplier

        result.final_quality = cls._compute_final_quality(
            result.base_quality, result.cd_multiplier, result.ofs_multiplier, result.ib_multiplier
        )

        # COMPOUND threshold logic: MMR warning + flow alignment
        min_q, bump_note = cls._compute_threshold(base_min_q, result.ofs_mmr_warning, result.ofs_flow_aligned)
        result.adjusted_min_quality = min_q

        if result.final_quality < min_q:
            result.execute = False
            result.blocked_by = "QUALITY"
            result.reason = f"Quality {result.final_quality:.0f} below threshold {min_q:.0f}{bump_note}"
            return result

        result.execute = True
        result.reason = cls._build_success_reason("SHORT", result)
        return result

    @classmethod
    def _build_success_reason(cls, direction: str, result: TradeGateResult) -> str:
        reasons: List[str] = []

        if result.structure_flipped:
            flip_type = "red to green" if direction == "LONG" else "green to red"
            reasons.append(flip_type)

        # Keep the multiplier reasoning (still meaningful)
        if result.cd_multiplier > 1.0:
            reasons.append(f"CD +{(result.cd_multiplier - 1) * 100:.0f}%")
        elif result.cd_multiplier < 0.95:
            reasons.append(f"CD {(result.cd_multiplier - 1) * 100:.0f}%")

        if result.ofs_multiplier > 1.0:
            reasons.append(f"OFS +{(result.ofs_multiplier - 1) * 100:.0f}%")
        elif result.ofs_multiplier < 0.95:
            reasons.append(f"OFS {(result.ofs_multiplier - 1) * 100:.0f}%")

        if result.ib_multiplier > 1.0:
            reasons.append(f"IB +{(result.ib_multiplier - 1) * 100:.0f}%")
        elif result.ib_multiplier < 0.95:
            reasons.append(f"IB {(result.ib_multiplier - 1) * 100:.0f}%")

        base = f"{direction} Q={result.final_quality:.0f}"
        return f"{base} [{', '.join(reasons)}]" if reasons else base

    # =========================================================================
    # Convenience "only" checks (public API unchanged)
    # =========================================================================

    @classmethod
    def check_cd_only(cls, cd_state: CDState, direction: str, base_quality: float, setup_type: str = "unknown") -> CDGateResult:
        return CDGate.check(cd_state, direction, base_quality, setup_type)

    @classmethod
    def check_ofs_only(cls, ofs_score, ofs_decision, direction: str, base_quality: float) -> Tuple[bool, float, str, bool, bool]:
        return cls._apply_ofs_gate(ofs_score, ofs_decision, direction, base_quality)

    @classmethod
    def check_ib_only(cls, ib_analysis: IBAnalysis, direction: str, current_price: float, session_open: float) -> IBTradeImpact:
        ib_analyzer = cls._get_ib_analyzer()
        return ib_analyzer.get_trade_impact(ib_analysis, direction, current_price, session_open)


# =============================================================================
# STANDALONE FUNCTIONS (Convenience) — public API unchanged
# =============================================================================

def check_trade_gate(
    trade_decision,
    cd_state: CDState,
    ib_analysis: IBAnalysis,
    current_price: float,
    session_open: float,
    trigger_as_now: bool = False,
    min_quality: float = 50,
    ofs_score=None,
    ofs_decision=None,
    stock_ofs_score=None,
    stock_ofs_decision=None
) -> TradeGateResult:
    return TradeGate.should_execute(
        trade_decision=trade_decision,
        cd_state=cd_state,
        ib_analysis=ib_analysis,
        current_price=current_price,
        session_open=session_open,
        trigger_as_now=trigger_as_now,
        min_quality=min_quality,
        ofs_score=ofs_score,
        ofs_decision=ofs_decision,
        stock_ofs_score=stock_ofs_score,
        stock_ofs_decision=stock_ofs_decision
    )


def check_long_gate(
    trade_decision,
    cd_state: CDState,
    ib_analysis: IBAnalysis,
    current_price: float,
    session_open: float,
    trigger_as_now: bool = False,
    min_quality: float = 50,
    ofs_score=None,
    ofs_decision=None,
    stock_ofs_score=None,
    stock_ofs_decision=None
) -> TradeGateResult:
    return TradeGate.should_execute_long(
        trade_decision=trade_decision,
        cd_state=cd_state,
        ib_analysis=ib_analysis,
        current_price=current_price,
        session_open=session_open,
        trigger_as_now=trigger_as_now,
        min_quality=min_quality,
        ofs_score=ofs_score,
        ofs_decision=ofs_decision,
        stock_ofs_score=stock_ofs_score,
        stock_ofs_decision=stock_ofs_decision
    )


def check_short_gate(
    trade_decision,
    cd_state: CDState,
    ib_analysis: IBAnalysis,
    current_price: float,
    session_open: float,
    trigger_as_now: bool = False,
    min_quality: float = 50,
    ofs_score=None,
    ofs_decision=None,
    stock_ofs_score=None,
    stock_ofs_decision=None
) -> TradeGateResult:
    return TradeGate.should_execute_short(
        trade_decision=trade_decision,
        cd_state=cd_state,
        ib_analysis=ib_analysis,
        current_price=current_price,
        session_open=session_open,
        trigger_as_now=trigger_as_now,
        min_quality=min_quality,
        ofs_score=ofs_score,
        ofs_decision=ofs_decision,
        stock_ofs_score=stock_ofs_score,
        stock_ofs_decision=stock_ofs_decision
    )


# =============================================================================
# INTEGRATION HELPER (public API unchanged)
# =============================================================================

class TradeGateKeeper:
    """
    Helper class for integrating TradeGate into existing analyzer.
    Public API unchanged.
    """

    def __init__(self, min_quality: float = 50):
        self.min_quality = min_quality
        self._ib_analyzer = IBAnalyzer()

    def check(
        self,
        trade_decision,
        cd_state: CDState,
        ib_analysis: Optional[IBAnalysis],
        current_price: float,
        session_open: float,
        trigger_as_now: bool = False,
        ofs_score=None,
        ofs_decision=None,
        stock_ofs_score=None,
        stock_ofs_decision=None
    ) -> TradeGateResult:
        if ib_analysis is None:
            ib_analysis = IBAnalysis()  # neutral
        return TradeGate.should_execute(
            trade_decision=trade_decision,
            cd_state=cd_state,
            ib_analysis=ib_analysis,
            current_price=current_price,
            session_open=session_open,
            trigger_as_now=trigger_as_now,
            min_quality=self.min_quality,
            ofs_score=ofs_score,
            ofs_decision=ofs_decision,
            stock_ofs_score=stock_ofs_score,
            stock_ofs_decision=stock_ofs_decision
        )

    def check_long(
        self,
        trade_decision,
        cd_state: CDState,
        ib_analysis: Optional[IBAnalysis],
        current_price: float,
        session_open: float,
        trigger_as_now: bool = False,
        ofs_score=None,
        ofs_decision=None,
        stock_ofs_score=None,
        stock_ofs_decision=None
    ) -> TradeGateResult:
        if ib_analysis is None:
            ib_analysis = IBAnalysis()
        return TradeGate.should_execute_long(
            trade_decision=trade_decision,
            cd_state=cd_state,
            ib_analysis=ib_analysis,
            current_price=current_price,
            session_open=session_open,
            trigger_as_now=trigger_as_now,
            min_quality=self.min_quality,
            ofs_score=ofs_score,
            ofs_decision=ofs_decision,
            stock_ofs_score=stock_ofs_score,
            stock_ofs_decision=stock_ofs_decision
        )

    def check_short(
        self,
        trade_decision,
        cd_state: CDState,
        ib_analysis: Optional[IBAnalysis],
        current_price: float,
        session_open: float,
        trigger_as_now: bool = False,
        ofs_score=None,
        ofs_decision=None,
        stock_ofs_score=None,
        stock_ofs_decision=None
    ) -> TradeGateResult:
        if ib_analysis is None:
            ib_analysis = IBAnalysis()
        return TradeGate.should_execute_short(
            trade_decision=trade_decision,
            cd_state=cd_state,
            ib_analysis=ib_analysis,
            current_price=current_price,
            session_open=session_open,
            trigger_as_now=trigger_as_now,
            min_quality=self.min_quality,
            ofs_score=ofs_score,
            ofs_decision=ofs_decision,
            stock_ofs_score=stock_ofs_score,
            stock_ofs_decision=stock_ofs_decision
        )


# def test_ofs_gate_integration():
#     """
#     Integration test for OFS gate logic.
#     Tests various scenarios with mock OFS score and decision objects.
#     """
#     from dataclasses import dataclass
#
#     # Mock OFS score class
#     @dataclass
#     class MockOFSScore:
#         entry_quality_score: float = 50.0
#         long_score: float = 50.0
#         short_score: float = 50.0
#         net_score: float = 0.0
#         confidence: float = 60.0
#
#     # Mock OFS decision class
#     @dataclass
#     class MockOFSDecision:
#         effective_mmr: str = "TREND_NEUTRAL"
#         flow_direction: str = "neutral"
#         flow_energy: float = 50.0
#         exhaustion_score: float = 0.0
#         conviction: str = "medium"
#
#     print("\n" + "=" * 80)
#     print("OFS GATE INTEGRATION TESTS")
#     print("=" * 80)
#
#     test_cases = [
#         # Test 1: Strong bullish setup
#         # {
#         #     "name": "Strong Bullish - All Aligned",
#         #     "direction": "long",
#         #     "base_quality": 100.0,
#         #     "ofs_score": MockOFSScore(
#         #         entry_quality_score=80,
#         #         long_score=48.0,
#         #         short_score=30.0,
#         #         net_score=18.0,
#         #         confidence=100.0
#         #     ),
#         #     "ofs_decision": MockOFSDecision(
#         #         effective_mmr="DEFENSIVE_CHOP_RISK",
#         #         flow_direction="bull",
#         #         flow_energy=42.56,
#         #         exhaustion_score=12.0,
#         #         conviction="high"
#         #     ),
#         #     "stock_ofs_score": None,
#         #     "stock_ofs_decision": None
#         # },
#         #
#         # # Test 2: CHOP risk scenario
#         # {
#         #     "name": "CHOP Risk - Low Quality",
#         #     "direction": "long",
#         #     "base_quality": 70.0,
#         #     "ofs_score": MockOFSScore(
#         #         entry_quality_score=35.0,
#         #         long_score=40.0,
#         #         short_score=38.0,
#         #         net_score=2.0,
#         #         confidence=45.0
#         #     ),
#         #     "ofs_decision": MockOFSDecision(
#         #         effective_mmr="DEFENSIVE_CHOP_RISK",
#         #         flow_direction="neutral",
#         #         flow_energy=35.0,
#         #         exhaustion_score=15.0,
#         #         conviction="none"
#         #     ),
#         #     "stock_ofs_score": None,
#         #     "stock_ofs_decision": None
#         # },
#         #
#         # # Test 3: Momentum opposing trade
#         # {
#         #     "name": "Momentum Down vs Long",
#         #     "direction": "long",
#         #     "base_quality": 80.0,
#         #     "ofs_score": MockOFSScore(
#         #         entry_quality_score=55.0,
#         #         long_score=48.0,
#         #         short_score=52.0,
#         #         net_score=-4.0,
#         #         confidence=60.0
#         #     ),
#         #     "ofs_decision": MockOFSDecision(
#         #         effective_mmr="MOMENTUM_DOWN",
#         #         flow_direction="bear",
#         #         flow_energy=55.0,
#         #         exhaustion_score=8.0,
#         #         conviction="medium"
#         #     ),
#         #     "stock_ofs_score": None,
#         #     "stock_ofs_decision": None
#         # },
#
#         # Test 4: Stock divergence - Stock strong, ETF weak
#         {
#             "name": "Stock Divergence - Strong Stock",
#             "direction": "long",
#             "base_quality": 100.0,
#             "ofs_score": MockOFSScore(
#                 entry_quality_score=70.0,
#                 long_score=24,
#                 short_score=6,
#                 net_score=18,
#                 confidence=84.0
#             ),
#             "ofs_decision": MockOFSDecision(
#                 effective_mmr="DEFENSIVE_CHOP_RISK",
#                 flow_direction="bull",
#                 flow_energy=42.0,
#                 exhaustion_score=12.0,
#                 conviction="high"
#             ),
#             "stock_ofs_score": MockOFSScore(
#                 entry_quality_score=70.0,
#                 long_score=52.0,
#                 short_score=30.0,
#                 net_score=22.0,
#                 confidence=100
#             ),
#             "stock_ofs_decision": MockOFSDecision(
#                 effective_mmr="ROTATION_OR_BALANCE",
#                 flow_direction="bull",
#                 flow_energy=54.0,
#                 exhaustion_score=20.0,
#                 conviction="high"
#             )
#         },
#
#         # Test 5: Hard block scenario - Both weak + low confidence
#         {
#             "name": "Hard Block - ETF & Stock Weak",
#             "direction": "long",
#             "base_quality": 60.0,
#             "ofs_score": MockOFSScore(
#                 entry_quality_score=30.0,
#                 long_score=20.0,
#                 short_score=25.0,
#                 net_score=-5.0,
#                 confidence=40.0
#             ),
#             "ofs_decision": MockOFSDecision(
#                 effective_mmr="DEFENSIVE_CHOP_RISK",
#                 flow_direction="bear",
#                 flow_energy=30.0,
#                 exhaustion_score=20.0,
#                 conviction="none"
#             ),
#             "stock_ofs_score": MockOFSScore(
#                 entry_quality_score=25.0,
#                 long_score=22.0,
#                 short_score=28.0,
#                 net_score=-6.0,
#                 confidence=35.0
#             ),
#             "stock_ofs_decision": MockOFSDecision(
#                 effective_mmr="DEFENSIVE_CHOP_RISK",
#                 flow_direction="bear",
#                 flow_energy=28.0,
#                 exhaustion_score=22.0,
#                 conviction="none"
#             )
#         },
#
#         # # Test 6: Short setup - Strong bearish
#         # {
#         #     "name": "Strong Bearish - Short Setup",
#         #     "direction": "short",
#         #     "base_quality": 78.0,
#         #     "ofs_score": MockOFSScore(
#         #         entry_quality_score=60.0,
#         #         long_score=25.0,
#         #         short_score=58.0,
#         #         net_score=-15.0,
#         #         confidence=72.0
#         #     ),
#         #     "ofs_decision": MockOFSDecision(
#         #         effective_mmr="MOMENTUM_DOWN",
#         #         flow_direction="bear",
#         #         flow_energy=68.0,
#         #         exhaustion_score=3.0,
#         #         conviction="high"
#         #     ),
#         #     "stock_ofs_score": None,
#         #     "stock_ofs_decision": None
#         # },
#         #
#         # # Test 7: No OFS data
#         # {
#         #     "name": "No OFS Data",
#         #     "direction": "long",
#         #     "base_quality": 70.0,
#         #     "ofs_score": None,
#         #     "ofs_decision": None,
#         #     "stock_ofs_score": None,
#         #     "stock_ofs_decision": None
#         # }
#     ]
#
#     # Run tests
#     for i, test in enumerate(test_cases, 1):
#         print(f"\n{'-' * 80}")
#         print(f"Test {i}: {test['name']}")
#         print(f"{'-' * 80}")
#         print(f"Direction: {test['direction'].upper()}")
#         print(f"Base Quality: {test['base_quality']:.1f}")
#
#         passed, mult, reason, flow_aligned, mmr_warning = TradeGate._apply_ofs_gate(
#             ofs_score=test['ofs_score'],
#             ofs_decision=test['ofs_decision'],
#             direction=test['direction'],
#             base_quality=test['base_quality'],
#             stock_ofs_score=test.get('stock_ofs_score'),
#             stock_ofs_decision=test.get('stock_ofs_decision')
#         )
#
#         print(f"\nResults:")
#         print(f"  Passed: {passed}")
#         print(f"  Multiplier: {mult:.3f} ({(mult - 1) * 100:+.1f}%)")
#         print(f"  Flow Aligned: {flow_aligned}")
#         print(f"  MMR Warning: {mmr_warning}")
#         print(f"  Reason: {reason}")
#
#         # Calculate impact on quality
#         adjusted_quality = test['base_quality'] * mult
#         quality_change = adjusted_quality - test['base_quality']
#         print(f"\nQuality Impact:")
#         print(f"  Before: {test['base_quality']:.1f}")
#         print(f"  After: {adjusted_quality:.1f} ({quality_change:+.1f})")
#
#         if not passed:
#             print(f"\n  ⚠️  HARD BLOCKED")
#
#     print(f"\n{'=' * 80}")
#     print("OFS GATE INTEGRATION TESTS COMPLETE")
#     print(f"{'=' * 80}\n")
#
#
# if __name__ == "__main__":
#     # Run integration tests
#     test_ofs_gate_integration()
