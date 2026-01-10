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
    blocked_by: str = ""                 # "TRADE_DECISION" | "CD" | "IB" | "QUALITY" | ""
    is_hard_block: bool = False

    # Original TradeDecision result
    trade_decision_passed: bool = False
    trade_decision_reason: str = ""

    # CD Gate result
    cd_passed: bool = True
    cd_multiplier: float = 1.0
    cd_reason: str = ""
    cd_state_summary: str = ""

    # IB Gate result
    ib_multiplier: float = 1.0
    ib_reason: str = ""
    ib_bias: str = ""
    structure_flipped: bool = False

    # Price context
    price_vs_open: str = ""              # "above" | "below"
    current_price: float = 0.0
    session_open: float = 0.0

    # Quality breakdown
    base_quality: float = 0.0
    quality_after_cd: float = 0.0
    quality_after_ib: float = 0.0
    total_multiplier: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "execute": self.execute,
            "direction": self.direction,
            "final_quality": round(self.final_quality, 1),
            "reason": self.reason,
            "blocked_by": self.blocked_by,
            "is_hard_block": self.is_hard_block,
            "td_passed": self.trade_decision_passed,
            "cd_passed": self.cd_passed,
            "cd_mult": round(self.cd_multiplier, 2),
            "ib_mult": round(self.ib_multiplier, 2),
            "total_mult": round(self.total_multiplier, 2),
            "structure_flipped": self.structure_flipped,
        }

    def write_to(self, notes: List[str], prefix: str = "") -> None:
        """Write gate result to log notes."""
        p = prefix
        status = "✅ EXECUTE" if self.execute else "❌ BLOCKED"
        notes.append(f"{p}[GATE_RESULT] {status} {self.direction.upper()} Q={self.final_quality:.0f}")
        notes.append(f"{p}[GATE_QUALITY] base={self.base_quality:.0f} → cd={self.quality_after_cd:.0f} → ib={self.quality_after_ib:.0f} → final={self.final_quality:.0f}")
        notes.append(f"{p}[GATE_MULTS] cd={self.cd_multiplier:.2f} ib={self.ib_multiplier:.2f} total={self.total_multiplier:.2f}")

        if self.structure_flipped:
            notes.append(f"{p}[GATE_STRUCTURE] Flipped: price {self.price_vs_open} open")

        notes.append(f"{p}[GATE_TD] passed={self.trade_decision_passed} | {self.trade_decision_reason}")
        notes.append(f"{p}[GATE_CD] passed={self.cd_passed} | {self.cd_reason}")
        notes.append(f"{p}[GATE_IB] bias={self.ib_bias} | {self.ib_reason}")

        if self.blocked_by:
            notes.append(f"{p}[GATE_BLOCK] by={self.blocked_by} hard={self.is_hard_block}")

        notes.append(f"{p}[GATE_REASON] {self.reason}")

    def to_one_liner(self) -> str:
        """Single line summary."""
        status = "EXEC" if self.execute else "BLOCK"
        return (
            f"[{status}] {self.direction.upper()} Q={self.final_quality:.0f} "
            f"(cd={self.cd_multiplier:.2f} ib={self.ib_multiplier:.2f}) "
            f"| {self.reason[:50]}"
        )


# =============================================================================
# TRADE GATE (STATELESS)
# =============================================================================

class TradeGate:
    """
    Stateless trade gate.

    All methods are class methods - no instance state.
    Pass CDState and IBAnalysis to each method.

    Hierarchy:
    1. TradeDecision checks (structure, session, volume, etc.)
    2. CD Gate (can hard block)
    3. IB adjustment (soft penalty/bonus)
    4. Quality threshold
    """

    # Configuration (class-level defaults)
    MIN_QUALITY_THRESHOLD = 50

    # Shared IB analyzer instance (lazy loaded)
    _ib_analyzer: IBAnalyzer = None

    @classmethod
    def _get_ib_analyzer(cls) -> IBAnalyzer:
        """Lazy-load IB analyzer."""
        if cls._ib_analyzer is None:
            cls._ib_analyzer = IBAnalyzer()
        return cls._ib_analyzer

    @classmethod
    def should_execute(
        cls,
        trade_decision,              # TradeDecision dataclass
        cd_state: CDState,           # Current CD state
        ib_analysis: IBAnalysis,     # IB analysis for session
        current_price: float,
        session_open: float,
        trigger_as_now: bool = False,
        min_quality: float = None
    ) -> TradeGateResult:
        """
        Check if trade should execute.

        Delegates to direction-specific methods based on TradeDecision.direction.

        Args:
            trade_decision: TradeDecision from your analyzer
            cd_state: Current CDState from cd_tracker.get_state()
            ib_analysis: IBAnalysis for current session
            current_price: Current price
            session_open: Session open price
            trigger_as_now: Treat trigger as immediate execution
            min_quality: Override minimum quality threshold

        Returns:
            TradeGateResult
        """
        direction = trade_decision.direction

        if direction == "long":
            return cls.should_execute_long(
                trade_decision, cd_state, ib_analysis,
                current_price, session_open, trigger_as_now, min_quality
            )

        elif direction == "short":
            return cls.should_execute_short(
                trade_decision, cd_state, ib_analysis,
                current_price, session_open, trigger_as_now, min_quality
            )

        elif direction == "either":
            # Try both, return first that passes
            long_result = cls.should_execute_long(
                trade_decision, cd_state, ib_analysis,
                current_price, session_open, trigger_as_now, min_quality
            )
            if long_result.execute:
                return long_result

            short_result = cls.should_execute_short(
                trade_decision, cd_state, ib_analysis,
                current_price, session_open, trigger_as_now, min_quality
            )
            if short_result.execute:
                return short_result

            # Neither passed - return the one with better quality
            if long_result.final_quality >= short_result.final_quality:
                return long_result
            return short_result

        else:
            # direction == "none"
            result = TradeGateResult()
            result.direction = "none"
            result.reason = trade_decision.blocked_by or "No trade direction"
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
        min_quality: float = None
    ) -> TradeGateResult:
        """
        Check if LONG trade should execute.

        Flow:
        1. TradeDecision.should_execute_long()
        2. CDGate.check()
        3. IB impact
        4. Quality threshold
        """
        min_q = min_quality if min_quality is not None else cls.MIN_QUALITY_THRESHOLD

        result = TradeGateResult()
        result.direction = "long"
        result.current_price = current_price
        result.session_open = session_open
        result.price_vs_open = "above" if current_price > session_open else "below"
        result.base_quality = trade_decision.adjusted_quality

        # =====================================================================
        # STEP 1: TradeDecision check
        # =====================================================================
        td_execute, td_reason = trade_decision.should_execute_long(trigger_as_now)
        result.trade_decision_passed = td_execute
        result.trade_decision_reason = td_reason

        if not td_execute:
            result.execute = False
            result.blocked_by = "TRADE_DECISION"
            result.reason = td_reason
            result.final_quality = 0
            return result

        # =====================================================================
        # STEP 2: CD Gate (hard gate)
        # =====================================================================
        cd_result = CDGate.check(cd_state, "long", result.base_quality, trade_decision.setup.value)

        result.cd_passed = cd_result.passed
        result.cd_multiplier = cd_result.quality_multiplier
        result.cd_reason = cd_result.reason
        result.cd_state_summary = cd_state.to_log_string()

        if not cd_result.passed:
            result.execute = False
            result.blocked_by = "CD"
            result.is_hard_block = cd_result.is_hard_block
            result.reason = f"CD blocked: {cd_result.reason}"
            result.final_quality = 0
            return result

        result.quality_after_cd = result.base_quality * result.cd_multiplier

        # =====================================================================
        # STEP 3: IB Impact (soft gate)
        # =====================================================================
        ib_analyzer = cls._get_ib_analyzer()
        ib_impact = ib_analyzer.get_trade_impact(
            ib_analysis, "long", current_price, session_open
        )

        result.ib_bias = ib_analysis.bias.value if hasattr(ib_analysis.bias, 'value') else str(ib_analysis.bias)
        result.structure_flipped = ib_impact.structure_flipped

        # If structure flipped (red to green), reduce IB penalty
        if ib_impact.structure_flipped:
            result.ib_multiplier = 0.95
            result.ib_reason = "Red to green - IB penalty reduced"
        else:
            result.ib_multiplier = ib_impact.quality_multiplier
            result.ib_reason = ib_impact.reason

        result.quality_after_ib = result.quality_after_cd * result.ib_multiplier

        # =====================================================================
        # STEP 4: Final quality
        # =====================================================================
        result.total_multiplier = result.cd_multiplier * result.ib_multiplier
        result.final_quality = result.base_quality * result.total_multiplier

        # Quality threshold
        if result.final_quality < min_q:
            result.execute = False
            result.blocked_by = "QUALITY"
            result.reason = f"Quality {result.final_quality:.0f} below threshold {min_q}"
            return result

        # =====================================================================
        # PASSED - Build success reason
        # =====================================================================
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
        min_quality: float = None
    ) -> TradeGateResult:
        """
        Check if SHORT trade should execute.

        Flow:
        1. TradeDecision.should_execute_short()
        2. CDGate.check()
        3. IB impact
        4. Quality threshold
        """
        min_q = min_quality if min_quality is not None else cls.MIN_QUALITY_THRESHOLD

        result = TradeGateResult()
        result.direction = "short"
        result.current_price = current_price
        result.session_open = session_open
        result.price_vs_open = "above" if current_price > session_open else "below"
        result.base_quality = trade_decision.adjusted_quality

        # =====================================================================
        # STEP 1: TradeDecision check
        # =====================================================================
        td_execute, td_reason = trade_decision.should_execute_short(trigger_as_now)
        result.trade_decision_passed = td_execute
        result.trade_decision_reason = td_reason

        if not td_execute:
            result.execute = False
            result.blocked_by = "TRADE_DECISION"
            result.reason = td_reason
            result.final_quality = 0
            return result

        # =====================================================================
        # STEP 2: CD Gate (hard gate)
        # =====================================================================
        cd_result = CDGate.check(cd_state, "short", result.base_quality)

        result.cd_passed = cd_result.passed
        result.cd_multiplier = cd_result.quality_multiplier
        result.cd_reason = cd_result.reason
        result.cd_state_summary = cd_state.to_log_string()

        if not cd_result.passed:
            result.execute = False
            result.blocked_by = "CD"
            result.is_hard_block = cd_result.is_hard_block
            result.reason = f"CD blocked: {cd_result.reason}"
            result.final_quality = 0
            return result

        result.quality_after_cd = result.base_quality * result.cd_multiplier

        # =====================================================================
        # STEP 3: IB Impact (soft gate)
        # =====================================================================
        ib_analyzer = cls._get_ib_analyzer()
        ib_impact = ib_analyzer.get_trade_impact(
            ib_analysis, "short", current_price, session_open
        )

        result.ib_bias = ib_analysis.bias.value if hasattr(ib_analysis.bias, 'value') else str(ib_analysis.bias)
        result.structure_flipped = ib_impact.structure_flipped

        # If structure flipped (green to red), reduce IB penalty
        if ib_impact.structure_flipped:
            result.ib_multiplier = 0.95
            result.ib_reason = "Green to red - IB penalty reduced"
        else:
            result.ib_multiplier = ib_impact.quality_multiplier
            result.ib_reason = ib_impact.reason

        result.quality_after_ib = result.quality_after_cd * result.ib_multiplier

        # =====================================================================
        # STEP 4: Final quality
        # =====================================================================
        result.total_multiplier = result.cd_multiplier * result.ib_multiplier
        result.final_quality = result.base_quality * result.total_multiplier

        # Quality threshold
        if result.final_quality < min_q:
            result.execute = False
            result.blocked_by = "QUALITY"
            result.reason = f"Quality {result.final_quality:.0f} below threshold {min_q}"
            return result

        # =====================================================================
        # PASSED - Build success reason
        # =====================================================================
        result.execute = True
        result.reason = cls._build_success_reason("SHORT", result)

        return result

    @classmethod
    def _build_success_reason(cls, direction: str, result: TradeGateResult) -> str:
        """Build success reason string."""
        reasons = []

        if result.structure_flipped:
            flip_type = "red to green" if direction == "LONG" else "green to red"
            reasons.append(flip_type)

        if result.cd_multiplier > 1.0:
            reasons.append(f"CD +{(result.cd_multiplier - 1) * 100:.0f}%")
        elif result.cd_multiplier < 0.95:
            reasons.append(f"CD {(result.cd_multiplier - 1) * 100:.0f}%")

        if result.ib_multiplier > 1.0:
            reasons.append(f"IB +{(result.ib_multiplier - 1) * 100:.0f}%")
        elif result.ib_multiplier < 0.95:
            reasons.append(f"IB {(result.ib_multiplier - 1) * 100:.0f}%")

        base = f"{direction} Q={result.final_quality:.0f}"
        if reasons:
            return f"{base} [{', '.join(reasons)}]"
        return base

    # =========================================================================
    # CD-ONLY CHECK (Skip TradeDecision and IB)
    # =========================================================================

    @classmethod
    def check_cd_only(
        cls,
        cd_state: CDState,
        direction: str,
        base_quality: float,
        setup_type: str = 'unknown'
    ) -> CDGateResult:
        """
        Quick CD-only gate check.

        Use when you just need CD gate without full TradeDecision.
        """
        return CDGate.check(cd_state, direction, base_quality, setup_type)

    # =========================================================================
    # IB-ONLY CHECK (Skip TradeDecision and CD)
    # =========================================================================

    @classmethod
    def check_ib_only(
        cls,
        ib_analysis: IBAnalysis,
        direction: str,
        current_price: float,
        session_open: float
    ) -> IBTradeImpact:
        """
        Quick IB-only impact check.

        Use when you just need IB impact without full gating.
        """
        ib_analyzer = cls._get_ib_analyzer()
        return ib_analyzer.get_trade_impact(
            ib_analysis, direction, current_price, session_open
        )


# =============================================================================
# STANDALONE FUNCTIONS (Convenience)
# =============================================================================

def check_trade_gate(
    trade_decision,
    cd_state: CDState,
    ib_analysis: IBAnalysis,
    current_price: float,
    session_open: float,
    trigger_as_now: bool = False,
    min_quality: float = 50
) -> TradeGateResult:
    """
    Standalone function to check trade gate.

    Convenience wrapper around TradeGate.should_execute().
    """
    return TradeGate.should_execute(
        trade_decision=trade_decision,
        cd_state=cd_state,
        ib_analysis=ib_analysis,
        current_price=current_price,
        session_open=session_open,
        trigger_as_now=trigger_as_now,
        min_quality=min_quality
    )


def check_long_gate(
    trade_decision,
    cd_state: CDState,
    ib_analysis: IBAnalysis,
    current_price: float,
    session_open: float,
    trigger_as_now: bool = False,
    min_quality: float = 50
) -> TradeGateResult:
    """Check long gate specifically."""
    return TradeGate.should_execute_long(
        trade_decision=trade_decision,
        cd_state=cd_state,
        ib_analysis=ib_analysis,
        current_price=current_price,
        session_open=session_open,
        trigger_as_now=trigger_as_now,
        min_quality=min_quality
    )


def check_short_gate(
    trade_decision,
    cd_state: CDState,
    ib_analysis: IBAnalysis,
    current_price: float,
    session_open: float,
    trigger_as_now: bool = False,
    min_quality: float = 50
) -> TradeGateResult:
    """Check short gate specifically."""
    return TradeGate.should_execute_short(
        trade_decision=trade_decision,
        cd_state=cd_state,
        ib_analysis=ib_analysis,
        current_price=current_price,
        session_open=session_open,
        trigger_as_now=trigger_as_now,
        min_quality=min_quality
    )

# =============================================================================
# INTEGRATION HELPERS
# =============================================================================

class TradeGateKeeper:
    """
    Helper class for integrating TradeGate into existing analyzer.
    """

    def __init__(self, min_quality: float = 50):
        self.min_quality = min_quality
        self._ib_analyzer = IBAnalyzer()

    def check(
            self,
            trade_decision,
            cd_state : CDState,  # CDTracker
            ib_analysis: Optional[IBAnalysis],
            current_price: float,
            session_open: float,
            trigger_as_now: bool = False
    ) -> TradeGateResult:
        """
        Check trade through all gates.

        If ib_analysis is None, uses neutral IB.
        """
        if ib_analysis is None:
            ib_analysis = IBAnalysis()  # Neutral

        return TradeGate.should_execute(
            trade_decision=trade_decision,
            cd_state=cd_state,
            ib_analysis=ib_analysis,
            current_price=current_price,
            session_open=session_open,
            trigger_as_now=trigger_as_now,
            min_quality=self.min_quality
        )

    def check_long(
            self,
            trade_decision,
            cd_state : CDState,
            ib_analysis: Optional[IBAnalysis],
            current_price: float,
            session_open: float,
            trigger_as_now: bool = False
    ) -> TradeGateResult:
        """Check long specifically."""
        if ib_analysis is None:
            ib_analysis = IBAnalysis()

        return TradeGate.should_execute_long(
            trade_decision=trade_decision,
            cd_state=cd_state,
            ib_analysis=ib_analysis,
            current_price=current_price,
            session_open=session_open,
            trigger_as_now=trigger_as_now,
            min_quality=self.min_quality
        )

    def check_short(
            self,
            trade_decision,
            cd_state : CDState,
            ib_analysis: Optional[IBAnalysis],
            current_price: float,
            session_open: float,
            trigger_as_now: bool = False
    ) -> TradeGateResult:
        """Check short specifically."""
        if ib_analysis is None:
            ib_analysis = IBAnalysis()

        return TradeGate.should_execute_short(
            trade_decision=trade_decision,
            cd_state=cd_state,
            ib_analysis=ib_analysis,
            current_price=current_price,
            session_open=session_open,
            trigger_as_now=trigger_as_now,
            min_quality=self.min_quality
        )



# =============================================================================
# EXAMPLE USAGE
# =============================================================================

def example_usage():
    """Example showing stateless usage."""
    from trading.cum_delta_tracker import CDTracker, CDState
    from trading.ib_analyzer import IBAnalysis, IBBias

    # === Setup ===
    cd_tracker = CDTracker()
    session_open = 598.00

    # Simulate some bars
    class MockCandle:
        def __init__(self, delta, volume=10000):
            self.delta_proxy = delta
            self.volume = volume

    for _ in range(10):
        cd_tracker.update(MockCandle(-500))

    # Get current state
    cd_state = cd_tracker.get_state()

    # IB Analysis
    ib_analysis = IBAnalysis()
    ib_analysis.bias = IBBias.BEARISH
    ib_analysis.strength = "moderate"

    # Mock TradeDecision
    class MockTD:
        direction = "long"
        adjusted_quality = 70
        blocked_by = None

        def should_execute_long(self, trigger_as_now=False):
            return True, "Long ready"

        def should_execute_short(self, trigger_as_now=False):
            return False, "Not short"

    trade_decision = MockTD()
    current_price = 594.00

    # === Gate Check (Stateless) ===
    result = TradeGate.should_execute(
        trade_decision=trade_decision,
        cd_state=cd_state,
        ib_analysis=ib_analysis,
        current_price=current_price,
        session_open=session_open
    )

    print("=" * 60)
    print("STATELESS TRADE GATE")
    print("=" * 60)
    print(f"Execute: {result.execute}")
    print(f"Direction: {result.direction}")
    print(f"Final Quality: {result.final_quality:.1f}")
    print(f"Blocked By: {result.blocked_by or 'None'}")
    print(f"Reason: {result.reason}")
    print()
    print(f"Quality Flow:")
    print(f"  Base: {result.base_quality:.0f}")
    print(f"  × CD ({result.cd_multiplier:.2f}): {result.quality_after_cd:.0f}")
    print(f"  × IB ({result.ib_multiplier:.2f}): {result.quality_after_ib:.0f}")
    print(f"  = Final: {result.final_quality:.0f}")
    print()
    print(f"CD State: {cd_state.to_log_string()}")


if __name__ == "__main__":
    example_usage()