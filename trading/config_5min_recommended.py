"""
Recommended Configuration for 5-Minute Bars

Key principle: Lookback counts in BARS need to scale to maintain
equivalent TIME windows when moving from 15-min to 5-min.

15-min bar → 5-min bar = 3x more bars for same time window
"""

from trading.bar_analyzer_enhanced import BarAnalyzerConfig
from trading.session_context import SessionConfig, VWAPSlopeConfig, IBOpenZoneConfig

# =============================================================================
# BAR ANALYZER CONFIG (5-MIN OPTIMIZED)
# =============================================================================

BAR_CONFIG_5MIN = BarAnalyzerConfig(
    # Body/wick ratios - UNCHANGED (scale-independent)
    strong_body_min=0.65,
    doji_body_max=0.15,
    weak_bar_upper_wick_min=0.35,
    hammer_wick_min=0.55,
    hammer_body_max=0.35,

    # Range thresholds - UNCHANGED (ATR-normalized)
    narrow_range_mult=0.6,
    wide_range_mult=1.5,

    # Trend lookback - INCREASED (was 10 bars = 150 min on 15-min)
    # Now: 25 bars × 5 min = 125 min (similar time window)
    trend_lookback=12, # was 10 → now 12 (60 min)
    min_trend_bars=4,  # was 3 → now 4 (20 min vs 15 min)

    # Extension - ADJUSTED
    extension_threshold=2.0,  # UNCHANGED (ATR-based)
    consecutive_for_extended=8,  # was 5 → now 8 (40 min vs 75 min)

    # Setup quality bonuses - UNCHANGED
    at_level_bonus=20.0,
    with_trend_bonus=15.0,

    # Consolidation - INCREASED lookbacks
    consol_min_bars=5,  # was 3 → now 5 (25 min)
    consol_range_max_atr=2.0,  # UNCHANGED
    squeeze_range_max_atr=1.2,  # UNCHANGED
    narrow_bar_threshold=0.7,  # UNCHANGED
    contraction_threshold=30.0,  # UNCHANGED
    coil_min_points=3,  # was 2 → now 3
    # NEW: Consolidation edge vs middle gating (for mean-reversion vs chop suppression)
    consol_edge_pct= 0.20,  # <=20% from range low/high counts as "at edge"
    consol_middle_low = 0.35,  # 35%..65% is "middle" (worst area to trade)
    consol_middle_high = 0.65,

    # Volume thresholds - UNCHANGED (relative measures)
    rvol_high=1.5,
    rvol_low=0.7,
    vol_z_spike=1.5,
    delta_confidence_min=60,
    flow_energy_min=50,

    # Impulse thresholds - UNCHANGED (ATR-normalized)
    impulse_threshold=1.0,
    strong_impulse_threshold=1.3,
    impulse_body_min=0.5,

    # Two-bar pattern - UNCHANGED
    similar_price_tolerance_atr=0.3,
    require_multi_bar_pattern=False, # only for etf run
)

# =============================================================================
# VWAP SLOPE CONFIG (5-MIN OPTIMIZED)
# =============================================================================

VWAP_SLOPE_CONFIG_5MIN = VWAPSlopeConfig(
    # Lookback - INCREASED (was 5 bars = 75 min on 15-min)
    # Now: 12 bars × 5 min = 60 min
    lookback_bars=12,

    # Slope thresholds - MAY NEED TUNING
    # 5-min bars have more noise, so slightly widen thresholds
    slope_threshold=0.012,  # was 0.015 → slightly tighter (more sensitive)
    strong_slope_threshold=0.030,  # was 0.035 → slightly tighter

    # Acceleration detection - INCREASED
    acceleration_lookback=5,  # was 3 → now 5 (25 min)

    # Trade filtering - UNCHANGED
    block_strong_counter=True,
    block_counter_below_vwap=True,

    # Quality adjustments - UNCHANGED
    aligned_quality_boost=1.10,
    counter_quality_penalty=0.85,
    strong_counter_penalty=0.70,
    decel_counter_allowance=0.95,

    # Early session - KEEP SAME (time-based, not bar-based)
    early_session_minutes=30,
    early_session_weight=0.5,
)

# =============================================================================
# SESSION CONFIG (5-MIN OPTIMIZED)
# =============================================================================

SESSION_CONFIG_5MIN = SessionConfig(
    # Time settings - UNCHANGED (already in minutes)
    ib_period_minutes=15,  # 15-min IB = 3 bars on 5-min
    early_session_minutes=45,  # Still 45 minutes
    late_session_minutes=90,  # Still 90 minutes before close
    rth_duration_minutes=390,  # 6.5 hours unchanged

    # Impulse thresholds - UNCHANGED (ATR-normalized)
    impulse_threshold=1.0,
    strong_impulse_threshold=1.3,
    weak_bar_threshold=0.5,

    # Balance/overlap - INCREASED
    # was 8 bars = 120 min on 15-min
    # now 20 bars = 100 min on 5-min
    overlap_lookback=20,
    balance_threshold=0.55,  # UNCHANGED
    chop_rotation_threshold=6,  # was 4 → now 6 (more rotations expected)

    # Trend - ADJUSTED
    trend_impulse_min=4,  # was 3 → now 4 (need more impulses)
    trend_persistence_threshold=60,  # UNCHANGED

    # Extension - UNCHANGED (ATR-based)
    extended_atr_threshold=1.5,
    exhaustion_atr_threshold=1.25,

    # Breakout - INCREASED (bar counts)
    breakout_hold_bars=3,
    failed_breakout_bars=3,

    # ORB mode - UNCHANGED
    orb_mode=False,

    # VWAP slope config
    vwap_slope=VWAP_SLOPE_CONFIG_5MIN,

    # IB Open Zone config - UNCHANGED
    ib_open_zone=IBOpenZoneConfig(),

# IB Trading controls (NEW)
    allow_ib_trades = True,           # Enable/disable IB trades
    ib_quality_penalty = 0.6,        # Quality multiplier during IB
    ib_min_quality =  70,             # Minimum quality threshold
    ib_position_mult= 0.5,          # Position size during IB
)


# =============================================================================
# ORB (Opening Range Breakout) PRESETS FOR 5-MIN
# =============================================================================

def orb_15min_5minbars() -> SessionConfig:
    """15-min Opening Range on 5-min bars (3 bars for IB)"""
    return SessionConfig(
        ib_period_minutes=15,  # 3 bars
        early_session_minutes=45,
        orb_mode=True,
        breakout_hold_bars=4,  # 20 min
        failed_breakout_bars=2,  # 10 min
        overlap_lookback=15,
        vwap_slope=VWAP_SLOPE_CONFIG_5MIN,
    )


def orb_30min_5minbars() -> SessionConfig:
    """30-min Opening Range on 5-min bars (6 bars for IB)"""
    return SessionConfig(
        ib_period_minutes=30,  # 6 bars
        early_session_minutes=60,
        orb_mode=True,
        breakout_hold_bars=6,  # 30 min
        failed_breakout_bars=3,  # 15 min
        overlap_lookback=18,
        vwap_slope=VWAP_SLOPE_CONFIG_5MIN,
    )


# =============================================================================
# USAGE EXAMPLE
# =============================================================================

if __name__ == "__main__":
    from bar_analyzer_enhanced import BarAnalyzer
    from session_context import SessionContextBuilder
    from bar_analyzer_session_integration import SessionAwareBarAnalyzer

    # Create 5-min optimized analyzer
    analyzer = SessionAwareBarAnalyzer(
        bar_config=BAR_CONFIG_5MIN,
        session_config=SESSION_CONFIG_5MIN
    )

    # Create session with 5-min timeframe
    ctx = analyzer.create_session(
        session_date="2025-01-15",
        prior_close=100.0,
        daily_atr=3.0,
        bar_timeframe_minutes=5  # <-- KEY: Set to 5
    )

    print("5-min Config Summary:")
    print(
        f"  IB Period: {SESSION_CONFIG_5MIN.ib_period_minutes} min = {SESSION_CONFIG_5MIN.ib_period_minutes // 5} bars")
    print(f"  Trend Lookback: {BAR_CONFIG_5MIN.trend_lookback} bars = {BAR_CONFIG_5MIN.trend_lookback * 5} min")
    print(
        f"  VWAP Slope Lookback: {VWAP_SLOPE_CONFIG_5MIN.lookback_bars} bars = {VWAP_SLOPE_CONFIG_5MIN.lookback_bars * 5} min")
    print(
        f"  Overlap Lookback: {SESSION_CONFIG_5MIN.overlap_lookback} bars = {SESSION_CONFIG_5MIN.overlap_lookback * 5} min")
    print(
        f"  Breakout Hold: {SESSION_CONFIG_5MIN.breakout_hold_bars} bars = {SESSION_CONFIG_5MIN.breakout_hold_bars * 5} min")