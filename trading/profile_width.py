"""
Profile Width Analyzer
======================
Simple method to determine if a volume profile is narrow/compressed or wide.
"""

from enum import Enum
from dataclasses import dataclass
from typing import Optional, Tuple

from services.daily_stats_service import DailyStats


class ProfileWidth(Enum):
    VERY_COMPRESSED = "VERY_COMPRESSED"  # Squeeze, breakout imminent
    COMPRESSED = "COMPRESSED"  # Narrow consolidation
    NORMAL = "NORMAL"  # Typical range
    WIDE = "WIDE"  # Trending/volatile
    VERY_WIDE = "VERY_WIDE"  # High volatility


@dataclass
class ProfileWidthResult:
    width: ProfileWidth
    value_area_range: float  # VAH - VAL (absolute $)
    value_area_pct: float  # (VAH - VAL) / POC * 100
    width_vs_atr: float  # (VAH - VAL) / ATR
    day_range: float  # High - Low
    va_pct_of_day: float  # Value area as % of day range
    poc_location: float  # 0-1, where POC sits in value area (0.5 = centered)

    @property
    def is_compressed(self) -> bool:
        return self.width in (ProfileWidth.VERY_COMPRESSED, ProfileWidth.COMPRESSED)

    @property
    def is_wide(self) -> bool:
        return self.width in (ProfileWidth.WIDE, ProfileWidth.VERY_WIDE)

    def to_dict(self) -> dict:
        return {
            "width": self.width.name,
            "value_area_range": round(self.value_area_range, 4),
            "value_area_pct": round(self.value_area_pct, 2),
            "width_vs_atr": round(self.width_vs_atr, 2),
            "day_range": round(self.day_range, 4),
            "va_pct_of_day": round(self.va_pct_of_day, 2),
            "poc_location": round(self.poc_location, 2),
            "is_compressed": self.is_compressed,
            "is_wide": self.is_wide,
        }


def analyze_profile_width(
        stats: DailyStats,
        # ATR-based thresholds (primary method)
        very_compressed_atr: float = 0.25,
        compressed_atr: float = 0.4,
        wide_atr: float = 0.85,
        very_wide_atr: float = 1.2,
) -> Optional[ProfileWidthResult]:
    """
    Analyze profile width from DailyStats.

    Args:
        stats: DailyStats object with session_high (VAH), session_low (VAL), poc, atr
        very_compressed_atr: Width below this ATR multiple = very compressed
        compressed_atr: Width below this ATR multiple = compressed
        wide_atr: Width above this ATR multiple = wide
        very_wide_atr: Width above this ATR multiple = very wide

    Returns:
        ProfileWidthResult or None if missing required fields

    Example:
        stats = daily_stats_service.get_day_stats("NVDA", "2025-01-15")
        result = analyze_profile_width(stats)

        if result.is_compressed:
            print(f"Profile compressed at {result.width_vs_atr:.2f}x ATR - watch for breakout")
    """
    # Validate required fields
    vah = stats.session_high
    val = stats.session_low
    poc = stats.poc
    atr = stats.atr
    high = stats.high
    low = stats.low

    if any(v is None for v in [vah, val, poc, atr, high, low]):
        return None

    if atr <= 0 or poc <= 0:
        return None

    # Calculate metrics
    va_range = vah - val
    day_range = high - low

    # Avoid division by zero
    if day_range <= 0:
        day_range = va_range if va_range > 0 else 0.0001

    value_area_pct = (va_range / poc) * 100
    width_vs_atr = va_range / atr
    va_pct_of_day = (va_range / day_range) * 100 if day_range > 0 else 100.0

    # POC location within value area (0 = at VAL, 0.5 = centered, 1 = at VAH)
    if va_range > 0:
        poc_location = (poc - val) / va_range
        poc_location = max(0.0, min(1.0, poc_location))  # Clamp to 0-1
    else:
        poc_location = 0.5

    # Classify width based on ATR
    if width_vs_atr <= very_compressed_atr:
        width = ProfileWidth.VERY_COMPRESSED
    elif width_vs_atr <= compressed_atr:
        width = ProfileWidth.COMPRESSED
    elif width_vs_atr >= very_wide_atr:
        width = ProfileWidth.VERY_WIDE
    elif width_vs_atr >= wide_atr:
        width = ProfileWidth.WIDE
    else:
        width = ProfileWidth.NORMAL

    return ProfileWidthResult(
        width=width,
        value_area_range=va_range,
        value_area_pct=value_area_pct,
        width_vs_atr=width_vs_atr,
        day_range=day_range,
        va_pct_of_day=va_pct_of_day,
        poc_location=poc_location,
    )


def is_profile_compressed(
        stats: DailyStats,
        threshold_atr: float = 0.8,
) -> bool:
    """
    Quick check if profile is compressed.

    Args:
        stats: DailyStats object
        threshold_atr: Width below this ATR multiple = compressed

    Returns:
        True if compressed, False otherwise

    Example:
        if is_profile_compressed(stats):
            print("Consolidation - expect breakout")
    """
    result = analyze_profile_width(stats, compressed_atr=threshold_atr)
    return result.is_compressed if result else False


def get_profile_width_vs_atr(stats: DailyStats) -> Optional[float]:
    """
    Get just the width/ATR ratio.

    Returns:
        (VAH - VAL) / ATR, or None if missing data

    Example:
        width_atr = get_profile_width_vs_atr(stats)
        if width_atr and width_atr < 0.7:
            print(f"Tight profile: {width_atr:.2f}x ATR")
    """
    vah = stats.session_high
    val = stats.session_low
    atr = stats.atr

    if any(v is None for v in [vah, val, atr]) or atr <= 0:
        return None

    return (vah - val) / atr