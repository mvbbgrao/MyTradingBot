
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum, auto
from typing import List, Optional
from services.candle_models import Candle

class TrendRegime(Enum):
    CHOP = auto()
    TREND_UP = auto()
    TREND_DOWN = auto()
    UNKNOWN = auto()

@dataclass
class TFRegimeResult:
    regime: TrendRegime
    avg_adx: float
    di_flips: int
    dominant_dir: int   # +1 bull, -1 bear, 0 none


@dataclass
class MTFRegimeResult:
    htf: TFRegimeResult              # 15m
    ltf: TFRegimeResult              # 5m
    combined_regime: TrendRegime
    trend_score: float               # -100..+100 (short ↔ long)
    chop_score: float                # 0..100

class TrendAnalyzer:
    def _di_direction(self, candle: Candle, deadband: float = 2.0) -> int:
        """
        Returns:
          +1 if DI+ dominates
          -1 if DI- dominates
           0 if no clear edge
        """
        if candle.di_plus is None or candle.di_minus is None:
            return 0

        diff = candle.di_plus - candle.di_minus
        if diff > deadband:
            return 1
        elif diff < -deadband:
            return -1
        else:
            return 0

    def _find_htf_index_for_ltf_ts(
            self, htf_candles: List[Candle],
            ltf_ts: datetime
    ) -> Optional[int]:
        """
        Find the index in htf_candles (15m) whose timestamp is the last
        one <= ltf_ts (5m candle timestamp).
        Assumes both lists are sorted oldest -> newest.
        """
        idx = None
        for i, c in enumerate(htf_candles):
            if c.timestamp <= ltf_ts:
                idx = i
            else:
                break
        return idx

    def get_ltf_indices_for_htf_candle(
            self, candles_5m: List[Candle],
            htf_start_ts,
            htf_duration_minutes: int = 15,
    ) -> List[int]:
        """
        Returns indices of 5m candles whose timestamp falls inside the
        15m candle that starts at `htf_start_ts` and lasts `htf_duration_minutes`.
        """
        start = htf_start_ts
        end = htf_start_ts + timedelta(minutes=htf_duration_minutes)

        indices: List[int] = []
        for i, c in enumerate(candles_5m):
            if c.timestamp >= end:
                break
            if start <= c.timestamp < end:
                indices.append(i)
        return indices

    def classify_tf_regime(
            self, candles: List[Candle],
            idx: int,
            lookback: int = 10,
            adx_chop_threshold: float = 20.0,
            min_trend_adx: float = 22.0,
            max_allowed_flips_in_trend: int = 2,
            deadband: float = 2.0,
    ) -> TFRegimeResult:
        """
        Classify regime on a single timeframe around candles[idx].
        - CHOP: ADX mostly low AND DI direction flips often
        - TREND_UP / TREND_DOWN: ADX elevated AND DI direction stable
        """
        n = len(candles)
        if n == 0 or idx <= 0 or idx >= n:
            return TFRegimeResult(TrendRegime.UNKNOWN, 0.0, 0, 0)

        start = max(0, idx - lookback + 1)
        window = candles[start:idx + 1]

        adx_vals: List[float] = []
        dirs: List[int] = []

        for c in window:
            if c.adx is not None:
                adx_vals.append(c.adx)
            dirs.append(self._di_direction(c, deadband=deadband))

        if not adx_vals:
            return TFRegimeResult(TrendRegime.UNKNOWN, 0.0, 0, 0)

        # --- ADX stats ---
        avg_adx = sum(adx_vals) / len(adx_vals)
        below_chop_frac = sum(1 for v in adx_vals if v < adx_chop_threshold) / len(adx_vals)

        # --- DI flips ---
        flips = 0
        last_dir: Optional[int] = None
        for d in dirs:
            if d == 0:
                continue
            if last_dir is None:
                last_dir = d
            elif d != last_dir:
                flips += 1
                last_dir = d

        # --- dominant direction (last non-zero) ---
        dominant_dir = 0
        for d in reversed(dirs):
            if d != 0:
                dominant_dir = d
                break

        # --- classify ---
        # CHOP: mostly low ADX + multiple flips
        if below_chop_frac > 0.75 and flips > 2:
            regime = TrendRegime.CHOP

        # TREND: elevated ADX + limited flips + clear direction
        elif dominant_dir != 0 and avg_adx >= min_trend_adx and flips <= max_allowed_flips_in_trend:
            regime = TrendRegime.TREND_UP if dominant_dir > 0 else TrendRegime.TREND_DOWN

        else:
            regime = TrendRegime.UNKNOWN

        return TFRegimeResult(regime=regime, avg_adx=avg_adx, di_flips=flips, dominant_dir=dominant_dir)

    def classify_mtf_regime(
            self, candles_5m: List[Candle],
            candles_15m: List[Candle],
            idx_5m: int,
            *,
            htf_lookback: int = 10,
            ltf_lookback: int = 10,
    ) -> Optional[MTFRegimeResult]:
        """
        Multi-timeframe regime classifier:
        - HTF = 15m
        - LTF = 5m (entry timeframe)

        Returns combined regime + scores for use in filters.
        """
        if not candles_5m or not candles_15m:
            return None
        if idx_5m <= 0 or idx_5m >= len(candles_5m):
            return None

        ltf_candle = candles_5m[idx_5m]

        # Map 5m candle timestamp to corresponding 15m index
        htf_idx = self._find_htf_index_for_ltf_ts(candles_15m, ltf_candle.timestamp)
        if htf_idx is None or htf_idx <= 0:
            return None

        # Classify each timeframe independently
        htf_res = self.classify_tf_regime(
            candles_15m,
            htf_idx,
            lookback=htf_lookback,
            adx_chop_threshold=20.0,
            min_trend_adx=22.0,
            max_allowed_flips_in_trend=2,
            deadband=2.0,
        )

        ltf_res = self.classify_tf_regime(
            candles_5m,
            idx_5m,
            lookback=ltf_lookback,
            adx_chop_threshold=18.0,  # slightly lower for 5m
            min_trend_adx=20.0,
            max_allowed_flips_in_trend=3,
            deadband=2.0,
        )

        # --- Combine regimes into a single decision ---

        # Base score from HTF
        if htf_res.regime == TrendRegime.TREND_UP:
            base = 60.0
        elif htf_res.regime == TrendRegime.TREND_DOWN:
            base = -60.0
        elif htf_res.regime == TrendRegime.CHOP:
            base = 0.0
        else:
            base = 0.0

        # Adjust score using LTF
        if ltf_res.regime == TrendRegime.TREND_UP:
            base += 20.0
        elif ltf_res.regime == TrendRegime.TREND_DOWN:
            base -= 20.0
        elif ltf_res.regime == TrendRegime.CHOP:
            # LTF chop reduces confidence in trend
            base *= 0.7

        # Clamp trend_score
        trend_score = max(-100.0, min(100.0, base))

        # Chop score: high when HTF or both show chop
        chop_score = 0.0
        if htf_res.regime == TrendRegime.CHOP:
            chop_score = 70.0
        if ltf_res.regime == TrendRegime.CHOP:
            chop_score = max(chop_score, 40.0)
        if htf_res.regime == TrendRegime.CHOP and ltf_res.regime == TrendRegime.CHOP:
            chop_score = 90.0

        # Final combined regime from scores / HTF dominance
        if chop_score >= 70.0:
            combined = TrendRegime.CHOP
        else:
            if trend_score > 20:
                combined = TrendRegime.TREND_UP
            elif trend_score < -20:
                combined = TrendRegime.TREND_DOWN
            else:
                combined = TrendRegime.UNKNOWN

        return MTFRegimeResult(
            htf=htf_res,
            ltf=ltf_res,
            combined_regime=combined,
            trend_score=trend_score,
            chop_score=chop_score,
        )

    def classify_mtf_regime_for_15m_signal(
            self, candles_15m: List[Candle],
            idx_15m: int,
            candles_5m: List[Candle],
            *,
            htf_lookback: int = 8,
            ltf_max_lookback_5m: int = 6,  # up to last 6×5m = full 15m
    ) -> Optional[MTFRegimeResult]:
        """
        MTF regime classifier when the signal is on 15m.

        - HTF: 15m, lookback across previous 15m candles.
        - LTF: uses 5m candles inside this 15m bar (or last few 5m bars).
        """
        if not candles_15m or not candles_5m:
            return None
        if idx_15m <= 0 or idx_15m >= len(candles_15m):
            return None

        htf_candle = candles_15m[idx_15m]

        # 1) HTF regime on 15m
        htf_res = self.classify_tf_regime(
            candles_15m,
            idx_15m,
            lookback=htf_lookback,
            adx_chop_threshold=16.0,
            min_trend_adx=20.0,
            max_allowed_flips_in_trend=2,
            deadband=2.0,
        )

        # 2) LTF regime from 5m candles inside this 15m bar
        ltf_indices = self.get_ltf_indices_for_htf_candle(
            candles_5m,
            htf_candle.timestamp,
            htf_duration_minutes=15,
        )
        if not ltf_indices:
            # no matching 5m data; you can decide to treat as None or UNKNOWN
            ltf_res = TFRegimeResult(TrendRegime.UNKNOWN, 0.0, 0, 0)
        else:
            last_5m_idx = ltf_indices[-1]
            # optional: limit lookback to at most ltf_max_lookback_5m 5m candles
            # in practice this is the same 15m window anyway if timestamps are clean
            ltf_res = self.classify_tf_regime(
                candles_5m,
                last_5m_idx,
                lookback=min(ltf_max_lookback_5m, len(ltf_indices)),
                adx_chop_threshold=18.0,
                min_trend_adx=20.0,
                max_allowed_flips_in_trend=3,
                deadband=2.0,
            )

        # 3) Combine HTF + LTF
        if htf_res.regime == TrendRegime.TREND_UP:
            base = 60.0
        elif htf_res.regime == TrendRegime.TREND_DOWN:
            base = -60.0
        elif htf_res.regime == TrendRegime.CHOP:
            base = 0.0
        else:
            base = 0.0

        if ltf_res.regime == TrendRegime.TREND_UP:
            base += 20.0
        elif ltf_res.regime == TrendRegime.TREND_DOWN:
            base -= 20.0
        elif ltf_res.regime == TrendRegime.CHOP:
            base *= 0.7  # micro chop reduces confidence

        trend_score = max(-100.0, min(100.0, base))

        chop_score = 0.0
        if htf_res.regime == TrendRegime.CHOP:
            chop_score = 70.0
        if ltf_res.regime == TrendRegime.CHOP:
            chop_score = max(chop_score, 40.0)
        if htf_res.regime == TrendRegime.CHOP and ltf_res.regime == TrendRegime.CHOP:
            chop_score = 90.0

        if chop_score >= 70.0:
            combined = TrendRegime.CHOP
        else:
            if trend_score > 20:
                combined = TrendRegime.TREND_UP
            elif trend_score < -20:
                combined = TrendRegime.TREND_DOWN
            else:
                combined = TrendRegime.UNKNOWN

        return MTFRegimeResult(
            htf=htf_res,
            ltf=ltf_res,
            combined_regime=combined,
            trend_score=trend_score,
            chop_score=chop_score,
        )

    def is_adx_rising(self, candles, n=0,
                      slope_min=0.4,
                      accel_min=0.6,
                      threshold=15,
                      lookback=4,
                      consistency_ratio=0.6):
        """
        Determine if ADX is rising using a robust multi-condition filter.

        Args:
            candles: List[Candle] with .adx and .adx_sma fields populated.
            n: index from the END (0 = last candle, 1 = previous, etc.)
            slope_min: minimum 1-bar ADX slope to consider meaningful
            accel_min: minimum acceleration over lookback period
            threshold: ADX must exceed this to avoid false chop signals
            lookback: number of bars to check for trend consistency
            consistency_ratio: minimum ratio of rising bars in lookback period

        Returns:
            bool: True if ADX rising with trend-strength logic
        """

        # Need sufficient candles for analysis
        required_candles = n + max(lookback + 1, 5)  # At least 5 for smoothing
        if len(candles) < required_candles:
            return False

        # Get current and historical candles
        current_idx = -1 - n
        c0 = candles[current_idx]
        c1 = candles[current_idx - 1]
        c2 = candles[current_idx - 2]
        # Validate ADX exists
        if c0.adx is None:
            return False
        if c1.adx is None or c2.adx is None:
            return False

        long_cross = (c0.adx > c0.adx_sma and c1.adx <= c1.adx_sma) and c0.di_plus > c0.di_minus

        # --- 1. Minimum threshold check (avoid chop zone) ---
        if c0.adx <= threshold:
            if not long_cross:
                return False

        # --- 2. Immediate momentum check (1-bar and 2-bar slopes) ---
        slope_1bar = c0.adx - c1.adx
        slope_2bar = (c0.adx - c2.adx) / 2.0

        # Both short-term slopes should be positive
        if slope_1bar <= slope_min or slope_2bar <= slope_min / 2 and not long_cross:
            return False

        # --- 3. Acceleration check (is the rise accelerating?) ---
        c_start = candles[current_idx - lookback]
        if c_start.adx is None:
            return False

        # Calculate average acceleration
        total_change = c0.adx - c_start.adx
        avg_acceleration = total_change / lookback

        if avg_acceleration <= accel_min and not long_cross:
            return False

        # Check if acceleration is increasing (second derivative)
        mid_idx = current_idx - (lookback // 2)
        c_mid = candles[mid_idx]
        if c_mid.adx is not None:
            first_half_accel = (c_mid.adx - c_start.adx) / (lookback // 2)
            second_half_accel = (c0.adx - c_mid.adx) / (lookback // 2)

            # Rising should be accelerating, not decelerating
            if second_half_accel < first_half_accel * 0.8:  # Allow 20% deceleration
                return False

        # --- 4. Consistency check (how many bars were rising?) ---
        rising_count = 0
        declining_count = 0

        for i in range(lookback):
            curr = candles[current_idx - i]
            prev = candles[current_idx - i - 1]

            if curr.adx is not None and prev.adx is not None:
                if curr.adx > prev.adx:
                    rising_count += 1
                elif curr.adx < prev.adx:
                    declining_count += 1

        # Should have consistent rising pattern
        if rising_count < (lookback * consistency_ratio):
            return False

        # --- 5. Smoothness check (avoid whipsaws) ---
        # Calculate standard deviation of bar-to-bar changes
        changes = []
        for i in range(min(lookback, 4)):
            curr = candles[current_idx - i]
            prev = candles[current_idx - i - 1]
            if curr.adx is not None and prev.adx is not None:
                changes.append(curr.adx - prev.adx)

        if changes:
            avg_change = sum(changes) / len(changes)
            variance = sum((x - avg_change) ** 2 for x in changes) / len(changes)
            std_dev = variance ** 0.5

            # High volatility relative to average change suggests noise
            if avg_change > 0 and std_dev > avg_change * 1.5:
                return False

        # --- 6. Trend strength filter (ADX vs ADX-SMA) ---
        if c0.adx_sma is not None:
            # ADX should be above its SMA and pulling away
            if c0.adx <= c0.adx_sma:
                return False

            # Check if the gap is widening (stronger trend)
            # if c1.adx_sma is not None:
            #     current_gap = c0.adx - c0.adx_sma
            #     prev_gap = c1.adx - c1.adx_sma
            #     if current_gap <= prev_gap:  # Gap should be widening
            #         return False

        # --- 7. Contextual ADX level check ---
        # Different thresholds for different ADX ranges
        if c0.adx > 40:  # Very strong trend
            # Be more lenient with slope requirements
            if slope_1bar <= 0:  # Just needs to be positive
                return False
        elif c0.adx > 25:  # Strong trend
            # Standard requirements (already checked)
            pass
        else:  # Weak trend (15-25)
            # Need stronger momentum to confirm
            if slope_1bar <= slope_min * 1.5:
                return False

        return True

    def is_adx_ok(self, candles, threshold = 12):
        """
        Determine if ADX is rising using a robust multi-condition filter.

        Args:
            candles: List[Candle] with .adx and .adx_sma fields populated.


        Returns:
            bool: True if ADX rising with trend-strength logic
        """

        # Get current and historical candles

        c0 = candles[-1]
        # Validate ADX exists
        if c0.adx is None:
            return False

        if c0.adx <= threshold or c0.adx <= c0.adx_sma:
            return False

        if c0.di_minus > c0.di_plus:
            return False

        return True
