"""
Candle Enrichment Module

Enriches raw OHLCV candles with order flow metrics to create "flow candles".

Flow candles contain:
- Geometry: range, body, body_frac, wicks, buying_pressure
- Delta: clv, delta_proxy, vwap_delta, range_delta, composite_delta, delta_confidence
- Volume: vol_mean, vol_std, vol_z, vol_mean_session, vol_std_session, vol_z_session
- Cumulative: cum_delta, cum_delta_session
- Volatility: range_vs_atr, atr_percent_of_price, expansion_score
- Session: session_id, in_rth, session_index

Usage:
    from trading.candle_enricher import CandleEnricher
    from trading.order_flow_models import OFConfig

    enricher = CandleEnricher(OFConfig.for_5min())
    enricher.enrich_all_sessions(candles)

    # Now candles are "flow candles" ready for analysis
"""

from __future__ import annotations

from datetime import datetime, time, timezone
from typing import List, Dict, Optional, Tuple
import statistics
from zoneinfo import ZoneInfo

from services.candle_models import Candle
from trading.order_flow_models import OFConfig


class CandleEnricher:
    """
    Enriches raw OHLCV candles with order flow metrics.

    This class is responsible for transforming basic candle data into
    enriched "flow candles" that can be used by OrderFlowAnalyzer.

    Attributes:
        cfg: Configuration object with lookback periods and thresholds

    Example:
        >>> enricher = CandleEnricher(OFConfig.for_5min())
        >>> enricher.enrich_all_sessions(candles)
        >>> assert enricher.is_enriched(candles[-1])
    """

    def __init__(self, cfg: OFConfig = None):
        """
        Initialize the enricher.

        Args:
            cfg: Configuration object. Defaults to OFConfig() if not provided.
        """
        self.cfg = cfg or OFConfig()
        self._tz = ZoneInfo(self.cfg.exchange_tz)

        # Parse RTH times
        hh1, mm1 = map(int, self.cfg.rth_start.split(":"))
        hh2, mm2 = map(int, self.cfg.rth_end.split(":"))
        self._rth_start_t = time(hh1, mm1)
        self._rth_end_t = time(hh2, mm2)

    # ==========================================================================
    # STATIC UTILITIES
    # ==========================================================================

    @staticmethod
    def _eps() -> float:
        """Small epsilon for numerical stability."""
        return 1e-9

    @staticmethod
    def _safe_range(c: Candle) -> float:
        """Get candle range with minimum epsilon to avoid division by zero."""
        return max(c.high - c.low, 1e-9)

    @staticmethod
    def _clamp(x: float, lo: float, hi: float) -> float:
        """Clamp value between lo and hi."""
        return max(lo, min(hi, x))

    @staticmethod
    def _linreg_slope(vals: List[float]) -> float:
        """Calculate linear regression slope of values."""
        n = len(vals)
        if n < 2:
            return 0.0
        mean_x = (n - 1) / 2.0
        mean_y = sum(vals) / n
        num = 0.0
        den = 0.0
        for i, y in enumerate(vals):
            dx = i - mean_x
            num += dx * (y - mean_y)
            den += dx * dx
        return num / (den or 1e-9)

    # ==========================================================================
    # SESSION / TIMEZONE HELPERS
    # ==========================================================================

    def _to_exchange(self, dt: datetime) -> datetime:
        """Convert datetime to exchange timezone."""
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(self._tz)

    def _session_id(self, dt: datetime) -> str:
        """Get session identifier (date string) for a datetime."""
        return self._to_exchange(dt).date().isoformat()

    def _in_rth(self, dt: datetime) -> bool:
        """Check if datetime is within Regular Trading Hours."""
        edt = self._to_exchange(dt)
        t = edt.time()
        return (t >= self._rth_start_t) and (t < self._rth_end_t)

    def group_sessions(self, candles: List[Candle], include_eth: bool = False) -> Dict[str, List[int]]:
        """
        Group candle indices by trading session.

        Also sets session_id and in_rth attributes on each candle.

        Args:
            candles: List of candles to group
            include_eth: If True, include Extended Trading Hours candles

        Returns:
            Dictionary mapping session_id to list of candle indices
        """
        buckets: Dict[str, List[int]] = {}
        for i, c in enumerate(candles):
            sid = self._session_id(c.timestamp)
            in_rth = self._in_rth(c.timestamp)
            c.session_id = sid
            c.in_rth = in_rth
            if include_eth or in_rth:
                buckets.setdefault(sid, []).append(i)
        return buckets

    def find_today_session_indices(self, candles: List[Candle],
                                   now: Optional[datetime] = None) -> List[int]:
        """
        Find indices of candles belonging to today's session.

        Args:
            candles: List of candles to search
            now: Reference time for "today". Defaults to current UTC time.

        Returns:
            List of indices for today's RTH candles
        """
        if not candles:
            return []
        now = now or datetime.now(timezone.utc)
        today_id = self._session_id(now)
        idxs: List[int] = []
        for i, c in enumerate(candles):
            if self._session_id(c.timestamp) == today_id and self._in_rth(c.timestamp):
                idxs.append(i)
        return idxs

    # ==========================================================================
    # ATR CALCULATION
    # ==========================================================================

    def calculate_simple_atr(self, candles: List[Candle], period: int = 10) -> float:
        """
        Calculate simple Average True Range.

        Args:
            candles: List of candles
            period: Lookback period for ATR calculation

        Returns:
            ATR value, or 0.0 if insufficient data
        """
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

    # ==========================================================================
    # DELTA CALCULATIONS
    # ==========================================================================

    def _clv(self, c: Candle) -> float:
        """
        Calculate Close Location Value.

        Normalized close within range [-1, +1].
        +1 if close = high, -1 if close = low.

        Args:
            c: Candle to analyze

        Returns:
            CLV value between -1 and +1
        """
        rng = c.high - c.low
        if rng < 1e-9:
            return 0.0
        return ((c.close - c.low) - (c.high - c.close)) / rng

    def _calculate_vwap_delta(self, c: Candle) -> float:
        """
        Calculate VWAP-based delta proxy.

        Measures how close the close is relative to VWAP, scaled by volume.
        Positive if close > vwap (buying pressure), negative if below.

        Args:
            c: Candle with vwap attribute

        Returns:
            VWAP delta value
        """
        if not c.volume:
            return 0.0
        if not hasattr(c, "vwap") or c.vwap is None:
            return 0.0
        diff = c.close - c.vwap
        rng = self._safe_range(c)
        # Normalize distance to ±1 range (capped)
        norm = max(-1.0, min(1.0, diff / rng))
        return norm * (c.volume or 0.0)

    def _calculate_delta_confidence_bar(self, c: Candle) -> float:
        """
        Calculate per-bar confidence in delta estimate.

        Higher confidence when:
        - Delta proxies agree on sign
        - Strong body (high body_frac)

        Args:
            c: Enriched candle with delta_proxy and vwap_delta

        Returns:
            Confidence value between 0 and 1
        """
        confidence = 0.5
        dp = c.delta_proxy or 0.0
        vd = c.vwap_delta or 0.0

        # Agreement bonus
        if dp * vd > 0:  # Same sign
            smaller = min(abs(dp), abs(vd))
            larger = max(abs(dp), abs(vd)) or 1.0
            correlation = smaller / larger
            confidence += correlation * 0.3

        # Strong body bonus
        if (c.body_frac or 0.0) > 0.7:
            confidence += 0.2

            # Clamp and scale to 0-100
        confidence = max(0.0, min(1.0, confidence))
        return round(confidence * 100)

    # ==========================================================================
    # ENRICHMENT PRIMITIVES
    # ==========================================================================

    def enrich_geometry(self, c: Candle) -> None:
        """
        Compute geometry fields on a candle.

        Sets: range, body, body_frac, upper_wick, lower_wick, buying_pressure

        Args:
            c: Candle to enrich (modified in place)
        """
        rng = self._safe_range(c)
        body = abs(c.close - c.open)

        c.range = rng
        c.body = body
        c.body_frac = body / rng
        c.upper_wick = c.high - max(c.open, c.close)
        c.lower_wick = min(c.open, c.close) - c.low
        c.buying_pressure = max(0.0, min(1.0, (c.close - c.low) / rng))

    def enrich_delta_calculations(self, c: Candle) -> None:
        """
        Compute delta proxy fields on a candle.

        Sets: clv, delta_proxy, vwap_delta, range_delta, composite_delta, delta_confidence

        Composite delta is a weighted blend:
        - 40% CLV-based delta
        - 40% VWAP-based delta  
        - 20% Range-position delta

        Args:
            c: Candle to enrich (modified in place)
        """
        # CLV-based delta
        c.clv = self._clv(c)
        clv_delta = (c.clv or 0.0) * (c.volume or 0.0)

        # VWAP-based delta
        vwap_delta = self._calculate_vwap_delta(c)

        # Range-position delta: close vs low/high, normalized to [-1, +1]
        rng = self._safe_range(c)
        pos = ((c.close - c.low) / rng) * 2.0 - 1.0
        range_delta = pos * (c.volume or 0.0)

        # Composite: blend for robustness
        composite = 0.4 * clv_delta + 0.4 * vwap_delta + 0.2 * range_delta

        # Store all values
        c.delta_proxy = clv_delta
        c.vwap_delta = vwap_delta
        c.range_delta = range_delta
        c.composite_delta = composite
        c.delta_confidence = self._calculate_delta_confidence_bar(c)

    def _enrich_volume_context(self, candles: List[Candle], i: int) -> None:
        """
        Compute volume statistics relative to lookback window.

        Sets: vol_mean, vol_std, vol_z

        Args:
            candles: Full candle list
            i: Index of candle to enrich
        """
        c = candles[i]
        lb_start = max(0, i - self.cfg.vol_lookback)
        window = candles[lb_start:i]
        vols = [w.volume or 0.0 for w in window] or [0.0]

        mu = statistics.mean(vols)
        sd = statistics.pstdev(vols) if len(vols) > 1 else 0.0

        c.vol_mean = mu
        c.vol_std = sd
        c.vol_z = ((c.volume or 0.0) - mu) / (sd or 1e-9)

    def _enrich_volatility_context(self, c: Candle,
                                   candles: Optional[List[Candle]] = None) -> None:
        """
        Compute volatility metrics.

        Sets: range_vs_atr, atr_percent_of_price, expansion_score

        Args:
            c: Candle to enrich
            candles: Optional candle list for ATR calculation if c.atr is None
        """
        atr = c.atr
        if atr is None and candles is not None:
            atr = self.calculate_simple_atr(candles)

        if atr and atr > 0:
            c.range_vs_atr = (c.range or 0.0) / atr
            c.atr_percent_of_price = atr / (c.close or 1e-9)
        else:
            c.range_vs_atr = None
            c.atr_percent_of_price = None

        # Expansion score combines range, volume, and close location
        rvol = getattr(c, 'rvol', None)
        if rvol is None:
            rvol = 1.0

        range_component = self._clamp((c.range_vs_atr or 1.0) / 1.2, 0, 1)
        vol_component = self._clamp(rvol / 1.8, 0, 1)
        clv_component = c.clv or 0.0

        c.expansion_score = 0.5 * range_component + 0.3 * vol_component + 0.2 * clv_component

    def _enrich_cum_delta(self, candles: List[Candle], i: int) -> None:
        """
        Compute cumulative delta with session reset.

        Sets: cum_delta

        Args:
            candles: Full candle list
            i: Index of candle to enrich
        """
        c = candles[i]
        if i == 0:
            c.cum_delta = c.delta_proxy or 0.0
            return

        prev = candles[i - 1]
        # Reset cumulative delta at session boundary
        if self._session_id(c.timestamp) != self._session_id(prev.timestamp):
            c.cum_delta = c.delta_proxy or 0.0
        else:
            c.cum_delta = (prev.cum_delta or 0.0) + (c.delta_proxy or 0.0)

    # ==========================================================================
    # SESSION WINDOW ENRICHMENT
    # ==========================================================================

    def _enrich_session_window(self, candles: List[Candle], idxs: List[int],
                               vol_lookback_in_session: Optional[int] = None) -> None:
        """
        Enrich a session window with all flow metrics.

        This is the core enrichment method that processes candles within
        a single trading session, computing session-aware statistics.

        Args:
            candles: Full candle list
            idxs: Indices of candles in this session
            vol_lookback_in_session: Override for volume lookback period
        """
        if not idxs:
            return
        lb = vol_lookback_in_session or self.cfg.vol_lookback

        # First pass: basic enrichment
        for j, i in enumerate(idxs):
            c = candles[i]
            self.enrich_geometry(c)
            self.enrich_delta_calculations(c)
            self._enrich_volume_context(candles, i)
            self._enrich_volatility_context(c, candles=candles)
            c.session_index = j

        # Second pass: session-aware rolling stats + cumulative delta
        cum = 0.0
        for j, i in enumerate(idxs):
            c = candles[i]
            w_start = max(0, j - lb)
            window_idxs = idxs[w_start:j]

            # Session-aware volume statistics
            if len(window_idxs) >= 3:  # Minimum bars for meaningful statistics
                vols = [(candles[k].volume or 0.0) for k in window_idxs]
                mu = statistics.mean(vols)
                sd = statistics.pstdev(vols) if len(vols) > 1 else 0.0
                vol_z = ((c.volume or 0.0) - mu) / (sd or 1e-9)

                c.vol_mean_session = mu
                c.vol_std_session = sd
                c.vol_z_session = vol_z
            else:
                # Not enough session data - fall back to global stats
                c.vol_mean_session = c.vol_mean
                c.vol_std_session = c.vol_std
                c.vol_z_session = c.vol_z

            # Session cumulative delta (prefer composite, fall back to proxy)
            delta_val = c.composite_delta if c.composite_delta is not None else (c.delta_proxy or 0.0)
            cum += delta_val or 0.0

            c.cum_delta_session = cum
            c.cum_delta = cum  # Also set generic cum_delta

    # ==========================================================================
    # PUBLIC API - ENRICHMENT METHODS
    # ==========================================================================

    def enrich_all_sessions(self, candles: List[Candle], include_eth: bool = False,
                            vol_lookback_in_session: Optional[int] = None) -> List[Candle]:
        """
        Enrich all candles with session-aware flow metrics.

        This is the primary enrichment method for historical data.
        Processes each trading session independently for proper
        cumulative delta and volume statistics.

        Args:
            candles: List of candles to enrich (modified in place)
            include_eth: If True, include Extended Trading Hours candles
            vol_lookback_in_session: Override for volume lookback period

        Returns:
            The same candle list (for chaining)

        Example:
            >>> enricher.enrich_all_sessions(candles)
            >>> # candles now have all flow attributes set
        """
        if not candles:
            return candles
        buckets = self.group_sessions(candles, include_eth=include_eth)
        for _, idxs in buckets.items():
            self._enrich_session_window(candles, idxs,
                                        vol_lookback_in_session=vol_lookback_in_session)
        return candles

    def enrich_session_today(self, candles: List[Candle], now: Optional[datetime] = None,
                             vol_lookback_in_session: Optional[int] = None) -> None:
        """
        Enrich only today's session candles.

        Useful for live trading where you only need to update
        the current session's metrics.

        Args:
            candles: List of candles (modified in place)
            now: Reference time for "today". Defaults to current UTC time.
            vol_lookback_in_session: Override for volume lookback period
        """
        idxs = self.find_today_session_indices(candles, now=now)
        if idxs:
            self._enrich_session_window(candles, idxs, vol_lookback_in_session)

    def enrich_last_session(self, candles: List[Candle], include_eth: bool = False,
                            vol_lookback_in_session: Optional[int] = None) -> None:
        """
        Enrich only the last session's candles.

        Useful when you only care about the most recent session.

        Args:
            candles: List of candles (modified in place)
            include_eth: If True, include Extended Trading Hours candles
            vol_lookback_in_session: Override for volume lookback period
        """
        if not candles:
            return
        buckets = self.group_sessions(candles, include_eth=include_eth)
        sid = self._session_id(candles[-1].timestamp)
        idxs = buckets.get(sid, [])
        self._enrich_session_window(candles, idxs, vol_lookback_in_session)

    def enrich_series(self, candles: List[Candle]) -> None:
        """
        Enrich candles without session awareness.

        Use for non-session-based analysis or when session context
        is not needed. Cumulative delta resets at session boundaries
        but volume statistics are calculated globally.

        Args:
            candles: List of candles (modified in place)
        """
        if not candles:
            return
        for i in range(len(candles)):
            c = candles[i]
            self.enrich_geometry(c)
            self.enrich_delta_calculations(c)
            self._enrich_volume_context(candles, i)
            self._enrich_volatility_context(c, candles=candles)
            self._enrich_cum_delta(candles, i)
            c.lookback_used = self.cfg.divergence_lookback

    # ==========================================================================
    # VALIDATION
    # ==========================================================================

    def is_enriched(self, c: Candle) -> bool:
        """
        Check if a candle has been enriched with flow metrics.

        Args:
            c: Candle to check

        Returns:
            True if candle has essential enrichment attributes
        """
        have_geom = (c.range is not None) and (c.delta_proxy is not None)
        have_cum = (c.cum_delta_session is not None) or (c.cum_delta is not None)
        have_volz = (c.vol_z_session is not None) or (c.vol_z is not None)
        return have_geom and (have_cum or have_volz)

    def validate_enrichment(self, candles: List[Candle],
                            raise_on_error: bool = False) -> Tuple[bool, List[str]]:
        """
        Validate that all candles are properly enriched.

        Args:
            candles: List of candles to validate
            raise_on_error: If True, raise ValueError on validation failure

        Returns:
            Tuple of (is_valid, list_of_errors)

        Raises:
            ValueError: If raise_on_error is True and validation fails
        """
        errors: List[str] = []

        if not candles:
            errors.append("Empty candle list")
            if raise_on_error:
                raise ValueError("Empty candle list")
            return False, errors

        for i, c in enumerate(candles):
            if not self.is_enriched(c):
                missing = []
                if c.range is None:
                    missing.append("range")
                if c.delta_proxy is None:
                    missing.append("delta_proxy")
                if c.cum_delta is None and c.cum_delta_session is None:
                    missing.append("cum_delta")
                if c.vol_z is None and c.vol_z_session is None:
                    missing.append("vol_z")
                errors.append(f"Candle {i} missing: {', '.join(missing)}")

        is_valid = len(errors) == 0

        if not is_valid and raise_on_error:
            raise ValueError(f"Enrichment validation failed: {errors}")

        return is_valid, errors

    # ==========================================================================
    # UTILITY METHODS (for analyzer access)
    # ==========================================================================

    def get_session_id(self, dt: datetime) -> str:
        """Public accessor for session ID calculation."""
        return self._session_id(dt)

    def is_in_rth(self, dt: datetime) -> bool:
        """Public accessor for RTH check."""
        return self._in_rth(dt)

    def get_timezone(self) -> ZoneInfo:
        """Get the configured exchange timezone."""
        return self._tz