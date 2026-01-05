from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple
from datetime import date as DateType

import json
import psycopg2
from psycopg2.extensions import connection as PgConnection
from enum import Enum



@dataclass
class CompositeProfile:
    symbol: str
    date: str           # 'YYYY-MM-DD'
    lookback_days: int
    poc: Optional[float]
    vah: Optional[float]
    val: Optional[float]
    total_volume: Optional[int]
    hvn_levels: Optional[List[float]]
    lvn_levels: Optional[List[float]]
    imbalance_score: Optional[float]

    # some convenience properties
    @property
    def range_width(self) -> Optional[float]:
        if self.vah is None or self.val is None:
            return None
        return self.vah - self.val

    @property
    def mid_price(self) -> Optional[float]:
        if self.vah is None or self.val is None:
            return None
        return (self.vah + self.val) / 2.0

    @property
    def poc_offset_from_mid(self) -> Optional[float]:
        """
        Normalized offset of POC from mid of VA range: [-0.5, 0.5+] ish
        > 0 => POC in upper half, < 0 => POC in lower half
        """
        if (
            self.poc is None
            or self.vah is None
            or self.val is None
        ):
            return None
        width = self.vah - self.val
        if width <= 0:
            return 0.0
        mid = (self.vah + self.val) / 2.0
        return (self.poc - mid) / width


class CompositeProfileService:
    """
    Read-only helper around composite_session_profiles.

    Designed to feel like DailyStatsService:
    - same DSN pattern
    - small cache
    - simple methods for levels + bias/regime.
    """

    def __init__(self, db_dsn: str):
        """
        db_dsn: same DSN string you pass to DailyStatsService, e.g.
        'dbname=market_data user=postgres password=xxx host=localhost port=5432'
        """
        self.db_dsn = db_dsn
        # cache: (symbol, session_date, lookback) -> CompositeProfile
        self._profile_cache: Dict[Tuple[str, str, int], CompositeProfile] = {}

    def _get_connection(self) -> PgConnection:
        return psycopg2.connect(self.db_dsn)

    # ---------------- core loaders ----------------

    def get_profile(
        self,
        symbol: str,
        session_date: str,
        lookback_days: int = 3,
    ) -> Optional[CompositeProfile]:
        """
        Fetch a composite profile for (symbol, session_date, lookback_days).

        session_date is the as-of date (usually today's or last trading day),
        formatted 'YYYY-MM-DD'.
        """
        key = (symbol, session_date, lookback_days)
        if key in self._profile_cache:
            return self._profile_cache[key]

        conn = self._get_connection()
        cur = conn.cursor()
        try:
            cur.execute(
                """
                SELECT
                    symbol,
                    session_date,
                    lookback_days,
                    composite_poc,
                    composite_vah,
                    composite_val,
                    total_volume,
                    hvn_levels,
                    lvn_levels,
                    imbalance_score
                FROM public.composite_session_profiles
                WHERE symbol = %s
                  AND session_date = %s
                  AND lookback_days = %s
                """,
                (symbol, session_date, lookback_days),
            )
            row = cur.fetchone()
        finally:
            cur.close()
            conn.close()

        if not row:
            return None

        hvn_raw = row[7]
        lvn_raw = row[8]

        # hvn_levels / lvn_levels can come out as list or JSON string depending on adapter
        def _to_float_list(val) -> List[float]:
            if val is None:
                return []
            if isinstance(val, str):
                try:
                    parsed = json.loads(val)
                except Exception:
                    return []
                if isinstance(parsed, list):
                    return [float(x) for x in parsed]
                return []
            if isinstance(val, list):
                return [float(x) for x in val]
            return []

        profile = CompositeProfile(
            symbol=row[0],
            date=row[1].isoformat() if isinstance(row[1], (DateType,)) else str(row[1]),
            lookback_days=int(row[2]),
            poc=float(row[3]) if row[3] is not None else None,
            vah=float(row[4]) if row[4] is not None else None,
            val=float(row[5]) if row[5] is not None else None,
            total_volume=int(row[6]) if row[6] is not None else None,
            hvn_levels=_to_float_list(hvn_raw),
            lvn_levels=_to_float_list(lvn_raw),
            imbalance_score=float(row[9]) if row[9] is not None else None,
        )

        self._profile_cache[key] = profile
        return profile

    def get_latest_profiles(
        self,
        symbol: str,
        session_date: str,
        lookbacks: Tuple[int, ...] = (1, 2, 3),
    ) -> Dict[int, CompositeProfile]:
        """
        Convenience: fetch multiple lookbacks (1/2/3) at once.

        Returns: {lookback_days: CompositeProfile}
        """
        out: Dict[int, CompositeProfile] = {}
        for lb in lookbacks:
            p = self.get_profile(symbol, session_date, lb)
            if p:
                out[lb] = p
        return out

    # ---------------- key-level helpers ----------------

    def get_key_levels(
        self,
        symbol: str,
        session_date: str,
        lookback_days: int = 3,
    ) -> Optional[Dict[str, object]]:
        """
        Returns a small dict of key levels for a given composite profile:
        {
            'poc': float,
            'vah': float,
            'val': float,
            'hvn': List[float],
            'lvn': List[float],
            'total_volume': int,
        }
        """
        profile = self.get_profile(symbol, session_date, lookback_days)
        if not profile:
            return None

        return {
            "poc": profile.poc,
            "vah": profile.vah,
            "val": profile.val,
            "hvn": profile.hvn_levels,
            "lvn": profile.lvn_levels,
            "total_volume": profile.total_volume,
        }

    # ---------------- bias / regime helpers ----------------
