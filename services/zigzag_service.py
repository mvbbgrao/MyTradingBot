"""
ZigZag Indicator implementation for trend detection
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple, Dict
from datetime import datetime
from dataclasses import dataclass
import logging
from services.candle_models import Candle,ZigZagSignal, ZigZagState, ZigZagSignalType

logger = logging.getLogger(__name__)


class ZigZagIndicator:
    def __init__(self, use_close_to_confirm: bool = True):
        self.use_close = use_close_to_confirm
        self.states: Dict[str, ZigZagState] = {}
        self.signals: Dict[str, List[ZigZagSignal]] = {}

    import pandas as pd

    # def calculate(self, symbol: str, df: pd.DataFrame) -> List[ZigZagSignal]:
    #     """
    #     Calculate ZigZag signals from a DataFrame.
    #     The DataFrame must have columns: 'timestamp', 'open', 'high', 'low', 'close', 'vwap', 'ema20', 'ema39'.
    #     """
    #     if df.empty or len(df) < 2:
    #         return []
    #
    #     bars = df.to_dict('records')
    #     return self.calculate_zigzag(symbol, bars)

    def calculate(self, symbol: str, bars: List[Candle]) -> List[ZigZagSignal]:
        if not bars or len(bars) < 2:
            return []

        if symbol not in self.states:
            self.states[symbol] = ZigZagState()

        if symbol not in self.signals:
            self.signals[symbol] = []

        state = self.states[symbol]
        signals = []

        for i, bar in enumerate(bars):
            high = bar.high
            low = bar.low
            close = bar.close
            timestamp = bar.timestamp

            if state.uptrend is None:
                prev_close = bars[i - 1].close if i > 0 else close
                state.uptrend = close > prev_close
                continue

            state.newtop = False
            state.newbot = False
            state.changed = False

            if state.uptrend:
                confirmation_condition = (
                    close < state.toplow if self.use_close
                    else low < state.toplow
                ) if state.toplow is not None else False

                if state.tophigh is None or high > state.tophigh:
                    state.tophigh = high
                    state.toplow = low
                    state.newtop = True

                if confirmation_condition:
                    state.bothigh = high
                    state.botlow = low
                    state.newbot = True
                    state.changed = True
                    state.uptrend = False

                    signal = ZigZagSignal(
                        timestamp=timestamp,
                        signal_type=ZigZagSignalType.TOP,
                        price=high,
                        uptrend=False,
                        resistance=state.tophigh
                    )
                    signals.append(signal)
                    bar.zSignal = signal

            else:
                confirmation_condition = (
                    close > state.bothigh if self.use_close
                    else high > state.bothigh
                ) if state.bothigh is not None else False

                if state.botlow is None or low < state.botlow:
                    state.bothigh = high
                    state.botlow = low
                    state.newbot = True



                if confirmation_condition:
                    state.tophigh = high
                    state.toplow = low
                    state.changed = True
                    state.newtop = True
                    state.uptrend = True

                    signal = ZigZagSignal(
                        timestamp=timestamp,
                        signal_type=ZigZagSignalType.BOTTOM,
                        price=low,
                        uptrend=True,
                        support=state.botlow,

                    )
                    signals.append(signal)
                    bar.zSignal = signal

        return signals


# class ZigZagIndicator:
#     def __init__(self, percentage: float = 5.0, lookback: int = 20):
#         """
#         Initialize ZigZag indicator
#
#         Args:
#             percentage: Minimum percentage change to register a new point
#             lookback: Number of periods to look back for validation
#         """
#         self.percentage = percentage
#         self.lookback = lookback
#         self.points: List[ZigZagPoint] = []
#
#     def calculate(self, df: pd.DataFrame) -> List[ZigZagPoint]:
#         """
#         Calculate ZigZag points from price data
#
#         Args:
#             df: DataFrame with columns ['timestamp', 'high', 'low', 'close']
#
#         Returns:
#             List of ZigZagPoint objects
#         """
#         if len(df) < self.lookback:
#             logger.warning(f"Not enough data for ZigZag calculation. Need {self.lookback}, got {len(df)}")
#             return []
#
#         points = []
#         highs = df['high'].values
#         lows = df['low'].values
#         timestamps = df['timestamp'].values
#
#         # Find initial point
#         start_idx = 0
#         current_high = highs[start_idx]
#         current_low = lows[start_idx]
#         current_high_idx = start_idx
#         current_low_idx = start_idx
#
#         # Determine if we start with a high or low
#         trend_direction = None  # 1 for up, -1 for down
#
#         i = 1
#         while i < len(df):
#             current_price_high = highs[i]
#             current_price_low = lows[i]
#
#             # Calculate percentage changes
#             high_change = ((current_price_high - current_low) / current_low) * 100
#             low_change = ((current_high - current_price_low) / current_high) * 100
#
#             # Check for new high
#             if high_change >= self.percentage:
#                 if trend_direction != 1:  # Direction change to up
#                     if trend_direction == -1:  # Add previous low point
#                         points.append(ZigZagPoint(
#                             timestamp=timestamps[current_low_idx],
#                             price=current_low,
#                             point_type="LOW"
#                         ))
#                     trend_direction = 1
#                     current_high = current_price_high
#                     current_high_idx = i
#                 elif current_price_high > current_high:  # New higher high
#                     current_high = current_price_high
#                     current_high_idx = i
#
#             # Check for new low
#             elif low_change >= self.percentage:
#                 if trend_direction != -1:  # Direction change to down
#                     if trend_direction == 1:  # Add previous high point
#                         points.append(ZigZagPoint(
#                             timestamp=timestamps[current_high_idx],
#                             price=current_high,
#                             point_type="HIGH"
#                         ))
#                     trend_direction = -1
#                     current_low = current_price_low
#                     current_low_idx = i
#                 elif current_price_low < current_low:  # New lower low
#                     current_low = current_price_low
#                     current_low_idx = i
#
#             i += 1
#
#         # Add final point
#         if trend_direction == 1:
#             points.append(ZigZagPoint(
#                 timestamp=timestamps[current_high_idx],
#                 price=current_high,
#                 point_type="HIGH"
#             ))
#         elif trend_direction == -1:
#             points.append(ZigZagPoint(
#                 timestamp=timestamps[current_low_idx],
#                 price=current_low,
#                 point_type="LOW"
#             ))
#
#         self.points = points
#         logger.info(f"ZigZag calculated {len(points)} points")
#         return points
#
#     def get_current_trend(self) -> Optional[str]:
#         """
#         Get current trend direction based on last two ZigZag points
#
#         Returns:
#             'UPTREND' if trending up, 'DOWNTREND' if trending down, None if insufficient data
#         """
#         if len(self.points) < 2:
#             return None
#
#         last_point = self.points[-1]
#         second_last_point = self.points[-2]
#
#         # Uptrend: Last point is HIGH and higher than previous HIGH
#         # OR Last point is LOW and higher than previous LOW
#         if (last_point.point_type == "HIGH" and
#             second_last_point.point_type == "LOW"):
#             return "UPTREND"
#         elif (last_point.point_type == "LOW" and
#               second_last_point.point_type == "HIGH" and
#               len(self.points) >= 3):
#             # Check if this low is higher than the previous low
#             third_last_point = self.points[-3]
#             if (third_last_point.point_type == "LOW" and
#                 last_point.price > third_last_point.price):
#                 return "UPTREND"
#
#         # Downtrend: Last point is LOW and lower than previous LOW
#         # OR Last point is HIGH and lower than previous HIGH
#         if (last_point.point_type == "LOW" and
#             second_last_point.point_type == "HIGH"):
#             return "DOWNTREND"
#         elif (last_point.point_type == "HIGH" and
#               second_last_point.point_type == "LOW" and
#               len(self.points) >= 3):
#             # Check if this high is lower than the previous high
#             third_last_point = self.points[-3]
#             if (third_last_point.point_type == "HIGH" and
#                 last_point.price < third_last_point.price):
#                 return "DOWNTREND"
#
#         return None
#
#     def is_uptrend(self) -> bool:
#         """Check if current trend is uptrend"""
#         return self.get_current_trend() == "UPTREND"
#
#     def is_downtrend(self) -> bool:
#         """Check if current trend is downtrend"""
#         return self.get_current_trend() == "DOWNTREND"
#
#     def update(self, new_candle: Candle) -> bool:
#         """
#         Update ZigZag with new candle data
#
#         Args:
#             new_candle: New candle to process
#
#         Returns:
#             True if ZigZag points were updated, False otherwise
#         """
#         # This is a simplified update - in practice you'd want to
#         # recalculate with a sliding window of recent data
#         logger.debug(f"Updating ZigZag with candle at {new_candle.timestamp}")
#         return False
#
#     def get_support_resistance_levels(self) -> Tuple[List[float], List[float]]:
#         """
#         Get support and resistance levels from ZigZag points
#
#         Returns:
#             Tuple of (support_levels, resistance_levels)
#         """
#         if not self.points:
#             return [], []
#
#         support_levels = [point.price for point in self.points if point.point_type == "LOW"]
#         resistance_levels = [point.price for point in self.points if point.point_type == "HIGH"]
#
#         return sorted(set(support_levels)), sorted(set(resistance_levels), reverse=True)