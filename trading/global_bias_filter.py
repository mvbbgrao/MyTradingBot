"""
Global Bias Filter - ETF-based hard filter with fade exception.

Evaluates sector ETF signal before allowing stock trades.
Continuation trades require ETF alignment; fades allowed when ETF is exhausted.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class ETFBiasResult:
    """Result of ETF bias check."""
    allow_long: bool
    allow_short: bool
    allow_fade_long: bool
    allow_fade_short: bool
    etf_flow: str
    etf_exhaustion: float
    is_fade_setup: bool
    reason: str
    
    def write_to(self, lines: List[str]) -> None:
        """Append formatted bias check to list of strings."""
        lines.append("ETF Bias Check:")
        lines.append(f"  allow_long: {self.allow_long}")
        lines.append(f"  allow_short: {self.allow_short}")
        lines.append(f"  allow_fade_long: {self.allow_fade_long}")
        lines.append(f"  allow_fade_short: {self.allow_fade_short}")
        lines.append(f"  is_fade_setup: {self.is_fade_setup}")
        lines.append(f"  reason: {self.reason}")


class GlobalBiasFilter:
    """Hard filter with fade exception: ETF must pass before stock signal is allowed."""
    
    def __init__(
        self,
        flow_energy_min: float = 20.0,
        net_score_min: float = 4.0,
        exhaustion_max: float = 50.0,
        confidence_min: float = 50.0,
        fade_exhaustion_min: float = 60.0
    ):
        """
        Args:
            flow_energy_min: Minimum flow energy to consider ETF signal valid
            net_score_min: Minimum absolute net_score for directional bias
            exhaustion_max: Maximum exhaustion for continuation trades
            confidence_min: Minimum confidence for continuation trades
            fade_exhaustion_min: Minimum exhaustion to allow fade trades
        """
        self.flow_energy_min = flow_energy_min
        self.net_score_min = net_score_min
        self.exhaustion_max = exhaustion_max
        self.confidence_min = confidence_min
        self.fade_exhaustion_min = fade_exhaustion_min
    
    def check_etf_bias(self, etf_signal: dict) -> ETFBiasResult:
        """
        Evaluate ETF signal and return allowed directions.
        Includes fade exception when exhaustion is high.
        
        Args:
            etf_signal: Dict containing ETF analysis with keys:
                - flow_direction: 'bull', 'bear', or 'neutral'
                - flow_energy: float
                - net_score: float
                - exhaustion_score: float
                - confidence: float
        
        Returns:
            ETFBiasResult with allowed directions and metadata
        """
        flow = etf_signal.get('flow_direction', 'neutral')
        energy = etf_signal.get('flow_energy', 0)
        net = etf_signal.get('net_score', 0)
        exhaustion = etf_signal.get('exhaustion_score', 100)
        confidence = etf_signal.get('confidence', 0)
        
        # Base conditions
        energy_ok = energy > self.flow_energy_min
        exhaustion_ok = exhaustion < self.exhaustion_max
        confidence_ok = confidence >= self.confidence_min
        
        # Standard directional pass
        allow_long = (
            flow != 'bear'
            and energy_ok
            and net >= self.net_score_min
            and exhaustion_ok
            and confidence_ok
        )
        
        allow_short = (
            flow != 'bull'
            and energy_ok
            and net <= -self.net_score_min
            and exhaustion_ok
            and confidence_ok
        )
        
        # Fade exception: allow counter-trend when ETF is exhausted
        allow_fade_long = (
            flow == 'bear'
            and exhaustion >= self.fade_exhaustion_min
            and energy_ok
        )
        
        allow_fade_short = (
            flow == 'bull'
            and exhaustion >= self.fade_exhaustion_min
            and energy_ok
        )
        
        return ETFBiasResult(
            allow_long=allow_long,
            allow_short=allow_short,
            allow_fade_long=allow_fade_long,
            allow_fade_short=allow_fade_short,
            etf_flow=flow,
            etf_exhaustion=exhaustion,
            is_fade_setup=exhaustion >= self.fade_exhaustion_min,
            reason=self._build_reason(flow, energy, net, exhaustion, confidence)
        )
    
    def _build_reason(self, flow, energy, net, exhaustion, confidence) -> str:
        """Build rejection reason for logging."""
        failures = []
        if energy <= self.flow_energy_min:
            failures.append(f"energy {energy:.1f} <= {self.flow_energy_min}")
        if exhaustion >= self.exhaustion_max:
            failures.append(f"exhaustion {exhaustion:.1f} >= {self.exhaustion_max}")
        if confidence < self.confidence_min:
            failures.append(f"confidence {confidence:.1f} < {self.confidence_min}")
        if abs(net) < self.net_score_min:
            failures.append(f"net_score {net:.1f} weak")
        
        if failures:
            return f"ETF filter: {', '.join(failures)}"
        return f"ETF bias: {flow}, net={net:.1f}"
    
    def filter_stock_signal(self, stock_signal: dict, etf_bias: ETFBiasResult) -> dict:
        """
        Apply ETF bias filter to stock signal. Modifies in place.
        
        Args:
            stock_signal: Dict containing stock analysis with keys:
                - direction: 'long', 'short', or 'none'
                - action: str (contains 'fade' for counter-trend trades)
                - allow_trade: bool
                - reasons_against: list
            etf_bias: ETFBiasResult from check_etf_bias()
        
        Returns:
            Modified stock_signal with:
                - allow_trade: set to False if blocked
                - blocked_by_etf: bool flag
                - reasons_against: appended with block reason
        """
        direction = stock_signal.get('direction', 'none')
        action = stock_signal.get('action', '')
        is_fade = 'fade' in action
        
        blocked = False
        reason = None
        
        if direction == 'long':
            if is_fade:
                if not etf_bias.allow_fade_long:
                    blocked = True
                    reason = f"Fade long blocked: ETF {etf_bias.etf_flow}, exhaustion {etf_bias.etf_exhaustion:.1f} < {self.fade_exhaustion_min}"
            else:
                if not etf_bias.allow_long:
                    blocked = True
                    reason = etf_bias.reason
        
        elif direction == 'short':
            if is_fade:
                if not etf_bias.allow_fade_short:
                    blocked = True
                    reason = f"Fade short blocked: ETF {etf_bias.etf_flow}, exhaustion {etf_bias.etf_exhaustion:.1f} < {self.fade_exhaustion_min}"
            else:
                if not etf_bias.allow_short:
                    blocked = True
                    reason = etf_bias.reason
        
        if blocked:
            stock_signal['allow_trade'] = False
            stock_signal['blocked_by_etf'] = True
            if 'reasons_against' not in stock_signal:
                stock_signal['reasons_against'] = []
            stock_signal['reasons_against'].append(reason)
        else:
            stock_signal['blocked_by_etf'] = False
        
        return stock_signal


# Example usage
if __name__ == '__main__':
    # Initialize filter
    bias_filter = GlobalBiasFilter(
        flow_energy_min=20.0,
        net_score_min=4.0,
        exhaustion_max=50.0,
        confidence_min=50.0,
        fade_exhaustion_min=60.0
    )
    
    # Example ETF signal (bullish but exhausted)
    etf_signal = {
        'flow_direction': 'bull',
        'flow_energy': 57.17,
        'net_score': 25.38,
        'exhaustion_score': 62.8,
        'confidence': 100.0
    }
    
    # Check ETF bias
    bias = bias_filter.check_etf_bias(etf_signal)
    
    # Use write_to method
    lines: List[str] = []
    bias.write_to(lines)
    for line in lines:
        print(line)
    
    # Example stock signal (fade short)
    stock_signal = {
        'direction': 'short',
        'action': 'fade_short',
        'allow_trade': True,
        'reasons_against': []
    }
    
    # Apply filter
    stock_signal = bias_filter.filter_stock_signal(stock_signal, bias)
    print("\nStock Signal After Filter:")
    print(f"  allow_trade: {stock_signal['allow_trade']}")
    print(f"  blocked_by_etf: {stock_signal['blocked_by_etf']}")
    print(f"  reasons_against: {stock_signal['reasons_against']}")
