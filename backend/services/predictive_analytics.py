"""Predictive analytics for spacecraft telemetry using exponential smoothing.

Provides time-series forecasting with confidence intervals, trend detection,
and anomaly forecasting for spacecraft parameter monitoring.
"""

from typing import Any, Dict, List, Optional, Tuple
from statistics import mean, stdev
import math

from backend.config.logging import get_logger, timed

logger = get_logger("predictive_analytics")


class PredictiveAnalytics:
    """Time-series forecasting for telemetry parameters using Holt's method."""

    def __init__(
        self,
        forecast_horizon: int = 10,
        default_alpha: float = 0.3,
        default_beta: float = 0.1,
        min_history: int = 5,
    ):
        self.forecast_horizon = forecast_horizon
        self.default_alpha = default_alpha
        self.default_beta = default_beta
        self.min_history = min_history
        self._forecast_cache: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @timed("forecast_parameter")
    def forecast_parameter(
        self,
        values: List[float],
        steps: Optional[int] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        confidence: float = 0.95,
    ) -> Dict[str, Any]:
        """Forecast a single parameter using Holt's exponential smoothing.

        Args:
            values: Historical time-series values.
            steps: Number of steps to forecast ahead.
            alpha: Level smoothing factor (0-1).
            beta: Trend smoothing factor (0-1).
            confidence: Confidence interval level (0-1).

        Returns:
            Dict with forecasts, confidence intervals, and trend info.
        """
        if len(values) < self.min_history:
            return {
                "error": f"Insufficient history. Need at least {self.min_history} points, got {len(values)}.",
                "values": values,
                "forecasts": [],
                "lower_bounds": [],
                "upper_bounds": [],
                "trend": "insufficient_data",
            }

        steps = steps or self.forecast_horizon
        alpha = alpha or self.default_alpha
        beta = beta or self.default_beta

        forecasts = self._exponential_smoothing(values, alpha, beta, steps)
        lower, upper = self._calculate_confidence_intervals(values, forecasts, confidence)
        trend_info = self._detect_trend(values, forecasts)

        return {
            "values": values,
            "forecasts": forecasts,
            "lower_bounds": lower,
            "upper_bounds": upper,
            "trend": trend_info["direction"],
            "trend_strength": trend_info["strength"],
            "projected_change_pct": trend_info.get("projected_change_pct", 0.0),
            "last_historical": values[-1],
            "next_forecast": forecasts[0],
            "confidence": confidence,
            "alpha": alpha,
            "beta": beta,
        }

    def forecast_multi_parameter(
        self,
        parameter_histories: Dict[str, List[float]],
        steps: Optional[int] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Forecast multiple parameters simultaneously."""
        results = {}
        for name, values in parameter_histories.items():
            results[name] = self.forecast_parameter(values, steps=steps)
        return results

    def detect_forecast_anomalies(
        self,
        actual_values: List[float],
        forecasts: List[float],
        upper_bounds: List[float],
        lower_bounds: List[float],
    ) -> List[Dict[str, Any]]:
        """Detect anomalies in actual vs forecasted values."""
        anomalies = []
        for i, (actual, forecast, upper, lower) in enumerate(
            zip(actual_values, forecasts, upper_bounds, lower_bounds)
        ):
            if actual > upper:
                anomalies.append({
                    "index": i,
                    "type": "above_upper_bound",
                    "actual": actual,
                    "forecast": forecast,
                    "upper_bound": upper,
                    "deviation": actual - upper,
                })
            elif actual < lower:
                anomalies.append({
                    "index": i,
                    "type": "below_lower_bound",
                    "actual": actual,
                    "forecast": forecast,
                    "lower_bound": lower,
                    "deviation": lower - actual,
                })
        return anomalies

    # ------------------------------------------------------------------
    # Forecasting methods
    # ------------------------------------------------------------------

    def _exponential_smoothing(
        self,
        values: List[float],
        alpha: float,
        beta: float,
        steps: int,
    ) -> List[float]:
        """Holt's linear exponential smoothing.

        Returns forecasted values for the next `steps` time points.
        """
        n = len(values)
        if n == 0:
            return []

        # Initialize level and trend
        level = values[0]
        trend = values[1] - values[0] if n > 1 else 0.0

        # Smooth historical data
        smoothed = [level]
        for i in range(1, n):
            prev_level = level
            level = alpha * values[i] + (1 - alpha) * (level + trend)
            trend = beta * (level - prev_level) + (1 - beta) * trend
            smoothed.append(level)

        # Generate forecasts
        forecasts = []
        for i in range(1, steps + 1):
            forecasts.append(level + i * trend)

        return forecasts

    def _calculate_confidence_intervals(
        self,
        values: List[float],
        forecasts: List[float],
        confidence: float = 0.95,
    ) -> Tuple[List[float], List[float]]:
        """Calculate confidence intervals that widen with forecast horizon."""
        n = len(values)
        if n < 2:
            return [0.0] * len(forecasts), [0.0] * len(forecasts)

        # Residual standard deviation
        residuals = [values[i] - values[i-1] for i in range(1, n)]
        sigma = stdev(residuals) if len(residuals) > 1 else abs(mean(residuals)) if residuals else 1.0
        sigma = max(sigma, 1e-6)  # Avoid zero

        # Z-score for confidence level
        z = 1.96 if confidence >= 0.95 else 1.645  # 95% or 90%

        lower = []
        upper = []
        for i in range(len(forecasts)):
            # Uncertainty grows with forecast horizon
            widening = math.sqrt(1 + i)
            margin = z * sigma * widening
            lower.append(forecasts[i] - margin)
            upper.append(forecasts[i] + margin)

        return lower, upper

    def _detect_trend(
        self,
        values: List[float],
        forecasts: List[float],
    ) -> Dict[str, Any]:
        """Detect trend direction and strength."""
        if len(values) < 3:
            return {"direction": "stable", "strength": 0.0}

        # Use linear regression for trend detection
        n = len(values)
        x = list(range(n))
        y = values

        x_mean = mean(x)
        y_mean = mean(y)

        numerator = sum((xi - x_mean) * (yi - y_mean) for xi, yi in zip(x, y))
        denominator = sum((xi - x_mean) ** 2 for xi in x)

        slope = numerator / denominator if denominator != 0 else 0.0

        # Normalize slope relative to mean
        rel_slope = slope / y_mean if y_mean != 0 else slope

        if abs(rel_slope) < 0.01:
            direction = "stable"
        elif rel_slope > 0:
            direction = "increasing"
        else:
            direction = "decreasing"

        # Strength: how much the forecast changes relative to variation
        strength = abs(rel_slope)

        # Projected change
        projected_change = forecasts[-1] - values[-1] if forecasts else 0.0
        projected_change_pct = (projected_change / values[-1] * 100) if values[-1] != 0 else 0.0

        return {
            "direction": direction,
            "strength": round(strength, 4),
            "slope": round(slope, 4),
            "projected_change": round(projected_change, 4),
            "projected_change_pct": round(projected_change_pct, 2),
        }
