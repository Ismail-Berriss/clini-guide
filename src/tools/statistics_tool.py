import json
from pathlib import Path
from scipy.stats import norm, linregress
from typing import Dict, List, Any, Optional
from datetime import datetime


from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

# Load population stats
POPULATION_STATS_PATH = Path("data/population_stats.json")


def load_population_stats():
    """Load biomarker reference values from JSON"""
    with open(POPULATION_STATS_PATH, "r") as f:
        return json.load(f)


def calculate_esr_threshold(age: int, sex: str) -> float:
    """Calculate ESR threshold based on age and sex using Westergren formula"""
    if sex.lower() == "male":
        return age / 2
    elif sex.lower() == "female":
        return (age + 10) / 2
    else:
        raise ValueError("Sex must be 'male' or 'female'")


def analyze_biomarker(
    patient_value: float, biomarker_name: str, age: int = None, sex: str = None
) -> dict:
    """
    Compute stastical analysis for a biomarker.

    Args:
      patient_value: Patient's measured value
      biomarker_name: e.g., "CRP", "ESR_MALE", "ESR_FEMALE"
      age: Patient's age (required for ESR)
      sex: Patient's sex (required for ESR)

      Returns:
        dict with z-score, p-value, 95% CI, and interpretation
    """
    stats = load_population_stats()

    if biomarker_name == "CRP":
        mean = stats["CRP"]["mean"]
        std = stats["CRP"]["std"]
        unit = stats["CRP"]["unit"]

        # Z-score
        z = (patient_value - mean) / std

        # Two-tailed p-value
        p_value = 2 * (1 - norm.cdf(abs(z)))

        # 95% CI (for the patient's true value, assuming normal distribution)
        ci_95 = [patient_value - 1.96 * std, patient_value + 1.96 * std]

        # Interpretation
        if p_value < 0.001:
            interpretation = f"Significantly elevated (p={p_value:.1e})"
        elif p_value < 0.05:
            interpretation = f"Mildly elevated (p={p_value:.3f})"
        else:
            interpretation = "Within normal range"

    elif biomarker_name.startswith("ESR"):
        if age is None or sex is None:
            raise ValueError("Age and sex are required for ESR analysis")

        threshold = calculate_esr_threshold(age, sex)
        unit = stats[biomarker_name]["unit"]

        # For ESR, we compare to a threshold, not a distribution
        # So we report differencce and whether it's above/below
        diff = patient_value - threshold
        if diff > 0:
            interpretation = f"Above normal threshold ({threshold} {unit})"
        else:
            interpretation = f"Within normal threshold ({threshold} {unit})"

        # No z/p for ESR since it's not normally distributed around a mean
        z = None
        p_value = None
        ci_95 = None
    else:
        raise ValueError(f"Unknown biomarker: {biomarker_name}")

    return {
        "z_score": z,
        "p_value": p_value,
        "ci_95": ci_95,
        "interpretation": interpretation,
        "unit": unit,
    }


def analyze_biomarker_trend(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze trend in biomarker values over time.

    Args:
        history: List of{'date': 'YYYY-MM-DD', 'value': float}

    Returns:
        dict with slope, percent_change, duration_weeks, interpretation
    """
    if len(history) < 2:
        return {"trend_available": False}

    # Sort by date
    sorted_hist = sorted(history, key=lambda x: x["date"])
    dates = [datetime.strptime(item["date"], "%Y-%m-%d") for item in sorted_hist]
    values = [float(item["value"]) for item in sorted_hist]

    # Compute days and weeks
    first_date = dates[0]
    last_date = dates[-1]
    duration_days = (last_date - first_date).days
    duration_weeks = duration_days / 7 if duration_days > 0 else 1

    # Percent change
    first_val = values[0]
    last_val = values[-1]
    percent_change = ((last_val - first_val) / first_val * 100) if first_val != 0 else 0

    # Linear regression for slope (value per week)
    if duration_weeks > 0:
        weeks_since_start = [(d - first_date).days / 7 for d in dates]
        slope, _, _, _, _ = linregress(weeks_since_start, values)
    else:
        slope = 0

    # Clinical interpretation
    if percent_change > 100:
        trend_interp = "Rapidly increasing"
    elif percent_change > 20:
        trend_interp = "Moderatly increasing"
    elif percent_change < -20:
        trend_interp = "Decreasing"
    else:
        trend_interp = "Stable"

    return {
        "trend_available": True,
        "first_value": first_val,
        "last_value": last_val,
        "percent_change": round(percent_change, 1),
        "duration_weeks": round(duration_weeks, 1),
        "slope": round(slope, 2),
        "interpretation": f"{trend_interp} ({'+' if percent_change > 0 else ''}{percent_change:.0f}% over {duration_weeks:.0f} weeks)",
    }


class BiomarkerInput(BaseModel):
    patient_value: float = Field(..., description="Biomarker value (e.g., CRP=12.0)")
    biomarker_name: str = Field(..., description="CRP or ESR")
    age: Optional[int] = Field(None, description="Age for ESR")
    sex: Optional[str] = Field(None, description="Sex for ESR")
    history: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Historical values as [{'date': 'YYYY-MM-DD', 'value': float}, ...]",
    )


class StatisticalAnalyzerTool(BaseTool):
    name: str = "StatisticalAnalyzer"
    description: str = (
        "Use this tool to compute statistical significance of a patient's biomarker value (e.g., CRP, ESR) compared to population norms. Input should be a dictionary with keys: 'patient_value', 'biomarker_name', 'age' (optional), 'sex' (optional)."
    )

    def _run(
        self,
        patient_value: float,
        biomarker_name: str,
        age: Optional[int] = None,
        sex: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        # Parse Input
        try:
            # Call the low-level function
            result = analyze_biomarker(
                patient_value=float(patient_value),
                biomarker_name=biomarker_name,
                age=int(age) if age is not None else None,
                sex=str(sex) if sex is not None else None,
            )

            # Format for LLM
            lines = [
                "Statistical Analysis:",
                f"  Biomarker: {biomarker_name}",
                f"  Value: {patient_value} {result['unit']}",
            ]

            # Trend analysis
            trend_result = None
            if history:
                # Ensure current value is in history (for continuity)
                full_history = history + [
                    {
                        "date": datetime.now().strftime("%Y-%m-%d"),
                        "value": patient_value,
                    }
                ]
                trend_result = analyze_biomarker_trend(full_history)

                if trend_result["trend_available"]:
                    lines.append(f"  Trend: {trend_result['interpretation']}")
                    lines.append(
                        f"  Slope: {trend_result['slope']} {result['unit']}/week"
                    )

            if result["z_score"] is not None:
                lines.append(f"  Z-score: {result['z_score']}")
                lines.append(f"  P-value: {result['p_value']:.2e}")
                lines.append(f"  95% CI: {result['ci_95'][0]}, {result['ci_95'][1]}")

            # Combine intenpretations
            interpretation = result["interpretation"]
            if trend_result and trend_result["trend_available"]:
                if "increasing" in trend_result["interpretation"].lower():
                    interpretation += (
                        "with rising trend suggesting active inflammation."
                    )
                elif "decreasing" in trend_result["interpretation"].lower():
                    interpretation += "with improving trend"
            lines.append(f"  Interpretation: {interpretation}")

            return "\n".join(lines)
        except Exception as e:
            print(f"Error parsing input: {e}")
            return f"Error parsing input: {e}"

    async def _arun(
        self,
        patient_value: float,
        biomarker_name: str,
        age: Optional[int] = None,
        sex: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        raise NotImplementedError("Async not supported.")
