import re
from typing import List, Dict, Any
from langchain_core.messages import AIMessage, ToolMessage


def extract_differential(messages) -> List[str]:
    """Extract differential diagnosis from final AIMessage."""
    if not messages or not isinstance(messages[-1], AIMessage):
        return ["No clear differential identified"]

    final_text = ""
    if isinstance(messages[-1].content, list):
        # Handle list-of-dicts format (Gemini)
        for part in messages[-1].content:
            if part.get("type") == "text":
                final_text = part["text"]
                break
    elif isinstance(messages[-1].content, str):
        final_text = messages[-1].content

    # Extract condition mentions (case-insensitive)
    differential = []
    ra_match = re.search(r"(rheumatoid arthritis|RA)", final_text, re.IGNORECASE)
    oa_match = re.search(r"(osteoarthritis|OA)", final_text, re.IGNORECASE)
    other_match = re.search(
        r"(inflammatory arthropathy|polyarticular arthritis)",
        final_text,
        re.IGNORECASE,
    )

    if ra_match:
        # Check if "less likely" or "unlikely" appears near it
        snippet = final_text[max(0, ra_match.start() - 30) : ra_match.end() + 30]
        label = (
            "less likely"
            if any(
                kw in snippet for kw in ["less likely", "unlikely", "not suggestive"]
            )
            else "likely"
        )
        differential.append(f"Rheumatoid Arthritis ({label})")

    if oa_match:
        snippet = final_text[max(0, oa_match.start() - 30) : oa_match.end() + 30]
        label = (
            "less likely"
            if any(
                kw in snippet for kw in ["less likely", "unlikely", "not suggestive"]
            )
            else "likely"
        )
        differential.append(f"Osteoarthritis ({label})")

    if other_match and not (ra_match or oa_match):
        differential.append("Other inflammatory arthropathy (likely)")

    return differential if differential else ["No clear differential identified"]


def extract_stats(messages) -> Dict[str, Any]:
    """Extract statistical resutls from ToolMessages."""
    stats = {}
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name == "StatisticalAnalyzer":
            content = msg.content

            biomarker_match = re.search(r"Biomarker:\s*(\w+)", content)
            value_match = re.search(r"Value:\s*([\d,]+)", content)
            z_match = re.search(r"Z-score:\s*([+-]?\d+\.?\d*)", content)
            p_match = re.search(r"P-value:\s*([0-9.eE+-]+)", content)
            ci_match = re.search(r"95% CI:\s*([-\d.,\s]+)", content)

            if biomarker_match:
                biomarker = biomarker_match.group(1)
                value = float(value_match.group(1)) if value_match else None
                p_val = float(p_match.group(1)) if p_match else None
                z_score = float(z_match.group(1)) if z_match else None
                ci = None
                if ci_match:
                    ci_str = ci_match.group(1)
                    try:
                        ci = [float(x.strip()) for x in ci_str.split(",")[:2]]
                    except:
                        ci = None

                # Trend info
                trend = {}

                trend_match = re.search(r"Trend:\s*(.+?)\n", content)
                if trend_match:
                    trend["description"] = trend_match.group(1).strip()

                slope_match = re.search(r"Slope:\s*([+-]?\d+\.?\d*)", content)
                if slope_match:
                    trend["slope"] = float(slope_match.group(1))

                pct_match = re.search(r"([+-]\d+)%", trend.get("description", ""))
                if pct_match:
                    trend["percent_change"] = int(pct_match.group(1))

                weeks_match = re.search(
                    r"(\d+)\s*weeks?", trend.get("description", ""), re.IGNORECASE
                )
                if weeks_match:
                    trend["duration_weeks"] = int(weeks_match.group(1))

                # Build final stat dict
                stat_entry = {
                    "value": value,
                    "z_score": z_score,
                    "p_value": p_val,
                    "ci_95": ci,
                }
                if trend:
                    stat_entry["trend"] = trend
                else:
                    stat_entry["trend"] = "not present"

                stats[biomarker] = stat_entry

    return stats


def parse_agent_output(agent_state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parse the full agent state into a structured output dict.

    Args:
      agent_state: Output from run_clinical_agent()

    Returns:
      Structured dict with keys: differential, evidence, stats
    """
    messages = agent_state["messages"]
    differential = extract_differential(messages)
    stats = extract_stats(messages)

    # --- Start extract evidence from EvidenceRetriever ToolMessage --

    evidence = []
    for msg in messages:
        if isinstance(msg, ToolMessage) and msg.name == "EvidenceRetriever":
            content = msg.content
            # Split by [Source: ...] pattern
            chunks = re.split(r"\[Source:\s*(.*?)\]\s*\n", content)
            # chunk[0] is before first source (usually empty)
            # Then: [Source1, text1, source2, text2, ...]
            for i in range(1, len(chunks), 2):
                source = chunks[i].strip()
                text = chunks[i + 1].strip() if i + 1 < len(chunks) else ""
                if source and text:
                    evidence.append({"source": source, "text": text})

    # --- End extract evidence from EvidenceRetriever ToolMessage --

    causal = agent_state.get("causal_assessment", {})
    gaps = agent_state.get("guideline_gaps", [])

    return {
        "differential": differential,
        "evidence": evidence,
        "stats": stats,
        "causal_assessment": causal,
        "guideline_gaps": gaps,
    }
