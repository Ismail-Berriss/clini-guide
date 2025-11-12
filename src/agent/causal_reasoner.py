from typing import Dict, List, Any
from dotenv import load_dotenv
import re
import json

from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=3,
)


def generate_causal_assessment(
    differential: List[str], stats: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Generate a causal assessment for abnormal biomarkers in context of suspected diagnosis.
    """
    if not differential or not stats:
        return {}

    # Get leading diagnosis (first in list)
    leading_dx = differential[0].replace(" (likely)", "").replace(" (less likely)", "")
    # Get first abnormal biomarker
    biomarker = next(iter(stats))
    value = stats[biomarker]["value"]
    unit = "mg/L" if biomarker == "CRP" else "mm/hr"

    causal_prompt = f"""
      You are an expert clinical pathophysiologist.
      
      A patient is suspected to have {leading_dx}. Their {biomarker} is elevated at {value} {unit}.
      
      Answer the following:
      1. Is this elevation likely CAUSED by {leading_dx} itself? (Yes/No)
      2. What is the biological mechanism linking {leading_dx} to {biomarker} elevation?
      3. What are 1-3 COMMON alternative causes (confounders) that could also elevate {biomarker}?
      
      Format your response EXACTLY as:
      CAUSED_BY_DISEASE: Yes/No
      MECHANISM: ...
      ALTERNATIVES: ..., ..., ...
    """

    response = llm.invoke(causal_prompt)
    text = response.content.strip()

    # Parse structured response
    caused_match = "CAUSED_BY_DISEASE: Yes" in text
    mechanism = ""
    alternatives = []

    mech_match = re.search(r"MECHANISM:\s*(.+?)(?:\n|$)", text)
    if mech_match:
        mechanism = mech_match.group(1).strip()

    alt_match = re.search(r"ALTERNATIVES:\s*(.+?)(?:\n|$)", text)
    if alt_match:
        alternatives = [a.strip() for a in alt_match.group(1).split(",") if a.strip()]

    return {
        f"{biomarker}_elevation_likely_due_to{leading_dx.replace(' ', '_')}": caused_match,
        "mechanism": mechanism,
        "alternative_explanations": alternatives,
        "full_reasoning": json.dumps(text),
    }
