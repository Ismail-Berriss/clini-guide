import re
from typing import List, Dict, Any


def extract_recommended_tests(final_text: str) -> List[str]:
    """
    Extract recommended diagnostic tests from clinical reasoning text.
    """
    recommendations = set()

    # Normalize text for case-insensitive matching
    text_lower = final_text.lower()

    # 1. Anti-CCP
    if re.search(r"anti[-\s]?ccp|cyclic\s+citrullinated\s+peptide", text_lower):
        recommendations.add("anti-CCP")

    # 2. RF (Rheumatoid Factor)
    if re.search(r"rheumatoid\s+factor|rf\b", text_lower):
        recommendations.add("RF")

    # 3. ESR
    if re.search(r"esr|erythrocyte\s+sedimentation\s+rate", text_lower):
        recommendations.add("ESR")

    # 4. Imaging
    if (
        re.search(r"hand|wrist|radiograph|x[-\s]?ray", text_lower)
        and "imaging" in text_lower
    ):
        recommendations.add("hand/wrist imaging")

    # 5. Symmetry
    if re.search(r"symmetric|symmetry", text_lower):
        recommendations.add("joint symmetry assessment")

    return sorted(recommendations)


def check_guideline_compliance(
    recommended_tests: List[str], patient_labs: Dict[str, Any], imaging_notes: str
) -> List[str]:
    """Check if recommended tests are present in patient data"""
    gaps = []

    # Normalize patient labs keys (case-insensitive)
    lab_keys = {k.lower(): v for k, v in patient_labs.items()}

    for test in recommended_tests:
        if test == "anti-CCP" and "anti-CCP" not in lab_keys and "ccp" not in lab_keys:
            gaps.append(
                "Missing anti-CCP test (recommended by ACR/EULAR 2010 for RA diagnosis)"
            )
        elif (
            test == "RF"
            and "rf" not in lab_keys
            and "rheumatoid factor" not in lab_keys
        ):
            gaps.append(
                "Missing RF test (recommended by ACR/EULAR 2010 for RA diagnosis)"
            )
        elif test == "ESR" and "esr" not in lab_keys:
            gaps.append(
                "Missing ESR test (ACR/EULAR 2010 includes ESR as an acute-phase reactant)"
            )
        elif (
            test == "hand/wrist imaging"
            and "hand" not in imaging_notes.lower()
            and "wrist" not in imaging_notes.lower()
        ):
            gaps.append(
                "Missing hand/wrist radiographs (recommended for RA diagnosis per ACR/EULAR)"
            )
        elif (
            test == "joint symmetry assessment"
            and "symmetric" not in imaging_notes.lower()
        ):
            gaps.append(
                "Joint symmetry not documented (key RA criterion per ACR/EULAR)"
            )

    return gaps
