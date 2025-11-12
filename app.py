from datetime import datetime

import streamlit as st

from src.agent.clinical_agent import run_clinical_agent
from src.agent.output_parser import parse_agent_output

# --- Start Page Config ---

st.set_page_config(
    page_title="CliniGuide - AI Clinical Decision Support", page_icon="⚕️", layout="wide"
)

st.title("⚕️ CliniGuide")
st.markdown(
    "_AI-powered, evidence-based clinical decision support for arthritis differential diagnosis_"
)
st.divider()

# --- End Page Config ---

# --- Start Sidebar: Patient Inpit ---

with st.sidebar:
    st.header("Patient Input")

    # Demographics
    age = st.number_input("Age", min_value=18, max_value=150)
    sex = st.selectbox("Sex", ["M", "F"])

    # Symptoms
    st.subheader("Symptoms")
    # symptoms = []
    # if st.checkbox("Joint pain"):
    #     symptoms.append("joint_pain")
    # if st.checkbox("Morning stiffness > 30 min"):
    #     symptoms.append("morning_stiffness > 30 min")
    # if st.checkbox("Fatigue"):
    #     symptoms.append("fatigue")
    # if st.checkbox("Joint swelling"):
    #     symptoms.append("joint_swelling")
    symptoms_input = st.text_area(
        "Symptoms",
        placeholder="e.g., morning stiffness > 60 min, symmetrical small joint swelling, fatigue, low-grade fever",
        height=100,
    )

    # Labs
    st.subheader("Current Labs")
    crp = st.number_input("CRP (mg/L)", format="%.1f")
    esr = st.number_input("ESR (mm/hr)", format="%.1f")
    rf = st.number_input("Rheumatoid Factor (IU/mL)", format="%.1f")
    anti_ccp = st.number_input("Anti-CCP (U/mL)", format="%.1f")

    # Imaging
    st.subheader("Imaging Notes")
    imaging = st.text_area(
        "Describe findings", placeholder="synovitis in MCP joints", height=80
    )

    # Biomarker History (for trend analysis)
    st.subheader("CRP History (Optional)")
    st.caption("Add past CRP values to enable trend analysis")
    history = []
    num_entries = st.number_input(
        "Number of past entries", min_value=0, max_value=10, value=3
    )

    for i in range(num_entries):
        col1, col2 = st.columns(2)
        with col1:
            date = col1.date_input(f"Date {i+1}", value=datetime(2025, 10, 1))
        with col2:
            val = col2.number_input(
                f"CRP {i+1} (mg/L)", min_value=0.0, value=5.0, key=f"crp_{i}"
            )
        history.append({"date": date.strftime("%Y-%m-%d"), "value": val})

    # Run button
    run_analysis = st.button("Analyze Patient", type="primary")

# --- End Sidebar: Patient Inpit ---

# --- Start main ---

if run_analysis:
    # Build patient data
    patient_data = {
        "age": age,
        "sex": sex,
        "symptoms": symptoms_input.strip(),
        "labs": {"CRP": crp, "ESR": esr, "RF": rf, "Anti-CCP": anti_ccp},
        "imaging_notes": imaging,
        "history": history if history else None,
    }

    with st.spinner("Analyzing patient case..."):
        try:
            # Run agent
            state = run_clinical_agent(patient_data)
            output = parse_agent_output(state)
        except Exception as e:
            st.error(f"Analysis failed: {str(e)}")
            st.stop()

    # --- Start Display Results ---

    # Differential Diagnosis
    st.header("Differential Diagnosis")
    for dx in output["differential"]:
        st.markdown(f"- **{dx}**")

    # Guideline Gaps (Alerts)
    if output.get("guideline_gaps"):
        st.warning("**Guideline Compliance Gaps**")
        for gap in output["guideline_gaps"]:
            st.markdown(f"- {gap}")

    st.divider()

    # Statistical Analysis
    st.header("Statistical Analysis")
    if "CRP" in output["stats"]:
        stats = output["stats"]["CRP"]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("CRP Value", f"{stats['value']} mg/L")
        col2.metric("Z-score", stats["z_score"] if stats["z_score"] else "N/A")
        col3.metric("P-value", f"{stats['p_value']:.1e}" if stats["p_value"] else "N/A")
        if stats.get("ci_95"):
            ci = stats["ci_95"]
            col4.metric("95% CI", f"[{ci[0]}, {ci[1]}]")

        # Trend Chart
        if "trend" in stats:
            st.subheader("CRP Trend")
            trend = stats["trend"]
            st.info(f"**{trend['description']}**")
            st.caption(f"Slope: {trend['slope']} mg/L/week")

            # Build chart data
            if patient_data["history"]:
                chart_data = {
                    "Date": [h["date"] for h in patient_data["history"]] + ["Today"],
                    "CRP": [h["value"] for h in patient_data["history"]]
                    + [stats["value"]],
                }
                st.line_chart(chart_data, x="Date", y="CRP")

    st.divider()

    # Supporting Evidence
    st.header("Supporting Evidence")
    for item in output["evidence"]:
        with st.expander(f"Source: {item['source']}"):
            st.markdown(f"> {item['text']}")

    st.divider()

    # Clinical Considerations (Causal + Summary)
    st.header("Clinical Considerations")
    if output.get("causal_assessment"):
        causal = output["causal_assessment"]
        key = next(iter(causal))
        if causal.get(key):
            st.success("**Causal Assessment**")
            st.markdown(f"**Mechanism**: {causal.get('mechanism', 'N/A')}")
            if causal.get("alternative_explanations"):
                st.markdown(
                    "**Alternative causes**: "
                    + ", ".join(causal["alternative_explanations"])
                )

        else:
            st.info("CRP elevation may not be directly caused by RA.")
    # --- End Display Results ---

    # Final LLM Sumarry
    st.divider()

    # Disclaimer
    st.caption(
        "**Disclaimer**: For educational purposes only. This tool does not provide medical advice."
        "Always consult a qualified healthcare professional for diagnosis and treatment."
    )
else:
    st.info("Enter patient data in the sidebar and click **Analyze Patient** to begin.")

# --- End main ---
