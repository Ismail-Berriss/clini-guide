## 🩺 **CliniGuide**

_Evidence-Based AI for RA vs. OA Differential Diagnosis_

> A LangChain/LangGraph-powered clinical decision support tool that integrates statistical inference, guideline adherence, and causal reasoning to assist clinicians in differentiating **Rheumatoid Arthritis (RA)** and **Osteoarthritis (OA)** — two of the most common arthritides with vastly different treatment pathways.

---

### 🎯 Problem Statement

Misdiagnosis between RA (autoimmune, inflammatory, erosive) and OA (mechanical, degenerative) is common in early disease stages, leading to delayed treatment, irreversible joint damage, and reduced quality of life.  
CliniGuide addresses this by providing **transparent, evidence-grounded reasoning** — not just an LLM opinion.

---

### 🧠 Architecture

![Architecture](screenshots/chart.png)

Key Components:

    🔍 EvidenceRetriever: RAG over PubMed Central papers on arthritis diagnostics
    📊 StatisticalAnalyzer: Z-scores, p-values, 95% CI, and trend analysis (slope, % change)
    ⚖️ Causal Layer: Counterfactual reasoning to assess biomarker-disease plausibility
    📋 Guideline Checker: Flags missing tests (e.g., anti-CCP, hand X-rays)

---

### ▶️ How to Run (Local)

#### Prerequisites

-   Python 3.10+
-   Google API key (Gemini) → set as `GOOGLE_API_KEY` in `.env`
-   [Optional] Pre-built Chroma vectorstore in `knowledge_base/vectorstore/`

#### Setup

```python
git clone https://github.com/your-username/clini-guide.git
cd clinu-guide

# Install deps
pip install -r requirements.txt

# Run Streamlit
streamlit run src/app/app.py
```

---

### 📸 Sample Output

![Demo 1](screenshots/demo1.png)
![Demo 2](screenshots/demo2.png)
![Demo 3](screenshots/demo3.png)
![Demo 4](screenshots/demo4.png)

**Structured JSON output**:

```json
{
    "differential": ["Rheumatoid Arthritis (likely)"],
    "stats": {
        "CRP": {
            "value": 32.4,
            "z_score": 21.0,
            "p_value": 0.0,
            "trend": "+135% over 10 weeks"
        }
    },
    "causal_assessment": {
        "CRP_elevation_likely_due_to_Rheumatoid_Arthritis": true,
        "alternative_explanations": ["Infection", "Trauma"]
    },
    "guideline_gaps": ["Missing anti-CCP test (recommended by ACR/EULAR 2010)"]
}
```

---

### ⚠️ Limitations

| AREA                 | CURRENT LIMITATION                           | FUTURE WORK                                     |
| -------------------- | -------------------------------------------- | ----------------------------------------------- |
| **Imaging**          | Text-based input only (no DICOM/MRI parsing) | Integrate SAMRI-2 or DINOv2 for MR/CT analysis  |
| **Scope**            | Focused on RA vs. OA                         | Expand to PsA, Gout, CPPD                       |
| **Evidence Base**    | Static PMC snapshot                          | Live PubMed API + automated updates             |
| **Causal Inference** | LLM-based counterfactuals                    | Integrate Hetionet for mechanistic KG reasoning |

---

### 🌟 Why This Matters

-   ✅ **Clinically safe**: Never diagnoses — only supports differential reasoning
-   ✅ **Explainable**: Every claim grounded in stats + evidence + guidelines
-   ✅ **Actionable**: Identifies missing tests before costly delays
-   ✅ **Scalable**: Modular design allows extension to other diseases (e.g., IBD, neurodegeneration)

> _“Technology should augment — not replace — clinical judgment.”_

---

### 📚 References

-   ACR/EULAR 2010 RA Classification Criteria: [DOI:10.1002/art.27334](https://doi.org/10.1002/art.27334)
-   BioBERT Embeddings: [BioBERT](https://huggingface.co/pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb)
-   Synthea (for synthetic data): [synthetichealth.github.io/synthea](https://synthetichealth.github.io/synthea/)
-   PubMed Central: [PMC](https://www.ncbi.nlm.nih.gov/pmc/)
