import json
from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import BaseTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.tools.evidence_retriever import EvidenceRetrieverTool
from src.tools.statistics_tool import StatisticalAnalyzerTool
from src.agent.output_parser import (
    parse_agent_output,
    extract_differential,
    extract_stats,
)
from src.agent.causal_reasoner import generate_causal_assessment
from src.agent.guideline_checker import (
    extract_recommended_tests,
    check_guideline_compliance,
)

load_dotenv()

# --- Start Agent State ---


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    patient_data: dict
    causal_assessment: dict
    guideline_gaps: list


# -- End Agent State ---

# --- Start Initialize LLM & Tools ---

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3,
    max_tokens=None,
    timeout=None,
    max_retries=3,
)

tools: list[BaseTool] = [
    EvidenceRetrieverTool(),
    StatisticalAnalyzerTool(),
]

tool_node = ToolNode(tools)

# Bind tools to LLM for tool calling
llm_with_tools = llm.bind_tools(tools)

# --- End Initialize LLM & Tools ---

# --- Start Agent Logic ---


def agent_node(state: AgentState):
    """Main agent that decides whether to call tools or finish."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def causal_node(state: AgentState):
    """Generate causal assessment after main reasoning."""
    differential = extract_differential(state["messages"])
    stats = extract_stats(state["messages"])

    if not differential or not state:
        return {"causal_assessment": {}}

    # Generate causal insight
    causal = generate_causal_assessment(differential, stats)
    return {"causal_assessment": causal}


def compliance_node(state: AgentState):
    """Check if recommended tests are present in patient data."""
    # Get final clinical reasoning
    final_text = ""
    if state["messages"] and isinstance(state["messages"][-1], AIMessage):
        content = state["messages"][-1].content
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    final_text = part["text"]
                    break
        else:
            final_text = content

    # Get patient data
    patient_data = state.get("patient_data", {})
    labs = patient_data.get("labs", {})
    imaging = patient_data.get("imaging_notes", {})

    # Extract and check recommendations
    recommended = extract_recommended_tests(final_text)
    gaps = check_guideline_compliance(recommended, labs, imaging)

    return {"guideline_gaps": gaps}


def should_continue(state: AgentState) -> str:
    """Determine if we should continue (tool calls) or end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0:
        return "continue"
    return END


# --- End Agent Logic ---

# --- Start Build Graph ---

workflow = StateGraph(AgentState)

# Define nodes
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)
workflow.add_node("causal", causal_node)
workflow.add_node("compliance", compliance_node)

# Set entry point
workflow.set_entry_point("agent")

# Tools always go back to agent
workflow.add_edge("tools", "agent")
workflow.add_edge("causal", "compliance")
workflow.add_edge("compliance", END)

# Conditional edge: agent -> tools if tool_calls_exist, else END
workflow.add_conditional_edges(
    "agent", should_continue, {"continue": "tools", END: "causal"}
)


# Compile the graph
app = workflow.compile()

# --- End Build Graph ---

# --- Start Public Interface ---


def run_clinical_agent(patient_data: dict) -> dict:
    """
    Run the LangGraph agent on a patient case.

    Returns:
      Full state dict including all messages
    """
    system_instruction = (
        "You are an evidence-based clinical assistant. "
        "First, parse the free-text symptoms into standard clinical terms: "
        "e.g., 'stiff >1h in morning' → 'morning_stiffness_>60_min'; "
        "'swollen fingers' → 'joint_swelling'; "
        "'worse with walking' → 'activity_related_pain'. "
        "Then proceed with differential reasoning using tools."
    )

    patient_str = f""" {system_instruction}
    
    Patient Profile:
      Age: {patient_data['age']}
      Sex: {patient_data['sex']}
      Symptoms: {', '.join(patient_data.get('symptoms', ''))}
      Labs: {patient_data.get('labs', {})}
      Imaging Notes: {patient_data.get('imaging_notes', 'None')}
      History: {patient_data.get('history', [])}
    """

    inputs = {
        "messages": [HumanMessage(content=patient_str)],
        "patient_data": patient_data,
        "causal_assessment": {},
        "guideline_gaps": [],
    }
    final_state = app.invoke(inputs)
    return final_state


if __name__ == "__main__":
    patient_ra = {
        "age": 52,
        "sex": "F",
        "symptoms": "morning stiffness >60 min, symmetrical swelling in MCP joints, fatigue",
        "labs": {"CRP": 18.5},
        "imaging_notes": "Bilateral MCP and wrist synovitis, no joint space narrowing",
        "history": [
            {"date": "2025-09-15", "value": 4.2},
            {"date": "2025-10-01", "value": 7.8},
            {"date": "2025-10-16", "value": 12.3},
            {"date": "2025-10-30", "value": 15.9},
        ],
    }

    state = run_clinical_agent(patient_data=patient_ra)
    structured_output = parse_agent_output(state)

    print(json.dumps(structured_output))

# --- End Public Interface ---
