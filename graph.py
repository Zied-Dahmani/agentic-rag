"""
graph.py - LangGraph Workflow with Tool Annotations
====================================================

This module builds an Agentic RAG workflow using LangGraph's
proper tool system with @tool decorators and ToolNode.

The agent:
1. Receives a question
2. Decides which tool(s) to call
3. Executes tools via ToolNode
4. Evaluates results and may loop for more info
5. Generates final answer

Works in two modes:
- DEMO mode: Uses a simple rule-based "LLM" (no API key needed)
- REAL mode: Uses actual LLM (set OPENAI_API_KEY or ANTHROPIC_API_KEY)
"""

import os
from typing import TypedDict, Annotated, Sequence, Literal
from langchain_core.messages import (
    BaseMessage, HumanMessage, AIMessage, ToolMessage, SystemMessage
)
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools import all_tools, local_search, web_search


# ============================================================
# STATE DEFINITION
# ============================================================

class AgentState(TypedDict):
    """
    State that flows through the graph.

    messages: Conversation history with tool calls/results
    iteration: Counter to prevent infinite loops
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    iteration: int


# ============================================================
# DEMO LLM (Rule-based, no API needed)
# ============================================================

class DemoLLM(BaseChatModel):
    """
    A simple rule-based LLM for demonstration.

    This allows the demo to run without any API keys.
    It uses keyword matching to decide which tools to call.
    """

    @property
    def _llm_type(self) -> str:
        return "demo"

    def _generate(self, messages: list, stop=None, **kwargs) -> ChatResult:
        """Generate a response based on the conversation."""

        # Get the original question and any tool results
        question = ""
        tool_results = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                question = msg.content.lower()
            elif isinstance(msg, ToolMessage):
                tool_results.append(msg.content)

        # If we have tool results, generate final answer
        if tool_results:
            context = "\n\n".join(tool_results)
            response = f"Based on my research:\n\n{context}\n\nIn summary, I found relevant information to answer your question."

            message = AIMessage(content=response)
            return ChatResult(generations=[ChatGeneration(message=message)])

        # Otherwise, decide which tool(s) to call
        tool_calls = []

        # Keywords that suggest local search
        local_keywords = ["scoutagent", "ceo", "team", "product", "pricing", "company", "feature"]
        # Keywords that suggest web search
        web_keywords = ["market", "trend", "industry", "startup", "competitor", "news"]

        needs_local = any(kw in question for kw in local_keywords)
        needs_web = any(kw in question for kw in web_keywords)

        # Default to local if nothing matches
        if not needs_local and not needs_web:
            needs_local = True

        if needs_local:
            tool_calls.append({
                "id": "call_local",
                "name": "local_search",
                "args": {"query": question}
            })

        if needs_web:
            tool_calls.append({
                "id": "call_web",
                "name": "web_search",
                "args": {"query": question}
            })

        # Create reasoning message
        tools_chosen = [tc["name"] for tc in tool_calls]
        reasoning = f"I'll search for information using: {', '.join(tools_chosen)}"

        message = AIMessage(content=reasoning, tool_calls=tool_calls)
        return ChatResult(generations=[ChatGeneration(message=message)])

    @property
    def _identifying_params(self):
        return {}


# ============================================================
# LLM SETUP
# ============================================================

def get_llm():
    """
    Get the LLM to use.

    Returns a real LLM if API keys are set, otherwise returns DemoLLM.
    """
    # Try OpenAI first
    if os.environ.get("OPENAI_API_KEY"):
        try:
            from langchain_openai import ChatOpenAI
            print("📡 Using OpenAI GPT-4o-mini")
            return ChatOpenAI(model="gpt-4o-mini", temperature=0)
        except ImportError:
            pass

    # Try Anthropic
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            from langchain_anthropic import ChatAnthropic
            print("📡 Using Anthropic Claude")
            return ChatAnthropic(model="claude-3-haiku-20240307", temperature=0)
        except ImportError:
            pass

    # Fall back to demo LLM
    print("🎮 Using Demo LLM (no API key needed)")
    return DemoLLM()


# Initialize LLM
llm = get_llm()

# Bind tools to LLM (skip for DemoLLM which handles tools internally)
if isinstance(llm, DemoLLM):
    llm_with_tools = llm
else:
    llm_with_tools = llm.bind_tools(all_tools)


# ============================================================
# NODE FUNCTIONS
# ============================================================

def agent(state: AgentState) -> dict:
    """
    AGENT NODE: Decides what to do next.

    The LLM looks at the conversation and either:
    - Calls a tool to get more information
    - Provides a final answer
    """
    messages = state["messages"]
    iteration = state.get("iteration", 0)

    print(f"\n{'='*50}")
    print(f"🤖 AGENT NODE (iteration {iteration})")
    print(f"{'='*50}")

    # Create system message
    system = SystemMessage(content="""You are a helpful research assistant.
Use local_search for company info, web_search for market data.
Provide clear answers based on retrieved information.""")

    # Call the LLM
    response = llm_with_tools.invoke([system] + list(messages))

    # Log decision
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"📞 Calling tools: {[tc['name'] for tc in response.tool_calls]}")
    else:
        print("💬 Providing final answer")

    return {
        "messages": [response],
        "iteration": iteration + 1
    }


def evaluate(state: AgentState) -> dict:
    """
    EVALUATE NODE: Log current state.
    """
    iteration = state["iteration"]
    tool_count = sum(1 for m in state["messages"] if isinstance(m, ToolMessage))

    print(f"\n{'='*50}")
    print(f"📊 EVALUATE: {tool_count} tool result(s), iteration {iteration}")
    print(f"{'='*50}")

    return state


# Create ToolNode for automatic tool execution
tool_node = ToolNode(all_tools)


def execute_tools(state: AgentState) -> dict:
    """
    TOOLS NODE: Execute tool calls using LangGraph's ToolNode.
    """
    print(f"\n{'='*50}")
    print(f"🔧 EXECUTING TOOLS...")
    print(f"{'='*50}")

    result = tool_node.invoke(state)

    for msg in result.get("messages", []):
        if isinstance(msg, ToolMessage):
            preview = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
            print(f"   ✓ {msg.name}: {preview}")

    return result


# ============================================================
# ROUTING FUNCTIONS
# ============================================================

def should_continue(state: AgentState) -> Literal["tools", "evaluate"]:
    """After AGENT: Check if there are tool calls to execute."""
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        print("   → Routing to TOOLS")
        return "tools"

    print("   → Routing to EVALUATE")
    return "evaluate"


def after_evaluate(state: AgentState) -> Literal["agent", "__end__"]:
    """After EVALUATE: Continue or finish."""
    if state["iteration"] >= 5:
        print("   → Max iterations, END")
        return "__end__"

    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and not getattr(last_message, 'tool_calls', None):
        print("   → Final answer provided, END")
        return "__end__"

    print("   → Continue to AGENT")
    return "agent"


# ============================================================
# BUILD THE GRAPH
# ============================================================

def build_graph() -> StateGraph:
    """
    Build the LangGraph workflow.

         START
           │
           ▼
        [AGENT] ◄───────┐
           │            │
      ┌────┴────┐       │
      │ tools?  │       │
      └─┬────┬──┘       │
     yes│    │no        │
        ▼    ▼          │
    [TOOLS] [EVALUATE]──┤
        │       │       │
        └───────┤ more? │
                │       │
               yes──────┘
                │
               no
                ▼
              END
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("agent", agent)
    workflow.add_node("tools", execute_tools)
    workflow.add_node("evaluate", evaluate)

    # Entry point
    workflow.set_entry_point("agent")

    # Conditional: agent -> tools or evaluate
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "evaluate": "evaluate"}
    )

    # After tools, back to agent
    workflow.add_edge("tools", "agent")

    # Conditional: evaluate -> agent or end
    workflow.add_conditional_edges(
        "evaluate",
        after_evaluate,
        {"agent": "agent", "__end__": END}
    )

    return workflow.compile()


# Compiled graph
agent_graph = build_graph()


def run_agent(question: str) -> dict:
    """
    Run the agent with a question.

    Args:
        question: User's question

    Returns:
        Dict with 'answer', 'messages', 'iterations'
    """
    print("\n" + "="*60)
    print("🚀 STARTING AGENTIC RAG WORKFLOW")
    print("="*60)
    print(f"❓ Question: {question}")
    print("="*60)

    initial_state = {
        "messages": [HumanMessage(content=question)],
        "iteration": 0
    }

    final_state = agent_graph.invoke(initial_state)

    # Extract final answer
    answer = ""
    for msg in reversed(final_state["messages"]):
        if isinstance(msg, AIMessage) and not getattr(msg, 'tool_calls', None):
            answer = msg.content
            break

    return {
        "answer": answer,
        "messages": final_state["messages"],
        "iterations": final_state["iteration"]
    }


if __name__ == "__main__":
    result = run_agent("Who is the CEO of ScoutAgent and what are the market trends?")
    print("\n" + "="*60)
    print("💡 FINAL ANSWER:")
    print("="*60)
    print(result["answer"])
