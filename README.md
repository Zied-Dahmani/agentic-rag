# ScoutAgent-LG: Agentic RAG with LangGraph

A minimal educational demo showing **Agentic RAG** using LangGraph's proper tool annotations.

## Key Features

- **`@tool` decorators** for clean tool definitions
- **`ToolNode`** for automatic tool execution
- **Conditional routing** for multi-step retrieval loops
- **Demo mode** - works without API keys!

## Quick Start

```bash
pip install -r requirements.txt
python3 main.py
```

## Project Structure

```
agentic-rag/
├── main.py          # CLI entry point
├── graph.py         # LangGraph workflow with ToolNode
├── tools.py         # @tool annotated search functions
├── docs/            # Local knowledge base
│   ├── company_info.txt
│   ├── product_features.txt
│   └── team_bios.txt
└── requirements.txt
```

## How It Works

### The Graph Flow

```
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
```

### Tool Annotations (tools.py)

```python
from langchain_core.tools import tool

@tool
def local_search(query: str) -> str:
    """
    Search local company documents.
    Use for: company info, products, team, pricing.
    """
    # ... search logic
```

### ToolNode Integration (graph.py)

```python
from langgraph.prebuilt import ToolNode

# Tools are automatically executed
tool_node = ToolNode([local_search, web_search])
workflow.add_node("tools", tool_node)
```

## Example Questions

| Type | Example | Tools Used |
|------|---------|------------|
| Local | "Who is the CEO?" | `local_search` |
| Web | "AI market trends" | `web_search` |
| Both | "ScoutAgent pricing vs market" | Both tools in parallel |

## Modes

**Demo Mode** (default):
- No API key needed
- Uses rule-based tool selection
- Great for understanding the workflow

**Real LLM Mode**:
```bash
export OPENAI_API_KEY='your-key'
# or
export ANTHROPIC_API_KEY='your-key'
python3 main.py
```

## Key Concepts

1. **@tool decorator**: Defines tools with schemas the LLM understands
2. **ToolNode**: Automatically executes tool calls from AIMessage
3. **Conditional edges**: `should_continue()` routes based on tool calls
4. **State with messages**: Uses `add_messages` reducer for conversation

---

Built for learning LangGraph's agentic patterns.
