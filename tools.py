"""
tools.py - Search Tools for ScoutAgent
=======================================

This module defines tools using LangGraph's @tool decorator.
Tools are annotated with proper types and docstrings so the
LLM can understand when and how to use them.
"""

import os
from langchain_core.tools import tool

# Path to our local knowledge base
DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")


@tool
def local_search(query: str) -> str:
    """
    Search through local company documents in the knowledge base.

    Use this tool when the user asks about:
    - ScoutAgent company information
    - Product features and pricing
    - Team members and leadership
    - Any internal company data

    Args:
        query: The search query to find relevant documents

    Returns:
        Matching content from local documents
    """
    results = []
    query_lower = query.lower()
    # Use more meaningful words (skip very short ones)
    query_words = [w for w in query_lower.split() if len(w) > 2]

    if not query_words:
        query_words = query_lower.split()

    for filename in os.listdir(DOCS_DIR):
        if filename.endswith(".txt"):
            filepath = os.path.join(DOCS_DIR, filename)

            with open(filepath, "r") as f:
                content = f.read()

            content_lower = content.lower()
            if any(word in content_lower for word in query_words):
                snippet = content[:500] + "..." if len(content) > 500 else content
                results.append(f"[{filename}]\n{snippet}")

    if results:
        return "\n\n---\n\n".join(results)
    return "No matching documents found in the local knowledge base."


@tool
def web_search(query: str) -> str:
    """
    Search the web for external information.

    Use this tool when the user asks about:
    - Industry trends and market information
    - General knowledge not in company documents
    - Competitor information
    - News and current events

    Args:
        query: The search query for web search

    Returns:
        Relevant web search results
    """
    query_lower = query.lower()

    # Fake web results for demonstration
    fake_results = {
        "ai": "AI Market Report 2024: The artificial intelligence market is projected to reach $500B by 2025. Key growth areas include generative AI, autonomous systems, and enterprise search solutions.",
        "search": "Enterprise Search Trends: Companies are rapidly adopting AI-powered search. Market leaders include Elastic, Algolia, and emerging startups. Average pricing ranges from $200-$1000/month.",
        "startup": "Startup Funding News: AI startups raised $50B+ in 2023. Top sectors: healthcare AI, enterprise software, and autonomous vehicles.",
        "pricing": "SaaS Pricing Guide: Enterprise software typically uses per-seat, per-document, or flat-fee models. Average enterprise tools cost $200-$1000/month.",
        "market": "Tech Market Analysis: Enterprise software market growing 12% annually. AI-powered tools seeing 3x faster adoption than traditional solutions."
    }

    results = []
    for keyword, content in fake_results.items():
        if keyword in query_lower:
            results.append(content)

    if results:
        return "\n\n".join(results)
    return f"Web search for '{query}': No specific results found. Try refining your search terms."


# List of all tools for easy import
all_tools = [local_search, web_search]


if __name__ == "__main__":
    # Test the tools
    print("Testing local_search:")
    print(local_search.invoke({"query": "CEO founder"}))
    print("\nTesting web_search:")
    print(web_search.invoke({"query": "AI startup market"}))
