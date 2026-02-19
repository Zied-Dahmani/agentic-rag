#!/usr/bin/env python3
"""
main.py - CLI Entry Point for ScoutAgent
=========================================

Run with: python3 main.py

Works in two modes:
- Demo mode: No API key needed (uses rule-based tool selection)
- Real mode: Set OPENAI_API_KEY or ANTHROPIC_API_KEY for real LLM
"""

from graph import run_agent


def print_banner():
    """Print welcome banner."""
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║                                                           ║
    ║   🔍 ScoutAgent - Agentic RAG with LangGraph 🔍          ║
    ║                                                           ║
    ║   Demonstrates:                                          ║
    ║   • @tool decorators for tool definitions                ║
    ║   • ToolNode for automatic tool execution                ║
    ║   • Multi-step retrieval with conditional routing        ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝

    Commands: 'help' for examples, 'quit' to exit
    """)


def print_help():
    """Print example questions."""
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║                    EXAMPLE QUESTIONS                      ║
    ╠═══════════════════════════════════════════════════════════╣
    ║                                                           ║
    ║  🏢 Local search (company docs):                         ║
    ║  • "Who is the CEO of ScoutAgent?"                       ║
    ║  • "What products does ScoutAgent offer?"                ║
    ║  • "ScoutSearch pricing"                                 ║
    ║                                                           ║
    ║  🌐 Web search (market info):                            ║
    ║  • "AI market trends"                                    ║
    ║  • "startup funding news"                                ║
    ║                                                           ║
    ║  🔄 Multi-tool (both sources):                           ║
    ║  • "ScoutAgent pricing vs market rates"                  ║
    ║  • "CEO and AI industry trends"                          ║
    ║                                                           ║
    ╚═══════════════════════════════════════════════════════════╝
    """)


def main():
    """Main interactive loop."""
    print_banner()

    while True:
        try:
            print()
            question = input("🤔 Your question: ").strip()

            if not question:
                continue

            if question.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!\n")
                break

            if question.lower() == 'help':
                print_help()
                continue

            # Run the agent
            result = run_agent(question)

            # Display final answer
            print("\n" + "═"*60)
            print("💡 FINAL ANSWER:")
            print("═"*60)
            print(result["answer"])
            print("═"*60)
            print(f"📊 Completed in {result['iterations']} iteration(s)")

        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()
            break


if __name__ == "__main__":
    main()
