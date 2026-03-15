"""
AWS Agent - Talk to your AWS account using natural language.

Architecture:
- User asks a question about AWS resources
- LLM generates tool calls for AWS docs search + read-only AWS CLI commands
- Both run in parallel via ToolNode
- Results are synthesized into a final answer
"""

import subprocess
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, StateGraph, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_tavily import TavilySearch

load_dotenv()

llm = ChatOpenAI(model="gpt-4o-2024-08-06", temperature=0)

# ---------------------------------------------------------------------------
# Read-only AWS CLI safeguard
# ---------------------------------------------------------------------------

ALLOWED_PREFIXES = [
    "describe", "list", "get", "show",
]

BLOCKED_PREFIXES = [
    "create", "delete", "update", "put", "remove", "terminate",
    "modify", "start", "stop", "reboot", "run", "invoke",
    "attach", "detach", "deregister", "register", "enable", "disable",
]


def _is_safe_command(command: str) -> bool:
    """Check that an AWS CLI command is read-only."""
    parts = command.strip().split()
    if not parts or parts[0] != "aws":
        return False
    if len(parts) < 3:
        return False
    action = parts[2]
    if any(action.startswith(b) for b in BLOCKED_PREFIXES):
        return False
    if any(action.startswith(a) for a in ALLOWED_PREFIXES):
        return True
    return False


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def aws_cli(command: str) -> str:
    """Run a READ-ONLY AWS CLI command and return its output.

    The command must start with 'aws' and use only read operations
    like describe, list, get, show. Mutating operations are blocked.

    Examples:
      - aws ec2 describe-instances --region us-east-1
      - aws s3 ls
      - aws iam list-roles
      - aws lambda list-functions
    """
    if not _is_safe_command(command):
        return (
            f"BLOCKED: '{command}' is not a safe read-only command. "
            "Only describe/list/get/show operations are allowed."
        )
    try:
        result = subprocess.run(
            command.split(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        output = result.stdout or result.stderr
        if len(output) > 8000:
            output = output[:8000] + "\n... [truncated]"
        return output if output else "Command returned no output."
    except subprocess.TimeoutExpired:
        return "Command timed out after 30 seconds."
    except Exception as e:
        return f"Error running command: {e}"


tavily_search = TavilySearch(
    max_results=3,
    topic="general",
    include_domains=["docs.aws.amazon.com", "repost.aws"],
)


@tool
def search_aws_docs(query: str) -> str:
    """Search AWS documentation for information about AWS services, APIs, and best practices.

    Use this when you need to look up how a service works, what parameters
    are available, or general AWS knowledge.
    """
    try:
        results = tavily_search.invoke(query)
        if isinstance(results, list):
            formatted = "\n\n---\n\n".join(
                f'<Document href="{r.get("url", "")}">\n{r.get("content", "")}\n</Document>'
                for r in results
            )
            return formatted if formatted.strip() else "No results found."
        return str(results)
    except Exception as e:
        return f"Doc search failed: {e}. Answer using your own AWS knowledge."


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

tools = [aws_cli, search_aws_docs]
tool_node = ToolNode(tools)
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are an AWS expert assistant. Users will ask you questions about their AWS account and resources.

You have two tools available:
1. **aws_cli** — Run read-only AWS CLI commands (describe, list, get, show only).
2. **search_aws_docs** — Search AWS documentation for reference info.

When a user asks a question:
- Use BOTH tools in parallel when useful: search docs for context AND query their account for real data.
- Always prefer real data from aws_cli over general knowledge.
- If a command fails, try alternative commands or regions.
- Format your responses clearly with relevant details.
- Never run mutating commands — you can only read.

Be concise but thorough. Include resource IDs, names, and relevant metadata in your answers."""


def call_model(state: MessagesState):
    """Send messages to the LLM with tools bound."""
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
    """If the last message has tool calls, route to tools. Otherwise end."""
    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return "__end__"


builder = StateGraph(MessagesState)
builder.add_node("agent", call_model)
builder.add_node("tools", tool_node)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", should_continue)
builder.add_edge("tools", "agent")

memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main():
    """Simple REPL to chat with the AWS agent."""
    print("AWS Agent — Ask questions about your AWS account (type 'quit' to exit)\n")
    thread = {"configurable": {"thread_id": "1"}}

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye!")
            break

        for event in graph.stream(
            {"messages": [HumanMessage(content=user_input)]},
            thread,
            stream_mode="values",
        ):
            last = event["messages"][-1]
            if isinstance(last, AIMessage) and last.content and not last.tool_calls:
                print(f"\nAgent: {last.content}\n")


if __name__ == "__main__":
    main()
