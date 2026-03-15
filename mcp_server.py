"""
MCP Server that exposes the AWS Agent as a tool for Claude Desktop / Claude Code.
"""

from mcp.server.fastmcp import FastMCP
from langchain_core.messages import HumanMessage
from aws_agent import graph

mcp = FastMCP("aws-agent")


@mcp.tool()
def ask_aws(question: str) -> str:
    """Ask a question about your AWS account and resources.

    This tool queries your AWS account using read-only CLI commands
    and searches AWS documentation to answer your question.

    Examples:
      - "What EC2 instances do I have running?"
      - "List my S3 buckets"
      - "What IAM roles exist in my account?"
      - "Describe my Lambda functions"
    """
    response = graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        {"configurable": {"thread_id": "mcp-session"}},
    )
    return response["messages"][-1].content


if __name__ == "__main__":
    mcp.run()
