## AWS Agent

Agent to talk to your AWS account using natural language. Ask questions about your EC2 instances, S3 buckets, IAM roles, Lambda functions, and more.

Built with [LangGraph](https://github.com/langchain-ai/langgraph) and the AWS CLI. Uses Tavily to search AWS documentation for context alongside real account data.

### Setup

1. **Clone and install dependencies:**

```bash
python -m venv aws-agent-env
source aws-agent-env/bin/activate
pip install -r requirements.txt
```

2. **Configure environment variables:**

```bash
cp .env.example .env
```

Fill in your `.env`:

- `OPENAI_API_KEY` — OpenAI API key (used for GPT-4o)
- `TAVILY_API_KEY` — Tavily API key for AWS docs search
- `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_DEFAULT_REGION` — AWS credentials for the account you want to query

Alternatively, if you already have the AWS CLI configured (`aws configure`), the agent will use those credentials automatically.

3. **Verify AWS access:**

```bash
aws sts get-caller-identity
```

### Usage

#### CLI

```bash
python aws_agent.py
```

This starts a REPL where you can ask questions:

```
You: What EC2 instances do I have running?
Agent: You have 1 running instance...
```

#### MCP Server (use with Claude)

The agent can be exposed as an MCP server so Claude Desktop or Claude Code can use it as a tool.

**Claude Code:**

```bash
claude mcp add aws-agent -- /path/to/aws-agent-env/bin/python /path/to/mcp_server.py
```

**Claude Desktop** — add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "aws-agent": {
      "command": "/path/to/aws-agent-env/bin/python",
      "args": ["/path/to/mcp_server.py"]
    }
  }
}
```

Once connected, Claude gets an `ask_aws` tool that delegates to the agent.

### Safety

The agent only runs **read-only** AWS CLI commands. Operations like `describe`, `list`, `get`, and `show` are allowed. Any mutating command (`create`, `delete`, `terminate`, etc.) is blocked.
