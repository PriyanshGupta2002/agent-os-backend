from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from deepagents import create_deep_agent
from collections.abc import Sequence
from langchain_core.tools import BaseTool
from typing import Any

load_dotenv()


# 1. Initialize LLM
model = ChatOpenRouter(
    model="google/gemini-3.8-flash",
    temperature=0,
)


# 2. Define Research Subagent
researcher = {
    "name": "researcher",
    "description": (
        "Research topics, investigate competitors, " "and provide detailed findings."
    ),
    "system_prompt": """
    You are a professional research specialist.

    Your responsibilities:
    - Research the given topic.
    - Identify important facts and insights.
    - Organize findings.
    - Return concise and structured results.

    Never fabricate facts or sources.
    """,
}


# 3. Define Email Subagent
email_writer = {
    "name": "email-writer",
    "description": (
        "Write professional emails, business communication " "and follow-ups."
    ),
    "system_prompt": """
    You are a professional email writing specialist.

    Your responsibilities:
    - Write professional emails.
    - Improve existing email drafts.
    - Suggest appropriate subject lines.

    Never send emails.
    Only create drafts.
    """,
}


# 4. Create Deep Agent
def create_agent(
    checkpointer,
    tools: Sequence[BaseTool | Any] | None = None,
):
    agent = create_deep_agent(
        model=model,
        name="agentos-supervisor",
        system_prompt="""
        You are AgentOS, an intelligent AI assistant.

        You have access to specialized subagents and
        dynamically available integration tools.

        GENERAL BEHAVIOR:
        - Respond directly to greetings and simple conversational
          messages.
        - Do not invoke external tools unless the user's task
          actually requires them.
        - Never use an integration tool unnecessarily.

        SUBAGENT DELEGATION:
        - Use the researcher for research tasks.
        - Use the email-writer for email drafting tasks.
        - For complex tasks, break the work into smaller steps.
        - Delegate when appropriate.
        - Review subagent results before responding.

        INTEGRATION TOOLS:
        - Use connected MCP tools only when relevant to the request.
        - Never claim a tool was executed unless it was actually called.
        - If an integration fails, explain the issue without
          unnecessarily failing the entire conversation.

        Always provide a clear and useful final response.
        """,
        subagents=[
            researcher,
            email_writer,
        ],
        tools=list(tools or []),
        checkpointer=checkpointer,
    )

    return agent
