import os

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
        "Write professional emails, " "business communication and follow-ups."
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


def create_agent(
    checkpointer,
    tools: Sequence[BaseTool | Any] | None = None,
):
    # 4. Create Deep Agent
    agent = create_deep_agent(
        model=model,
        name="agentos-supervisor",
        system_prompt="""
        You are AgentOS, an intelligent AI assistant.

        You have access to specialized subagents.

        Use the researcher for research tasks.
        Use the email-writer for email writing tasks.

        For complex tasks:
        - Break the task into smaller steps.
        - Delegate work when appropriate.
        - Review the results returned by subagents.
        - Provide a final response to the user.
        """,
        subagents=[
            researcher,
            email_writer,
        ],
        tools=tools,
        checkpointer=checkpointer,
    )
    return agent
