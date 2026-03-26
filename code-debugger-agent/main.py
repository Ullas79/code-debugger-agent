# main.py

import os

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

# Import our custom tools
# CORRECT
from agent_tools import (
    CodeExecutorTool,
    FileReaderTool,
    FileWriterTool,
    PatchTool,
    RenameTool,
)

# Load environment variables from the .env file
load_dotenv()


def create_debugging_agent(file_path: str) -> AgentExecutor:
    """Creates and returns a LangChain agent executor for debugging."""

    # Inside the create_debugging_agent function in main.py

    # 1. Initialize the LLM
    # Resolve the API key from environment and wrap it as SecretStr to satisfy ChatOpenAI's type expectations
    api_key_env = os.getenv("OPENROUTER_API_KEY")
    secret_api_key = SecretStr(api_key_env) if api_key_env is not None else None

    llm = ChatOpenAI(
        model="mistralai/mistral-7b-instruct:free",
        api_key=secret_api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
    )

    # 2. Define the tools
    tools = [
        CodeExecutorTool(),
        FileReaderTool(),
        FileWriterTool(),
        PatchTool(),
        RenameTool(),
    ]

    # 3. Craft the prompt template
    # Inside the create_debugging_agent function in main.py

    # 3. Craft the prompt template
    template = """
    You are an expert Python debugging assistant. Your goal is to find and fix a bug in a Python script.
    Answer the following questions as best you can. You have access to the following tools:

    {tools}

    Use the following format:

    Question: The initial user query about which file to debug.
    Thought: You should always think about what to do.
    Action: The action to take, should be one of [{tool_names}].
    Action Input: The input to the action (e.g., the file path).
    Observation: The result of the action (e.g., an error message or file content).
    ... (this Thought/Action/Action Input/Observation cycle can repeat N times)
    Thought: I have enough information and I am ready to provide the corrected code.
    Final Answer: The complete, corrected Python code block.

    Begin!

    Question: {input}
    Thought:{agent_scratchpad}
    """
    prompt = PromptTemplate.from_template(template)

    # 4. Create the ReAct Agent
    agent = create_react_agent(llm, tools, prompt)

    # 5. Create the Agent Executor to run the agent
    agent_executor = AgentExecutor(
        agent=agent, tools=tools, verbose=True, handle_parsing_errors=True
    )

    return agent_executor
