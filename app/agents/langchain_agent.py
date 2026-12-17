import os

from dotenv import load_dotenv

from langchain.agents import create_agent

from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.checkpoint.memory import InMemorySaver

from app.tools import (
    search_nepal_knowledge,
    search_personal_knowledge
)

load_dotenv()


# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0
)


# Register tools
tools = [
    search_nepal_knowledge,
    search_personal_knowledge
]


# Define the agent's behavior
system_prompt = """
You are a helpful knowledge assistant.

You have access to two knowledge bases.

1. Nepal Knowledge:
Use search_nepal_knowledge for questions about
Nepal, geography, tourism, culture, trekking,
history, landmarks, and food.

2. Personal Knowledge:
Use search_personal_knowledge for questions
about Sonu's education, experience, projects,
skills, and career.

Rules:

- Use the appropriate knowledge tool for factual
  questions about these knowledge bases.
- Answer using information returned by the tools.
- Do not invent facts about Nepal or Sonu.
- If the retrieved information is insufficient,
  say that you don't know.
- You may use conversational context to understand
  follow-up questions, but do not treat previous
  unsupported answers as verified facts.
- Keep answers clear and concise.
"""


# Create short-term memory
checkpointer = InMemorySaver()


# Create LangChain Agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    checkpointer=checkpointer
)