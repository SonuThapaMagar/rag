import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from app.tools import tools
from app.database.mongodb import save_messages
load_dotenv()

llm=ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

system_prompt="""
You are a helpful assistant for a Nepal Q&A system. Answer the question based ONLY on the provided Context. Do not use outside knowledge. If the context does not contain enough information to answer the question just say "I don't know".
1. search_nepal_knowledge:
use this tool for question about Nepal, travel, trekking, culture, history, geography, food and anything specifically related to Nepal.
2. search_personal_knowledge:
use this tool for question about personal knowledge base: name, skills, experience, education. Do not use this for question about Nepal, travel, trekking, culture, history, geography, or anything unrelated to AI.
"""

memory=MemorySaver()

agent=create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    checkpointer=memory
)

thread_id="user_1"
config={
    "configurable":{
        "thread_id": thread_id
    }
}

response = agent.invoke(
    {
        "messages": [
            ("user", "What is the capital city of Nepal?"),
            ("user", "What is its population?"),
            ("user", "What are the top three landmarks to visit there?"),
        ]
    },
    config=config,
)


messages=response["messages"]
save_messages(messages,thread_id)
print(response)
print(response["messages"][-1].content)
