from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage
from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from app.tools import (
    search_nepal_knowledge,
    search_personal_knowledge
)


load_dotenv()


# Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)


# Register tools
tools = [
    search_nepal_knowledge,
    search_personal_knowledge
]


# Give Gemini access to tools
llm_with_tools = llm.bind_tools(tools)


# Define the system prompt
SYSTEM_PROMPT = """
You are a helpful knowledge assistant.

Use search_nepal_knowledge for questions about Nepal.

Use search_personal_knowledge for questions
about Sonu's education, experience, skills,
projects, and personal knowledge.

Answer using retrieved information.

If sufficient information is not found,
say that you don't know.

Do not invent facts.
"""


# Define the LLM node
def call_model(state: MessagesState):

    response = llm_with_tools.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT)
        ] + state["messages"]
    )

    return {
        "messages": [response]
    }


# Create the graph builder
builder = StateGraph(MessagesState)


# Register graph nodes
builder.add_node("llm", call_model)

builder.add_node(
    "tools",
    ToolNode(tools)
)


# Connect START to LLM
builder.add_edge(
    START,
    "llm"
)


# Conditional routing
builder.add_conditional_edges(
    "llm",
    tools_condition,
    {
        "tools": "tools",
        END: END
    }
)


# After tool execution, return to LLM
builder.add_edge(
    "tools",
    "llm"
)


# Add memory
checkpointer = InMemorySaver()


# Compile graph
graph = builder.compile(
    checkpointer=checkpointer
)

def run_agent(query: str, thread_id: str = "user-1"):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    response = graph.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": query
                }
            ]
        },
        config=config
    )

    return response["messages"][-1].content


if __name__ == "__main__":

    answer = run_agent(
        "What is the capital city of Nepal?"
    )

    print(answer)