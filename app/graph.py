import os
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph,MessagesState,START,END
from langgraph.prebuilt import ToolNode,tools_condition
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

llm=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature=0)

@tool
def add(a:int,b:int)->int:
    """Add two integers together"""
    return a+b

@tool
def multiply(a:int,b:int)->int:
    """Multiply two integers together"""
    return a *b

class State(MessagesState):
    route:str

def show(label,messages):
    print(f"\n{'='*60}n{label}\n{'='*60}")

    for m in messages:
        print(f"[{m.type}]{m.content!r}")
        if getattr(m,"tool_calls",None):
            print(f"tool_calls ->{m.tool_calls}")

class RouteDecision(BaseModel):
    route:Literal["addition","multiplication"]

router_llm=llm.with_structured_output(RouteDecision)

def router(state:State):
    decision=router_llm.invoke([
        SystemMessage(content=(
            "Classify the user's latest request.Answer 'addition if it asks to add/sum numbers or 'multiplication if it asks to multiplu/product numbers"
        )),
        state["messages"][-1],
    ])
    print(f"\n[router] decided route={decision.route}")
    return {"route":decision.route}

def select_node(state:State)->Literal["addition_agent","multiplication_agent"]:
    return "addition_agent" if state["route"]=="addition" else "multiplication_agent"

add_llm=llm.bind_tools([add])
def addition_agent(state:State):
    show("addition_agent INPUT (messages it receives)", state["messages"])
    response=add_llm.invoke(state["messages"])
    show("addition_agent OUTPUT",[response])
    return {"messages":[response]}

addition_tools=ToolNode([add])

mul_llm=llm.bind_tools([multiply])
def multiplication_agent(state:State):
    show("multiplication_agent INPUT (messages it receives)", state["messages"])
    response=mul_llm.invoke(state["messages"])
    show("multiplication_agent OUTPUT", [response])
    return {"messages":[response]}

multiply_tools=ToolNode([multiply])

builder=StateGraph(State)
builder.add_node("router",router)
builder.add_node("addition_agent",addition_agent)
builder.add_node("addition_tools",addition_tools)
builder.add_node("multiplication_agent",multiplication_agent)
builder.add_node("multiplication_tools",multiply_tools)

builder.add_edge(START,"router")
builder.add_conditional_edges("router",select_node)
builder.add_conditional_edges("addition_agent",tools_condition,{"tools":"addition_tools",END:END})
builder.add_edge("addition_tools","addition_agent")

builder.add_conditional_edges(
"multiplication_agent",tools_condition,
{"tools":"multiplication_tools",END:END}
)
builder.add_edge("multiplication_tools","multiplication_agent")

graph=builder.compile(checkpointer=InMemorySaver())

print(graph.get_graph().draw_ascii())

def run(query: str, thread_id: str = "user-1"):
    config = {"configurable": {"thread_id": thread_id}}
    print(f"\n\n### USER QUERY ###")

    for chunk in graph.stream(
        {"messages": [{"role": "user", "content": query}]},
        config,
        stream_mode="updates",
    ):
        for node_name, update in chunk.items():
            print(f"\n---NODE FINISHED---: {node_name}")
            print(
                f"state update: {{k: ('<messages>' if k == 'messages' else v) for k, v in update.items()}}"
            )

    final = graph.get_state(config)
    print("\n" + "#" * 60)
    print("FINAL STATE")
    print("#" * 60)
    print("route:", final.values["route"])
    print("next:", final.next)
    show("all messages in final state", final.values["messages"])


run("What is 15 plus 27?")
