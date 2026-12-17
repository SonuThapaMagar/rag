from langchain_core.tools import tool
from dotenv import load_dotenv
from langchain.agents import create_agent

load_dotenv()

#add
@tool
def add(a:float,b:float)->float:
    """Add two numbers and return their sum."""
    return a+b

#subtract
@tool
def subtract(a:float,b:float)->float:
    """Subtract the second number from the first number."""
    return a-b

#multiply
@tool
def multiply(a:float,b:float)->float:
    """Multiply two numbers and return their product."""
    return a*b

tools=[add,subtract,multiply]

agent=create_agent(
    model="google_genai:gemini-3.5-flash-lite",
    tools=tools,
    system_prompt="You are a helpful assistant that can perform basic arithmetic operations.",
)

while True:
    question = input("\nYou: ")

    if question.lower() == "exit":
        print("AI: Goodbye!")
        break
        
    result=agent.invoke(
        {
            "messages":[
                {
                    "role":"user",
                    "content":question  
                }
            ]
        }
    )
    print(result["messages"][-1].content_blocks)