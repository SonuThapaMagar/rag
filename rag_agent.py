import urllib.error
import urllib.request
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()

SYSTEM_PROMPT = """You are a literary data assistant."""

@tool
def fetch_text_from_url(url: str) -> str:
    """Fetch the document from a URL.

    Args:
        url: The full URL of the web page or document to fetch
    """
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except urllib.error.URLError as e:
        return f"Fetch failed: {e}"
    text = raw.decode("utf-8", errors="replace")
    return text


agent = create_agent(
    model="google_genai:gemini-3.5-flash-lite",
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Fetch and summarize https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
            }
        ]
    }
)
print(result["messages"][-1].content_blocks)


# def get_weather(city: str) -> str:
#     """Get weather for a given city."""
#     return f"It's always sunny in {city}!"

# agent = create_agent(
#     model="google_genai:gemini-2.5-flash-lite",
#     tools=[get_weather],
#     system_prompt="You are a helpful assistant",
# )

# result = agent.invoke(
#     {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
# )
# print(result["messages"][-1].content_blocks)


