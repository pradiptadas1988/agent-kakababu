import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from tavily import TavilyClient

load_dotenv()


tavily = TavilyClient()

@tool
def search(query: str) -> str:
    """
    Tool that Search the web for information
    Args:
        query: The query to search for
    Returns:
        The search results
    """
    print(f"Searching the web for {query}")
    return tavily.search(query)

llm = ChatOpenAI(model="gpt-5")
tools = [search]

agent = create_agent(
    model=llm,
    tools=tools
)

def main():
    print("Hello from agent-kakababu!")
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content="whats the weather in Bangalore"
            )
        }
    )
    print(result)


if __name__ == "__main__":
    main()
