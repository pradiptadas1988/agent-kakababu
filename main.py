import os

from typing import List
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from tavily import TavilyClient
from pydantic import BaseModel, Field

load_dotenv()

tavily = TavilyClient()

class Source(BaseModel):
    """Schema for a source used by the agent"""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""

    answer: str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(
        default_factory=list, description="List of sources used to generate the answer"
    )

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
    tools=tools,
    response_format=AgentResponse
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
