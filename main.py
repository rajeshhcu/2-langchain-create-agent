from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from typing import Any
from pydantic import BaseModel, Field

class StockPrices(BaseModel):
    current_price: float = Field(description="Current price of the stock")
    future_price: float = Field(description="Future price of the stock")

class PercentIncrease(StockPrices):
    percent_increase: float = Field(description="Percentage increase in stock price")

tavily_search = TavilySearch(search_kwargs={"k": 1}) # Searches in only 1 website

@tool
def percentage_increase(current_price: float, future_price: float):
    """Calculates stock price increase in percentage.

    :param current_price: Current price of the stock.
    :param future_price: Future price of the stock.
    :return: float
    """
    return (future_price - current_price)*100/current_price


def main(query: str):
    agent = create_agent(model="gpt-4o-mini",
                         tools=[tavily_search, percentage_increase],
                         response_format=PercentIncrease)
    agent_input: Any = {"messages": [HumanMessage(content=query)]}
    response = agent.invoke(agent_input)
    response_message = response["messages"][-1]
    print(response_message.content)

if __name__ == "__main__":
    main("What is the current and projected future value of Nvidia's share price according to J.P. Morgan, and what is the projected percentage increase?")
