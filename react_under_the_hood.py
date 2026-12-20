from __future__ import annotations

import os
import json
import pprint
from math import nan
from typing import (
    TypedDict,
    overload,
    Final,
    Self,
    Any,
)

from dotenv import load_dotenv
from langchain.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from langchain.agents.middleware import ToolCallLimitMiddleware, ModelRetryMiddleware
from langchain.chat_models import init_chat_model
from langsmith import traceable


load_dotenv()

MAX_ITERATIONS: Final[int] = 10
MODEL: Final[str] = r"openai/gpt-oss-120b"


# --- Langchain tools ---


@tool
def get_product_price(product: str) -> float:
    """Look up the price of a particular product given as input in the function in the catalog, which is available.

    Args:
        product (str): product whose price has to be determined from the catalog.

    Returns:
        float: price of the product that is present in the catalog.
    """

    return {
        "laptop": 120.25,
        "mobile": 25.59,
        "television": 250.29
    }.get(product, nan)


@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: gold, silver, bronze.

    Args:
        price (float): price of the item on which the discount has to be applied.
        discount_tier (str): discount tier.

    Returns:
        float: discounted price of the item, based on the tier that is selected.
    """

    discounts = {
        "bronze": 5,
        "silver": 10,
        "gold": 15,
    }

    return round((1 - discounts.get(discount_tier) / 100) * price, 4)


@traceable(name=r"Langchain Agent Loop")
def run_agent(question: str) -> str:
    tools = [get_product_price, apply_discount]
    tools_dictionary = {tool.name: tool for tool in tools}
    llm = init_chat_model(f"groq:{MODEL}", temperature=0, )
    llm_with_tools = llm.bind_tools(tools)

    messages = [
        SystemMessage(content="""
            You, are a helpful shopping assistant.
            You, have access to a product catalog tool and a discount tool.
            ***STRICT RULES***
            1> Never guess or assume any product price.
            2> Only call apply_discount tool AFTER you have received a price from get_product_price tool. Pass the exact price. (don't pass a made up number)
            3> Never calculate discounts yourself, always use the tool.
            4> If the discount does not specify a user tier then assume there is no discount and don't call any tool.
        """),
        HumanMessage(content=question)
    ]

    for iteration in range(MAX_ITERATIONS):
        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        if not tool_calls:
            print(f"Done in the {iteration + 1}th iteration.")
            return ai_message.content

        messages.append(ai_message)

        for tool_to_be_called in tool_calls:
            tool_arguments = tool_to_be_called.get("args")
            tool_name = tool_to_be_called.get("name")

            tool_output = tools_dictionary.get(tool_name).invoke(input=tool_arguments)
            messages.append(
                ToolMessage(
                    content=f"{tool_output!r}",
                    tool_call_id=tool_to_be_called.get("id"),
                )
            )

    print(f"There was some error and the llm did not finish in time.")


def main() -> int:
    agent_output = run_agent("What is the price of a laptop after applying a gold discount.")

    print(agent_output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
