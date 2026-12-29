from __future__ import annotations
import os
import re
import json
import inspect
from math import nan
from typing import (
    Callable,
    Sequence,
    Mapping,
    Final,
    Self,
    Any,
)

import ollama
from langsmith import traceable
from dotenv import load_dotenv
from ollama import (
    ChatResponse,
    Message
)


load_dotenv()

MAX_ITERATIONS: Final[int] = 10
MODEL: Final[str] = r"gemma4:12b"


tools_for_llm = [
    {
        "type": "function",
        "function": {
            "name": "get_product_price",
            "description": "Look up the price of a particular product given as input in the function in the catalog, which is available.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {
                        "type": "string",
                        "description": "The product name, e.g. 'laptop', 'headphones', 'keyboard'",
                    }
                },
                "required": ["product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_discount",
            "description": "Apply a discount tier to a price and return the final price. Available tiers: gold, silver, bronze.",
            "parameters": {
                "type": "object",
                "properties": {
                    "price": {
                        "type": "number",
                        "description": "The price of the item on which the discount has to be applied.",
                    },
                    "discount_tier": {
                        "type": "string",
                        "enum": ["gold", "silver", "bronze"],
                        "description": "The discount tier to apply: 'gold' (15%), 'silver' (10%) or 'bronze' (5%).",
                    },
                },
                "required": ["price", "discount_tier"],
            },
        },
    },
]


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
    }.get(product, 0)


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


def get_tool_descriptions(tools_dictionary: Mapping[Callable[..., Any], Any]) -> str:
    tool_descritions = []

    for tool_name, tool in tools_dictionary.items():
        original_function = getattr(tool, "__wrapped__", tool)
        signature = inspect.signature(original_function)
        docstring = inspect.getdoc(original_function)
        tool_descritions.append(f"{tool_name}{signature} - {docstring}")

    return "\n\n".join(tool_descritions)


tools = [get_product_price, apply_discount]
tools_dictionary = {tool.__name__: tool for tool in tools}



react_prompt = f"""
You, are a helpful shopping assistant.
You, have access to a product catalog tool and a discount tool.
***STRICT RULES***
1> Never guess or assume any product price.
2> Only call apply_discount tool AFTER you have received a price from get_product_price tool. Pass the exact price. (don't pass a made up number)
3> Never calculate discounts yourself, always use the tool.
4> If the discount does not specify a user tier then assume there is no discount and don't call any tool.

Answer the following questions as best you can. You have access to the following tools:

{get_tool_descriptions()}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{"".join(tool.__name__ for tool in tools)}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {{}}
Thought
"""


@traceable(name="ollama_chat", run_type="llm")
def ollama_chat_traced(model: str, messages: Sequence[Mapping[str, Any] | Message], configurations: Mapping[str, Any]) -> ChatResponse:
    return ollama.chat(model=model, messages=messages, options=configurations)


@traceable(name=r"Langchain Agent Loop")
def run_agent(question: str) -> str:
    prompt = react_prompt.format(question)
    scratchpad = ""

    for iteration in range(MAX_ITERATIONS):
        full_prompt = prompt + scratchpad

        response = ollama_chat_traced(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": full_prompt,
            }],
            options={
                "stop": ["\nObservation"],
                "temperature": 0,
            }
        )

        output = response.message.content

        print(output)

    print(f"There was some error and the llm did not finish in time.")


def main() -> int:
    tool_description = get_tool_descriptions(tools_dictionary)
    print(tool_description)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
