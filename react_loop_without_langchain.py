from __future__ import annotations
import os
import sys
from math import nan
from typing import (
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


# --Helper function for langsmight tracing


@traceable(name="ollama_chat", run_type="llm")
def ollama_chat_traced(messages: Sequence[Mapping[str, Any] | Message]) -> ChatResponse:
    return ollama.chat(model=MODEL, tools=tools_for_llm, messages=messages)


@traceable(name=r"Langchain Agent Loop")
def run_agent(question: str) -> str:
    tools = [get_product_price, apply_discount]
    tools_dictionary = {tool.__name__: tool for tool in tools}
    # llm = init_chat_model(f"groq:{MODEL}", temperature=0, )
    # llm_with_tools = llm.bind_tools(tools)

    messages = [
        {
            "role": "system",
            "content": """
                You, are a helpful shopping assistant.
                You, have access to a product catalog tool and a discount tool.
                ***STRICT RULES***
                1> Never guess or assume any product price.
                2> Only call apply_discount tool AFTER you have received a price from get_product_price tool. Pass the exact price. (don't pass a made up number)
                3> Never calculate discounts yourself, always use the tool.
                4> If the discount does not specify a user tier then assume there is no discount and don't call any tool.
            """,
        },
        {
            "role": "user",
            "content": question,
        }
    ]

    for iteration in range(MAX_ITERATIONS):
        response = ollama_chat_traced(messages=messages)
        ai_message = response.message

        tool_calls = ai_message.tool_calls

        print(tool_calls)

        if not tool_calls:
            print(f"Done in the {iteration + 1}th iteration.")
            return ai_message.content

        messages.append(ai_message)

        for tool_to_be_called in tool_calls:
            tool_arguments = tool_to_be_called.function.arguments
            tool_name = tool_to_be_called.function.name

            print(f"{tool_name = }, {tool_arguments = }")

            tool_output = tools_dictionary.get(tool_name)(**tool_arguments)
            messages.append(
                {
                    "role": "tool",
                    "content": f"{tool_output!r}",
                }
            )

    print(f"There was some error and the llm did not finish in time.")


def main() -> int:
    output = run_agent(question="What is the price of a laptop after applying a gold discount?")

    print(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
