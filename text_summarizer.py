from __future__ import annotations
import os
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain.agents.middleware import ToolCallLimitMiddleware, ModelRetryMiddleware
import groq
from pydantic import BaseModel, Field
from langchain.tools import tool
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from google import genai
from langchain_tavily import TavilySearch
import pprint


load_dotenv()


class AgentSources(BaseModel):
    """Scheme for a source used by the agent.
    """

    url: str = Field(..., description="The URL of the source.")


class AgentResponse(BaseModel):
    """Scheme for the response returned by the agent.
    """

    answer: str = Field(..., description="The answer to the query.")
    sources: list[AgentSources] = Field(default_factory=list, description="A list of sources used to generate the answer.")


_tavily = TavilySearch(
    max_results=3,              # default is 5; fewer results = fewer tokens
    search_depth="basic",
    include_raw_content=False,  # never pull full page text
    include_answer=True,        # Tavily's own short answer, very cheap
)


@tool
def web_search(query: str) -> str:
    """Search the web for current information. Returns a short answer and a few trimmed results with URLs."""
    data = _tavily.invoke({"query": query})
    if isinstance(data, str):
        return data[:MAX_TOOL_CHARS]
    parts = []
    if data.get("answer"):
        parts.append(f"Answer: {data['answer']}")
    for r in data.get("results", []):
        parts.append(f"- {r.get('title', '')} ({r.get('url', '')}): {r.get('content', '')[:MAX_SNIPPET_CHARS]}")
    return "\n".join(parts)[:MAX_TOOL_CHARS]


MAX_SNIPPET_CHARS = 500   # ~125 tokens per result
MAX_TOOL_CHARS = 2500     # ~600 tokens for the whole tool result


def main() -> int:
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        api_key=os.environ.get("GROQ_API_KEY"),
        temperature=0.2,  # lower = fewer made-up tool names
        max_tokens=1024,  # Groq counts reserved output tokens toward the limit too
    )

    # For the text summarization task, we can define a system message that instructs the model to summarize the given text. The human message will contain the text that needs to be summarized.̉

    # messages = [
    #     SystemMessage(content="You are a text summarizer. You will be given a text and you will summarize it in a concise manner."),
    #     HumanMessage(content="Summarize the following text: 'The quick brown fox jumps over the lazy dog. The dog was not amused by the fox's antics and decided to take a nap instead. Foxes are also called Vulpes, and they are known for their cunning nature. Dogs, on the other hand, are loyal companions and have been domesticated for thousands of years. In this story, the fox's playful behavior contrasts with the dog's calm demeanor, highlighting the differences between these two animals. In conclusion, the fox and the dog represent two different aspects of the animal kingdom, with the fox embodying cleverness and mischief, while the dog symbolizes loyalty and tranquility.'")
    # ]

    messages = [
        SystemMessage(content="Answer concisely. Use web_search at most once or twice, then give the final answer by calling the AgentResponse tool."),
        HumanMessage(content="What is the weather in kolkata?"),
    ]

    agent = create_agent(
        model=llm,
        tools=[web_search],
        response_format=ToolStrategy(AgentResponse),
        # Every extra search re-sends the whole growing history, so cap it.
        middleware=[
            ToolCallLimitMiddleware(tool_name="web_search", run_limit=2),
            # gpt-oss sometimes calls the answer tool by a wrong name (e.g. 'agent_output'),
            # which Groq rejects with a 400. Retrying the call usually fixes it.
            ModelRetryMiddleware(
                max_retries=3,
                retry_on=lambda e: isinstance(e, groq.BadRequestError) and "tool_use_failed" in str(e),
                on_failure="error",
            ),
        ],
    )

    result = agent.invoke({
        "messages": messages
    })

    response: AgentResponse = result["structured_response"]

    pprint.pprint(response)
    print("=" * 80)
    print(response.answer)
    print("=" * 80)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
