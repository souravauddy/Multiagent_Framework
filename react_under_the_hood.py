from __future__ import annotations

import os
import pprint 
from typing import (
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
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents.middleware import ToolCallLimitMiddleware, ModelRetryMiddleware


def main() -> int:

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
