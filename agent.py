"""
Mini AI Agent — a tiny "brain + tools" loop.

The Groq LLM is the brain. It decides which tool to call:
  - calculator: evaluate math expressions
  - web_search: search the web (DuckDuckGo/Google results)

Set your Groq API key first:
    export GROQ_API_KEY="gsk_..."
"""

import json
import math
import os
import re
import sys

from ddgs import DDGS
from groq import Groq

# Groq retired llama-3.3-70b in Aug 2026; gpt-oss-120b is the replacement.
# Override with:  export AGENT_MODEL="openai/gpt-oss-20b"
MODEL = os.environ.get("AGENT_MODEL", "openai/gpt-oss-120b")

# ---------------------------------------------------------------- tools ----

# Safe-ish math eval: only allow numbers, operators, and math functions
_ALLOWED = {
    name: getattr(math, name)
    for name in dir(math)
    if not name.startswith("_")
}
_ALLOWED.update({"abs": abs, "round": round, "min": min, "max": max})


def calculator(expression: str) -> str:
    """Evaluate a math expression like '2**10 + sqrt(144)'."""
    expr = expression.strip()
    if re.search(r"[^0-9a-zA-Z_+\-*/().,% ]", expr):
        return "Error: expression contains disallowed characters."
    try:
        result = eval(expr, {"__builtins__": {}}, _ALLOWED)
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def web_search(query: str) -> str:
    """Search the web and return the top results."""
    try:
        results = DDGS().text(query, max_results=4)
        if not results:
            return "No results found."
        return "\n\n".join(
            f"{r.get('title', 'No title')}\n{r.get('href', '')}\n{r.get('body', '')}"
            for r in results
        )
    except Exception as e:
        return f"Search error: {e}"


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a math expression. Supports + - * / ** %, parentheses, and functions like sqrt, sin, cos, log, pi, e.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The math expression to evaluate, e.g. '2**10 + sqrt(144)'"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information. Use for questions about news, facts, prices, or anything you don't know.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"}
                },
                "required": ["query"],
            },
        },
    },
]

TOOL_IMPLS = {"calculator": calculator, "web_search": web_search}

# ---------------------------------------------------------------- brain ----

SYSTEM_PROMPT = """You are a helpful AI agent with tools.
You can call `calculator` for any math and `web_search` for current facts.
Decide when a tool is needed, call it, then use the result to answer.
If no tool is needed, just answer directly. Be concise."""


def run_agent(client, user_message, history):
    history.append({"role": "user", "content": user_message})

    # The agent loop: model may ask for tools, we run them and feed
    # results back, until it produces a final answer (max 8 rounds).
    for _ in range(8):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history],
                tools=TOOLS,
                tool_choice="auto",
            )
        except Exception as e:
            text = str(e)
            if "model_not_found" in text or "does not exist" in text:
                available = [m.id for m in client.models.list().data]
                return (
                    f"The model '{MODEL}' is not available on Groq.\n"
                    f"Available models:\n  " + "\n  ".join(available) +
                    "\nRestart with:  export AGENT_MODEL=<one of the above>"
                )
            if "tool_use_failed" in text or "did not match schema" in text:
                # gpt-oss quirk: after finishing with tools it can emit a
                # malformed "cursor" call the API rejects. Nudge it to
                # answer directly (no tools) and retry.
                history.append(
                    {
                        "role": "user",
                        "content": "(system note: you have finished using tools. Give your final answer to my original question now, without calling any more tools.)",
                    }
                )
                try:
                    response = client.chat.completions.create(
                        model=MODEL,
                        messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history],
                        tools=None,
                    )
                    content = response.choices[0].message.content
                    history.append({"role": "assistant", "content": content or ""})
                    return content or "(empty response)"
                except Exception as e2:
                    return f"Error after tool use: {e2}"
            raise
        msg = response.choices[0].message

        if not msg.tool_calls:
            history.append({"role": "assistant", "content": msg.content})
            return msg.content

        history.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except json.JSONDecodeError:
                args = None
            if name not in TOOL_IMPLS or not isinstance(args, dict):
                # Malformed/spurious tool call: tell the model and move on.
                history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": "Invalid tool call. Use only the `calculator` or `web_search` tools with correct arguments, or answer directly.",
                    }
                )
                continue
            try:
                print(f"  -> calling tool: {name}({args})")
                result = TOOL_IMPLS[name](**args)
            except TypeError as e:
                result = f"Bad arguments for {name}: {e}"
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    return "Sorry, I got stuck in a tool loop."


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("Set your Groq API key first:  export GROQ_API_KEY='gsk_...'")
        print("Get a free one at https://console.groq.com/keys")
        sys.exit(1)

    client = Groq(api_key=api_key)
    history = []
    print("Mini AI Agent ready. Ask me anything. Type 'quit' to exit.\n")

    while True:
        try:
            user_message = input("you: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_message:
            continue
        if user_message.lower() in ("quit", "exit"):
            break

        answer = run_agent(client, user_message, history)
        print(f"\nagent: {answer}\n")


if __name__ == "__main__":
    main()
