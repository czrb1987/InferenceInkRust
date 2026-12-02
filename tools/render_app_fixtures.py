"""Reference renderings of the app's chat requests, for tests/app_api.rs.

Each case is a request body as a client of the app protocol sends it to /api/chat (OpenAI-style messages, tools
in function format, a `thinking` flag, assistant tool calls with object arguments, tool results
without name or id). The reference side is independent of the Rust code: the app messages are
turned into what the checkpoint's chat template wants (a tool result carries the name of the
matching call, calls in order) and rendered by the reference tokenizer's `apply_chat_template`.
Thinking on is `reasoning_effort` 0.9, off is "none". Output: tests/fixtures/app_prompts.json
with the request, the rendered text and the token ids.

Only the tokenizer and the template are loaded, never the model:

    $LMS_PY -I tools/render_app_fixtures.py [model_dir]

with LMS_PY the LM Studio MLX backend's Python (see tools/ref_noise_tokens.py).
"""

import copy
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

DEFAULT_MODEL = Path.home() / ".lmstudio/models/lmstudio-community/Inkling-2-Mini-MLX-4bit"
OUT = Path(__file__).resolve().parent.parent / "tests/fixtures/app_prompts.json"

SYSTEM = "You are a helpful assistant. Use the tools when they help."

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web & return <results> for the user's query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "what to look for"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_task",
            "description": "Run a task with options.",
            "parameters": {
                "type": "object",
                "properties": {"options": {"type": "object"}, "retries": {"type": "number"}},
            },
        },
    },
]


def call(name, **arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


# Nested keys are written in sorted order: the Rust side sorts object keys at every level.
TOOL_ROUND = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "Find the news from Zürich and run the weekly task."},
    {
        "role": "assistant",
        "content": "Let me look that up.",
        "tool_calls": [
            call("web_search", query="Zürich news", limit=5),
            call("run_task", options={"dry": False, "tags": ["a", "b"]}, retries=2.5),
        ],
    },
    {"role": "tool", "content": "1. First result\n2. Second \"result\""},
    {"role": "tool", "content": "task finished"},
]

TWO_ROUNDS = TOOL_ROUND + [
    {"role": "assistant", "content": "", "tool_calls": [call("web_search", query="more")]},
    {"role": "tool", "content": "nothing more"},
]

CASES = [
    (
        "tools_user_thinking",
        {
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "What is the news today?"}],
            "tools": TOOLS,
            "thinking": True,
        },
    ),
    ("tools_round_trip", {"messages": TOOL_ROUND, "tools": TOOLS, "thinking": True}),
    ("tools_two_rounds", {"messages": TWO_ROUNDS, "tools": TOOLS, "thinking": True}),
    (
        "thinking_off_tools",
        {
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Hi."}],
            "tools": TOOLS,
            "thinking": False,
        },
    ),
    ("thinking_off_round_trip", {"messages": TOOL_ROUND, "tools": TOOLS, "thinking": False}),
    (
        "plain_thinking_off",
        {"messages": [{"role": "user", "content": "Say hello in one word."}], "thinking": False},
    ),
    (
        "plain_thinking_on",
        {"messages": [{"role": "user", "content": "Say hello in one word."}], "thinking": True},
    ),
]


def template_messages(app_messages):
    """What the template needs: a tool result is named after the matching call of the preceding
    assistant turn, in order."""
    out, pending = [], []
    for m in copy.deepcopy(app_messages):
        if m["role"] == "assistant":
            pending = [c["function"]["name"] for c in m.get("tool_calls", [])]
        elif m["role"] == "tool":
            m["name"] = pending.pop(0)
        out.append(m)
    return out


def main():
    model_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MODEL
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    fixtures = []
    for name, request in CASES:
        kwargs = {"reasoning_effort": 0.9 if request["thinking"] else "none"}
        if request.get("tools"):
            kwargs["tools"] = request["tools"]
        text = tok.apply_chat_template(template_messages(request["messages"]), tokenize=False, **kwargs)
        ids = tok.encode(text, add_special_tokens=False)
        fixtures.append({"name": name, "request": request, "rendered": text, "ids": ids})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fixtures, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {len(fixtures)} cases to {OUT}")


if __name__ == "__main__":
    main()
