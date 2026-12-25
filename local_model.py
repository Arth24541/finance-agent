"""Run the agent against a local Ollama model instead of the Claude API.

No API key, no cost, no network. Uses urllib so it adds no dependency.

    brew install ollama && ollama serve        # in one terminal
    ollama pull qwen2.5-coder:7b
    python agent.py AAPL "biggest single-day drop?" --local qwen2.5-coder:7b

Presents the same surface agent.answer() expects of the Anthropic client:
a .messages.create(...) returning an object whose .content is a list of blocks
with .type and .text.
"""

import json
import urllib.error
import urllib.request

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5-coder:7b"


class _Block:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Response:
    def __init__(self, text):
        self.content = [_Block(text)]


class OllamaClient:
    """Minimal stand-in for anthropic.Anthropic() backed by a local model."""

    def __init__(self, model=DEFAULT_MODEL, host=DEFAULT_HOST, timeout=180):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.messages = self  # so client.messages.create(...) works

    def payload(self, system, messages, max_tokens):
        """The request body. Separated out so it can be tested without a server."""
        chat = ([{"role": "system", "content": system}] if system else []) + [
            {"role": m["role"], "content": m["content"]} for m in messages
        ]
        return {
            "model": self.model,
            "messages": chat,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0},
        }

    def create(self, model=None, max_tokens=4096, system=None, messages=(), **_ignored):
        """`model` from the caller is ignored - the local model is fixed at construction."""
        body = json.dumps(self.payload(system, list(messages), max_tokens)).encode()
        request = urllib.request.Request(
            f"{self.host}/api/chat", data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.URLError as e:
            raise SystemExit(
                f"Cannot reach Ollama at {self.host} ({e.reason}).\n"
                "Start it with:  ollama serve\n"
                f"and make sure the model is pulled:  ollama pull {self.model}"
            ) from e
        return _Response(data["message"]["content"])


def selfcheck():
    """Payload shape without a server, then a live call if Ollama happens to be up."""
    client = OllamaClient("test-model")
    body = client.payload("be terse", [{"role": "user", "content": "hi"}], 500)
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["options"]["num_predict"] == 500
    assert body["messages"] == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hi"},
    ], body["messages"]

    # No system prompt means no system message, not an empty one.
    body = client.payload(None, [{"role": "user", "content": "hi"}], 10)
    assert body["messages"] == [{"role": "user", "content": "hi"}], body["messages"]

    # Extra blocks in the history (as the retry loop produces) survive unchanged.
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "that failed"},
    ]
    assert client.payload(None, history, 10)["messages"] == history

    assert _Response("x").content[0].type == "text"
    assert _Response("x").content[0].text == "x"

    try:
        urllib.request.urlopen(f"{DEFAULT_HOST}/api/tags", timeout=2)
    except Exception:
        print("selfcheck passed (Ollama not running - live call skipped)")
        return
    reply = OllamaClient().create(
        max_tokens=50, system="Reply with one word.",
        messages=[{"role": "user", "content": "Say OK"}])
    assert reply.content[0].text.strip(), "empty reply from Ollama"
    print(f"selfcheck passed (live: {reply.content[0].text.strip()[:40]!r})")


if __name__ == "__main__":
    selfcheck()
