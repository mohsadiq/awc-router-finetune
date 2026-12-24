"""The two calls this repo makes to a local Ollama server."""

import json
import math
import os
import urllib.request

URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")


def request(path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(f"{URL}{path}", data, timeout=300) as response:
        return json.load(response)


def chat(model: str, system: str, user: str, options: dict, field: str) -> str:
    """Ask for one line of text. A JSON schema keeps the model from adding remarks around it."""
    schema = {"type": "object", "properties": {field: {"type": "string"}}, "required": [field]}
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": schema,
        "options": options,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    try:
        return json.loads(request("/api/chat", body)["message"]["content"])[field]
    except (json.JSONDecodeError, KeyError):
        return ""


def embed(model: str, texts: list[str]) -> list[list[float]]:
    """Unit-length embeddings, so the dot product of two is their cosine similarity."""
    vectors = []
    for start in range(0, len(texts), 64):
        body = {"model": model, "input": texts[start : start + 64]}
        for vector in request("/api/embed", body)["embeddings"]:
            length = math.sqrt(sum(x * x for x in vector))
            vectors.append([x / length for x in vector])
    return vectors


def model_details(model: str) -> dict:
    """The exact model used, because a tag such as `qwen3:8b` can move to another build."""
    for entry in request("/api/tags")["models"]:
        if entry["name"] in (model, f"{model}:latest"):
            return {
                "name": model,
                "digest": entry["digest"],
                "quantization": entry["details"]["quantization_level"],
            }
    raise SystemExit(f"Ollama doesn't have {model}. Run: ollama pull {model}")
