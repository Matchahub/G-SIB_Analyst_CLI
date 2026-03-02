"""LLM helper functions for calling Ollama and parsing responses."""

import json
import time
import requests


def ollama_generate(prompt, model="llama3", timeout=200, retries=1):
    # Call the local Ollama server and return the model response.
    last_error = None
    for attempt in range(retries):
        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": model, "prompt": prompt, "stream": False},
                timeout=timeout,
            )
            response.raise_for_status()
            return response.json().get("response", "")
        except requests.RequestException as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1)
                continue
            raise last_error


def parse_keyword_suggestions(text):
    # Normalises the LLM output into a clean keyword list.
    keywords = []
    for line in text.splitlines():
        line = line.strip("-• \t").strip()
        if not line:
            continue
        if "," in line:
            keywords.extend([k.strip() for k in line.split(",") if k.strip()])
        else:
            keywords.append(line)
    return list(dict.fromkeys(keywords))