import os
from litellm import completion


def chat(messages, **kw) -> str:
    resp = completion(model=os.getenv("MODEL_NAME", "ollama/qwen3:8b"), messages=messages, **kw)
    return resp.choices[0].message.content


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "Reply with the word: pong"}]))