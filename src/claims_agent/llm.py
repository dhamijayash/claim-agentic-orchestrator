import base64
import mimetypes
import os
from pathlib import Path

from litellm import completion


def chat(messages, **kw) -> str:
    """The text model, with thinking OFF and the context window stated.

    THINKING IS OFF. Measured on this machine (qwen3:8b, 100% CPU, 4.4 tok/s),
    same prompt, four switches:
        baseline                                 136.4s, 456 output tokens
        think=False                                9.3s,  35 output tokens
        chat_template_kwargs enable_thinking       83.0s, 347  <- NOT disabled
        "/no_think" appended to the prompt         72.7s, 327  <- NOT disabled
    ONLY `think=False` works through LiteLLM. The other two are accepted and
    silently ignored, so do not "tidy" this into either of them. Nothing in the
    repo reads the reasoning: `_THINK_RE` in coverage.py and grounding.py strips
    it on arrival, so with thinking on a coverage judgement spent six to nine
    minutes generating 1,600-2,300 tokens that are deleted. Set TEXT_THINKING=1
    to put it back for an experiment.

    num_ctx IS SET because Ollama's default is 4096, which is too small. A
    ~1,800-token clause prompt leaves ~2,300 for the reply, and a thinking reply
    hit that ceiling exactly (2,325 generated) and was cut off mid-sentence.
    A truncated reply loses its "OUTCOME:" line, so parse_outcome returned
    cannot_determine: a WINDOW failure wearing the costume of a model
    judgement, which is the hardest kind of bug to see.
    """
    kw.setdefault("num_ctx", int(os.getenv("TEXT_NUM_CTX", "8192")))
    # A SAFETY NET, not a budget. `select_clauses` asks for "clause ids only,
    # comma separated, and nothing else" and was measured generating 2,100+
    # tokens and still going, which at 4 tokens a second is a nine-minute call
    # for a forty-token answer. Nothing here legitimately needs more than a few
    # hundred: the coverage judge writes about 100. Raise TEXT_NUM_PREDICT if
    # TEXT_THINKING is ever turned back on, since reasoning needs thousands.
    kw.setdefault("num_predict", int(os.getenv("TEXT_NUM_PREDICT", "512")))
    # A judge call measures 130-145s on this machine, so 300s is ample. On
    # CL-009 one call ran 1,961 SECONDS before LiteLLM gave up at its own
    # 600s default, and the failure was then swallowed into a grounding pass.
    kw.setdefault("timeout", float(os.getenv("TEXT_TIMEOUT", "300")))
    if os.getenv("TEXT_THINKING", "0").lower() not in ("1", "true", "yes"):
        kw.setdefault("think", False)

    resp = completion(model=os.getenv("MODEL_NAME", "ollama/qwen3:8b"), messages=messages, **kw)
    return resp.choices[0].message.content


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def chat_vision(prompt: str, images: list[Path], **kw) -> str:
    """Send a prompt plus images to the multimodal model.

    VISION_MODEL_NAME picks it, so the text model stays on MODEL_NAME.
    Ollama defaults to a 4096-token context, which a handful of images
    overflows, so the window is widened unless the caller sets its own.
    """
    content: list[dict] = [{"type": "text", "text": prompt}]
    for image in images:
        content.append({"type": "image_url", "image_url": {"url": _data_url(image)}})

    kw.setdefault("num_ctx", int(os.getenv("VISION_NUM_CTX", "16384")))

    resp = completion(
        model=os.getenv("VISION_MODEL_NAME", "ollama/qwen2.5vl:7b"),
        messages=[{"role": "user", "content": content}],
        **kw,
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "Reply with the word: pong"}]))
