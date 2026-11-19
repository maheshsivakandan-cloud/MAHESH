"""Latency of one Gemini call under different setups (context size, tools on/off), to find what is slow."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chat  # noqa: E402
from google.genai import types  # noqa: E402

sys.argv = sys.argv[:1]
from time_assistant import load  # noqa: E402

pred, t, cfg, hist = load()
ctx = chat.build_context(pred, t, cfg, None, None, None)
tools = chat.make_tools(hist, t["flood_events"], t["recent_flood_reports"])
client = chat.make_client(False)
model = sys.argv[1] if len(sys.argv) > 1 else chat.DEFAULT_MODEL
Q = "Which districts flood most often?"


def run(label, system, tl, think=None):
    cfg_ = dict(system_instruction=system, temperature=0.2, max_output_tokens=600)
    if tl:
        cfg_["tools"] = tl
        cfg_["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(maximum_remote_calls=4)
    if think is not None:
        cfg_["thinking_config"] = types.ThinkingConfig(thinking_budget=think)
    a = time.time()
    first = None
    try:
        for ch in client.models.generate_content_stream(model=model, contents=Q,
                                                        config=types.GenerateContentConfig(**cfg_)):
            if ch.text and first is None:
                first = time.time() - a
        print(f"{label:38s} first {first or -1:5.1f} s  total {time.time() - a:5.1f} s")
    except Exception as e:
        print(f"{label:38s} ERROR {str(e)[:120]}")


for _ in range(2):
    run("tiny prompt, no tools", "Answer briefly.", None)
    run("full context, no tools", chat.SYSTEM + "\n\n" + ctx, None)
    run("full context, tools", chat.SYSTEM + "\n\n" + ctx, tools)
    run("full context, no tools, thinking 0", chat.SYSTEM + "\n\n" + ctx, None, 0)
    run("full context, tools, thinking 0", chat.SYSTEM + "\n\n" + ctx, tools, 0)
