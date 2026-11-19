"""Time to first words for each Flash model this key can use, with default and reduced thinking."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chat  # noqa: E402
from google.genai import types  # noqa: E402

client = chat.make_client(False)
models = sys.argv[1:] or chat.discover_models(client)[:8]
print("models:", models)
for m in models:
    for level in (None, "minimal", "low"):
        cfg = dict(system_instruction="Answer in one sentence.", temperature=0.2, max_output_tokens=200)
        if level:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_level=level)
        a = time.time()
        try:
            first = None
            for ch in client.models.generate_content_stream(model=m, contents="Why do floods happen in Kelantan?",
                                                            config=types.GenerateContentConfig(**cfg)):
                if ch.text and first is None:
                    first = time.time() - a
            print(f"{m:32s} thinking={str(level):8s} first {first or -1:5.1f} s  total {time.time() - a:5.1f} s")
        except Exception as e:
            print(f"{m:32s} thinking={str(level):8s} ERROR {str(e)[:90]}")
