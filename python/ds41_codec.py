"""Official local DeepSeek text encoding for the HTTP boundary."""

import importlib.util
from pathlib import Path
from transformers import AutoTokenizer


class TextCodec:
    def __init__(self, source_root, *, max_context):
        root = Path(source_root)
        self.tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        spec = importlib.util.spec_from_file_location(
            "ds41_serving_encoding", root / "encoding/encoding.py"
        )
        self.encoding = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.encoding)
        self.max_context = max_context

    def chat_prompt(self, messages):
        if not isinstance(messages, list) or not messages:
            raise ValueError("nonempty messages required")
        for message in messages:
            if not isinstance(message, dict) or set(message) - {"role", "content"}:
                raise ValueError("only text role/content messages supported")
            if message.get("role") not in (
                "system",
                "user",
                "assistant",
            ) or not isinstance(message.get("content"), str):
                raise ValueError("text system/user/assistant messages required")
        try:
            return self.encoding.encode_messages(messages, thinking_mode="chat")
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid DeepSeek text conversation") from exc

    def validate(self, prompt, max_tokens):
        count = len(self.tokenizer.encode(prompt, add_special_tokens=True))
        if count + max_tokens > self.max_context:
            raise ValueError("prompt and requested output exceed the context limit")

    def decode(self, ids):
        return self.tokenizer.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
