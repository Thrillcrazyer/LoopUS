from __future__ import annotations

import random
import re

from datasets import load_dataset


class UltraChatTextPool:
    """Нейтральная текстовая подложка для needle-in-text-haystack и pure-text регуляризации."""

    _EMOTIONAL_OR_FICTION_RE = re.compile(
        r"(?i)\b("
        r"write a story|short story|poem|poetry|roleplay|pretend you are|"
        r"fictional|protagonist|character in a|dialogue between|"
        r"feel sad|depressed|heartbroken|romantic|love letter"
        r")\b"
    )

    def __init__(
        self,
        dataset_name: str = "HuggingFaceH4/ultrachat_200k",
        split: str = "train_sft",
        max_samples: int = 6000,
        seed: int = 42,
    ) -> None:
        ds = load_dataset(dataset_name, split=split, streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=5000)

        self.dialogs: list[list[dict[str, str]]] = []
        for row in ds:
            msgs = row.get("messages") or row.get("conversation")
            if not msgs or len(msgs) < 2:
                continue

            clean_msgs = [
                {"role": m["role"], "content": str(m["content"]).strip()}
                for m in msgs
                if m.get("role") in ("system", "user", "assistant") and str(m.get("content", "")).strip()
            ]
            if len(clean_msgs) < 2:
                continue

            first_user = next((m["content"] for m in clean_msgs if m["role"] == "user"), "")
            if self._EMOTIONAL_OR_FICTION_RE.search(first_user):
                continue

            self.dialogs.append(clean_msgs)
            if len(self.dialogs) >= max_samples:
                break

    def __len__(self) -> int:
        return len(self.dialogs)

    def sample_full_dialog(self, rng: random.Random | None = None) -> list[dict[str, str]]:
        r = rng or random
        return self.dialogs[r.randrange(len(self.dialogs))]

    def sample_assistant_terminated_prefix(
        self,
        target_chars: int = 1800,
        rng: random.Random | None = None,
    ) -> list[dict[str, str]]:
        """Возвращает 1..K полных пар (user, assistant), гарантированно заканчивающихся на assistant."""
        r = rng or random
        dialog = self.sample_full_dialog(r)
        start = 1 if dialog[0]["role"] == "system" else 0
        prefix: list[dict[str, str]] = dialog[:start]
        acc_chars = 0

        for i in range(start, len(dialog) - 1, 2):
            u_msg, a_msg = dialog[i], dialog[i + 1]
            if u_msg["role"] != "user" or a_msg["role"] != "assistant":
                break
            prefix.extend([u_msg, a_msg])
            acc_chars += len(u_msg["content"]) + len(a_msg["content"])
            if acc_chars >= target_chars:
                break

        return prefix