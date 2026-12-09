from __future__ import annotations

import json
import random
import re

import pandas as pd
import torch

from .base_pool import BaseAudioFeaturePool
from .types import AudioTurn


class BasisEmotionsPool(BaseAudioFeaturePool):
    """Паралингвистика: перестановка ключей JSON, дропаут полей и compact/standard форматирование."""

    _PROMPT_TEMPLATES = (
        "Analyze the speech in [BEGIN_AUDIO]<|audio|> and return {fmt_desc} with keys [{keys_str}].{enum_hint}",
        "Listen to [BEGIN_AUDIO]<|audio|> and extract speech attributes as {fmt_desc} containing {keys_str}.{enum_hint}",
        "[BEGIN_AUDIO]<|audio|>\nClassify the speaker metadata. Output {fmt_desc} with exact keys: {keys_str}.{enum_hint}",
        "From the audio [BEGIN_AUDIO]<|audio|>, output a {fmt_desc} object with the following fields in order: {keys_str}.{enum_hint}",
        "Speech paralinguistics task for [BEGIN_AUDIO]<|audio|> -> {fmt_desc} ({keys_str}).{enum_hint}",
        "Identify the requested vocal characteristics in [BEGIN_AUDIO]<|audio|> and respond with {fmt_desc} using keys [{keys_str}].{enum_hint}",
        "Provide {fmt_desc} for [BEGIN_AUDIO]<|audio|> restricted to keys: {keys_str}.{enum_hint}",
        "[BEGIN_AUDIO]<|audio|>\nReturn valid {fmt_desc} representing [{keys_str}] for this utterance.{enum_hint}",
    )

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_repo: str,
        dtype: torch.dtype,
        augment_json: bool = True,
        subset_prob: float = 0.35,
        compact_prob: float = 0.50,
        max_cached_shards: int = 8,
    ) -> None:
        super().__init__(df, dataset_repo, dtype, max_cached_shards=max_cached_shards)
        self.augment_json = augment_json
        self.subset_prob = subset_prob
        self.compact_prob = compact_prob

    def sample_turn(self, idx: int | None = None, rng: random.Random | None = None, **_: object) -> AudioTurn:
        r = rng or random
        if idx is None:
            idx = r.randrange(len(self.df))
        row = self.df.iloc[idx]
        u, a = self.extract_raw_pair(row)
        emb = self.get_audio_tensor(row["feature_path"], row["recording_id"])

        if not self.augment_json or r.random() < 0.20:
            return AudioTurn(user_content=u, assistant_content=a, audio_embeds=[emb])

        try:
            obj = json.loads(a.strip())
        except Exception:
            return AudioTurn(user_content=u, assistant_content=a, audio_embeds=[emb])

        if not isinstance(obj, dict) or len(obj) < 2:
            return AudioTurn(user_content=u, assistant_content=a, audio_embeds=[emb])

        keys = list(obj.keys())
        if len(keys) > 2 and r.random() < self.subset_prob:
            k_keep = r.randint(2, len(keys) - 1)
            if "emotion" in keys and r.random() < 0.80:
                others = [k for k in keys if k != "emotion"]
                chosen = ["emotion"] + r.sample(others, k_keep - 1)
            else:
                chosen = r.sample(keys, k_keep)
        else:
            chosen = list(keys)

        r.shuffle(chosen)
        aug_obj = {k: obj[k] for k in chosen}

        enum_hint = ""
        if "emotion" in aug_obj:
            m = re.search(r"(?:Allowed emotions|emotions|labels)\s*:\s*\[([^\]]+)\]", u, flags=re.IGNORECASE)
            if m:
                items = [x.strip().strip("\"'") for x in m.group(1).split(",") if x.strip()]
                if len(items) > 2:
                    r.shuffle(items)
                    enum_hint = f" Allowed emotions: [{', '.join(items)}]."

        if r.random() < self.compact_prob:
            new_json = json.dumps(aug_obj, ensure_ascii=False, separators=(",", ":"))
            fmt_desc = "compact minified JSON"
        else:
            new_json = json.dumps(aug_obj, ensure_ascii=False)
            fmt_desc = "standard JSON"

        new_user = r.choice(self._PROMPT_TEMPLATES).format(
            fmt_desc=fmt_desc,
            keys_str=", ".join(chosen),
            enum_hint=enum_hint,
        )
        return AudioTurn(user_content=new_user, assistant_content=new_json, audio_embeds=[emb])


class FleursASRPool(BaseAudioFeaturePool):
    """Мультиязычный ASR: чередует голый repeater с явными командами транскрибации."""

    _ASR_PROMPTS = (
        "Transcribe the speech verbatim.\n[BEGIN_AUDIO]<|audio|>",
        "[BEGIN_AUDIO]<|audio|>\nTranscribe what is spoken.",
        "Write down the exact transcription of [BEGIN_AUDIO]<|audio|>.",
    )

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_repo: str,
        dtype: torch.dtype,
        instruct_prob: float = 0.25,
        max_cached_shards: int = 8,
    ) -> None:
        super().__init__(df, dataset_repo, dtype, max_cached_shards=max_cached_shards)
        self.instruct_prob = instruct_prob

    def sample_turn(
        self,
        idx: int | None = None,
        rng: random.Random | None = None,
        force_repeater: bool = False,
        **_: object,
    ) -> AudioTurn:
        r = rng or random
        if idx is None:
            idx = r.randrange(len(self.df))
        row = self.df.iloc[idx]
        _, a = self.extract_raw_pair(row)
        emb = self.get_audio_tensor(row["feature_path"], row["recording_id"])

        if force_repeater or r.random() >= self.instruct_prob:
            u = "[BEGIN_AUDIO]<|audio|>"
        else:
            u = r.choice(self._ASR_PROMPTS)

        return AudioTurn(user_content=u, assistant_content=a, audio_embeds=[emb])


class SilenceNoisePool(BaseAudioFeaturePool):
    """Калиброванный пул тишины и 7 профилей шума: ходы молчания + вырезка паддинг-окон."""

    def sample_pad_slice(
        self,
        min_frames: int = 4,
        max_frames: int = 22,
        rng: random.Random | None = None,
    ) -> torch.Tensor:
        r = rng or random
        row = self.df.iloc[r.randrange(len(self.df))]
        emb = self.get_audio_tensor(row["feature_path"], row["recording_id"])
        total = emb.size(0)
        if total <= min_frames:
            return emb
        take = min(total, r.randint(min_frames, max_frames))
        start = r.randint(0, total - take)
        return emb[start : start + take]


class DestaInstructPool(BaseAudioFeaturePool):
    """Акустический инструкт по звукам окружения и музыке со свободным порядком аудио/вопроса."""

    def sample_turn(self, idx: int | None = None, rng: random.Random | None = None, **_: object) -> AudioTurn:
        r = rng or random
        if idx is None:
            idx = r.randrange(len(self.df))
        row = self.df.iloc[idx]
        u, a = self.extract_raw_pair(row)
        emb = self.get_audio_tensor(row["feature_path"], row["recording_id"])

        q_clean = u.replace("[BEGIN_AUDIO]<|audio|>", "").strip()
        if q_clean:
            u_norm = f"[BEGIN_AUDIO]<|audio|>\n{q_clean}" if r.random() < 0.5 else f"{q_clean}\n[BEGIN_AUDIO]<|audio|>"
        else:
            u_norm = "[BEGIN_AUDIO]<|audio|>"

        return AudioTurn(user_content=u_norm, assistant_content=a, audio_embeds=[emb])
