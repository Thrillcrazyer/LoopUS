from __future__ import annotations

import json
import random
from collections import OrderedDict

import pandas as pd
import torch
from safetensors.torch import load_file

from .types import AudioTurn, resolve_shard_path, strip_legacy_audio_tags


class BaseAudioFeaturePool:
    """Базовый пул аудио-эмбеддингов (.safetensors) с LRU-кэшированием шардов."""

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_repo: str,
        dtype: torch.dtype,
        max_cached_shards: int = 8,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.dataset_repo = dataset_repo
        self.dtype = dtype
        self.max_cached_shards = max_cached_shards
        self._shard_cache: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.df)

    def get_audio_tensor(self, feature_path: str, recording_id: str) -> torch.Tensor:
        local_shard = resolve_shard_path(self.dataset_repo, feature_path)
        if local_shard in self._shard_cache:
            self._shard_cache.move_to_end(local_shard)
        else:
            self._shard_cache[local_shard] = load_file(local_shard)
            if len(self._shard_cache) > self.max_cached_shards:
                self._shard_cache.popitem(last=False)
        return self._shard_cache[local_shard][str(recording_id)].to(dtype=self.dtype)

    def extract_raw_pair(self, row: pd.Series) -> tuple[str, str]:
        conv = row.get("conversation")
        if isinstance(conv, str):
            conv = json.loads(conv)
        if isinstance(conv, list) and len(conv) >= 2:
            u = strip_legacy_audio_tags(str(conv[0]["content"]))
            a = strip_legacy_audio_tags(str(conv[1]["content"]))
            return u, a

        rendered = strip_legacy_audio_tags(str(row["rendered_prompt"]))
        idx = rendered.rfind("[/INST]")
        if idx == -1:
            raise ValueError(f"Cannot locate [/INST] in prompt: {rendered[:120]!r}")

        u = rendered[:idx]
        if u.startswith("<s>"):
            u = u[3:]
        if u.startswith("[INST]"):
            u = u[6:]

        a = rendered[idx + len("[/INST]") :]
        if a.endswith("</s>"):
            a = a[:-4]
        return u, a

    def sample_turn(self, idx: int | None = None, rng: random.Random | None = None, **_: object) -> AudioTurn:
        r = rng or random
        if idx is None:
            idx = r.randrange(len(self.df))
        row = self.df.iloc[idx]
        u, a = self.extract_raw_pair(row)
        emb = self.get_audio_tensor(row["feature_path"], row["recording_id"])
        return AudioTurn(user_content=u, assistant_content=a, audio_embeds=[emb])
