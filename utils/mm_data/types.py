from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

DEFAULT_CHAT_TEMPLATE_REPO = "vxltxrllc/voxtral-mini-3b-text-llama"


def sync_chat_template(
    tokenizer: Any,
    source: str = DEFAULT_CHAT_TEMPLATE_REPO,
    filename: str = "chat_template.jinja",
) -> str:
    local_dir = Path(source)
    if local_dir.is_dir() and (local_dir / filename).is_file():
        template_path = local_dir / filename
    elif local_dir.is_file():
        template_path = local_dir
    else:
        template_path = Path(hf_hub_download(repo_id=source, filename=filename))

    template = template_path.read_text(encoding="utf-8")
    if not template.strip():
        raise ValueError(f"Empty chat template loaded from {source}/{filename}")
    tokenizer.chat_template = template
    return template


@dataclass
class AudioTurn:
    user_content: str
    assistant_content: str
    audio_embeds: list[torch.Tensor] = field(default_factory=list)


def strip_legacy_audio_tags(text: str) -> str:
    return text.replace(" [END_AUDIO]", "").replace("[END_AUDIO]", "")


def load_manifest(dataset_source: str, split_file: str = "data/train.parquet") -> pd.DataFrame:
    local_path = Path(dataset_source)
    if local_path.exists() and local_path.is_file():
        return pd.read_parquet(local_path)
    last_err = None
    for c in dict.fromkeys([split_file, "train.parquet", "data/train-00000-of-00001.parquet"]):
        try:
            return pd.read_parquet(hf_hub_download(repo_id=dataset_source, filename=c, repo_type="dataset"))
        except EntryNotFoundError as e:
            last_err = e
    raise last_err


def resolve_shard_path(dataset_repo: str, feature_path: str) -> str:
    raw = str(feature_path).lstrip("./")
    p = Path(raw)
    if p.exists() and p.is_file():
        return str(p)
    last_err = None
    for c in dict.fromkeys([raw, f"features/{p.name}", f"data/{p.name}", p.name]):
        try:
            return hf_hub_download(repo_id=dataset_repo, filename=c, repo_type="dataset")
        except EntryNotFoundError as e:
            last_err = e
    raise last_err