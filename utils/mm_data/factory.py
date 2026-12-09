from __future__ import annotations

from typing import Any

import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from .base_pool import BaseAudioFeaturePool
from .composer import DynamicMultimodalMixDataset
from .pools import BasisEmotionsPool, DestaInstructPool, FleursASRPool, SilenceNoisePool
from .text_pool import UltraChatTextPool
from .types import DEFAULT_CHAT_TEMPLATE_REPO, load_manifest, sync_chat_template


class DeterministicEvalDataset(Dataset):
    """Deterministic single-turn validation split without augmentations."""

    def __init__(
        self,
        pool: BaseAudioFeaturePool,
        tokenizer: Any,
        embed_weight_cpu: torch.Tensor,
        max_length: int = 1024,
        chat_template_repo: str = DEFAULT_CHAT_TEMPLATE_REPO,
    ) -> None:
        self.pool = pool
        self.tokenizer = tokenizer
        sync_chat_template(self.tokenizer, source=chat_template_repo)
        self.embed_weight = embed_weight_cpu
        self.max_length = max_length
        self.audio_tag = "<|audio|>"

    def __len__(self) -> int:
        return len(self.pool)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.pool.df.iloc[idx]
        u, a = self.pool.extract_raw_pair(row)
        emb = self.pool.get_audio_tensor(row["feature_path"], row["recording_id"])

        messages = [
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]
        user_str = self.tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=False)
        full_str = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        target_str = full_str[len(user_str) :]

        seq_embeds: list[torch.Tensor] = []
        prefix_len = 0
        parts = user_str.split(self.audio_tag)
        for i, part in enumerate(parts):
            if part:
                ids = self.tokenizer(part, add_special_tokens=False, return_tensors="pt").input_ids[0]
                seq_embeds.append(self.embed_weight[ids])
                prefix_len += ids.size(0)
            if i < len(parts) - 1:
                seq_embeds.append(emb)
                prefix_len += emb.size(0)

        target_ids = self.tokenizer(target_str, add_special_tokens=False, return_tensors="pt").input_ids[0]
        seq_embeds.append(self.embed_weight[target_ids])

        inputs_embeds = torch.cat(seq_embeds, dim=0)[: self.max_length]
        labels = torch.cat(
            [torch.full((prefix_len,), -100, dtype=torch.long), target_ids.to(dtype=torch.long)],
            dim=0,
        )[: self.max_length]

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": torch.ones(inputs_embeds.size(0), dtype=torch.long),
            "labels": labels,
        }


def multimodal_collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    max_len = max(x["inputs_embeds"].size(0) for x in batch)
    hidden_dim = batch[0]["inputs_embeds"].size(1)
    dtype = batch[0]["inputs_embeds"].dtype

    bsz = len(batch)
    padded_embeds = torch.zeros((bsz, max_len, hidden_dim), dtype=dtype)
    padded_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    padded_labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = item["inputs_embeds"].size(0)
        padded_embeds[i, :seq_len] = item["inputs_embeds"]
        padded_mask[i, :seq_len] = item["attention_mask"]
        padded_labels[i, :seq_len] = item["labels"]

    return {
        "inputs_embeds": padded_embeds,
        "attention_mask": padded_mask,
        "labels": padded_labels,
    }


def _split_repo_df(repo: str, limit: int, val_ratio: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_manifest(repo).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if limit > 0:
        df = df.iloc[:limit].reset_index(drop=True)
    n_val = max(1, int(len(df) * val_ratio)) if val_ratio > 0 and len(df) > 10 else 0
    if n_val > 0:
        return df.iloc[n_val:].reset_index(drop=True), df.iloc[:n_val].reset_index(drop=True)
    return df, df.iloc[:0]


def create_multimodal_sft_dataloaders(
    dataset_repo: str,
    tokenizer: Any,
    embed_weight_cpu: torch.Tensor,
    max_samples: int = 14291,
    val_ratio: float = 0.02,
    max_length: int = 1024,
    batch_size: int = 1,
    num_workers: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
    text_mix_ratio: float = 0.20,
    text_dataset_repo: str | None = None,
    asr_dataset_repo: str | None = None,
    asr_max_samples: int = 0,
    silence_dataset_repo: str | None = "vxltxrllc/voxtral-silence-noise-v1",
    desta_dataset_repo: str | None = None,
    desta_max_samples: int = 0,
    augment_json: bool = True,
    chat_template_repo: str = DEFAULT_CHAT_TEMPLATE_REPO,
) -> tuple[DataLoader, DataLoader | None, int, int]:
    sync_chat_template(tokenizer, source=chat_template_repo)
    dtype = embed_weight_cpu.dtype
    pools: dict[str, BaseAudioFeaturePool] = {}
    pool_weights: dict[str, float] = {}
    eval_parts: list[Dataset] = []

    train_df, val_df = _split_repo_df(dataset_repo, max_samples, val_ratio, seed)
    pools["basis"] = BasisEmotionsPool(train_df, dataset_repo, dtype=dtype, augment_json=augment_json)
    pool_weights["basis"] = 0.40
    if len(val_df) > 0:
        eval_parts.append(
            DeterministicEvalDataset(
                BasisEmotionsPool(val_df, dataset_repo, dtype=dtype, augment_json=False),
                tokenizer,
                embed_weight_cpu,
                max_length=max_length,
                chat_template_repo=chat_template_repo,
            )
        )

    if asr_dataset_repo:
        asr_tr, asr_va = _split_repo_df(asr_dataset_repo, asr_max_samples, val_ratio, seed)
        pools["fleurs"] = FleursASRPool(asr_tr, asr_dataset_repo, dtype=dtype, instruct_prob=0.25)
        pool_weights["fleurs"] = 0.30
        if len(asr_va) > 0:
            eval_parts.append(
                DeterministicEvalDataset(
                    FleursASRPool(asr_va, asr_dataset_repo, dtype=dtype, instruct_prob=0.0),
                    tokenizer,
                    embed_weight_cpu,
                    max_length=max_length,
                    chat_template_repo=chat_template_repo,
                )
            )

    if desta_dataset_repo:
        dst_tr, dst_va = _split_repo_df(desta_dataset_repo, desta_max_samples, val_ratio, seed)
        pools["desta"] = DestaInstructPool(dst_tr, desta_dataset_repo, dtype=dtype)
        pool_weights["desta"] = 0.30
        if len(dst_va) > 0:
            eval_parts.append(
                DeterministicEvalDataset(
                    DestaInstructPool(dst_va, desta_dataset_repo, dtype=dtype),
                    tokenizer,
                    embed_weight_cpu,
                    max_length=max_length,
                    chat_template_repo=chat_template_repo,
                )
            )

    silence_pool: SilenceNoisePool | None = None
    if silence_dataset_repo:
        sil_df = load_manifest(silence_dataset_repo)
        silence_pool = SilenceNoisePool(sil_df, silence_dataset_repo, dtype=dtype)

    text_pool: UltraChatTextPool | None = None
    if text_dataset_repo and text_mix_ratio > 0.0:
        text_pool = UltraChatTextPool(dataset_name=text_dataset_repo, max_samples=6000, seed=seed)

    total_audio_rows = sum(len(p) for p in pools.values())
    train_ds = DynamicMultimodalMixDataset(
        pools=pools,
        pool_weights=pool_weights,
        tokenizer=tokenizer,
        embed_weight_cpu=embed_weight_cpu,
        silence_pool=silence_pool,
        text_pool=text_pool,
        max_length=max_length,
        epoch_size=max(total_audio_rows, 15000),
        chat_template_repo=chat_template_repo,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=multimodal_collate_fn,
        persistent_workers=num_workers > 0,
    )

    eval_loader = None
    n_eval = 0
    if eval_parts:
        eval_ds: Dataset = ConcatDataset(eval_parts) if len(eval_parts) > 1 else eval_parts[0]
        n_eval = len(eval_ds)
        eval_loader = DataLoader(
            eval_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_memory,
            collate_fn=multimodal_collate_fn,
        )

    return train_loader, eval_loader, len(train_ds), n_eval