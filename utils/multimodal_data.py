from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

from datasets import load_dataset
import pandas as pd
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset


TEKKEN_V7_CLEAN_TEMPLATE = (
    "{{ bos_token }}"
    "{%- if messages[0]['role'] == 'system' %}"
        "{{- '[SYSTEM_PROMPT]' + messages[0]['content'] + '[/SYSTEM_PROMPT]' }}"
        "{%- set loop_messages = messages[1:] %}"
    "{%- else %}"
        "{%- set loop_messages = messages %}"
    "{%- endif %}"
    "{%- for message in loop_messages %}"
        "{%- if message['role'] == 'user' %}"
            "{{- '[INST]' + message['content'] + '[/INST]' }}"
        "{%- elif message['role'] == 'assistant' %}"
            "{{- message['content'] + eos_token }}"
        "{%- endif %}"
    "{%- endfor %}"
)


def load_manifest(dataset_source: str) -> pd.DataFrame:
    local_path = Path(dataset_source)
    if local_path.exists() and local_path.is_file():
        return pd.read_parquet(local_path)
    parquet_path = hf_hub_download(
        repo_id=dataset_source,
        filename="data/train.parquet",
        repo_type="dataset",
    )
    return pd.read_parquet(parquet_path)


def resolve_shard_path(dataset_repo: str, feature_path: str) -> str:
    p = Path(str(feature_path))
    if p.exists() and p.is_file():
        return str(p)
    shard_filename = p.name
    return hf_hub_download(
        repo_id=dataset_repo,
        filename=f"features/{shard_filename}",
        repo_type="dataset",
    )


import json
import random
import re
from collections import OrderedDict
from typing import Any

import pandas as pd
import torch
from torch.utils.data import Dataset


class MultimodalHFDataset(Dataset):
    _PROMPT_TEMPLATES = (
        "Analyze the speech in <|audio|> and return {fmt_desc} with keys [{keys_str}].{enum_hint}",
        "Listen to <|audio|> and extract speech attributes as {fmt_desc} containing {keys_str}.{enum_hint}",
        "<|audio|>\nClassify the speaker metadata. Output {fmt_desc} with exact keys: {keys_str}.{enum_hint}",
        "From the audio <|audio|>, output a {fmt_desc} object with the following fields in order: {keys_str}.{enum_hint}",
        "Speech paralinguistics task for <|audio|> -> {fmt_desc} ({keys_str}).{enum_hint}",
        "Identify the requested vocal characteristics in <|audio|> and respond with {fmt_desc} using keys [{keys_str}].{enum_hint}",
        "Provide {fmt_desc} for <|audio|> restricted to keys: {keys_str}.{enum_hint}",
        "<|audio|>\nReturn valid {fmt_desc} representing [{keys_str}] for this utterance.{enum_hint}",
    )

    def __init__(
        self,
        df: pd.DataFrame,
        dataset_repo: str,
        tokenizer: Any,
        embed_weight_cpu: torch.Tensor,
        max_length: int = 1024,
        max_cached_shards: int = 8,
        augment_json: bool = False,
        subset_prob: float = 0.35,
        compact_prob: float = 0.50,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.dataset_repo = dataset_repo
        self.tokenizer = tokenizer
        self.embed_weight = embed_weight_cpu  # [vocab, hidden] on CPU
        self.max_length = max_length
        self.max_cached_shards = max_cached_shards
        self._shard_cache: OrderedDict[str, dict[str, torch.Tensor]] = OrderedDict()

        self.audio_tag = "<|audio|>"
        self.augment_json = augment_json
        self.subset_prob = subset_prob
        self.compact_prob = compact_prob

    def __len__(self) -> int:
        return len(self.df)

    def _get_audio_tensor(self, feature_path: str, recording_id: str) -> torch.Tensor:
        local_shard = resolve_shard_path(self.dataset_repo, feature_path)
        if local_shard in self._shard_cache:
            self._shard_cache.move_to_end(local_shard)
        else:
            self._shard_cache[local_shard] = load_file(local_shard)
            if len(self._shard_cache) > self.max_cached_shards:
                self._shard_cache.popitem(last=False)
        return self._shard_cache[local_shard][str(recording_id)]

    def _split_prefix_and_target(self, rendered_prompt: str) -> tuple[str, str]:
        if "[/INST]" in rendered_prompt:
            idx = rendered_prompt.rfind("[/INST]") + len("[/INST]")
            if idx < len(rendered_prompt) and rendered_prompt[idx] == " ":
                idx += 1
            return rendered_prompt[:idx], rendered_prompt[idx:]

        for marker in ("<|im_start|>assistant\n", "<|im_start|>assistant"):
            if marker in rendered_prompt:
                prefix, target = rendered_prompt.split(marker, 1)
                return prefix + marker, target

        raise ValueError(f"Cannot locate assistant turn boundary in prompt: {rendered_prompt[:120]!r}")

    def _augment_json_pair(self, prefix_text: str, target_text: str) -> tuple[str, str]:
        # Отделяем </s> в конце таргета, если он есть
        eos_str = self.tokenizer.eos_token or "</s>"
        has_eos = target_text.endswith(eos_str)
        raw_target = target_text[: -len(eos_str)].strip() if has_eos else target_text.strip()

        # Проверяем, является ли таргет JSON-объектом (ASR-сэмплы пропускаем без изменений)
        if not (raw_target.startswith("{") and raw_target.endswith("}")):
            return prefix_text, target_text

        try:
            obj = json.loads(raw_target)
        except Exception:
            return prefix_text, target_text

        if not isinstance(obj, dict) or len(obj) < 2:
            return prefix_text, target_text

        # В 20% случаев оставляем оригинальный канонический промпт без изменений
        if random.random() < 0.20:
            return prefix_text, target_text

        keys = list(obj.keys())

        # 1. Опциональный дропаут ключей (оставляем 2..len-1 ключей, приоритетно сохраняя emotion)
        if len(keys) > 2 and random.random() < self.subset_prob:
            k_keep = random.randint(2, len(keys) - 1)
            if "emotion" in keys and random.random() < 0.80:
                others = [k for k in keys if k != "emotion"]
                chosen = ["emotion"] + random.sample(others, k_keep - 1)
            else:
                chosen = random.sample(keys, k_keep)
        else:
            chosen = list(keys)

        # 2. Случайная перестановка порядка ключей
        random.shuffle(chosen)
        aug_obj = {k: obj[k] for k in chosen}

        # 3. Если в исходном префиксе был список допустимых эмоций в скобках/кавычках — перемешиваем его
        enum_hint = ""
        if "emotion" in aug_obj:
            m = re.search(r"(?:Allowed emotions|emotions|labels)\s*:\s*\[([^\]]+)\]", prefix_text, flags=re.IGNORECASE)
            if m:
                items = [x.strip().strip("\"'") for x in m.group(1).split(",") if x.strip()]
                if len(items) > 2:
                    random.shuffle(items)
                    enum_hint = f" Allowed emotions: [{', '.join(items)}]."

        # 4. Compact vs Standard JSON formatting
        is_compact = random.random() < self.compact_prob
        if is_compact:
            new_json = json.dumps(aug_obj, ensure_ascii=False, separators=(",", ":"))
            fmt_desc = "compact minified JSON"
        else:
            new_json = json.dumps(aug_obj, ensure_ascii=False)
            fmt_desc = "standard JSON"

        keys_str = ", ".join(chosen)
        user_body = random.choice(self._PROMPT_TEMPLATES).format(
            fmt_desc=fmt_desc,
            keys_str=keys_str,
            enum_hint=enum_hint,
        )

        # Сохраняем системный блок и обертку <s>[INST] ... [/INST]
        bos_str = self.tokenizer.bos_token or "<s>"
        sys_prefix = bos_str
        if "[SYSTEM_PROMPT]" in prefix_text and "[/SYSTEM_PROMPT]" in prefix_text:
            end_sys = prefix_text.find("[/SYSTEM_PROMPT]") + len("[/SYSTEM_PROMPT]")
            sys_prefix = prefix_text[:end_sys]

        new_prefix = f"{sys_prefix}[INST]{user_body}[/INST]"
        new_target = f"{new_json}{eos_str}" if has_eos else new_json
        return new_prefix, new_target

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        rendered_prompt: str = row["rendered_prompt"]
        audio_embed = self._get_audio_tensor(row["feature_path"], row["recording_id"]).to(
            dtype=self.embed_weight.dtype
        )

        prefix_text, target_text = self._split_prefix_and_target(rendered_prompt)

        if self.augment_json:
            prefix_text, target_text = self._augment_json_pair(prefix_text, target_text)

        prompt_parts = prefix_text.split(self.audio_tag)
        seq_embeds: list[torch.Tensor] = []
        prefix_len = 0

        for i, part in enumerate(prompt_parts):
            if part:
                ids = self.tokenizer(part, add_special_tokens=False, return_tensors="pt").input_ids[0]
                seq_embeds.append(self.embed_weight[ids])
                prefix_len += ids.size(0)
            if i < len(prompt_parts) - 1:
                seq_embeds.append(audio_embed)
                prefix_len += audio_embed.size(0)

        target_ids = self.tokenizer(target_text, add_special_tokens=False, return_tensors="pt").input_ids[0]
        if target_ids.size(0) == 0:
            target_ids = torch.tensor([self.tokenizer.eos_token_id], dtype=torch.long)

        seq_embeds.append(self.embed_weight[target_ids])

        inputs_embeds = torch.cat(seq_embeds, dim=0)
        labels = torch.cat(
            [
                torch.full((prefix_len,), -100, dtype=torch.long),
                target_ids.to(dtype=torch.long),
            ],
            dim=0,
        )

        if inputs_embeds.size(0) > self.max_length:
            inputs_embeds = inputs_embeds[: self.max_length]
            labels = labels[: self.max_length]

        attention_mask = torch.ones(inputs_embeds.size(0), dtype=torch.long)
        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        

class TextMixHFDataset(Dataset):
    """Чисто текстовый SFT-датасет в родном Tekken v7 формате для удержания длинного контекста."""

    def __init__(
        self,
        dataset_name: str = "HuggingFaceH4/ultrachat_200k",
        split: str = "train_sft",
        tokenizer: Any = None,
        embed_weight: torch.Tensor = None,
        max_samples: int = 2800,
        max_length: int = 1024,
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.embed_weight = embed_weight
        self.max_length = max_length

        # Ставим чистый Tekken v7 шаблон без 250-токенного дефолтного системного промпта
        self.tokenizer.chat_template = TEKKEN_V7_CLEAN_TEMPLATE

        ds = load_dataset(dataset_name, split=split, streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=5000)

        self.samples: list[list[dict[str, str]]] = []
        for row in ds:
            msgs = row.get("messages") or row.get("conversation")
            if not msgs or len(msgs) < 2:
                continue
            clean_msgs = [
                {"role": m["role"], "content": str(m["content"])}
                for m in msgs
                if m.get("role") in ("system", "user", "assistant") and m.get("content")
            ]
            if any(m["role"] == "assistant" for m in clean_msgs):
                self.samples.append(clean_msgs)
            if len(self.samples) >= max_samples:
                break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        messages = self.samples[idx]
        seq_ids: list[torch.Tensor] = []
        seq_labels: list[torch.Tensor] = []

        for i, msg in enumerate(messages):
            sub_text = self.tokenizer.apply_chat_template(
                messages[: i + 1],
                tokenize=False,
                add_generation_prompt=False,
            )
            prev_text = (
                self.tokenizer.apply_chat_template(
                    messages[:i],
                    tokenize=False,
                    add_generation_prompt=False,
                )
                if i > 0
                else ""
            )

            full_ids = self.tokenizer(sub_text, add_special_tokens=False, return_tensors="pt").input_ids[0]
            if prev_text:
                prev_ids = self.tokenizer(prev_text, add_special_tokens=False, return_tensors="pt").input_ids[0]
                chunk_ids = full_ids[prev_ids.size(0) :]
            else:
                chunk_ids = full_ids

            if chunk_ids.size(0) == 0:
                continue

            seq_ids.append(chunk_ids)
            if msg["role"] == "assistant":
                seq_labels.append(chunk_ids.clone())
            else:
                seq_labels.append(torch.full_like(chunk_ids, -100))

        input_ids = torch.cat(seq_ids, dim=0)[: self.max_length]
        labels = torch.cat(seq_labels, dim=0)[: self.max_length]

        if (labels != -100).sum() == 0:
            return self.__getitem__((idx + 1) % len(self.samples))

        with torch.no_grad():
            inputs_embeds = self.embed_weight[input_ids]

        attention_mask = torch.ones(inputs_embeds.size(0), dtype=torch.long)
        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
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
    augment_json: bool = False,
) -> tuple[DataLoader, DataLoader | None, int, int]:
    def _split_repo_df(repo: str, limit: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        repo_df = load_manifest(repo)
        repo_df = repo_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        if limit > 0:
            repo_df = repo_df.iloc[:limit].reset_index(drop=True)

        n_val = max(1, int(len(repo_df) * val_ratio)) if val_ratio > 0 and len(repo_df) > 10 else 0
        if n_val > 0:
            return repo_df.iloc[n_val:].reset_index(drop=True), repo_df.iloc[:n_val].reset_index(drop=True)
        return repo_df, repo_df.iloc[:0]

    train_df, val_df = _split_repo_df(dataset_repo, max_samples)
    audio_train_parts: list[Dataset] = [
        MultimodalHFDataset(
            df=train_df,
            dataset_repo=dataset_repo,
            tokenizer=tokenizer,
            embed_weight_cpu=embed_weight_cpu,
            max_length=max_length,
            augment_json=augment_json,
        )
    ]
    audio_eval_parts: list[Dataset] = []
    if len(val_df) > 0:
        audio_eval_parts.append(
            MultimodalHFDataset(
                df=val_df,
                dataset_repo=dataset_repo,
                tokenizer=tokenizer,
                embed_weight_cpu=embed_weight_cpu,
                max_length=max_length,
                augment_json=False,
            )
        )

    if asr_dataset_repo:
        asr_train_df, asr_val_df = _split_repo_df(asr_dataset_repo, asr_max_samples)
        audio_train_parts.append(
            MultimodalHFDataset(
                df=asr_train_df,
                dataset_repo=asr_dataset_repo,
                tokenizer=tokenizer,
                embed_weight_cpu=embed_weight_cpu,
                max_length=max_length,
                augment_json=False,
            )
        )
        if len(asr_val_df) > 0:
            audio_eval_parts.append(
                MultimodalHFDataset(
                    df=asr_val_df,
                    dataset_repo=asr_dataset_repo,
                    tokenizer=tokenizer,
                    embed_weight_cpu=embed_weight_cpu,
                    max_length=max_length,
                    augment_json=False,
                )
            )

    combined_audio_ds: Dataset = (
        ConcatDataset(audio_train_parts) if len(audio_train_parts) > 1 else audio_train_parts[0]
    )

    if text_dataset_repo is not None and text_mix_ratio > 0.0:
        n_text_samples = max(1, int(round(len(combined_audio_ds) * text_mix_ratio)))

        text_train_dataset = TextMixHFDataset(
            dataset_name=text_dataset_repo,
            split="train_sft",
            tokenizer=tokenizer,
            embed_weight=embed_weight_cpu,
            max_samples=n_text_samples,
            max_length=max_length,
            seed=seed,
        )

        train_ds: Dataset = ConcatDataset([combined_audio_ds, text_train_dataset])
    else:
        train_ds = combined_audio_ds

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
    if audio_eval_parts:
        eval_ds: Dataset = ConcatDataset(audio_eval_parts) if len(audio_eval_parts) > 1 else audio_eval_parts[0]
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