from __future__ import annotations

import random
from typing import Any

import torch
from torch.utils.data import Dataset

from .base_pool import BaseAudioFeaturePool
from .pools import FleursASRPool, SilenceNoisePool
from .text_pool import UltraChatTextPool
from .types import AudioTurn, DEFAULT_CHAT_TEMPLATE_REPO, sync_chat_template


class DynamicMultimodalMixDataset(Dataset):
    """Динамический композитор мультимодальных и мультитёрн последовательностей."""

    def __init__(
        self,
        pools: dict[str, BaseAudioFeaturePool],
        pool_weights: dict[str, float],
        tokenizer: Any,
        embed_weight_cpu: torch.Tensor,
        silence_pool: SilenceNoisePool | None = None,
        text_pool: UltraChatTextPool | None = None,
        max_length: int = 1024,
        epoch_size: int = 20000,
        mode_probs: tuple[float, float, float, float, float] = (0.30, 0.22, 0.23, 0.18, 0.07),
        noise_pad_prob: float = 0.35,
        chat_template_repo: str = DEFAULT_CHAT_TEMPLATE_REPO
    ) -> None:
        self.pools = pools
        self.pool_names = list(pool_weights.keys())
        self.pool_weights = [pool_weights[k] for k in self.pool_names]
        self.tokenizer = tokenizer
        self.tokenizer.chat_template = sync_chat_template(self.tokenizer, source=chat_template_repo)
        self.embed_weight = embed_weight_cpu
        self.silence_pool = silence_pool
        self.text_pool = text_pool
        self.max_length = max_length
        self.epoch_size = epoch_size
        # Порядок режимов: (single, homo_multi, hetero_multi, needle_in_text, pure_text)
        self.mode_probs = mode_probs
        self.noise_pad_prob = noise_pad_prob
        self.audio_tag = "<|audio|>"

    def __len__(self) -> int:
        return self.epoch_size

    def _pick_pool(self) -> BaseAudioFeaturePool:
        name = random.choices(self.pool_names, weights=self.pool_weights, k=1)[0]
        return self.pools[name]

    def _maybe_pad_audio(self, turn: AudioTurn) -> AudioTurn:
        if self.silence_pool is None or not turn.audio_embeds or random.random() >= self.noise_pad_prob:
            return turn
        padded: list[torch.Tensor] = []
        for emb in turn.audio_embeds:
            parts: list[torch.Tensor] = []
            if random.random() < 0.65:
                parts.append(self.silence_pool.sample_pad_slice(4, 20))
            parts.append(emb)
            if random.random() < 0.65:
                parts.append(self.silence_pool.sample_pad_slice(4, 20))
            padded.append(torch.cat(parts, dim=0))
        turn.audio_embeds = padded
        return turn

    def _render_sequence(
        self,
        messages: list[dict[str, str]],
        ordered_audio_embeds: list[torch.Tensor],
        mask_until_msg_idx: int = 0,
    ) -> dict[str, torch.Tensor]:
        seq_embeds: list[torch.Tensor] = []
        seq_labels: list[torch.Tensor] = []
        audio_cursor = 0

        for i, msg in enumerate(messages):
            sub_text = self.tokenizer.apply_chat_template(
                messages[: i + 1], tokenize=False, add_generation_prompt=False
            )
            prev_text = (
                self.tokenizer.apply_chat_template(
                    messages[:i], tokenize=False, add_generation_prompt=False
                )
                if i > 0
                else ""
            )
            chunk_text = sub_text[len(prev_text) :]
            if not chunk_text:
                continue

            parts = chunk_text.split(self.audio_tag)
            chunk_parts: list[torch.Tensor] = []
            for p_idx, part in enumerate(parts):
                if part:
                    ids = self.tokenizer(part, add_special_tokens=False, return_tensors="pt").input_ids[0]
                    chunk_parts.append(self.embed_weight[ids])
                if p_idx < len(parts) - 1:
                    chunk_parts.append(ordered_audio_embeds[audio_cursor])
                    audio_cursor += 1

            if not chunk_parts:
                continue

            chunk_embeds = torch.cat(chunk_parts, dim=0)
            seq_embeds.append(chunk_embeds)

            if msg["role"] == "assistant" and i >= mask_until_msg_idx:
                target_ids = self.tokenizer(chunk_text, add_special_tokens=False, return_tensors="pt").input_ids[0]
                seq_labels.append(target_ids.to(dtype=torch.long))
            else:
                seq_labels.append(torch.full((chunk_embeds.size(0),), -100, dtype=torch.long))

        inputs_embeds = torch.cat(seq_embeds, dim=0)[: self.max_length]
        labels = torch.cat(seq_labels, dim=0)[: self.max_length]
        attention_mask = torch.ones(inputs_embeds.size(0), dtype=torch.long)

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        mode = random.choices(
            ("single", "homo_multi", "hetero_multi", "needle_in_text", "pure_text"),
            weights=self.mode_probs,
            k=1,
        )[0]

        if mode == "pure_text" and self.text_pool is not None and len(self.text_pool) > 0:
            dialog = self.text_pool.sample_full_dialog()
            sample = self._render_sequence(dialog, [], mask_until_msg_idx=0)
            if (sample["labels"] != -100).sum() > 0:
                return sample

        messages: list[dict[str, str]] = []
        audio_embeds: list[torch.Tensor] = []
        mask_until = 0

        if mode == "needle_in_text" and self.text_pool is not None and len(self.text_pool) > 0:
            prefix = self.text_pool.sample_assistant_terminated_prefix(target_chars=1650)
            messages.extend(prefix)
            mask_until = len(messages)  # Весь текстовый префикс закрыт labels=-100
            turn = self._maybe_pad_audio(self._pick_pool().sample_turn())
            messages.append({"role": "user", "content": turn.user_content})
            messages.append({"role": "assistant", "content": turn.assistant_content})
            audio_embeds.extend(turn.audio_embeds)

        elif mode == "homo_multi":
            pool = self._pick_pool()
            for _ in range(random.randint(2, 4)):
                turn = pool.sample_turn(force_repeater=isinstance(pool, FleursASRPool))
                turn = self._maybe_pad_audio(turn)
                messages.append({"role": "user", "content": turn.user_content})
                messages.append({"role": "assistant", "content": turn.assistant_content})
                audio_embeds.extend(turn.audio_embeds)

        elif mode == "hetero_multi":
            for _ in range(random.randint(2, 4)):
                if self.silence_pool is not None and random.random() < 0.15:
                    turn = self.silence_pool.sample_turn()
                else:
                    turn = self._maybe_pad_audio(self._pick_pool().sample_turn())
                messages.append({"role": "user", "content": turn.user_content})
                messages.append({"role": "assistant", "content": turn.assistant_content})
                audio_embeds.extend(turn.audio_embeds)

        else:  # single
            turn = self._maybe_pad_audio(self._pick_pool().sample_turn())
            messages.append({"role": "user", "content": turn.user_content})
            messages.append({"role": "assistant", "content": turn.assistant_content})
            audio_embeds.extend(turn.audio_embeds)

        sample = self._render_sequence(messages, audio_embeds, mask_until_msg_idx=mask_until)
        if (sample["labels"] != -100).sum() == 0:
            return self.__getitem__((idx + 1) % self.epoch_size)
        return sample