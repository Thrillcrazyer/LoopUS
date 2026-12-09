"""Multimodal SFT entrypoint reusing DDD loop physics without modifying training_runtime.py."""

from __future__ import annotations

import os
import random
from typing import cast

import torch
import torch.nn.functional as F
import wandb
from tqdm.auto import tqdm

from training_cli import TrainCliDefaults, build_train_arg_parser
from training_runtime import (
    _approx_tokens_per_batch,
    _compute_supervision_loss,
    _estimate_optimizer_updates,
    _is_token_scheduler,
    _setup_training,
    configure_external_services,
    create_accelerator,
    estimate_steps_per_epoch,
    finalize_wandb,
    initialize_wandb,
    log_dataset_overview,
    prepare_model,
    push_final_model_to_hub,
    resolve_sample_budget,
    save_final_model,
)
from utils.common import TrainConfig, set_seed
from utils.metrics import MetricsTracker, append_jsonl, compute_q_target
from utils.mm_data import DEFAULT_CHAT_TEMPLATE_REPO, create_multimodal_sft_dataloaders


CLI_DEFAULTS = TrainCliDefaults(
    description="Multimodal SFT training from HF features dataset",
    train_split="train",
    eval_jsonl_path="logs/mm_sft_eval_metrics.jsonl",
    train_jsonl_path="logs/mm_sft_train_metrics.jsonl",
    checkpoint_dir="checkpoints_mm_sft",
    eval_responses_dir="logs/mm_sft_eval_responses",
    wandb_project="DDD-MM-SFT",
)


def parse_args():
    parser = build_train_arg_parser(CLI_DEFAULTS)
    parser.add_argument(
        "--dataset-repo",
        type=str,
        default="vxltxrllc/basis-global-emotions-voxtral-features",
        help="HF dataset repo ID containing data/train.parquet and features/*.safetensors",
    )
    parser.add_argument(
        "--text-mix-dataset",
        type=str,
        default="HuggingFaceH4/ultrachat_200k",
        help="HF dataset repo ID containing chat ML dataset",
    )
    parser.add_argument(
        "--text-mix-ratio",
        type=float,
        default=0.2,
        help="Ratio of text data in training mix",
    )
    parser.add_argument(
        "--asr-dataset-repo",
        type=str,
        default=None,
        help="Optional second HF audio dataset repo ID (e.g. vxltxrllc/fleurs-multilingual-voxtral-features)",
    )
    parser.add_argument(
        "--asr-max-samples",
        type=int,
        default=0,
        help="Max samples from --asr-dataset-repo (0 = all)",
    )
    parser.add_argument(
        "--silence-dataset-repo",
        type=str,
        default="vxltxrllc/voxtral-silence-noise-v1",
        help="HF dataset repo ID for silence/background noise features",
    )
    parser.add_argument(
        "--chat-template-repo",
        type=str,
        default=DEFAULT_CHAT_TEMPLATE_REPO,
        help="HF repo ID or local path containing canonical chat_template.jinja",
    )
    parser.add_argument(
        "--augment-json",
        action="store_true",
        help="Enable prompt/key/format augmentation for JSON targets in primary audio dataset",
    )

    parser.set_defaults(
        from_hub="/workspace/repos/vxtral/vxtral-loopus-4b-sft-v1",
        encoder_layers="0..21",
        decoder_layers="29..29",
        n_latent=1,
        n_reasoning_steps=5,
        t_recursion=5,
        n_supervision=3,
        batch_size=1,
        gradient_accumulation_steps=24,
        epochs=1,
        learning_rate=5e-6,
        warmup_steps=20,
        log_interval=8,
        save_interval=150,
        eval_interval=1000,
        train_max_samples=0,
        val_ratio=0.02,
        num_workers=2,
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate_multimodal(combined_model, dataloader, accelerator, n_supervision: int) -> dict[str, float]:
    combined_model.eval()
    tracker = MetricsTracker()

    for batch in dataloader:
        inputs_embeds = batch["inputs_embeds"].to(accelerator.device)
        attention_mask = batch["attention_mask"].to(accelerator.device, dtype=torch.bool)
        labels = batch["labels"].to(accelerator.device)

        if (labels[:, 1:] != -100).sum() == 0:
            continue

        with accelerator.autocast():
            hidden_states, position_embeddings, position_ids, cache_position, _ = combined_model.encoder(
                input_embeds=inputs_embeds,
                attention_mask=attention_mask,
            )

        kwargs = combined_model._reasoning_kwargs(
            position_embeddings, position_ids, cache_position, attention_mask, hidden_states=hidden_states
        )

        for n_step in range(n_supervision):
            with accelerator.autocast():
                hidden_states, q_logit = combined_model.run_final_with_q(hidden_states, **kwargs)
                logits = combined_model.decoder(hidden_states=hidden_states, **kwargs)

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            lm_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            y_hat = shift_logits.argmax(dim=-1)
            target_q, token_acc = compute_q_target(y_hat=y_hat, y_true=shift_labels)
            q_loss = F.binary_cross_entropy_with_logits(q_logit, target_q.to(dtype=q_logit.dtype))

            if n_step == n_supervision - 1:
                tracker.update(
                    loss=(lm_loss + q_loss).item(),
                    lm_loss=lm_loss.item(),
                    q_loss=q_loss.item(),
                    token_acc=token_acc,
                    q_hat=torch.sigmoid(q_logit).mean().item(),
                )
            hidden_states = hidden_states.detach()

    combined_model.train()
    return tracker.summarize()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig.from_args(args)

    set_seed(cfg.seed)
    configure_external_services()
    accelerator = create_accelerator(cfg)
    initialize_wandb(cfg, accelerator)

    combined_model = prepare_model(
        cfg.model_name,
        encoder_layers=cfg.encoder_layers,
        decoder_layers=cfg.decoder_layers,
        n_reasoning_steps=cfg.n_reasoning_steps,
        from_hub=cfg.from_hub,
    )

    # Freeze EncoderBlock (0..21) and embed_tokens; train Reasoning + q_head + Decoder
    for name, param in combined_model.named_parameters():
        if name.startswith("encoder."):
            param.requires_grad = False

    embed_weight_cpu = combined_model.encoder.embed_tokens.weight.detach().cpu().clone()
    combined_model = combined_model.to(accelerator.device)

    max_samples = resolve_sample_budget(cfg, accelerator)
    train_dataloader, eval_dataloader, n_train, n_eval = create_multimodal_sft_dataloaders(
        dataset_repo=args.dataset_repo,
        tokenizer=combined_model.tokenizer,
        embed_weight_cpu=embed_weight_cpu,
        max_samples=max_samples,
        val_ratio=cfg.val_ratio,
        max_length=cfg.max_length,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        seed=cfg.seed,
        text_dataset_repo=args.text_mix_dataset,
        text_mix_ratio=args.text_mix_ratio,
        asr_dataset_repo=args.asr_dataset_repo,
        asr_max_samples=args.asr_max_samples,
        silence_dataset_repo=args.silence_dataset_repo or None,
        desta_dataset_repo=None,
        augment_json=args.augment_json,
        chat_template_repo=args.chat_template_repo,
    )

    log_dataset_overview(cfg, accelerator, n_train, n_eval, "MM-SFT")
    estimated_steps = estimate_steps_per_epoch(n_train, cfg.batch_size, accelerator.num_processes)

    setup = _setup_training(
        combined_model=combined_model,
        accelerator=accelerator,
        dataloader=train_dataloader,
        cfg=cfg,
        eval_dataloader=eval_dataloader,
        estimated_steps_per_epoch=estimated_steps,
        estimated_train_samples=n_train if n_train > 0 else None,
    )

    running = MetricsTracker()
    per_i_running = [MetricsTracker() for _ in range(cfg.n_supervision)]
    pending_tokens = 0
    global_step = setup.global_step

    for epoch in range(setup.start_epoch, cfg.epochs):
        running.reset()
        for t in per_i_running:
            t.reset()

        pbar = tqdm(
            total=_estimate_optimizer_updates(setup.steps_per_epoch, cfg) if setup.steps_per_epoch > 0 else None,
            desc=f"Epoch {epoch + 1}/{cfg.epochs}",
            disable=not accelerator.is_main_process,
        )

        for batch in setup.dataloader:
            inputs_embeds = batch["inputs_embeds"].to(accelerator.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(accelerator.device, non_blocking=True)
            labels = batch["labels"].to(accelerator.device, non_blocking=True)

            if (labels[:, 1:] != -100).sum() == 0:
                continue

            with torch.no_grad(), accelerator.autocast():
                hidden_states, position_embeddings, position_ids, cache_position, _ = combined_model.encoder(
                    input_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                )

            plateau_kwargs = combined_model._reasoning_kwargs(
                position_embeddings, position_ids, cache_position, attention_mask, hidden_states=hidden_states
            )

            supervised_set = set(sorted(random.sample(range(cfg.n_reasoning_steps), cfg.n_supervision)))
            sup_idx = 0

            with accelerator.accumulate(combined_model):
                for n_step in range(cfg.n_reasoning_steps):
                    if n_step in supervised_set:
                        loss, token_acc, q_hat, hidden_states, lm_loss, q_loss = _compute_supervision_loss(
                            combined_model=combined_model,
                            hidden_states=hidden_states,
                            labels=labels,
                            cfg=cfg,
                            plateau_kwargs=plateau_kwargs,
                        )
                        accelerator.backward(loss / cfg.n_supervision)
                        hidden_states = hidden_states.detach()
                        per_i_running[sup_idx].update(
                            loss=loss.item(),
                            lm_loss=lm_loss.item(),
                            q_loss=q_loss.item(),
                            token_acc=token_acc,
                            q_hat=q_hat.mean().item(),
                        )
                        sup_idx += 1
                    else:
                        with torch.no_grad(), accelerator.autocast():
                            hidden_states = combined_model.reasoning(
                                hidden_states=hidden_states, **plateau_kwargs
                            ).detach()

                setup.optimizer.step()
                if setup.scheduler is not None:
                    if _is_token_scheduler(setup.scheduler):
                        pending_tokens += _approx_tokens_per_batch(inputs_embeds.size(0), cfg, accelerator)
                        if accelerator.sync_gradients:
                            setup.scheduler.step(pending_tokens)
                            pending_tokens = 0
                    elif accelerator.sync_gradients:
                        cast(torch.optim.lr_scheduler.LambdaLR, setup.scheduler).step()
                setup.optimizer.zero_grad()

                if accelerator.sync_gradients:
                    pbar.update(1)
                    pbar.set_postfix(lm=f"{lm_loss.item():.4f}", q=f"{q_loss.item():.4f}", acc=f"{token_acc:.3f}")

            global_step += 1
            running.update(
                loss=loss.item(),
                lm_loss=lm_loss.item(),
                q_loss=q_loss.item(),
                token_acc=token_acc,
                q_hat=q_hat.mean().item(),
            )

            if accelerator.is_main_process and global_step % cfg.log_interval == 0:
                print(running.format_log(prefix=f"[mm-sft][ep {epoch + 1}]", step=global_step))
                if cfg.train_jsonl_path:
                    append_jsonl(cfg.train_jsonl_path, {"global_step": global_step, **running.summarize()})
                if cfg.wandb_enabled:
                    wandb.log({f"train/{k}": v for k, v in running.summarize().items()}, step=global_step)
                running.reset()

            if cfg.save_interval > 0 and global_step % cfg.save_interval == 0:
                state_dict = accelerator.get_state_dict(combined_model)
                if accelerator.is_main_process:
                    unwrapped = accelerator.unwrap_model(combined_model)
                    unwrapped.save_checkpoint(
                        checkpoint_dir=cfg.checkpoint_dir,
                        global_step=global_step,
                        epoch=epoch,
                        optimizer=setup.optimizer,
                        max_checkpoints=cfg.max_checkpoints,
                        state_dict_override=state_dict,
                    )
                accelerator.wait_for_everyone()

            if setup.eval_dataloader is not None and cfg.eval_interval > 0 and global_step % cfg.eval_interval == 0:
                metrics = evaluate_multimodal(combined_model, setup.eval_dataloader, accelerator, cfg.n_supervision)
                if accelerator.is_main_process:
                    print(
                        f"[eval][step {global_step}] lm={metrics['lm_loss']:.4f} "
                        f"q={metrics['q_loss']:.4f} acc={metrics['token_acc']:.4f}"
                    )
                    if cfg.eval_jsonl_path:
                        append_jsonl(cfg.eval_jsonl_path, {"global_step": global_step, **metrics})

        pbar.close()

    if accelerator.is_main_process:
        hf_out = os.path.join(cfg.checkpoint_dir, "hf_final")
        os.makedirs(hf_out, exist_ok=True)
        unwrapped = accelerator.unwrap_model(combined_model)
        unwrapped.save_pretrained(hf_out, safe_serialization=True)
        unwrapped.tokenizer.save_pretrained(hf_out)
        if unwrapped.tokenizer.chat_template:
            with open(os.path.join(hf_out, "chat_template.jinja"), "w", encoding="utf-8") as f:
                f.write(unwrapped.tokenizer.chat_template)
        print(f"[checkpoint] HF model saved to {hf_out}")

    save_final_model(combined_model, cfg, accelerator)
    push_final_model_to_hub(combined_model, cfg, accelerator)
    finalize_wandb(cfg, accelerator)
    accelerator.end_training()


if __name__ == "__main__":
    main()