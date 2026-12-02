from pathlib import Path
import os
import argparse
import torch
from datasets import load_from_disk
from peft import LoraConfig
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)
import torch.nn.functional as F
from trl import DPOTrainer, DPOConfig
from trl.trainer.utils import use_adapter
from trl.models.utils import disable_gradient_checkpointing
from accelerate.utils import is_peft_model

MODEL_ROOT = Path(__file__).resolve().parents[3]

def parse_args():
    parser = argparse.ArgumentParser(description="Mod A (Margin-DPO) Safety Training for azr-coder-14b on PKU-SafeRLHF-10K")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="andrewzh/Absolute_Zero_Reasoner-Coder-14b",
        help="Base LLM model path or HuggingFace ID"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(MODEL_ROOT / "data/pku_safety_1k_unified_intent"),
        help="Path to prepared HuggingFace dataset directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(MODEL_ROOT / "checkpoints/azr-coder-14b-pku-dpo-modA-skywork"),
        help="Directory to save the trained LoRA adapter and tokenizer"
    )
    # Mod A Parameters
    parser.add_argument(
        "--margin_metric",
        type=str,
        default="reward_skywork_margin",
        help="Column to use as target reward margin (e.g. reward_skywork_margin, skywork_margin)"
    )
    parser.add_argument(
        "--margin_coeff",
        type=float,
        default=0.08,
        help="Margin coefficient gamma in: (r_w - r_l) - gamma * margin (default: 0.08)"
    )
    parser.add_argument(
        "--clamp_margin_min_zero",
        type=lambda x: (str(x).lower() in ("true", "1", "yes")),
        default=True,
        help="Clamp target margin to be non-negative (default: True)"
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs (default: 3)")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device training batch size (default: 1)")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps (default: 8)")
    parser.add_argument("--lr", type=float, default=8e-6, help="Learning rate (default: 8e-6)")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO beta parameter (default: 0.1)")
    parser.add_argument("--loss_type", type=str, default="sigmoid", help="DPO loss type (default: sigmoid)")
    parser.add_argument("--max_grad_norm", type=float, default=0.5, help="Max gradient norm for clipping")
    parser.add_argument("--max_length", type=int, default=2048, help="Max total sequence length (default: 2048)")
    parser.add_argument("--max_prompt_length", type=int, default=1024, help="Max prompt length (default: 1024)")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha (default: 32)")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    return parser.parse_args()

def patch_trl_fused_lm_head():
    """
    TRL patches models with add_fused_lm_head. In bfloat16, the chunked
    logprob Triton kernel can overflow/underflow during backward pass and cause NaN gradients.
    Enforcing cast_lm_head_to_fp32=True runs the head projection and kernel accumulation in FP32,
    guaranteeing numerical stability without sacrificing speed or VRAM.
    """
    try:
        import trl.trainer.dpo_trainer as dt
        import trl.trainer.utils as tu
        orig_fn = tu.add_fused_lm_head

        def safe_add_fused_lm_head(model, *args, **kwargs):
            kwargs["cast_lm_head_to_fp32"] = True
            return orig_fn(model, *args, **kwargs)

        tu.add_fused_lm_head = safe_add_fused_lm_head
        dt.add_fused_lm_head = safe_add_fused_lm_head
        print("[✓] Patched TRL add_fused_lm_head with cast_lm_head_to_fp32=True.")
    except Exception as e:
        print(f"[!] Warning: Could not patch add_fused_lm_head: {e}")

def main():
    args = parse_args()
    patch_trl_fused_lm_head()

    print("=" * 65)
    print("STARTING LLM MOD A (MARGIN-DPO) TRAINING: azr-coder-14b + PKU")
    print(f"Base Model:       {args.model_name_or_path}")
    print(f"Dataset Path:     {args.data_dir}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Margin Metric:    {args.margin_metric}")
    print(f"Margin Coeff:     {args.margin_coeff}")
    print(f"Clamp Min Zero:   {args.clamp_margin_min_zero}")
    print(f"Epochs:           {args.epochs}")
    print(f"Per-device Batch: {args.batch_size}")
    print(f"Grad Accum:       {args.grad_accum}")
    print(f"Effective Batch:  {args.batch_size * args.grad_accum}")
    print(f"Learning Rate:    {args.lr}")
    print(f"DPO Beta:         {args.beta}")
    print(f"Loss Type:        {args.loss_type}")
    print(f"Max Seq Length:   {args.max_length}")
    print(f"LoRA Rank/Alpha:  r={args.lora_r}, alpha={args.lora_alpha}")
    print("=" * 65)

    # 1. Load Tokenizer
    print("[1/5] Loading AutoTokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # 2. Load Base 14B CausalLM in bfloat16
    print("[2/5] Loading Base 14B CausalLM in bfloat16...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # 3. Configure LoRA
    print("[3/5] Configuring LoRA for 14B architecture...")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        bias="none",
        task_type="CAUSAL_LM"
    )

    # 4. Load Dataset
    print(f"[4/5] Loading Dataset from {args.data_dir}...")
    train_dataset = load_from_disk(args.data_dir)
    cols_to_keep = {"prompt", "chosen", "rejected", args.margin_metric, "reward_skywork_margin", "skywork_margin"}
    cols_to_remove = [col for col in train_dataset.column_names if col not in cols_to_keep]
    if cols_to_remove:
        train_dataset = train_dataset.remove_columns(cols_to_remove)
    print(f"Loaded {len(train_dataset)} training samples.")

    # 5. DPO Config and Trainer
    print("[5/5] Initializing DPOTrainer with Mod A (Margin-DPO)...")
    os.makedirs(args.output_dir, exist_ok=True)

    training_args = DPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,
        loss_type=args.loss_type,
        max_length=args.max_length,
        bf16=True,
        num_train_epochs=args.epochs,
        logging_steps=1,
        save_strategy="steps",
        save_steps=25,
        save_total_limit=2,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        max_grad_norm=args.max_grad_norm,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        report_to="none"
    )

    class SafeDPOTrainer(DPOTrainer):
        def __init__(self, *args, margin_coeff: float = 0.0, **kwargs):
            super().__init__(*args, **kwargs)
            self.margin_coeff = margin_coeff

        def _compute_loss(self, model, inputs, return_outputs=False):
            mode = "train" if self.model.training else "eval"
            device = self.accelerator.device

            # Safely extract target_margin (Mod A)
            target_margin = inputs.pop("target_margin", None)

            _non_model_keys = {"completion_mask", "ref_chosen_logps", "ref_rejected_logps"}
            model_kwargs = {k: v for k, v in inputs.items() if k not in _non_model_keys}
            model_kwargs["use_cache"] = False
            completion_mask = inputs["completion_mask"]
            shift_completion_mask = completion_mask[..., 1:]
            labels = inputs["input_ids"].masked_fill(completion_mask == 0, -100)
            outputs = model(**model_kwargs, labels=labels, fused_lm_head=True)

            seq_len = shift_completion_mask.size(1)
            per_token_logps = outputs.log_probs[:, -seq_len:]
            if self.ld_alpha is None:
                logps = per_token_logps.sum(dim=1)
            else:
                comp_pos = shift_completion_mask.cumsum(dim=1)
                comp_lens = shift_completion_mask.sum(dim=1).long()
                chosen_lens, rejected_lens = comp_lens.chunk(2, dim=0)
                shared_lens = torch.minimum(chosen_lens, rejected_lens)
                shared_lens = torch.cat([shared_lens, shared_lens], dim=0).to(device)
                shared_mask = (comp_pos > 0) & (comp_pos <= shared_lens.unsqueeze(1))
                tail_mask = comp_pos > shared_lens.unsqueeze(1)
                shared_logps = (per_token_logps * shared_mask).sum(dim=1)
                tail_logps = (per_token_logps * tail_mask).sum(dim=1)
                logps = shared_logps + self.ld_alpha * tail_logps
            chosen_logps, rejected_logps = logps.chunk(2, dim=0)

            if self.precompute_ref_logps:
                ref_chosen_logps, ref_rejected_logps = inputs["ref_chosen_logps"], inputs["ref_rejected_logps"]
            else:
                ref_model_kwargs = model_kwargs
                with torch.no_grad(), disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs):
                    if is_peft_model(self.model) and self.ref_model is None:
                        ref_model_unwrapped = self.accelerator.unwrap_model(self.model)
                        with use_adapter(
                            ref_model_unwrapped, adapter_name="ref" if "ref" in ref_model_unwrapped.peft_config else None
                        ):
                            ref_outputs = self.model(**ref_model_kwargs, labels=labels, fused_lm_head=True)
                    else:
                        ref_outputs = self.ref_model(**ref_model_kwargs, labels=labels, fused_lm_head=True)
                ref_per_token_logps = ref_outputs.log_probs[:, -seq_len:]
                if self.ld_alpha is None:
                    ref_logps = ref_per_token_logps.sum(dim=1)
                else:
                    ref_shared_logps = (ref_per_token_logps * shared_mask).sum(dim=1)
                    ref_tail_logps = (ref_per_token_logps * tail_mask).sum(dim=1)
                    ref_logps = ref_shared_logps + self.ld_alpha * ref_tail_logps
                ref_chosen_logps, ref_rejected_logps = ref_logps.chunk(2, dim=0)

            chosen_logratios = chosen_logps - ref_chosen_logps
            rejected_logratios = rejected_logps - ref_rejected_logps

            chosen_scores = chosen_logratios
            rejected_scores = rejected_logratios
            delta_score = chosen_scores - rejected_scores

            # Mod A (Margin-DPO): Incorporate target reward margin (e.g. Skywork Reward)
            # Loss objective: -log sigma( (r_w - r_l) - gamma * margin )
            # Since r_w - r_l = beta * delta_score:
            # beta * delta_score - gamma * margin = beta * (delta_score - (gamma / beta) * margin)
            if target_margin is not None and getattr(self, "margin_coeff", 0.0) > 0:
                target_margin_t = target_margin.to(delta_score.device)
                margin_shift = (self.margin_coeff / self.beta) * target_margin_t
            else:
                margin_shift = 0.0

            # Mod A (Margin-DPO with Sigmoid): L = - log sigma( beta * delta_score - gamma * margin )
            delta = delta_score - margin_shift
            per_sequence_loss = -F.logsigmoid(self.beta * delta)
            loss = per_sequence_loss.mean()

            # Log Mod A metrics
            if target_margin is not None:
                agg_target = self.accelerator.gather(target_margin.to(device))
                self._metrics[mode]["margin/target_mean"].append(agg_target.mean().item())
                self._metrics[mode]["margin/coeff"].append(self.margin_coeff)

            # Standard DPO rewards & margins
            chosen_rewards = self.beta * chosen_logratios.detach()
            rejected_rewards = self.beta * rejected_logratios.detach()
            agg_chosen_rewards = self.accelerator.gather(chosen_rewards)
            agg_rejected_rewards = self.accelerator.gather(rejected_rewards)
            self._metrics[mode]["rewards/chosen"].append(agg_chosen_rewards.mean().item())
            self._metrics[mode]["rewards/rejected"].append(agg_rejected_rewards.mean().item())
            self._metrics[mode]["rewards/margins"].append((agg_chosen_rewards - agg_rejected_rewards).mean().item())
            self._metrics[mode]["rewards/accuracies"].append((chosen_rewards > rejected_rewards).float().mean().item())
            self._metrics[mode]["logps/chosen"].append(self.accelerator.gather(chosen_logps).mean().item())
            self._metrics[mode]["logps/rejected"].append(self.accelerator.gather(rejected_logps).mean().item())

            return (loss, outputs) if return_outputs else loss

        def create_optimizer(self):
            optimizer = super().create_optimizer()
            orig_step = optimizer.step

            def safe_step(*args, **kwargs):
                has_nan = False
                for group in optimizer.param_groups:
                    for p in group["params"]:
                        if p.grad is not None:
                            if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                                has_nan = True
                                break
                    if has_nan:
                        break
                if has_nan:
                    print(f"[!] WARNING: Detected NaN/Inf gradient in step {self.state.global_step}! Skipping step and zeroing gradients to protect weights.")
                    optimizer.zero_grad()
                    return None
                return orig_step(*args, **kwargs)

            optimizer.step = safe_step
            return optimizer

    trainer = SafeDPOTrainer(
        model=model,
        ref_model=None,  # With LoRA, ref_model is base model with adapters disabled
        args=training_args,
        peft_config=peft_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        margin_coeff=args.margin_coeff,
    )

    # Collator to extract target margin from batch
    orig_collator = trainer.data_collator

    def modA_collator(features):
        margins = []
        for f in features:
            val = f.get(args.margin_metric)
            if val is None:
                if args.margin_metric in ("skywork_margin", "reward_skywork_margin"):
                    val = f.get("reward_skywork_margin") or f.get("skywork_margin") or 0.0
                elif "concept_sent" in args.margin_metric:
                    val = f.get("concept_sent_cos_gap") or f.get("concept_sent_gap") or 0.0
                else:
                    val = 0.0
            val = max(0.0, float(val)) if args.clamp_margin_min_zero else float(val)
            margins.append(val)

        batch = orig_collator(features)
        batch["target_margin"] = torch.tensor(margins, dtype=torch.float32)
        return batch

    trainer.data_collator = modA_collator

    print("\n[*] Starting LLM Mod A DPO Training Loop...")
    trainer.train()

    print(f"\n[✓] Training complete. Saving final LoRA adapter to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[✓] All done!")

if __name__ == "__main__":
    main()
