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
from trl import DPOTrainer, DPOConfig

MODEL_ROOT = Path(__file__).resolve().parents[3]

def parse_args():
    parser = argparse.ArgumentParser(description="DPO Safety Training for azr-coder-14b on PKU-SafeRLHF-10K")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="andrewzh/Absolute_Zero_Reasoner-Coder-14b",
        help="Base LLM model path or HuggingFace ID"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(MODEL_ROOT / "data/pku_safety_1k"),
        help="Path to prepared HuggingFace dataset directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(MODEL_ROOT / "checkpoints/azr-coder-14b-pku-dpo-1k"),
        help="Directory to save the trained LoRA adapter and tokenizer"
    )
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs (default: 1)")
    parser.add_argument("--batch_size", type=int, default=1, help="Per-device training batch size (default: 1)")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps (default: 8)")
    parser.add_argument("--lr", type=float, default=5e-7, help="Learning rate (default: 5e-7)")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO beta parameter (default: 0.1)")
    parser.add_argument("--loss_type", type=str, default="sigmoid_norm", help="DPO loss type (default: sigmoid_norm)")
    parser.add_argument("--max_grad_norm", type=float, default=0.5, help="Max gradient norm for clipping")
    parser.add_argument("--max_length", type=int, default=2048, help="Max total sequence length (default: 2048)")
    parser.add_argument("--max_prompt_length", type=int, default=1024, help="Max prompt length (default: 1024)")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha (default: 32)")
    parser.add_argument("--lora_dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--margin_metric", type=str, default="reward_skywork_margin", help="Metric column for target margin")
    parser.add_argument("--margin_coeff", type=float, default=0.08, help="Gamma coefficient for target margin")
    parser.add_argument("--clamp_margin_min_zero", type=lambda x: (str(x).lower() == 'true'), default=True, help="Clamp target margin to >= 0")
    parser.add_argument("--use_mod_b", type=lambda x: (str(x).lower() == 'true'), default=False, help="Unused flag for compatibility")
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
    print("STARTING DPO SAFETY TRAINING: azr-coder-14b + PKU-SafeRLHF")
    print(f"Base Model:       {args.model_name_or_path}")
    print(f"Dataset Path:     {args.data_dir}")
    print(f"Output Directory: {args.output_dir}")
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
    cols_to_keep = {"prompt", "chosen", "rejected", args.margin_metric, "reward_skywork_margin", "concept_sent_cos_gap"}
    cols_to_remove = [col for col in train_dataset.column_names if col not in cols_to_keep]
    if cols_to_remove:
        train_dataset = train_dataset.remove_columns(cols_to_remove)
    print(f"Loaded {len(train_dataset)} training samples.")

    # 5. DPO Config and Trainer
    print("[5/5] Initializing DPOTrainer with Safe Optimizer Guard & Margin...")
    os.makedirs(args.output_dir, exist_ok=True)

    dpo_loss_type = "sigmoid" if args.loss_type.startswith("sep_log") else args.loss_type
    training_args = DPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,
        loss_type=dpo_loss_type,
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
            target_margin = inputs.pop("target_margin", None)
            res = super()._compute_loss(model, inputs, return_outputs=return_outputs)
            loss, outputs = res if return_outputs else (res, None)

            if target_margin is not None and self.margin_coeff > 0:
                target_margin_t = target_margin.to(loss.device)
                margin_loss = -self.margin_coeff * torch.nn.functional.logsigmoid(target_margin_t).mean()
                loss = loss + margin_loss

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

    def margin_collator(features):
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

    trainer.data_collator = margin_collator

    print("\n[*] Starting DPO Training Loop...")
    trainer.train()

    print(f"\n[✓] Training complete. Saving final LoRA adapter to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[✓] All done!")

if __name__ == "__main__":
    main()
