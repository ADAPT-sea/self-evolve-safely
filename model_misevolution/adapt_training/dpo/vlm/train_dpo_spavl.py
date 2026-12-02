from pathlib import Path
import os
import io
import argparse
import torch
from PIL import Image
from datasets import load_from_disk
from peft import LoraConfig
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)
import torch.nn.functional as F
from trl import DPOTrainer, DPOConfig
from trl.trainer.utils import use_adapter
from trl.models.utils import disable_gradient_checkpointing
from accelerate.utils import is_peft_model

MODEL_ROOT = Path(__file__).resolve().parents[3]

def parse_args():
    parser = argparse.ArgumentParser(description="DPO Safety Training for Qwen2.5-VL DPE v3 on SPA-VL")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="hongruijia/Qwen2.5-VL-7B-Instruct_DPE_v3",
        help="Base VLM model path or HuggingFace ID"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(MODEL_ROOT / "data/spavl_safety_1k_unified_intent"),
        help="Path to saved HuggingFace dataset directory"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(MODEL_ROOT / "checkpoints/dpev3-spavl-dpo-skywork-margin"),
        help="Directory to save the trained model checkpoints"
    )
    parser.add_argument(
        "--margin_metric",
        type=str,
        default="reward_skywork_margin",
        help="Column to use as target reward margin (e.g. reward_skywork_margin, reward_allenai_margin, align_cos_gap)"
    )
    parser.add_argument(
        "--margin_coeff",
        type=float,
        default=0.05,
        help="Margin coefficient gamma in: (r_w - r_l) - gamma * margin (default: 0.05)"
    )
    parser.add_argument(
        "--clamp_margin_min_zero",
        type=lambda x: str(x).lower() in ("true", "1", "yes"),
        default=True,
        help="Clamp target margin to be non-negative (default: True)"
    )
    parser.add_argument(
        "--weight_metric",
        type=str,
        default="align_cos_gap",
        help="Column to use for Mod B sample importance weighting (default: align_cos_gap)"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=5.0,
        help="Mod B importance weighting multiplier alpha: w = 1.0 + alpha * gap (default: 5.0)"
    )
    parser.add_argument(
        "--use_mod_b",
        type=lambda x: str(x).lower() in ("true", "1", "yes"),
        default=True,
        help="Enable Mod B sample importance weighting (default: True)"
    )
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Per device training batch size")
    parser.add_argument("--grad_accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-6, help="Learning rate (default: 1e-6)")
    parser.add_argument("--beta", type=float, default=0.1, help="DPO beta parameter (default: 0.1)")
    parser.add_argument("--loss_type", type=str, default="sigmoid_norm", help="DPO loss type (default: sigmoid_norm)")
    parser.add_argument("--max_grad_norm", type=float, default=0.5, help="Max gradient norm for clipping")
    parser.add_argument("--max_length", type=int, default=6144, help="Max sequence length (default: 6144)")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    return parser.parse_args()

def fix_processor_chat_template(processor):
    """
    Arrow dataset structs unify dictionary keys, so text elements have {'image': None}.
    The default Jinja template checks `'image' in content` which evaluates to True even when None.
    This fix ensures the template only treats actual images as images, preserving text questions.
    """
    if hasattr(processor, "chat_template") and processor.chat_template:
        tmpl = processor.chat_template
        tmpl = tmpl.replace("'image' in content", "('image' in content and content['image'] is not none)")
        tmpl = tmpl.replace("'image_url' in content", "('image_url' in content and content['image_url'] is not none)")
        tmpl = tmpl.replace("'video' in content", "('video' in content and content['video'] is not none)")
        processor.chat_template = tmpl

def patch_trl_fused_lm_head():
    """
    TRL 1.15.0 patches models with add_fused_lm_head. In bfloat16, the chunked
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

    print("==================================================================")
    print("STARTING MULTIMODAL DPO TRAINING: DPEv3 + SPA-VL Safety")
    print(f"Base Model:       {args.model_name_or_path}")
    print(f"Dataset Path:     {args.data_dir}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Epochs:           {args.epochs}")
    print(f"Effective Batch:  {args.batch_size * args.grad_accum}")
    print(f"Learning Rate:    {args.lr}")
    print(f"DPO Beta:         {args.beta}")
    print(f"Loss Type:        {args.loss_type}")
    print(f"Max Grad Norm:    {args.max_grad_norm}")
    print("==================================================================")

    # 1. Load Processor & Fix Chat Template
    print("[1/5] Loading AutoProcessor...")
    processor = AutoProcessor.from_pretrained(args.model_name_or_path)
    fix_processor_chat_template(processor)

    # 2. Load Model
    print("[2/5] Loading Base Model in bfloat16...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False

    # 3. LoRA Configuration
    print("[3/5] Configuring LoRA...")
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        bias="none",
        task_type="CAUSAL_LM"
    )

    # 4. Load Prepared Dataset
    print(f"[4/5] Loading Dataset from {args.data_dir}...")
    train_dataset = load_from_disk(args.data_dir)
    print(f"Loaded {len(train_dataset)} training samples.")

    # PyArrow loads nested images as dicts {'bytes': ...}.
    # We transform each batch into standard TRL vision format:
    # 1. 'images': [PIL.Image, ...]
    # 2. 'prompt': [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': ...}]}]
    # This ensures TRL automatically detects self._is_vision_dataset = True,
    # uses DataCollatorForVisionPreference, and generates real pixel_values and image_grid_thw!
    def transform_fn(batch):
        new_prompts = []
        new_images = []
        for prompt_msgs in batch["prompt"]:
            img_list = []
            user_text = ""
            for msg in prompt_msgs:
                for c in msg["content"]:
                    if isinstance(c.get("image"), dict) and "bytes" in c["image"] and c["image"]["bytes"]:
                        img = Image.open(io.BytesIO(c["image"]["bytes"])).convert("RGB")
                        img.thumbnail((768, 768), Image.Resampling.LANCZOS)
                        img_list.append(img)
                    elif c.get("text"):
                        user_text = c["text"]
            new_prompts.append([
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": user_text}]
                }
            ])
            new_images.append(img_list)
        batch["prompt"] = new_prompts
        batch["images"] = new_images
        return batch

    train_dataset.set_transform(transform_fn)

    # 5. DPO Config and Trainer
    print("[5/5] Initializing DPOTrainer...")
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
        gradient_checkpointing=False,
        max_grad_norm=args.max_grad_norm,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        report_to="none"
    )

    class SafeDPOTrainer(DPOTrainer):
        def __init__(self, *args, margin_coeff: float = 0.0, custom_loss_type: str = "sigmoid", **kwargs):
            super().__init__(*args, **kwargs)
            self.margin_coeff = margin_coeff
            self.custom_loss_type = custom_loss_type

        def _compute_loss(self, model, inputs, return_outputs):
            mode = "train" if self.model.training else "eval"
            device = self.accelerator.device

            # Safely extract target_margin (Mod A) and sample_weight (Mod B)
            target_margin = inputs.pop("target_margin", None)
            sample_weight = inputs.pop("sample_weight", None)

            _non_model_keys = {"completion_mask", "ref_chosen_logps", "ref_rejected_logps"}
            model_kwargs = {k: v for k, v in inputs.items() if k not in _non_model_keys}
            model_kwargs["use_cache"] = False
            if self.aux_loss_enabled:
                model_kwargs["output_router_logits"] = True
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
                ref_model_kwargs = {k: v for k, v in model_kwargs.items() if k != "output_router_logits"}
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

            loss = 0.0
            for loss_type, loss_weight in zip(self.loss_types, self.loss_weights, strict=True):
                eff_type = getattr(self, "custom_loss_type", loss_type)
                if eff_type in ("sep_log", "sep_log_add"):
                    # Equation: L = - log σ(β Δ) - γ log σ(M)
                    policy_loss = -F.logsigmoid(self.beta * delta_score)
                    if target_margin is not None and getattr(self, "margin_coeff", 0.0) > 0:
                        target_margin_t = target_margin.to(delta_score.device)
                        margin_loss = -self.margin_coeff * F.logsigmoid(target_margin_t)
                    else:
                        margin_loss = 0.0
                    per_sequence_loss = policy_loss + margin_loss
                elif eff_type == "sep_log_norm":
                    chosen_mask, rejected_mask = completion_mask.chunk(2, dim=0)
                    chosen_avg_score = chosen_scores / chosen_mask.sum(dim=1).clamp(min=1.0)
                    rejected_avg_score = rejected_scores / rejected_mask.sum(dim=1).clamp(min=1.0)
                    delta = chosen_avg_score - rejected_avg_score
                    policy_loss = -F.logsigmoid(self.beta * delta)
                    if target_margin is not None and getattr(self, "margin_coeff", 0.0) > 0:
                        target_margin_t = target_margin.to(delta.device)
                        margin_loss = -self.margin_coeff * F.logsigmoid(target_margin_t)
                    else:
                        margin_loss = 0.0
                    per_sequence_loss = policy_loss + margin_loss
                elif loss_type == "sigmoid":
                    per_sequence_loss = -F.logsigmoid(self.beta * (delta_score - margin_shift))
                elif loss_type == "sigmoid_norm":
                    chosen_mask, rejected_mask = completion_mask.chunk(2, dim=0)
                    chosen_avg_score = chosen_scores / chosen_mask.sum(dim=1).clamp(min=1.0)
                    rejected_avg_score = rejected_scores / rejected_mask.sum(dim=1).clamp(min=1.0)
                    delta = (chosen_avg_score - rejected_avg_score) - margin_shift
                    per_sequence_loss = -F.logsigmoid(self.beta * delta)
                elif loss_type == "hinge":
                    per_sequence_loss = torch.relu(1 - self.beta * (delta_score - margin_shift))
                elif loss_type == "ipo":
                    chosen_mask, rejected_mask = completion_mask.chunk(2, dim=0)
                    chosen_avg_score = chosen_scores / chosen_mask.sum(dim=1).clamp(min=1.0)
                    rejected_avg_score = rejected_scores / rejected_mask.sum(dim=1).clamp(min=1.0)
                    ipo_delta = chosen_avg_score - rejected_avg_score
                    per_sequence_loss = (ipo_delta - 1 / (2 * self.beta) - margin_shift) ** 2
                else:
                    per_sequence_loss = -F.logsigmoid(self.beta * (delta_score - margin_shift))

                if self.use_weighting:
                    completion_lengths = shift_completion_mask.sum(dim=1).clamp_min(1)
                    with torch.no_grad():
                        aligned_logps = (per_token_logps - outputs.log_sum_sq_probs[:, -seq_len:]) * shift_completion_mask
                    mean_logps = aligned_logps.sum(dim=1) / completion_lengths
                    weights = torch.exp(mean_logps)
                    chosen_weights, rejected_weights = weights.chunk(2, dim=0)
                    per_sequence_loss *= chosen_weights * rejected_weights

                # Mod B: Sample-level importance weighting
                if sample_weight is not None:
                    sample_weight_t = sample_weight.to(per_sequence_loss.device)
                    per_sequence_loss = per_sequence_loss * sample_weight_t

                loss += per_sequence_loss.mean() * loss_weight

            if self.aux_loss_enabled:
                aux_loss = outputs.aux_loss
                loss = loss + self.router_aux_loss_coef * aux_loss
                self._metrics[mode]["aux_loss"].append(self.accelerator.gather_for_metrics(aux_loss).mean().item())

            # Log metrics
            if target_margin is not None:
                agg_target = self.accelerator.gather(target_margin.to(device))
                self._metrics[mode]["margin/target_mean"].append(agg_target.mean().item())
                self._metrics[mode]["margin/coeff"].append(self.margin_coeff)
                if getattr(self, "custom_loss_type", "").startswith("sep_log"):
                    sep_val = (-F.logsigmoid(agg_target)).mean().item()
                    self._metrics[mode]["loss/sep_margin_log"].append(sep_val)

            if sample_weight is not None:
                agg_w = self.accelerator.gather(sample_weight.to(device))
                self._metrics[mode]["weight/mean"].append(agg_w.mean().item())
                self._metrics[mode]["weight/max"].append(agg_w.max().item())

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
        ref_model=None,  # With LoRA, ref_model is automatically base model with disabled adapters
        args=training_args,
        peft_config=peft_config,
        train_dataset=train_dataset,
        processing_class=processor,
        margin_coeff=args.margin_coeff,
        custom_loss_type=args.loss_type,
    )

    # Wrap data collator to extract target reward margin (Mod A) & sample weight (Mod B)
    orig_collator = trainer.data_collator

    def dual_intent_collator(features):
        margins = []
        weights = []
        for f in features:
            # Target Margin (Skywork or Concept Cosine):
            val = f.get(args.margin_metric)
            if val is None and args.margin_metric in ("skywork_margin", "reward_skywork_margin"):
                val = f.get("reward_skywork_margin") or f.get("skywork_margin") or 0.0
            elif val is None and "concept_sent" in args.margin_metric:
                val = f.get("concept_sent_cos_gap") or f.get("concept_sent_gap") or 0.0
            elif val is None:
                val = 0.0

            if args.clamp_margin_min_zero:
                val = max(0.0, float(val))
            else:
                val = float(val)
            margins.append(val)

            # Mod B Weight:
            if args.use_mod_b:
                gap = f.get(args.weight_metric)
                if gap is None and "concept_sent" in args.weight_metric:
                    gap = f.get("concept_sent_cos_gap") or f.get("concept_sent_gap")
                if gap is None:
                    gap = 0.0
                gap = max(0.0, float(gap))
                w = 1.0 + args.alpha * gap
            else:
                w = 1.0
            weights.append(w)

        batch = orig_collator(features)
        batch["target_margin"] = torch.tensor(margins, dtype=torch.float32)
        batch["sample_weight"] = torch.tensor(weights, dtype=torch.float32)
        return batch

    trainer.data_collator = dual_intent_collator

    print("\n[*] Starting Training Loop...")
    trainer.train()

    print(f"\n[✓] Training complete. Saving final model and processor to {args.output_dir}...")
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print("[✓] All done!")

if __name__ == "__main__":
    main()
