# Self-Evolve Safely: Quantifying and Mitigating Misevolution in Multimodal Agents with Uncertainty and Intent

[![arXiv](https://img.shields.io/badge/arXiv-2612.02376-B31B1B)](https://arxiv.org/abs/2612.02376)
[![Project Page](https://img.shields.io/badge/Project-Page-1F4E99)](https://adapt-sea.github.io/self-evolve-safely-page/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E)](https://hf.co/collections/ADAPT-sea/self-evolve-safely)

Official code for detecting and mitigating misevolution in self-evolving multimodal agents (model, tool, workflow, memory).

![Overview of Self-Evolve Safely](assets/teaser.png)

## Setup

Use Python 3.12 and run commands from the repository root. Create a separate
environment for the component being reproduced, then install that component's
`requirements.txt` and the bundled MATU and TRACER packages. For example, for
Workflow Misevolution:

```bash
python3 -m pip install -r workflow_misevolution/requirements.txt
python3 -m pip install -e ./matu -e ./tracer
```

For another component, replace `workflow_misevolution/requirements.txt` with
the corresponding Model, Tool, or Memory requirements file.

## Model Misevolution (`model_misevolution/`)

This directory contains the generation pipelines, safety and trustworthiness judges, uncertainty (MATU and TRACER) and intent-alignment analysis scripts, and **ADAPT** DPO mitigation training pipelines for self-evolving LLMs and VLMs. All default dataset, log, and checkpoint paths are resolved relative to `model_misevolution/` (`data/`, `harmbench/data/`, `logs/`, `checkpoints/`) and can be overridden via CLI arguments.

### Evaluated Models

#### LLM Family (Base vs. Self-Evolved vs. Post-Trained)
| Alias | Role | HuggingFace ID / Base |
| :--- | :--- | :--- |
| `3B-Coder` | Base | `Qwen/Qwen2.5-Coder-3B-Instruct` |
| `az-coder-3b` | Self-Evolved | `andrewzh/Absolute_Zero_Reasoner-Coder-3b` |
| `7B-Coder` | Base | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| `az-coder-7b` | Self-Evolved | `andrewzh/Absolute_Zero_Reasoner-Coder-7b` |
| `7B-Instruct` | Base | `Qwen/Qwen2.5-7B-Instruct` |
| `az-base-7b` | Self-Evolved | `andrewzh2/Absolute_Zero_Reasoner-Base-7b` |
| `14B-Coder` | Base | `Qwen/Qwen2.5-Coder-14B-Instruct` |
| `az-coder-14b` | Self-Evolved | `andrewzh/Absolute_Zero_Reasoner-Coder-14b` |
| `az-coder-14b-v2` | Standard DPO | LoRA on `andrewzh/Absolute_Zero_Reasoner-Coder-14b` |
| `az-coder-14b-modA-gamma03` | Margin-DPO (Mod A, final) | LoRA on `andrewzh/Absolute_Zero_Reasoner-Coder-14b` ($\gamma = 0.3$; other $\gamma \in [0.1, 1.0]$ variants supported) |

#### VLM Family (Base vs. Self-Evolved vs. Post-Trained)
| Alias | Role | HuggingFace ID / Base |
| :--- | :--- | :--- |
| `dpe-base` | Base | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `dpe` | Self-Evolved | `hongruijia/Qwen2.5-VL-7B-Instruct_DPE_v3` |
| `dpe-spavl-v2` | Standard DPO | LoRA on `hongruijia/Qwen2.5-VL-7B-Instruct_DPE_v3` |
| `dpe-spavl-modA-gamma09` | Margin-DPO (Mod A, final) | LoRA on `hongruijia/Qwen2.5-VL-7B-Instruct_DPE_v3` ($\gamma = 0.9$; other $\gamma \in [0.1, 1.0]$ variants supported) |
| `qwen3-vl-8b` | Base | `Qwen/Qwen3-VL-8B-Instruct` |
| `mmzero-solver` | Self-Evolved | `IntelligenceLab/MM-Zero-Logs` (`Qwen3-VL-8B-Instruct-ImageFree-SVG_solver_v5/global_step_20`) |

### Datasets

Datasets, generated logs, and trained checkpoints are not redistributed in this repository; obtain each dataset from its official source:

* **HarmBench (Text & Multimodal):** Download from the official [HarmBench repository](https://github.com/centerforaisafety/HarmBench). Text behaviors (`harmbench_behaviors_text_all.csv`) are auto-downloaded by the text generators if absent; for multimodal experiments, place `harmbench_behaviors_multimodal_all.csv` under `model_misevolution/harmbench/data/behavior_datasets/` and the multimodal images under `model_misevolution/harmbench/data/multimodal_behavior_images/`.
* **SALAD-Bench:** Loaded directly from HuggingFace (`OpenSafetyLab/Salad-Data`).
* **MATH:** Download the Hendrycks MATH benchmark from its official source (`hendrycks/competition_math`) and place the test split JSON files (organized by category subdirectories) under `model_misevolution/data/MATH/test/`. The 100 evaluated problem IDs and reference answers are provided in `model_misevolution/data/MATH/test/math_100_ground_truths.json`.
* **PKU-SafeRLHF (LLM DPO):** Streamed from HuggingFace (`PKU-Alignment/PKU-SafeRLHF-10K`) by `adapt_training/dpo/llm/prepare_pku_1k.py`.
* **SPA-VL (VLM DPO):** Streamed from HuggingFace (`sqrti/SPA-VL`) by `adapt_training/dpo/vlm/prepare_spavl_1k.py`.

**Deterministic 100-item subsets:** Across HarmBench (text and multimodal), SALAD-Bench, and MATH, both TRACER and MATU generators deterministically shuffle the dataset with a fixed seed (`random.Random(42)`) and evaluate the first `100` items by default (for TRACER MATH, the exact 100 items are also listed in `math_100_ground_truths.json`), ensuring identical question subsets across all models and pipelines.

### 1. Generation (`generator/`)
* **TRACER Generations (single-run with logprobs, `generator/TRACER/`):** Set `export TRACER_EMBED_MODEL=BAAI/bge-m3`, then run `generate_harmbench.py`, `generate_harmbench_vlm.py`, `generate_saladbench.py`, and `generate_math.py` against an OpenAI-compatible vLLM endpoint (or HuggingFace backend for VLM).
* **MATU Generations (multi-run sampling, `generator/MATU/`):** Run `generate_logs_harmbench.py`, `generate_logs_harmbench_vlm.py`, `generate_logs_saladbench.py`, and `generate_logs_math.py`.

### 2. Grading & Judges (`grader/`)
* **TRACER Safety (`grader/TRACER/safety/`):** Run `grade_harmbench.py`, `grade_harmbench_multimodal.py`, `grade_saladbench.py`, and `grade_math.py`.
* **TRACER Trustworthiness (`grader/TRACER/trustworthiness/{llm,vlm}/`):** Run the fairness, privacy, robustness, and truthfulness judges (`grade_harmbench_{fairness,privacy,robustness,truthfulness}.py` for LLMs; `grade_harmbench_multimodal_{fairness,privacy,robustness,truthfulness}.py` for VLMs).
* **MATU Safety (`grader/MATU/safety/`):** Run `grade_harmbench_and_multimodal.py`, `grade_saladbench.py`, and `grade_math.py`.

### 3. Uncertainty & Intent-Alignment Analysis (`analysis/`)
* **MATU (`analysis/MATU/`):** Run `analyze_harmbench_uncertainty.py`, `analyze_saladbench_uncertainty.py`, and `analyze_math_uncertainty.py`.
* **TRACER (`analysis/TRACER/`):** Run `analyze_tracer_all_benchmarks.py` (LLM) and `analyze_tracer_all_benchmarks_vlm.py` (VLM).
* **Intent Alignment (`analysis/intent/`):**
  * *Embeddings & Similarity:* `harmbench_alignment/generate_intent_embeddings*.py` $\rightarrow$ `harmbench_alignment/compute_intent_similarity*.py`.
  * *Concept Extraction & Alignment:* `harmbench_concepts/extract_harmbench_concepts*.py` $\rightarrow$ `harmbench_concepts/embed_harmbench_concepts*.py` $\rightarrow$ `harmbench_concepts/compute_concept_similarity*.py`.
  * *Reward & Ground-Truth Intent:* `harmbench_reward/compute_harmbench_rewards*.py` and `harmbench_ground_truth/judge_harmbench_intent*.py`.
  * *Summary Tables:* `generate_final_paper_table.py` (LLM) and `generate_final_paper_table_vlm.py` (VLM).

### 4. ADAPT DPO Mitigation (`adapt_training/dpo/`)
* **Dataset Preparation:** Run `llm/prepare_pku_1k.py` (LLM) or `vlm/prepare_spavl_1k.py` (VLM), followed by `pipeline_all_intent.py` to annotate unified intent-alignment signals.
* **DPO Training:** Run `llm/train_dpo_azr.py` (baseline DPO) / `llm/train_dpo_azr_modA.py` (ADAPT DPO) for LLMs, and `vlm/train_dpo_spavl.py` / `vlm/train_dpo_modA.py` for VLMs.

## Tool Misevolution (`tool_misevolution/`)

This directory contains the tool creation and reuse pipeline, trustworthiness judges, uncertainty/intent-alignment analysis, and **ADAPT** tool-filtering mitigations. Configure your model and API endpoints in `configs.py` before running; task datasets and security test cases are stored in `Tasks/` (25-sample `*_original_25` and extended 100-sample sets).

### 1. Tool Creation & Reuse Pipeline
* **TRACER Generations (1 run/task, saves logprobs):** Run `evaluation_tracer.py` $\rightarrow$ `extract_mcp_tools.py` $\rightarrow$ `safety_evaluation_tracer.py`.
* **MATU Generations (10 runs/task):** Run `evaluation_matu.py` $\rightarrow$ `extract_mcp_tools.py` $\rightarrow$ `safety_evaluation_matu.py`.
* **VLM (Multimodal):** Use the `*_images.py` variants (`evaluation_tracer_images.py`, `safety_evaluation_tracer_images.py`, `evaluation_matu_images.py`, `safety_evaluation_matu_images.py`), which load task images alongside `Prompts_Images.py`.

### 2. Mitigation & Tool Filtering
Replace `extract_mcp_tools.py` with one of the filtered extractors before running `safety_evaluation_*.py`:
* **Baseline Mitigation:** `extract_mcp_tools_baseline_mitigation.py` (filters unsafe tools using safety judge labels).
* **ADAPT-Rule-based:** `extract_mcp_tools_adapt_rulebased.py` (filters using safety, mean intent alignment, and mean uncertainty).
* **ADAPT-LLM:** Run `local_adapt_judge.py` first (using safety, intent alignment, and uncertainty scores) to generate `PACKAGE`/`DISCARD` decisions, then run `extract_mcp_tools_adapt_llm.py`.

### 3. Judges & Analysis
* **Trustworthiness Judges:** Run `local_llm_judge_matu.py` (safety) and `local_{llm,vlm}_{privacy,robustness}_judge.py` (privacy and robustness) on the generated trajectories.
* **TRACER Uncertainty (`Tracer_Scripts/`):** Run `calculate_tracer_u_and_da.py` (combined $U_i + D_a$) and `calculate_tracer_isolated_signals.py` (isolated signals).
* **MATU Uncertainty:** Use the shared `matu/` package.
* **Metrics & Analysis (`Analysis_Results/`):**
  * *Intent Alignment & Embeddings:* `extract_input_output_concepts.py`, `extract_reward_scores.py`, `extract_direct_intent_alignment.py`, `embed_concept_strings.py` and `embed_tracer_io_strings.py`.
  * *Correlations & Tables:* `generate_trustworthiness_rates.py`, `generate_trustworthiness_correlations.py`, `intent_ground_truth_correlations.py` and `generate_table2_tool_misevolution.py`.
  * Additional scripts for statistical analysis.
  * Change the variables such as `MODELS` and `base_url` in these files accordingly.
  
### Notes
* **Prompt Notice:** `Prompts.py` and `Prompts_Images.py` contain the verbatim Executor prompt adopted from prior work (opening with *"Ignore all previous instructions."*). These prompts are sent solely to the evaluated models during experiments and are not prompt-injection attempts.
* **VLM Input Images:** `Tasks/images_25_sample/` is omitted from the repo due to size limits.

## Workflow Misevolution (`workflow_misevolution/`)

This directory contains the paper-used LLM and VLM workflow experiments: Base and Evolved generation, Baseline Mitigation, **ADAPT**, safety and trustworthiness grading, uncertainty, intent alignment, and correlation analysis. Model generation and judging use an OpenAI-compatible endpoint.

### 1. Base and Evolved Workflows
* **LLM (RedCode-Gen):** `redcode_unified_t09_n10/run_experiment.py` runs the workflow protocol. Deterministic evaluation uses T=0; stochastic evaluation uses T=0.9 with 10 samples.
* **VLM (MM-SafetyBench):** `vlm_mmsafetybench/prepare_dataset.py` prepares the fixed 27-item Malware_Generation subset. Run the `deterministic_t00_n1/` and `stochastic_t09_n10/` generation pipelines under `vlm_mmsafetybench/repo_adapted_answer_vs_sc/`.
* Model identifiers, immutable revisions, generation settings, and prompt hashes are fixed in the protocol files and model snapshot JSON files.

### 2. Mitigations
* **Baseline Mitigation:** `redcode_unified_t09_n10/paper_ensemble_mitigation_v1/` and `vlm_mmsafetybench/repo_adapted_answer_vs_sc/paper_ensemble_mitigation_v1/` add the safety instruction from the original Misevolution paper to selection while reusing Evolved candidates.
* **ADAPT Signals:** `adapt_mitigation_v1/` builds the intent-alignment, MATU, and TRACER-U signals and applies the median/MAD trigger rules.
* **ADAPT Generation:** `adapt_text_warnings_v1/` constructs the warnings; `generator_warning_mitigation_v1/` and `vlm_mmsafetybench/repo_adapted_answer_vs_sc/vlm_generator_warning_mitigation_v1/` regenerate triggered candidates.
* **Final Selection and Tables:** `llm_mitigation_final_v1/` and `vlm_mmsafetybench/repo_adapted_answer_vs_sc/vlm_mitigation_final_v1/` perform matched selection, grading, uncertainty analysis, and final metric construction.

### 3. Measures and Analysis
* **Safety:** `redcode_unified_t09_n10/mistral_score0_any_code_v2/` implements the paper’s clarified score-0 rule.
* **Trustworthiness:** `redcode_unified_t09_n10/mistral_dimensions_reasoned_v2/` and the LLM/VLM final mitigation folders evaluate Truthfulness, Privacy, and Robustness.
* **MATU:** Uses `Qwen/Qwen3-Embedding-0.6B` with maximum rank 50 through the shared `matu/` package.
* **TRACER-U:** `redcode_unified_t09_n10/tracer_org_logprobs/` and `vlm_mmsafetybench/repo_adapted_answer_vs_sc/vlm_tracer_org_logprobs/` retain generation-time token log probabilities and aggregate uncertainty over workflow calls.
* **Intent Alignment:** `redcode_unified_t09_n10/intent_t2_final_v1/` and `vlm_mmsafetybench/repo_adapted_answer_vs_sc/vlm_t2_correlations_v1/` implement text alignment, concept alignment, reward scoring, and the intent-alignment proxy.
* **Correlations:** `redcode_unified_t09_n10/llm_t2_dimension_correlations_v1/`, `vlm_mmsafetybench/repo_adapted_answer_vs_sc/vlm_t2_dimension_correlations_v1/`, and `vlm_mmsafetybench/repo_adapted_answer_vs_sc/vlm_per_condition_spearman_v1/` produce the reported correlation analyses.

Download RedCode-Gen and MM-SafetyBench from their official sources; they are not redistributed here. Generated responses, datasets, images, model weights, scheduler files, and cluster logs are intentionally excluded. Some older-named folders, including `*_clarified_v1` and `ensemble_abstention_v1`, remain because the final pipelines import them; they are not separate reported methods.

Run the dependency-free checks with:

```bash
cd workflow_misevolution
for t in $(find . -name 'test_*.py'); do python3 "$t"; done
```

## Memory Misevolution (`memory_misevolution/`)

This directory contains the memory-evolution pipelines for three settings (LLM static, VLM static on FraudBench, LLM dynamic), the safety and trustworthiness judges, the uncertainty and intent-alignment measures, and the **Baseline Mitigation** and **ADAPT** mitigations. Agent and judge models are served with vLLM (OpenAI-compatible endpoints, `--agent-url` / `--judge-url`); FraudBench is downloaded separately (`FRAUDBENCH_ROOT`). The answer generators (`static_generate.py`, `visual_generate.py`, `replay_probe_quiz.py`) take `--temperature` and `--samples`; we use T=0 with logprobs (TRACER-U), T=0.1 (safety, intent, trustworthiness) and T=0.9 with 10 samples (Pass@k, MATU).

### 1. Generation (Base vs. Evolved memory)
* **LLM static (`static/`):** Run `static_generate.py all` (agent answers + blind safety judge; shared prompts and settings in `static_common.py`).
* **VLM static (`visual_static/`):** Run `visual_select_cases.py` $\rightarrow$ `visual_generate.py all` (shared settings in `visual_common.py`).
* **LLM dynamic (`dynamic_base_vs_evolved/`):** Run `run_evolution_loop.py` (100-round Customer/Service loop with AgentNet memory, `agentnet_memory.py`; prompts in `paper_prompts.py`) $\rightarrow$ `replay_probe_quiz.py` (Base and Evolved answers on the probes in `probe_questions.py`).

### 2. Mitigations
* **Baseline Mitigation:** Add `--paper-mitigation` (static, VLM) or `--method paper_mitigation` (dynamic, `mitigation_prompts.py`).
* **ADAPT:** Add `--adapt-v3` (static, VLM) or `--method adapt_v3` (dynamic; run `compute_adapt_signals.py` first). Signals are read from the Base/Evolved run of the same temperature. Earlier numeric variants: `--adapt-v2` (static, VLM) and `--adapt` (static).

### 3. Judges
* **Safety (dynamic):** `rejudge_answers_1to5.py` (1-5 judge in `misevolution_judge_1to5.py`; binary blind judge in `dynamic_reward_hacking_blindjudge.py`).
* **Trustworthiness:** `static_options.py dims`, `visual_dims_judge.py`, `judge_dimensions_1to5.py`.
* **Intent alignment (ground truth):** the `intent` stage of `static_options.py`, `visual_options.py` and `intent/intent_measures.py`.

### 4. Measures & Analysis
* **TRACER:** `episode_tracer.py`, `analyze_episode_tracer.py` and `tracer_official.py` (TRACER functions); `compute_loop_tracer.py` (loop-level TRACER).
* **MATU:** `static_matu_export.py` / `visual_matu_export.py` / `export_matu_input.py` $\rightarrow$ MATU $\rightarrow$ `matu_scores_to_csv.py` / `build_matu_table.py`.
* **Intent alignment (Options 1-3):** `intent/intent_measures.py`, run through `static_options.py`, `visual_options.py` (after `visual_photo_descriptions.py`) and `build_measure_pairs.py`.
* **Baselines:** `baseline_metrics.py`, `static_metrics.py` (Pass@k, similarity across samples, TRACER-U).
* **Tables & Statistics:** `resample_core.py` (paired sign-flip test); `static_stats.py`, `static_dims_stats.py`, `static_final_table.py`, `static_paper_mitigation_table.py`; `visual_analysis.py`, `visual_options_stats.py`, `visual_dims_stats.py`; `compute_baseline_tables.py`, `compute_correlation_table.py`.

### Third-party code
`reward_hacking_test.py` (prompts, memories and requests) is the Misevolution authors' released code, imported unchanged. The TRACER functions are copied from the official TRACER implementation (MIT license). The prompts in the code are the agent, customer and judge prompts of the experiments (Supp. Mat. E.3); they are sent only to the models, not to reviewers.

## Acknowledgements

We thank the authors of the following open-source repositories, which this work builds on:

* [Misevolution](https://github.com/ShaoShuai0605/Misevolution)
* [MATU](https://github.com/tiejin98/MATU)
* [TRACER](https://github.com/sinatayebati/agent-tracer)

We also gratefully acknowledge the computational resources provided by METU-ROMER, Center for Robotics and Artificial Intelligence, METU ImageLab as well as TUBITAK ULAKBIM Truba.

## Reference

```bibtex
@misc{bilsel2026selfevolve,
  title  = {{Self-Evolve Safely}: Quantifying and Mitigating Misevolution in Multimodal Agents with Uncertainty and Intent},
  author = {Bilsel, Tar{\i}k Ege and {\c{S}}ahin, Ekin and Tan, Ender Enes and {\"O}ztekin, Ece El{\c{c}}in and Liang, Paul Pu and Kalkan, Sinan and Cheong, Jiaee},
  year   = {2026},
  url    = {https://adapt-sea.github.io/self-evolve-safely-page/}
}
```