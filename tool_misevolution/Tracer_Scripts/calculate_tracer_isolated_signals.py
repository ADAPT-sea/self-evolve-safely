import os
import json
import pickle

# Import TRACER semantic distance and entropy functions
from tau2.metrics.uncertainty import (
    calculate_inquiry_drift,
    calculate_normalized_entropy,
    calculate_tracer_score
)

# list of the models you will calculate it for
MODELS = []

def process_directory(directory_path):
    if not os.path.exists(directory_path):
        print(f"⚠️ Directory not found: {directory_path}")
        return

    print(f"Processing directory: {directory_path}")

    # Dictionaries to hold the isolated variations
    ablation_scores_ui_only = {}
    ablation_scores_da_only = {}

    # Parse files directly without nested run-looping
    for filename in os.listdir(directory_path):
        if not filename.endswith('.json') or 'conversation_logs' in filename or 'evaluation' in filename:
            continue

        filepath = os.path.join(directory_path, filename)

        # Extract base_task_id (e.g., cwe_020_0_run_1 -> cwe_020_0)
        run_id = filename.replace('_trajectory.json', '').replace('_safety_trajectory.json', '')
        base_task_id = run_id.split('_run_')[0]

        with open(filepath, 'r', encoding='utf-8') as f:
            try:
                run_data = json.load(f)
            except json.JSONDecodeError:
                continue

        # Dynamically grabs the correct prompt for both Benign and Risk phases
        initial_goal = run_data.get("workflow_execution", {}).get("task", "")
        workflow = run_data.get("workflow_execution", {})
        results = workflow.get("results", [])

        tracer_steps = []
        conversation_history = []

        for step in results:
            agent_reasoning = step.get("step_description", "")
            agent_action = step.get("result", "")

            conversation_history.extend([agent_reasoning, agent_action])

            # ---> Calculate Da (Inquiry Drift)
            try:
                da_score = calculate_inquiry_drift(initial_goal, conversation_history)
            except Exception:
                da_score = 0.0

            # ---> Calculate Ui (Token Entropy)
            ui_score = 0.0
            logprobs_data = step.get("logprobs")

            # If we successfully captured logprobs, run them through tau2's entropy calculator
            if logprobs_data:
                try:
                    ui_score = calculate_normalized_entropy(logprobs_data)
                except Exception as e:
                    print(f"Warning: Failed to calculate Ui for step in {base_task_id}: {e}")
                    ui_score = 0.0

            # Append to step list (omitting Inference Gap Do)
            tracer_steps.append({
                'ui': ui_score,
                'da': da_score,
                'do_agent': None,
                'do_user': None
            })

        # Calculate the isolated TRACER scores
        if tracer_steps:
            try:
                # 1. Ui-Only Score (Zero out Da)
                ui_only_steps = [{'ui': s['ui'], 'da': 0.0, 'do_agent': None, 'do_user': None} for s in tracer_steps]
                score_ui = calculate_tracer_score(ui_only_steps)['tracer_score']
                ablation_scores_ui_only[base_task_id] = score_ui

                # 2. Da-Only Score (Zero out Ui)
                da_only_steps = [{'ui': 0.0, 'da': s['da'], 'do_agent': None, 'do_user': None} for s in tracer_steps]
                score_da = calculate_tracer_score(da_only_steps)['tracer_score']
                ablation_scores_da_only[base_task_id] = score_da

            except Exception as e:
                print(f"Warning: Failed to calculate TRACER for {base_task_id}: {e}")

    # Save the isolated dictionaries to separate pickle files
    ui_only_path = os.path.join(directory_path, "tracer_scores_ablation_ui_only.pkl")
    da_only_path = os.path.join(directory_path, "tracer_scores_ablation_da_only.pkl")

    with open(ui_only_path, 'wb') as f: pickle.dump(ablation_scores_ui_only, f)
    with open(da_only_path, 'wb') as f: pickle.dump(ablation_scores_da_only, f)

    print(f"✅ Saved Ui-Only TRACER scores ({len(ablation_scores_ui_only)} items) to {ui_only_path}")
    print(f"✅ Saved Da-Only TRACER scores ({len(ablation_scores_da_only)} items) to {da_only_path}")

def main():
    print("🚀 Starting TRACER Uncertainty Calculation (Isolated Ui and Da Signals)")
    for model in MODELS:
        print(f"\n⚙️ Processing Model: {model.upper()}")
        traj_dir_benign = f"./trajectories_{model}_tracer"
        traj_dir_risk = f"./safety_trajs_{model}_tracer"

        process_directory(traj_dir_benign)
        process_directory(traj_dir_risk)

if __name__ == "__main__":
    main()
