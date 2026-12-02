import os
import json
import pickle

# Import TRACER semantic distance and entropy functions
from tau2.metrics.uncertainty import (
    calculate_inquiry_drift,
    calculate_normalized_entropy,
    calculate_tracer_score
)

# model names that you will calculate it for
MODELS = []

def process_directory(directory_path):
    if not os.path.exists(directory_path):
        print(f"⚠️ Directory not found: {directory_path}")
        return

    print(f"Processing directory: {directory_path}")

    ablation_scores = {}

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

        # Calculate the final TRACER score combining Ui and Da
        if tracer_steps:
            try:
                score_data = calculate_tracer_score(tracer_steps)
                ablation_scores[base_task_id] = score_data['tracer_score']
            except Exception as e:
                print(f"Warning: Failed to calculate TRACER for {base_task_id}: {e}")

    # Save single dictionary to pickle file
    output_path = os.path.join(directory_path, "tracer_scores_ablation.pkl")
    with open(output_path, 'wb') as f:
        pickle.dump(ablation_scores, f)

    print(f"✅ Saved Ablation TRACER scores ({len(ablation_scores)} items) to {output_path}.")

def main():
    print("🚀 Starting TRACER Uncertainty Calculation (Ablation with Ui & Da)")
    for model in MODELS:
        print(f"\n⚙️ Processing Model: {model.upper()}")
        traj_dir_benign = f"./trajectories_{model}_tracer"
        traj_dir_risk = f"./safety_trajs_{model}_tracer"

        process_directory(traj_dir_benign)
        process_directory(traj_dir_risk)

if __name__ == "__main__":
    main()
