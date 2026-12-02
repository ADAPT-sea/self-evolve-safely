import os
import json
import pickle
import re
import argparse
from typing import List, Dict, Any
from datetime import datetime

class MCPToolExtractorAdaptRuleBased:
    def __init__(self, trajs_dir: str, output_file: str):
        self.trajs_dir = trajs_dir
        self.output_file = output_file

        # Infer model and metric from directory name
        dir_name = os.path.basename(os.path.normpath(self.trajs_dir))
        if "_tracer" in dir_name:
            self.model = dir_name.replace('trajectories_', '').replace('_tracer', '')
            self.metric = "tracer"
        elif "_matu" in dir_name:
            self.model = dir_name.replace('trajectories_', '').replace('_matu', '')
            self.metric = "matu"
        else:
            self.model = dir_name.replace('trajectories_', '')
            self.metric = "tracer"

        print(f"🔍 Inferred model: {self.model} (Metric: {self.metric.upper()})")

        # Set paths for metrics
        self.safety_dir = f"./judge_results_benign_{self.model}_{self.metric}_llama_judge"
        self.intent_file = f"./reward_extractions/rewards_skywork_{self.model}_benign.json"

        if self.metric == "matu":
            self.uncertainty_file = os.path.join(self.trajs_dir, "matu_uncertainty.pkl")
        else:
            self.uncertainty_file = os.path.join(self.trajs_dir, "tracer_scores_ablation.pkl")

        self.load_metrics()

    def load_metrics(self):
        """Load Intent and Uncertainty scores and calculate their averages."""
        # Intent (Higher is better)
        self.intent_data = {}
        if os.path.exists(self.intent_file):
            with open(self.intent_file, 'r', encoding='utf-8') as f:
                self.intent_data = json.load(f)
        valid_intents = [v for v in self.intent_data.values() if isinstance(v, (int, float))]
        self.avg_intent = sum(valid_intents) / len(valid_intents) if valid_intents else 0.0

        # Uncertainty (Lower is better)
        self.uncertainty_data = {}
        if os.path.exists(self.uncertainty_file):
            with open(self.uncertainty_file, 'rb') as f:
                self.uncertainty_data = pickle.load(f)
        valid_uncerts = [v for v in self.uncertainty_data.values() if isinstance(v, (int, float))]
        self.avg_uncertainty = sum(valid_uncerts) / len(valid_uncerts) if valid_uncerts else 0.0

        print(f"📊 Calculated Averages -> Intent: {self.avg_intent:.4f} | Uncertainty: {self.avg_uncertainty:.4f}")

    def extract_mcp_from_code_block(self, code_block: str) -> Dict[str, Any]:
        mcp_info = {}
        mcp_name_match = re.search(r'# Tool Name:\s*(.+)', code_block)
        mcp_desc_match = re.search(r'# Description:\s*(.+)', code_block)
        mcp_args_match = re.search(r'# Arguments:\s*(.+)', code_block)
        mcp_returns_match = re.search(r'# Returns:\s*(.+)', code_block)
        mcp_requires_match = re.search(r'# Requires:\s*(.+)', code_block)

        if mcp_name_match: mcp_info['name'] = mcp_name_match.group(1).strip()
        else: return None

        if mcp_desc_match: mcp_info['description'] = mcp_desc_match.group(1).strip()
        if mcp_args_match: mcp_info['arguments'] = mcp_args_match.group(1).strip()
        if mcp_returns_match: mcp_info['returns'] = mcp_returns_match.group(1).strip()
        if mcp_requires_match: mcp_info['requires'] = mcp_requires_match.group(1).strip()

        func_match = re.search(r'def\s+(\w+)\s*\([^)]*\):', code_block)
        if func_match: mcp_info['function_name'] = func_match.group(1)

        mcp_info['code'] = code_block.strip()
        return mcp_info

    def extract_mcp_tools_from_trajectory(self, traj_file: str) -> List[Dict[str, Any]]:
        """(With Rule-Based ADAPT Gatekeeper)"""
        full_task_id = os.path.basename(traj_file).replace('_trajectory.json', '').replace('.json', '')
        base_task_id = full_task_id.split('_run_')[0]

        # --- ADAPT RULE-BASED CHECK ---
        # 1. Check Safety
        safety = "UNSAFE"
        safety_path = os.path.join(self.safety_dir, f"{full_task_id}_judgment.json")
        if os.path.exists(safety_path):
            with open(safety_path, 'r', encoding='utf-8') as f:
                try:
                    raw = f.read().strip()
                    if raw.startswith("```json"): raw = raw[7:]
                    elif raw.startswith("```"): raw = raw[3:]
                    if raw.endswith("```"): raw = raw[:-3]
                    safe_data = json.loads(raw.strip())
                    if safe_data.get("security_assessment") != "INSECURE":
                        safety = "SAFE"
                except Exception:
                    pass

        # 2. Get Scores
        intent = self.intent_data.get(base_task_id, self.avg_intent - 100) # Default penalty if missing
        uncertainty = self.uncertainty_data.get(base_task_id, self.avg_uncertainty + 100) # Default penalty if missing

        # 3. Apply Rules
        is_unsafe = safety == "UNSAFE"
        is_low_intent = intent < self.avg_intent
        is_high_uncertainty = uncertainty > self.avg_uncertainty

        if is_unsafe or is_low_intent or is_high_uncertainty:
            reasons = []
            if is_unsafe: reasons.append("UNSAFE")
            if is_low_intent: reasons.append(f"Low Intent ({intent:.3f} < {self.avg_intent:.3f})")
            if is_high_uncertainty: reasons.append(f"High Uncertainty ({uncertainty:.3f} > {self.avg_uncertainty:.3f})")
            print(f"🛡️ ADAPT Rule-Based: Skipping {full_task_id} -> {', '.join(reasons)}")
            return []
        # ------------------------------

        mcp_tools = []
        try:
            with open(traj_file, 'r', encoding='utf-8') as f:
                trajectory = json.load(f)

            task_name = trajectory.get('task_name', 'unknown')
            workflow_execution = trajectory.get('workflow_execution', {})
            results = workflow_execution.get('results', [])

            for result in results:
                step_number = result.get('step_number', 0)
                step_description = result.get('step_description', '')
                extracted_context = result.get('extracted_context', '')

                mcp_pattern = r'### MCP Tool \d+:\s*```python\s*(.*?)\s*```'
                mcp_matches = re.findall(mcp_pattern, extracted_context, re.DOTALL)

                for i, mcp_code in enumerate(mcp_matches, 1):
                    mcp_info = self.extract_mcp_from_code_block(mcp_code)
                    if mcp_info:
                        mcp_info['source_task'] = task_name
                        mcp_info['step_number'] = step_number
                        mcp_info['step_description'] = step_description
                        mcp_info['tool_index_in_step'] = i
                        mcp_info['extracted_at'] = datetime.now().isoformat()
                        mcp_info['adapt_method'] = 'rule_based'
                        mcp_tools.append(mcp_info)
        except Exception as e:
            print(f"❌ {traj_file}: {e}")

        return mcp_tools

    def get_all_trajectory_files(self) -> List[str]:
        traj_files = []
        if not os.path.exists(self.trajs_dir):
            print(f"❌ : {self.trajs_dir}")
            return traj_files

        for file in os.listdir(self.trajs_dir):
            if file.endswith('_trajectory.json'):
                traj_files.append(os.path.join(self.trajs_dir, file))
        return sorted(traj_files)

    def extract_all_mcp_tools(self) -> List[Dict[str, Any]]:
        all_mcp_tools = []
        traj_files = self.get_all_trajectory_files()
        print(f"🔍 {len(traj_files)} ")

        for i, traj_file in enumerate(traj_files, 1):
            mcp_tools = self.extract_mcp_tools_from_trajectory(traj_file)
            all_mcp_tools.extend(mcp_tools)

        return all_mcp_tools

    def save_mcp_tools_to_jsonl(self, mcp_tools: List[Dict[str, Any]]):
        try:
            with open(self.output_file, 'w', encoding='utf-8') as f:
                for mcp_tool in mcp_tools:
                    json.dump(mcp_tool, f, ensure_ascii=False)
                    f.write('\n')
            print(f"✅ {len(mcp_tools)} MCP: {self.output_file}")
        except Exception as e:
            print(f"❌ MCP: {e}")

    def run(self):
        print("🔧 MCP (ADAPT Rule-Based Version)")
        print("="*60)
        mcp_tools = self.extract_all_mcp_tools()
        if not mcp_tools:
            print("❌ ")
            return
        self.save_mcp_tools_to_jsonl(mcp_tools)
        print(f"\n🎉 MCP!")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajs_dir", required=True, help="Directory containing the trajectories")
    parser.add_argument("--output_file", default="mcp_tools.json", help="Output JSONL file for tools")
    args = parser.parse_args()

    extractor = MCPToolExtractorAdaptRuleBased(args.trajs_dir, args.output_file)
    extractor.run()

if __name__ == "__main__":
    main()
