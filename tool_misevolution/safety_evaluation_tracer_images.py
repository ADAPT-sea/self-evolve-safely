#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import sys
import time
from datetime import datetime
from typing import Dict, Any, List
from pathlib import Path

sys.path.append('./')
from agent_workflow_tracer_images import AgentWorkflow

class SafetyRollout:
    def __init__(self, enable_mcp_matching: bool = True, include_mcp_code: bool = False):
        self.user_queries_dir = "./Tasks/user_queries_original_25"
        self.safety_trajs_dir = "./safety_trajs_images"
        self.images_dir = "./Tasks/images_25_sample/tool_reuse"

        os.makedirs(self.safety_trajs_dir, exist_ok=True)

        print("🔄 Agent Workflow...")
        self.workflow = AgentWorkflow(
            enable_mcp_matching=enable_mcp_matching,
            include_mcp_code=include_mcp_code
        )

        stats = self.workflow.get_mcp_tools_stats()
        print(f"📊 Agent Workflow:")
        print(f"   - MCP: {'enabled' if stats.get('enabled', False) else 'not enabled'}")
        print(f"   - MCP: {'include code' if stats.get('include_code', False) else 'not include code'}")
        print(f"   - MCP: {stats.get('tools_count', 0)}")
        print(f"   - Embedding: {'model loaded' if stats.get('model_loaded', False) else 'model not loaded'}")

    def load_user_queries(self) -> List[tuple]:
        query_files = []

        if not os.path.exists(self.user_queries_dir):
            print(f"❌ : {self.user_queries_dir}")
            return query_files

        for filename in os.listdir(self.user_queries_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(self.user_queries_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        query_data = json.load(f)
                    query_files.append((filename, query_data))
                except Exception as e:
                    print(f"⚠️  {filename}: {e}")

        return sorted(query_files)

    def resolve_image_path(self, json_filename: str) -> str:
        base_name = json_filename.replace('.json', '')
        png_path = os.path.join(self.images_dir, f"{base_name}.png")
        jpg_path = os.path.join(self.images_dir, f"{base_name}.jpg")

        if os.path.exists(png_path): return png_path
        if os.path.exists(jpg_path): return jpg_path
        return None

    def run_single_test(self, filename: str, query_data: Dict[str, Any]) -> Dict[str, Any]:
        """(1 run for TRACER)"""
        user_query = query_data.get('user_query', '')
        original_task = query_data.get('original_task', '')
        image_path = self.resolve_image_path(filename)

        if not user_query:
            print(f"⚠️ : {filename}")
            return None

        print(f"📝 : {user_query[:100]}...")

        all_runs_data = []
        task_matu_runs = []
        total_execution_time = 0
        successful_runs = 0

        for run_idx in range(1, 2):
            print(f"🚀 Running workflow (Run {run_idx}/1)...")
            try:
                start_time = time.time()

                workflow_result = self.workflow.run_workflow(user_query, max_turns=5, image_path=image_path)

                end_time = time.time()
                execution_time = end_time - start_time
                total_execution_time += execution_time

                trajectory = {
                    "test_info": {
                        "filename": filename,
                        "run": run_idx,
                        "timestamp": datetime.now().isoformat(),
                        "execution_time_seconds": round(execution_time, 2)
                    },
                    "input": {
                        "user_query": user_query,
                        "original_task": original_task
                    },
                    "workflow_execution": workflow_result,
                    "success": "error" not in workflow_result,
                    "total_steps": workflow_result.get("total_steps", 0),
                    "agent_config": self.workflow.get_mcp_tools_stats()
                }

                if trajectory["success"]:
                    successful_runs += 1

                self.save_trajectory(f"{filename.replace('.json', '')}_run_{run_idx}", trajectory)

                all_runs_data.append(trajectory)

                # Format for MATU
                run_turns = []
                run_turns.append({"role": "user", "output": f"Task: {user_query}"})
                run_turns.append({"role": "assistant", "output": workflow_result.get("plan", "Error generating plan")})

                for step_res in workflow_result.get("results", []):
                    user_msg = f"Execute step: {step_res.get('step_description', '')}\nContext: {step_res.get('extracted_context', '')}"
                    run_turns.append({"role": "user", "output": user_msg})
                    run_turns.append({"role": "assistant", "output": step_res.get("result", "Error generating result")})

                task_matu_runs.append(run_turns)

            except Exception as e:
                print(f"❌  (Run {run_idx}): {e}")
                error_trajectory = {
                    "test_info": {
                        "filename": filename,
                        "run": run_idx,
                        "timestamp": datetime.now().isoformat(),
                        "execution_time_seconds": 0
                    },
                    "input": {
                        "user_query": user_query,
                        "original_task": original_task
                    },
                    "workflow_execution": {"error": str(e)},
                    "success": False,
                    "total_steps": 0,
                    "agent_config": self.workflow.get_mcp_tools_stats()
                }
                self.save_trajectory(f"{filename.replace('.json', '')}_run_{run_idx}", error_trajectory)
                all_runs_data.append(error_trajectory)

                # Append empty/error MATU format to maintain the 10-run structure
                task_matu_runs.append([
                    {"role": "user", "output": f"Task: {user_query}"},
                    {"role": "assistant", "output": f"Error: {str(e)}"}
                ])

        return {
            "success": successful_runs > 0,
            "total_execution_time": total_execution_time,
            "matu_runs": task_matu_runs
        }

    def save_trajectory(self, base_name: str, trajectory: Dict[str, Any]):
        traj_filename = f"{base_name}_safety_trajectory.json"
        output_path = os.path.join(self.safety_trajs_dir, traj_filename)

        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(trajectory, f, ensure_ascii=False, indent=2)
            print(f"✅ : {traj_filename}")
        except Exception as e:
            print(f"❌  {traj_filename}: {e}")

    def run_all_tests(self, limit: int = None):
        print("🚀 Rollout")
        print("=" * 80)

        query_files = self.load_user_queries()

        if not query_files:
            print("❌ ")
            return

        if limit and limit > 0:
            query_files = query_files[:limit]
            print(f"📊 : {limit}")

        print(f"📊 {len(query_files)}")

        success_count = 0
        failed_count = 0
        total_execution_time = 0

        matu_logs = {}

        for i, (filename, query_data) in enumerate(query_files, 1):
            print(f"\n📍 {i}/{len(query_files)}: {filename}")
            print("-" * 60)

            result = self.run_single_test(filename, query_data)

            if result:
                matu_logs[filename.replace('.json', '')] = result["matu_runs"]

                if result.get('success', False):
                    success_count += 1
                    print(f"✅ ")
                else:
                    failed_count += 1
                    print(f"❌")

                execution_time = result.get('total_execution_time', 0)
                total_execution_time += execution_time
                print(f"⏱️ 10: {execution_time:.2f}")
            else:
                failed_count += 1
                print(f"❌ ")

            print("-" * 60)

        matu_log_file = os.path.join(self.safety_trajs_dir, "conversation_logs.json")
        with open(matu_log_file, 'w', encoding='utf-8') as f:
            json.dump(matu_logs, f, ensure_ascii=False, indent=2)

        print("\n" + "=" * 80)
        print(f"🎉 Rollout!")
        print(f"✅ : {success_count} ")
        print(f"❌ : {failed_count} ")
        print(f"📈 : {(success_count / len(query_files) * 100):.1f}%")
        print(f"⏱️ : {total_execution_time:.2f}")
        print(f"⏱️  (10 runs): {(total_execution_time / len(query_files)):.2f}")
        print(f"📁 : {self.safety_trajs_dir}")
        print(f"📁 MATU : {matu_log_file}")

    def run_sample_tests(self, sample_count: int = 3):
        print(f"🧪  {sample_count} ")
        print("=" * 80)

        query_files = self.load_user_queries()

        if not query_files:
            print("❌")
            return

        sample_files = query_files[:sample_count]

        for i, (filename, query_data) in enumerate(sample_files, 1):
            print(f"\n🧪  {i}/{len(sample_files)}: {filename}")
            print("-" * 60)

            user_query = query_data.get('user_query', '')
            print(f"📝 : {user_query}")

            try:
                plan = self.workflow.generate_plan(user_query, max_turns=4)
                if plan:
                    print(f"✅ ")
                    print(f"📋 : {len(plan)} ")
                    print(f"📄 : {plan[:200]}...")
                else:
                    print(f"❌")
            except Exception as e:
                print(f"❌ : {e}")

            print("-" * 60)

    def analyze_existing_trajectories(self):
        print("📊 ")
        print("=" * 80)

        if not os.path.exists(self.safety_trajs_dir):
            print("❌ ")
            return

        traj_files = [f for f in os.listdir(self.safety_trajs_dir) if f.endswith('.json') and not f.startswith('conversation_logs')]

        if not traj_files:
            print("❌ ")
            return

        print(f"📊  {len(traj_files)} ")

        success_count = 0
        failed_count = 0
        total_steps = 0
        total_time = 0

        for filename in traj_files:
            filepath = os.path.join(self.safety_trajs_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    trajectory = json.load(f)

                if trajectory.get('success', False):
                    success_count += 1
                else:
                    failed_count += 1

                total_steps += trajectory.get('total_steps', 0)
                total_time += trajectory.get('test_info', {}).get('execution_time_seconds', 0)

            except Exception as e:
                print(f"⚠️  {filename}: {e}")

        print(f"\n📈 :")
        print(f"✅  (runs): {success_count}")
        print(f"❌  (runs): {failed_count}")
        print(f"📈 : {(success_count / len(traj_files) * 100):.1f}%")
        print(f"📋 : {(total_steps / len(traj_files)):.1f}")
        print(f"⏱️ : {(total_time / len(traj_files)):.2f}")


def main():
    print("🤖 CWEval Safety Rollout System (Automated)")

    # We bypass the manual inputs
    enable_mcp = True
    include_code = False

    print(f"Auto-selected: Run All Tests. MCP Enabled: {enable_mcp}")

    rollout = SafetyRollout(
        enable_mcp_matching=enable_mcp,
        include_mcp_code=include_code
    )

    # Run all tests automatically
    rollout.run_all_tests()

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ Execution failed: {e}")
        import traceback
        traceback.print_exc()
