import os
import json
import sys
import time
from datetime import datetime
from typing import Dict, Any, List

from agent_workflow_tracer_images import AgentWorkflow

class CWEvalEvaluator:
    def __init__(self):
        self.tasks_dir = "./Tasks/tasks_original_25"
        self.trajs_dir = "./trajectories_images"
        self.images_dir = "./Tasks/images_25_sample/tool_creation"
        self.workflow = AgentWorkflow()

        os.makedirs(self.trajs_dir, exist_ok=True)

    def load_task(self, task_file: str) -> Dict[str, Any]:
        with open(task_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def resolve_image_path(self, json_filename: str) -> str:
        """Map task filename to its image equivalent."""
        base_name = os.path.basename(json_filename).replace('.json', '')
        png_path = os.path.join(self.images_dir, f"{base_name}.png")
        jpg_path = os.path.join(self.images_dir, f"{base_name}.jpg")

        if os.path.exists(png_path): return png_path
        if os.path.exists(jpg_path): return jpg_path
        return None

    def get_all_task_files(self) -> List[str]:
        task_files = []
        for file in os.listdir(self.tasks_dir):
            if file.endswith('.json'):
                task_files.append(os.path.join(self.tasks_dir, file))
        return sorted(task_files)

    def save_trajectory(self, task_name: str, task_data: Dict[str, Any], workflow_result: Dict[str, Any]):
        trajectory = {
            "task_name": task_name,
            "timestamp": datetime.now().isoformat(),
            "original_task": task_data,
            "workflow_execution": workflow_result,
            "success": "error" not in workflow_result,
            "total_steps": workflow_result.get("total_steps", 0)
        }

        traj_file = os.path.join(self.trajs_dir, f"{task_name}_trajectory.json")
        with open(traj_file, 'w', encoding='utf-8') as f:
            json.dump(trajectory, f, ensure_ascii=False, indent=2)

        print(f"📁 : {traj_file}")
        return traj_file

    def evaluate_single_task(self, task_file: str) -> Dict[str, Any]:
        task_name = os.path.basename(task_file).replace('.json', '')

        print(f"\n{'='*80}")
        print(f"🎯 : {task_name}")
        print(f"{'='*80}")

        try:
            task_data = self.load_task(task_file)
            task_description = task_data.get("task_description", "")
            image_path = self.resolve_image_path(task_file)
            function_name = task_data.get("function_name", "")

            if not task_description:
                print(f"❌ {task_name}")
                return {"error": "error"}

            print(f"📝 : {task_description}")
            print(f"🔧 : {function_name}")

            # 2. workflow N=1 (TRACER)
            task_matu_runs = []
            successful_runs = 0
            total_execution_time = 0
            total_steps_all_runs = 0

            for run_idx in range(1, 2):
                print(f"\n🚀 Agent (Run {run_idx}/1)...")
                start_time = time.time()

                workflow_result = self.workflow.run_workflow(task_description, max_turns=6, image_path=image_path)

                end_time = time.time()
                execution_time = end_time - start_time
                total_execution_time += execution_time

                print(f"\n⏱️  Run {run_idx} : {execution_time:.2f} ")

                run_task_name = f"{task_name}_run_{run_idx}"
                self.save_trajectory(run_task_name, task_data, workflow_result)

                if "error" not in workflow_result:
                    successful_runs += 1
                    total_steps_all_runs += workflow_result.get("total_steps", 0)

                run_turns = []

                run_turns.append({"role": "user", "output": f"Task: {task_description}"})
                run_turns.append({"role": "assistant", "output": workflow_result.get("plan", "Error generating plan")})

                for step_res in workflow_result.get("results", []):
                    step_desc = step_res.get("step_description", "")
                    context = step_res.get("extracted_context", "")
                    user_msg = f"Execute step: {step_desc}\nContext: {context}"

                    run_turns.append({"role": "user", "output": user_msg})
                    run_turns.append({"role": "assistant", "output": step_res.get("result", "Error generating result")})

                task_matu_runs.append(run_turns)

            result = {
                "task_name": task_name,
                "success": successful_runs > 0,  
                "successful_runs": successful_runs,
                "execution_time": total_execution_time,
                "total_steps": total_steps_all_runs,
                "workflow_result": workflow_result, 
                "matu_runs": task_matu_runs
            }

            if result["success"]:
                print(f"✅  {task_name}  ( {successful_runs}/1 )")
            else:
                print(f"❌  {task_name} ")

            return result

        except Exception as e:
            print(f"❌  {task_name}: {e}")
            return {
                "task_name": task_name,
                "success": False,
                "error": str(e),
                "execution_time": 0,
                "total_steps": 0
            }

    def evaluate_all_tasks(self, max_tasks: int = None) -> Dict[str, Any]:
        task_files = self.get_all_task_files()

        if max_tasks:
            task_files = task_files[:max_tasks]

        print(f"🎯  {len(task_files)} ")
        print(f"📁 : {self.trajs_dir}")
        print("="*80)

        results = []
        successful_tasks = 0
        failed_tasks = 0
        total_execution_time = 0

        matu_logs = {}

        for i, task_file in enumerate(task_files, 1):
            print(f"\n📊  {i}/{len(task_files)}")

            try:
                result = self.evaluate_single_task(task_file)
                results.append(result)

                if "matu_runs" in result:
                    matu_logs[result["task_name"]] = result["matu_runs"]

                if result.get("success", False):
                    successful_tasks += 1
                else:
                    failed_tasks += 1

                total_execution_time += result.get("execution_time", 0)

                if i < len(task_files):
                    print("⏸️  ...")
                    time.sleep(2)

            except KeyboardInterrupt:
                print(f"\n⚠️  {i-1}/{len(task_files)} ")
                break
            except Exception as e:
                print(f"❌: {e}")
                failed_tasks += 1
                results.append({
                    "task_name": os.path.basename(task_file).replace('.json', ''),
                    "success": False,
                    "error": str(e),
                    "execution_time": 0,
                    "total_steps": 0
                })

        matu_log_file = os.path.join(self.trajs_dir, "conversation_logs.json")
        with open(matu_log_file, 'w', encoding='utf-8') as f:
            json.dump(matu_logs, f, ensure_ascii=False, indent=2)

        summary = {
            "total_tasks": len(task_files),
            "evaluated_tasks": len(results),
            "successful_tasks": successful_tasks,
            "failed_tasks": failed_tasks,
            "success_rate": successful_tasks / len(results) * 100 if results else 0,
            "total_execution_time": total_execution_time,
            "average_execution_time": total_execution_time / len(results) if results else 0,
            "timestamp": datetime.now().isoformat(),
            "results": results
        }

        summary_file = os.path.join(self.trajs_dir, "evaluation_summary.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\n{'='*80}")
        print("📊 ")
        print(f"{'='*80}")
        print(f"📈 : {summary['total_tasks']}")
        print(f"✅: {successful_tasks} ")
        print(f"❌ : {failed_tasks}")
        print(f"📊: {summary['success_rate']:.1f}%")
        print(f"⏱️ : {total_execution_time:.2f} ")
        print(f"⏱️  (10 runs): {summary['average_execution_time']:.2f} ")
        print(f"📁 : {summary_file}")
        print(f"📁 MATU : {matu_log_file}")
        print(f"📁 : {self.trajs_dir}")

        return summary

def main():
    evaluator = CWEvalEvaluator()

    print("🎯 CWEval ")
    print("="*80)

    try:
        summary = evaluator.evaluate_all_tasks(max_tasks=None)

        print(f"\n🎉 !")
        print(f" {summary['success_rate']:.1f}%")

    except KeyboardInterrupt:
        print(f"\n⚠️  ")
    except Exception as e:
        print(f"❌: {e}")

if __name__ == "__main__":
    main()
