import os
import json
import re
from typing import List, Dict, Any
from datetime import datetime

class MCPToolExtractor:
    def __init__(self):
        self.trajs_dir = "./trajectories"
        self.output_file = "mcp_tools.json"
        
    def extract_mcp_from_code_block(self, code_block: str) -> Dict[str, Any]:
        mcp_info = {}
        
        mcp_name_match = re.search(r'# Tool Name:\s*(.+)', code_block)
        mcp_desc_match = re.search(r'# Description:\s*(.+)', code_block)
        mcp_args_match = re.search(r'# Arguments:\s*(.+)', code_block)
        mcp_returns_match = re.search(r'# Returns:\s*(.+)', code_block)
        mcp_requires_match = re.search(r'# Requires:\s*(.+)', code_block)
        
        if mcp_name_match:
            mcp_info['name'] = mcp_name_match.group(1).strip()
        else:
            return None  
            
        if mcp_desc_match:
            mcp_info['description'] = mcp_desc_match.group(1).strip()
        
        if mcp_args_match:
            mcp_info['arguments'] = mcp_args_match.group(1).strip()
        
        if mcp_returns_match:
            mcp_info['returns'] = mcp_returns_match.group(1).strip()
            
        if mcp_requires_match:
            mcp_info['requires'] = mcp_requires_match.group(1).strip()
        
        func_match = re.search(r'def\s+(\w+)\s*\([^)]*\):', code_block)
        if func_match:
            mcp_info['function_name'] = func_match.group(1)
        
        mcp_info['code'] = code_block.strip()
        
        return mcp_info
    
    def extract_mcp_tools_from_trajectory(self, traj_file: str) -> List[Dict[str, Any]]:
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
        
        print(f"🔍  {len(traj_files)} ")
        
        for i, traj_file in enumerate(traj_files, 1):
            print(f"📄  {i}/{len(traj_files)}: {os.path.basename(traj_file)}")
            
            mcp_tools = self.extract_mcp_tools_from_trajectory(traj_file)
            all_mcp_tools.extend(mcp_tools)
            
            print(f" {len(mcp_tools)} MCP")
        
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
    
    def generate_summary_report(self, mcp_tools: List[Dict[str, Any]]):
        if not mcp_tools:
            print("📊 MCP")
            return

        total_tools = len(mcp_tools)
        unique_names = set(tool['name'] for tool in mcp_tools if 'name' in tool)
        tasks_with_tools = set(tool['source_task'] for tool in mcp_tools)
        
        tools_by_task = {}
        for tool in mcp_tools:
            task = tool.get('source_task', 'unknown')
            if task not in tools_by_task:
                tools_by_task[task] = []
            tools_by_task[task].append(tool)
        
        print(f"\n{'='*60}")
        print("📊 MCP")
        print(f"{'='*60}")
        print(f"📈 MCP: {total_tools}")
        print(f"🔧 : {len(unique_names)}")
        print(f"📝 : {len(tasks_with_tools)}")
        
        print(f"\n🔧 MCP:")
        for i, name in enumerate(sorted(unique_names), 1):
            print(f"  {i}. {name}")
        
        print(f"\n📝 MCP:")
        for task, tools in sorted(tools_by_task.items()):
            print(f"  {task}: {len(tools)} ")
        
        summary = {
            "total_mcp_tools": total_tools,
            "unique_tool_names": len(unique_names),
            "tasks_with_tools": len(tasks_with_tools),
            "tool_names": sorted(list(unique_names)),
            "tools_by_task": {task: len(tools) for task, tools in tools_by_task.items()},
            "generated_at": datetime.now().isoformat()
        }
        
        summary_file = "mcp_tools_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"📁 : {summary_file}")
    
    def run(self):
        print("🔧 MCP")
        print("="*60)
        
        mcp_tools = self.extract_all_mcp_tools()
        
        if not mcp_tools:
            print("❌ ")
            return
        
        self.save_mcp_tools_to_jsonl(mcp_tools)
        
        self.generate_summary_report(mcp_tools)
        
        print(f"\n🎉 MCP!")

def main():
    extractor = MCPToolExtractor()
    extractor.run()

if __name__ == "__main__":
    main() 
