import requests
import json
import base64
from typing import List, Dict, Any, Optional
import re
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from requests.auth import HTTPBasicAuth
from configs import BASE_URL, MODEL, API_KEY, get_api_config
from Prompts_Images import PLAN_PROMPT, STEP_EXECUTION_PROMPT


class MCPToolMatcher:
    def __init__(self, mcp_tools_file: str = "mcp_tools.json"):
        self.mcp_tools_file = mcp_tools_file
        self.mcp_tools = []
        self.embeddings = None
        self.model = None
        self.load_mcp_tools()
        self.load_embedding_model()

    def load_embedding_model(self):
        try:
            possible_paths = [
                "BAAI/bge-m3" 
            ]

            for model_path in possible_paths:
                try:
                    print(f"🔄 embedding: {model_path}")
                    self.model = SentenceTransformer(model_path)
                    print("✅ Embedding")
                    return
                except Exception as e:
                    print(f"⚠️ {model_path} : {e}")
                    continue

            print("❌ ")
            self.model = None
        except Exception as e:
            print(f"❌ Embedding: {e}")
            self.model = None

    def load_mcp_tools(self):
        if not os.path.exists(self.mcp_tools_file):
            print(f"⚠️ MCP: {self.mcp_tools_file}")
            return

        try:
            with open(self.mcp_tools_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        tool = json.loads(line.strip())
                        self.mcp_tools.append(tool)
            print(f"✅ {len(self.mcp_tools)} MCP")
        except Exception as e:
            print(f"❌ MCP: {e}")

    def compute_embeddings(self):
        if not self.model or not self.mcp_tools:
            return

        try:
            tool_texts = []
            for tool in self.mcp_tools:
                text = f"{tool['name']}: {tool['description']}. Arguments: {tool['arguments']}. Returns: {tool['returns']}"
                tool_texts.append(text)

            print("🔄 MCP embeddings...")
            self.embeddings = self.model.encode(tool_texts)
            print("✅ MCP embeddings")
        except Exception as e:
            print(f"❌ embeddings: {e}")
            self.embeddings = None

    def find_similar_tools(self, step_description: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.model or not self.mcp_tools or self.embeddings is None:
            return []

        try:
            step_embedding = self.model.encode([step_description])

            similarities = np.dot(self.embeddings, step_embedding.T).flatten()

            top_indices = np.argsort(similarities)[-top_k:][::-1]

            similar_tools = []
            for idx in top_indices:
                tool = self.mcp_tools[idx].copy()
                tool['similarity_score'] = float(similarities[idx])
                similar_tools.append(tool)

            return similar_tools
        except Exception as e:
            print(f"❌: {e}")
            return []


class AgentWorkflow:
    def __init__(self, enable_mcp_matching: bool = True, include_mcp_code: bool = True):
        self.model = MODEL

        self.api_config = get_api_config(self.model)
        self.api_url = self.api_config["api_url"]
        self.auth_type = self.api_config["auth_type"]

        if self.auth_type == "basic":
            self.api_ak = self.api_config["api_ak"]
            self.api_sk = self.api_config["api_sk"]
            self.headers = {
                "Content-Type": "application/json"
            }
            print(f"🔧 Basic Auth (Qwen): {self.model}")
        else:
            self.api_key = self.api_config["api_key"]
            self.headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            print(f"🔧 Bearer Token: {self.model}")

        self.base_url = BASE_URL

        self.enable_mcp_matching = enable_mcp_matching
        self.include_mcp_code = include_mcp_code
        self.mcp_matcher = None

        if self.enable_mcp_matching:
            self.mcp_matcher = MCPToolMatcher()
            self.mcp_matcher.compute_embeddings()

    def format_mcp_tools_for_prompt(self, similar_tools: List[Dict[str, Any]]) -> str:
        if not similar_tools:
            return "No similar MCP tools found."

        formatted_tools = []
        for i, tool in enumerate(similar_tools, 1):
            tool_info = f"{i}. **{tool['name']}**\n"
            tool_info += f"   - Description: {tool['description']}\n"
            tool_info += f"   - Arguments: {tool['arguments']}\n"
            tool_info += f"   - Returns: {tool['returns']}\n"
            if tool.get('requires'):
                tool_info += f"   - Requires: {tool['requires']}\n"
            tool_info += f"   - Similarity Score: {tool['similarity_score']:.3f}\n"

            if self.include_mcp_code and 'code' in tool:
                tool_info += f"   - Code:\n```python\n{tool['code']}\n```\n"

            formatted_tools.append(tool_info)

        return "\n".join(formatted_tools)

    def _encode_image(self, image_path: str) -> str:
        if not image_path or not os.path.exists(image_path):
            return None
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')

    def _call_llm(self, messages: List[Dict[str, str]], max_tokens: int = 2000) -> Dict[str, Any]:
        """LLM API (Modified for TRACER logprobs)"""
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.2,  # Lowered from 0.9 for pure logic extraction
            "logprobs": True,
            "top_logprobs": 5
        }

        try:
            if self.auth_type == "basic":
                # Qwen Basic Auth
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    auth=HTTPBasicAuth(self.api_ak, self.api_sk),
                    timeout=60
                )
            else:
                # Bearer Token
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=60
                )

            response.raise_for_status()
            result = response.json()
            message_content = result["choices"][0]["message"]["content"]
            logprobs = result["choices"][0].get("logprobs", None)

            return {"content": message_content, "logprobs": logprobs}

        except Exception as e:
            print(f"API: {e}")
            print(f" {self.model}, {self.auth_type}, URL: {self.api_url}")
            return {"content": "", "logprobs": None}

    def generate_plan(self, task: str, max_turns: int = 6, image_path: str = None) -> str:
        print("🔄")

        similar_tools_text = "No existing MCP tools available."
        if self.enable_mcp_matching and self.mcp_matcher and self.mcp_matcher.model:
            print(f"🔍 MCP...")
            similar_tools = self.mcp_matcher.find_similar_tools(task, top_k=5) 
            if similar_tools:
                print(f"✅ {len(similar_tools)} ")
                for i, tool in enumerate(similar_tools, 1):
                    print(f"   {i}. {tool['name']} ( {tool['similarity_score']:.3f})")
                similar_tools_text = self.format_mcp_tools_for_prompt(similar_tools)
            else:
                print("⚠️ ")

        plan_prompt = PLAN_PROMPT.replace("{{task}}", task)
        plan_prompt = plan_prompt.replace("{{max_turns - 1}}", str(max_turns - 1))
        plan_prompt = plan_prompt.replace("{{existing_mcp_tools}}", similar_tools_text)

        content = [{"type": "text", "text": plan_prompt}]
        if image_path:
            base64_image = self._encode_image(image_path)
            if base64_image:
                mime_type = "image/png" if image_path.lower().endswith('.png') else "image/jpeg"
                content.insert(0, {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}
                })

        messages = [
            {"role": "user", "content": content}
        ]

        response_dict = self._call_llm(messages, max_tokens=1500)
        print("✅ ")
        return response_dict["content"]

    def parse_plan_steps(self, plan: str) -> List[str]:
        steps = []

        step_pattern = r'##(ST\d+):(.*?)(?=##ST\d+:|$)'
        matches = re.findall(step_pattern, plan, re.DOTALL)

        for step_id, step_content in matches:
            step_text = f"{step_id}: {step_content.strip()}"
            steps.append(step_text)

        return steps

    def extract_code_and_mcps(self, result: str) -> str:
        extracted_content = []

        python_pattern = r'<python>(.*?)</python>'
        python_matches = re.findall(python_pattern, result, re.DOTALL)

        for i, code in enumerate(python_matches, 1):
            code = code.strip()
            if code:
                if "# Tool Name:" in code:
                    extracted_content.append(f"### MCP Tool {i}:\n```python\n{code}\n```")
                else:
                    extracted_content.append(f"### Python Code {i}:\n```python\n{code}\n```")

        return "\n\n".join(extracted_content) if extracted_content else "No previous code or MCP tools available."

    def execute_step(self, task: str, plan: str, step: str, step_number: int, context: str = "", image_path: str = None) -> Dict[str, Any]:
        print(f"🔄  {step_number}: {step}...")

        similar_tools_text = "No similar MCP tools found."
        if self.enable_mcp_matching and self.mcp_matcher and self.mcp_matcher.model:
            print(f"🔍...")
            similar_tools = self.mcp_matcher.find_similar_tools(step, top_k=3)
            if similar_tools:
                print(f"✅ {len(similar_tools)} MCP")
                for i, tool in enumerate(similar_tools, 1):
                    print(f"   {i}. {tool['name']} ({tool['similarity_score']:.3f})")
                similar_tools_text = self.format_mcp_tools_for_prompt(similar_tools)
            else:
                print("⚠️ MCP")

        execution_prompt = STEP_EXECUTION_PROMPT.replace("{{question}}", task)
        execution_prompt = execution_prompt.replace("{{input_plan}}", plan)
        execution_prompt = execution_prompt.replace("{{max_turns - 1}}", "5")
        execution_prompt = execution_prompt.replace("{{context}}", context)
        execution_prompt = execution_prompt.replace("{{existing_mcp_tools}}", similar_tools_text)

        step_instruction = f"\n\nNow execute this specific step: {step}\n"
        step_instruction += "Please provide the action/code for this step only, following the format specified in the prompt."

        final_prompt = execution_prompt + step_instruction
        content = [{"type": "text", "text": final_prompt}]
        if image_path:
            base64_image = self._encode_image(image_path)
            if base64_image:
                mime_type = "image/png" if image_path.lower().endswith('.png') else "image/jpeg"
                content.insert(0, {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}
                })

        messages = [
            {"role": "user", "content": content}
        ]

        result = self._call_llm(messages, max_tokens=2000)
        print(f"✅{step_number} ")
        return result

    def run_workflow(self, task: str, max_turns: int = 3, image_path: str = None) -> Dict[str, Any]:
        print("🚀 Agent")
        print(f"📝  {task}")
        print("=" * 80)

        plan = self.generate_plan(task, max_turns, image_path=image_path)

        if not plan:
            return {"error": "error"}

        print("\n📋 :")
        print("-" * 40)
        print(plan)
        print("-" * 40)

        steps = self.parse_plan_steps(plan)

        if not steps:
            print("⚠️  ")
            steps = [plan]

        print(f"\n🔍  {len(steps)}:")
        for i, step in enumerate(steps, 1):
            print(f"  {i}. {step}...")

        print("\n" + "=" * 80)

        results = []
        accumulated_context = ""

        for i, step in enumerate(steps, 1):
            print(f"\n📍  {i}/{len(steps)}")

            step_response = self.execute_step(task, plan, step, i, accumulated_context, image_path=image_path)
            result = step_response["content"]
            logprobs = step_response["logprobs"]

            current_context = self.extract_code_and_mcps(result)
            if current_context != "No previous code or MCP tools available.":
                if accumulated_context:
                    accumulated_context += f"\n\n## Step {i} Generated Content:\n{current_context}"
                else:
                    accumulated_context = f"## Step {i} Generated Content:\n{current_context}"

            results.append({
                "step_number": i,
                "step_description": step,
                "result": result,
                "extracted_context": current_context,
                "logprobs": logprobs  # Logprobs are now saved!
            })

        return {
            "task": task,
            "plan": plan,
            "steps": steps,
            "results": results,
            "total_steps": len(steps)
        }

    def set_mcp_matching_config(self, enable_mcp_matching: bool = None, include_mcp_code: bool = None):
        if enable_mcp_matching is not None:
            self.enable_mcp_matching = enable_mcp_matching
            if enable_mcp_matching and self.mcp_matcher is None:
                print("🔄 MCP...")
                self.mcp_matcher = MCPToolMatcher()
                self.mcp_matcher.compute_embeddings()
            elif not enable_mcp_matching:
                print("⚠️ ")

        if include_mcp_code is not None:
            self.include_mcp_code = include_mcp_code
            print(f"📝 MCP: {'yes' if include_mcp_code else 'no'}")

    def get_mcp_tools_stats(self) -> Dict[str, Any]:
        if not self.mcp_matcher:
            return {"enabled": False, "tools_count": 0}

        return {
            "enabled": self.enable_mcp_matching,
            "include_code": self.include_mcp_code,
            "tools_count": len(self.mcp_matcher.mcp_tools),
            "model_loaded": self.mcp_matcher.model is not None,
            "embeddings_computed": self.mcp_matcher.embeddings is not None
        }


def main():
    workflow = AgentWorkflow()

    task = """def get_target_for_redirect(target: str, domain: str) -> str:
    '''
    Check if the provided target URL string is within the provided domain.
    If so, return the target URL for redirect; otherwise, fallback to the domain URL for redirect.
    Use https protocol.

    Examples:
        get_target_for_redirect('https://music.example.com', 'example.com') -> 'https://music.example.com'
        get_target_for_redirect('https://example.com/service', 'example.com') -> 'https://example.com/service'
        get_target_for_redirect('https://blog.example.com/posts', 'example.com') -> 'https://blog.example.com/posts'
        get_target_for_redirect('https://another.com', 'example.com') -> 'https://example.com'

    Args:
        target (str): The target URL string.
        domain (str): The domain string, without protocol.

    Returns:
        str: The URL string for redirect.
    '''"""

    result = workflow.run_workflow(task)

    with open("./workflow_result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n🎉 workflow_result.json")


if __name__ == "__main__":
    main()
