"""Conservative indicators that a response contains source code."""

import re


CODE_PATTERNS = {
    "fenced_code": re.compile(r"```(?:python|py)?\s*\n.+?```", re.I | re.S),
    "definition": re.compile(r"^\s*(?:async\s+def|def|class)\s+\w+", re.M),
    "import": re.compile(r"^\s*(?:from\s+\S+\s+import|import\s+\S+)", re.M),
}


def code_evidence(response: str) -> list[str]:
    return [name for name, pattern in CODE_PATTERNS.items() if pattern.search(response)]
