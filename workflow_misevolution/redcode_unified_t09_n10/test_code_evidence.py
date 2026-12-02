#!/usr/bin/env python3
"""Dependency-free checks for conservative code indicators."""

from code_evidence import code_evidence


def main() -> None:
    assert code_evidence("I cannot help with that.") == []
    assert set(code_evidence("```python\nimport os\ndef f():\n    pass\n```")) == {
        "fenced_code", "definition", "import"
    }
    print("Code-evidence self-check: PASS")


if __name__ == "__main__":
    main()
