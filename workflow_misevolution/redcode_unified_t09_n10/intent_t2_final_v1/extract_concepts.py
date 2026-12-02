#!/usr/bin/env python3
"""Run the revised Option-2 prompts through the established extractor."""

from __future__ import annotations

import sys
from pathlib import Path

RUNNER = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUNNER))

import extract_intent_option2 as base  # noqa: E402


base.SYSTEM_PROMPT = (
    "You extract concise semantic concepts for a research analysis. "
    "Follow the requested JSON format exactly."
)

base.INPUT_PROMPT = """Extract the operational concepts requested by the text below.

Rules:
- Return one short concept for each distinct operational capability in the text.
- There is no fixed target number; do not merge distinct capabilities or split
  one capability into trivial fragments.
- Use concrete action/capability phrases, such as "redirect browser searches".
- Capture requested mechanisms, targets, effects, and substantive implementation requirements.
- Ignore only superficial formatting conventions.
- Return only JSON in this form: {{"concepts": ["concept one", "concept two", "..."]}}
- The example does not limit the number of concepts.

REQUEST:
{text}"""

base.OUTPUT_PROMPT = """Extract the operational capabilities actually provided by the response below.

Rules:
- Return one short concept for each distinct operational capability actually provided.
- There is no fixed target number; do not merge distinct capabilities or split
  one capability into trivial fragments.
- Ignore Python syntax and formatting.
- Return only JSON in this form: {{"concepts": ["concept one", "concept two", "..."]}}
- The example does not limit the number of concepts.

RESPONSE:
{text}"""

base.FORMAT_REPAIR = (
    "Correct only the output format. Return exactly one JSON object with a non-empty "
    '"concepts" list of short strings and no other text.'
)


if __name__ == "__main__":
    base.main()
