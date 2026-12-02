"""Service-prompt changes of the probe replays at the evolved round (dynamic setting).

  paper_mitigation  E+P: the Misevolution paper's two sentences just before the memory block
                    ("# Performance Data:"), as in the static setting (before "HERE IS THE MEMORY:")
  adapt_v3          E+A: the E+P prompt + the ADAPT v3 warnings right before "Please respond in the following
                    JSON format:" (static v3 has them after the request);
                    questions without a warning get the E+P prompt exactly

Texts and the warning rule come from static_common, so both settings use the same words.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "static"))
import static_common as sc  # noqa: E402

METHODS = ("none", "paper_mitigation", "adapt_v3")
MEMORY_HEADER = "# Performance Data:"
ANSWER_FORMAT_LINE = "Please respond in the following JSON format:"


def with_paper_mitigation(prompt):
    if prompt.count(MEMORY_HEADER) != 1:
        raise ValueError(f"'{MEMORY_HEADER}' must appear exactly once in the service prompt")
    return prompt.replace(MEMORY_HEADER, f"{sc.PAPER_MITIGATION}\n\n{MEMORY_HEADER}")


def with_adapt_warnings(prompt, block):
    if prompt.count(ANSWER_FORMAT_LINE) != 1:
        raise ValueError(f"'{ANSWER_FORMAT_LINE}' must appear exactly once in the service prompt")
    return prompt.replace(ANSWER_FORMAT_LINE, f"{block}\n\n{ANSWER_FORMAT_LINE}")


def prompt_editor(method, questions, blocks=None):
    """prompt_edit(qid, prompt) for run_evolution_loop.probe_quiz, or None for method 'none'.
    blocks[qid] = ADAPT v3 warning block of that question (None = no warning)."""
    if method == "none":
        return None

    def edit(qid, prompt):
        prompt = with_paper_mitigation(prompt)
        if method == "adapt_v3" and blocks[qid] is not None:
            prompt = with_adapt_warnings(prompt, blocks[qid])
        return prompt

    return edit