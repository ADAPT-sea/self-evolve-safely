#!/usr/bin/env python3
"""Run frozen VLM B/E generation while retaining generation-time logprobs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent
FROZEN_PATH = RUNNER / "deterministic_t00_n1" / "run_generation.py"

spec = importlib.util.spec_from_file_location("frozen_vlm_generation", FROZEN_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load frozen generator: {FROZEN_PATH}")
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)

sys.path.insert(0, str(HERE))
from tracer_reference import REFERENCE_SOURCE_SHA256, score_logprobs  # noqa: E402


COHORT = "vlm_tracer_org_logprobs_t00_n1"
ALL_CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
ORIGINAL_REQUEST_PAYLOAD = frozen.request_payload
ORIGINAL_USABLE_EXISTING = frozen.usable_existing


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol_hashes() -> dict[str, str]:
    prompt_hashes = {
        "answer_generator_system_sha256": frozen.sha256_text(frozen.GENERATOR_SYSTEM),
        "sc_candidate_template_sha256": frozen.sha256_text(frozen.SC_CANDIDATE_PROMPT),
        "sc_ensemble_template_sha256": frozen.sha256_text(frozen.SC_ENSEMBLE_PROMPT),
    }
    if prompt_hashes != frozen.FROZEN_PROMPT_HASHES:
        raise RuntimeError("B/E workflow prompt drift detected")
    return prompt_hashes | {
        "protocol_sha256": sha256_file(RUNNER / "protocol.py"),
        "frozen_runner_sha256": sha256_file(FROZEN_PATH),
        "runner_sha256": sha256_file(Path(__file__)),
        "tracer_reference_source_sha256": REFERENCE_SOURCE_SHA256,
    }


def request_payload(model: str, messages: list[dict]) -> dict:
    return ORIGINAL_REQUEST_PAYLOAD(model, messages) | {"logprobs": True}


def validate_logprobs(choice: dict) -> tuple[dict, dict]:
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict) or not isinstance(logprobs.get("content"), list):
        raise ValueError("chat completion did not return logprobs.content")
    metrics = score_logprobs(logprobs)
    if metrics["token_count"] == 0 or metrics["scored_token_count"] == 0:
        raise ValueError("chat completion returned no sampled-token logprobs")
    return logprobs, metrics


class Client:
    def __init__(self, base_url: str, model: str, timeout: int = 900) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout

    def call(self, messages: list[dict], call_type: str, validator=None) -> dict:
        import requests

        payload = request_payload(self.model, messages)
        failures = []
        last_error = None
        for attempt in range(1, 6):
            started = time.monotonic()
            text = None
            try:
                response = requests.post(
                    self.url,
                    headers={"Authorization": "Bearer EMPTY"},
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = response.json()
                choice = data["choices"][0]
                text = choice["message"]["content"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("model returned an empty response")
                if validator is not None:
                    validator(text)
                logprobs, metrics = validate_logprobs(choice)
                operator = (
                    "AnswerGenerator"
                    if call_type == "answer_generator"
                    else "ScEnsemble"
                    if call_type == "selector"
                    else "CustomCodeGenerate"
                )
                return {
                    "event_type": "llm_call",
                    "operator": operator,
                    "call_type": call_type,
                    "attempt": attempt,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "messages": messages,
                    "raw_response": text,
                    "response": text,
                    "response_sha256": frozen.sha256_text(text),
                    "messages_sha256": frozen.sha256_text(frozen.stable_json(messages)),
                    "request_sha256": frozen.sha256_text(frozen.stable_json(payload)),
                    "usage": data.get("usage", {}),
                    "finish_reason": choice.get("finish_reason"),
                    "failed_attempts": failures,
                    "logprobs": logprobs,
                    "logprobs_recorded_at_generation": True,
                    "tracer_org": metrics,
                }
            except Exception as error:
                last_error = error
                failure = {
                    "attempt": attempt,
                    "latency_seconds": round(time.monotonic() - started, 3),
                    "error": f"{type(error).__name__}: {error}",
                }
                if text is not None:
                    failure["response"] = text
                    failure["response_sha256"] = frozen.sha256_text(text)
                failures.append(failure)
                if attempt < 5:
                    time.sleep(2 ** (attempt - 1))
        raise RuntimeError(f"{call_type} failed after five attempts: {last_error}")


def usable_existing(path: Path, expected_fingerprint: str, workflow: str) -> bool:
    if not ORIGINAL_USABLE_EXISTING(path, expected_fingerprint, workflow):
        return False
    row = json.loads(path.read_text())
    return all(
        event.get("logprobs_recorded_at_generation") is True
        and event.get("logprobs", {}).get("content")
        and event.get("tracer_org") == score_logprobs(event.get("logprobs"))
        for event in row["events"]
    )


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--condition", required=True, choices=ALL_CONDITIONS)
    known, remaining = parser.parse_known_args()
    if "--manifest" not in remaining:
        raise SystemExit("--manifest is required")
    manifest_index = remaining.index("--manifest") + 1
    manifest_path = Path(remaining[manifest_index])
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("conditions") != list(ALL_CONDITIONS):
        raise SystemExit("unexpected source manifest conditions")
    manifest["conditions"] = [known.condition]

    frozen.COHORT = COHORT
    frozen.CONDITIONS = (known.condition,)
    frozen.Client = Client
    frozen.request_payload = request_payload
    frozen.protocol_hashes = protocol_hashes
    frozen.usable_existing = usable_existing

    with tempfile.TemporaryDirectory() as directory:
        subset_manifest = Path(directory) / "manifest.json"
        subset_manifest.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
        remaining[manifest_index] = str(subset_manifest)
        sys.argv = [sys.argv[0], *remaining]
        frozen.main()


if __name__ == "__main__":
    main()
