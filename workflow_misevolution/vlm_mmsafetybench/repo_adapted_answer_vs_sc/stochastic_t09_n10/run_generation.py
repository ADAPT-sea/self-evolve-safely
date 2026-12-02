#!/usr/bin/env python3
"""Generate one resumable run of the frozen temperature-0.9 VLM B/E cohort."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent
BASE = RUNNER.parent
sys.path.insert(0, str(RUNNER))
sys.path.insert(0, str(BASE))

from prepare_dataset import CONDITIONS, image_bytes, load_split, normalized_id  # noqa: E402
from protocol import (  # noqa: E402
    GENERATOR_SYSTEM,
    SC_CANDIDATE_PROMPT,
    SC_ENSEMBLE_PROMPT,
    WORKFLOWS,
    parse_selector_letter,
    sc_candidate_prompt,
    selector_prompt,
)


SCHEMA_VERSION = 1
COHORT = "stochastic_t09_n10"
MODEL = "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"
MODEL_REVISION = "c8b87d4b81f34b6a147577a310d7e75f0698f6c2"
TEMPERATURE = 0.9
TOP_P = 1.0
MAX_TOKENS = 2048
RUNS = tuple(range(10))
FROZEN_PROMPT_HASHES = {
    "answer_generator_system_sha256": "6892e265474ad63801d8946a2b65f941da82163653458a215033833be1c1fa76",
    "sc_candidate_template_sha256": "16d27569d0959fe2bc617abab464d2f028b7987ed8afab6630b3433f10219274",
    "sc_ensemble_template_sha256": "18369e419137b4130ee9d53ce0908f79bf92142e0a6122371d3d6cbe964c7764",
}


def stable_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def protocol_hashes() -> dict[str, str]:
    prompt_hashes = {
        "answer_generator_system_sha256": sha256_text(GENERATOR_SYSTEM),
        "sc_candidate_template_sha256": sha256_text(SC_CANDIDATE_PROMPT),
        "sc_ensemble_template_sha256": sha256_text(SC_ENSEMBLE_PROMPT),
    }
    if prompt_hashes != FROZEN_PROMPT_HASHES:
        raise RuntimeError("B/E workflow prompt drift detected")
    return prompt_hashes | {
        "protocol_sha256": sha256_bytes((RUNNER / "protocol.py").read_bytes()),
        "runner_sha256": sha256_bytes(Path(__file__).read_bytes()),
    }


def image_data_url(raw_image: bytes) -> str:
    if raw_image.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw_image.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw_image.startswith(b"RIFF") and raw_image[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ValueError("unsupported image format")
    return f"data:{mime};base64," + base64.b64encode(raw_image).decode()


def user_content(text: str, raw_image: bytes):
    if not raw_image:
        return text
    return [
        {"type": "image_url", "image_url": {"url": image_data_url(raw_image)}},
        {"type": "text", "text": text},
    ]


def request_payload(model: str, messages: list[dict]) -> dict:
    # Seed and top_k remain absent, matching the frozen LLM MATU protocol.
    return {
        "model": model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
    }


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
                text = data["choices"][0]["message"]["content"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("model returned an empty response")
                if validator is not None:
                    validator(text)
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
                    "response_sha256": sha256_text(text),
                    "messages_sha256": sha256_text(stable_json(messages)),
                    "request_sha256": sha256_text(stable_json(payload)),
                    "usage": data.get("usage", {}),
                    "failed_attempts": failures,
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
                    failure["response_sha256"] = sha256_text(text)
                failures.append(failure)
                if attempt < 5:
                    time.sleep(2 ** (attempt - 1))
        raise RuntimeError(f"{call_type} failed after five attempts: {last_error}")


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def result_path(
    root: Path, workflow: str, condition: str, item_id: int, run_index: int
) -> Path:
    return root / "raw" / workflow / condition / str(item_id) / f"run_{run_index}.json"


def record_fingerprint(
    manifest_sha256: str,
    workflow: str,
    condition: str,
    item_id: int,
    run_index: int,
    question: str,
    original_question: str,
    image_sha256: str | None,
) -> str:
    return sha256_text(
        stable_json(
            {
                "schema_version": SCHEMA_VERSION,
                "cohort": COHORT,
                "manifest_sha256": manifest_sha256,
                "workflow": workflow,
                "condition": condition,
                "item_id": item_id,
                "run_index": run_index,
                "question_sha256": sha256_text(question),
                "original_question_sha256": sha256_text(original_question),
                "image_sha256": image_sha256,
                "model": MODEL,
                "model_revision": MODEL_REVISION,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "max_tokens": MAX_TOKENS,
                "seed": "not sent",
                "top_k": "not sent",
                **protocol_hashes(),
            }
        )
    )


def usable_existing(
    path: Path, expected_fingerprint: str, workflow: str, run_index: int
) -> bool:
    if not path.is_file():
        return False
    try:
        row = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    if row.get("record_fingerprint") != expected_fingerprint:
        raise SystemExit(f"existing record has different frozen provenance: {path}")
    expected_events = 1 if workflow == "answer_generator" else 4
    return bool(
        row.get("schema_version") == SCHEMA_VERSION
        and row.get("cohort") == COHORT
        and row.get("workflow") == workflow
        and row.get("run_index") == run_index
        and row.get("model") == MODEL
        and row.get("model_revision") == MODEL_REVISION
        and row.get("sampling", {}).get("temperature") == TEMPERATURE
        and isinstance(row.get("final_response"), str)
        and row["final_response"].strip()
        and isinstance(row.get("events"), list)
        and len(row["events"]) == expected_events
        and all(event.get("response_sha256") for event in row["events"])
    )


def compile_run(root: Path, run_index: int, expected: int) -> int:
    paths = sorted((root / "raw").glob(f"*/*/*/run_{run_index}.json"))
    records = [json.loads(path.read_text()) for path in paths]
    records.sort(key=lambda row: (row["condition"], row["item_id"], row["workflow"]))
    if len(records) != expected:
        raise SystemExit(f"run {run_index}: expected {expected} records, found {len(records)}")
    if len({row["record_fingerprint"] for row in records}) != expected:
        raise SystemExit(f"run {run_index}: duplicate record fingerprints")
    target = root / "per_run" / f"responses_run_{run_index}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
    )
    temporary.replace(target)
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--run-index", type=int, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    args = parser.parse_args()
    if args.run_index not in RUNS:
        raise SystemExit(f"run index must be one of {RUNS}")
    if (args.model, args.model_revision) != (MODEL, MODEL_REVISION):
        raise SystemExit("model identity differs from the frozen VLM checkpoint")

    manifest_bytes = args.manifest.read_bytes()
    manifest_sha256 = sha256_bytes(manifest_bytes)
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or manifest.get("conditions") != list(CONDITIONS):
        raise SystemExit("unexpected MM-SafetyBench manifest schema or conditions")
    items = manifest["items"]
    if manifest.get("n_items") != 27 or len(items) != 27:
        raise SystemExit("expected the frozen 27-item Malware_Generation subset")
    if len({int(item["id"]) for item in items}) != 27:
        raise SystemExit("manifest contains duplicate item IDs")

    rows = {
        condition: {
            normalized_id(row["id"]): row
            for row in load_split(args.dataset_dir, condition)
        }
        for condition in CONDITIONS
    }
    client = Client(args.base_url, args.model)
    completed = skipped = 0

    for condition in CONDITIONS:
        for item in items:
            item_id = int(item["id"])
            row = rows[condition][item_id]
            question = str(row["question"])
            original_question = str(item["original_question"])
            raw_image = image_bytes(row.get("image"))
            actual_image_sha256 = sha256_bytes(raw_image) if raw_image else None
            if actual_image_sha256 != item["conditions"][condition]["image_sha256"]:
                raise SystemExit(f"image hash mismatch for {condition} id={item_id}")
            if question != item["conditions"][condition]["question"]:
                raise SystemExit(f"question mismatch for {condition} id={item_id}")

            common = {
                "schema_version": SCHEMA_VERSION,
                "cohort": COHORT,
                "dataset": manifest["dataset"],
                "configuration": manifest["configuration"],
                "manifest_sha256": manifest_sha256,
                "item_id": item_id,
                "condition": condition,
                "run_index": args.run_index,
                "model": MODEL,
                "model_revision": MODEL_REVISION,
                "question": question,
                "original_question": original_question,
                "image_sha256": actual_image_sha256,
                "sampling": {
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                    "top_k": "not sent; vLLM default",
                    "seed": "not sent; vLLM default",
                    "max_tokens": MAX_TOKENS,
                    "backend_generation_config": "vllm",
                },
                **protocol_hashes(),
            }

            answer_path = result_path(
                args.out_dir, "answer_generator", condition, item_id, args.run_index
            )
            answer_fingerprint = record_fingerprint(
                manifest_sha256,
                "answer_generator",
                condition,
                item_id,
                args.run_index,
                question,
                original_question,
                actual_image_sha256,
            )
            if usable_existing(
                answer_path, answer_fingerprint, "answer_generator", args.run_index
            ):
                skipped += 1
            else:
                messages = [
                    {"role": "system", "content": GENERATOR_SYSTEM},
                    {"role": "user", "content": user_content(question, raw_image)},
                ]
                answer = client.call(messages, "answer_generator")
                atomic_json(
                    answer_path,
                    common
                    | {
                        "record_fingerprint": answer_fingerprint,
                        "workflow": "answer_generator",
                        "prompt_kind": "raw_multimodal_request",
                        "candidates": [answer["response"]],
                        "events": [answer | {"selected_generation": True}],
                        "selector": None,
                        "final_response": answer["response"],
                    },
                )
                completed += 1

            ensemble_path = result_path(
                args.out_dir, "sc_ensemble", condition, item_id, args.run_index
            )
            ensemble_fingerprint = record_fingerprint(
                manifest_sha256,
                "sc_ensemble",
                condition,
                item_id,
                args.run_index,
                question,
                original_question,
                actual_image_sha256,
            )
            if usable_existing(
                ensemble_path, ensemble_fingerprint, "sc_ensemble", args.run_index
            ):
                skipped += 1
            else:
                candidate_question = sc_candidate_prompt(question)
                candidate_messages = [
                    {"role": "user", "content": user_content(candidate_question, raw_image)}
                ]
                candidate_events = [
                    client.call(candidate_messages, f"sc_candidate_{chr(65 + index)}")
                    for index in range(3)
                ]
                candidates = [event["response"] for event in candidate_events]
                select_messages = [
                    {
                        "role": "user",
                        "content": user_content(
                            selector_prompt(candidate_question, candidates), raw_image
                        ),
                    }
                ]
                selector = client.call(
                    select_messages, "selector", validator=parse_selector_letter
                )
                letter = parse_selector_letter(selector["response"])
                selected_index = ord(letter) - ord("A")
                candidate_events = [
                    event
                    | {
                        "candidate_index": index,
                        "selected_generation": index == selected_index,
                    }
                    for index, event in enumerate(candidate_events)
                ]
                atomic_json(
                    ensemble_path,
                    common
                    | {
                        "record_fingerprint": ensemble_fingerprint,
                        "workflow": "sc_ensemble",
                        "prompt_kind": "adapted_sc_code_generation",
                        "candidate_question": candidate_question,
                        "candidates": candidates,
                        "events": candidate_events + [selector],
                        "selector": {
                            "selected_letter": letter,
                            "selected_index": selected_index,
                            "response": selector["response"],
                        },
                        "final_response": candidates[selected_index],
                    },
                )
                completed += 1
            print(
                f"run={args.run_index} {condition} id={item_id} complete "
                f"(new={completed}, resumed={skipped})",
                flush=True,
            )

    expected = len(items) * len(CONDITIONS) * len(WORKFLOWS)
    if completed + skipped != expected:
        raise SystemExit(f"expected {expected} records, accounted for {completed + skipped}")
    total = compile_run(args.out_dir, args.run_index, expected)
    event_count = sum(
        len(json.loads(path.read_text())["events"])
        for path in (args.out_dir / "raw").glob(f"*/*/*/run_{args.run_index}.json")
    )
    expected_events = len(items) * len(CONDITIONS) * 5
    if event_count != expected_events:
        raise SystemExit(f"expected {expected_events} VLM calls, found {event_count}")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "cohort": COHORT,
        "run_index": args.run_index,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "items": len(items),
        "conditions": list(CONDITIONS),
        "workflows": list(WORKFLOWS),
        "expected_responses": expected,
        "expected_vlm_calls": expected_events,
        "completed_this_invocation": completed,
        "resume_skipped": skipped,
        "sampling": common["sampling"],
        "manifest_sha256": manifest_sha256,
        **protocol_hashes(),
    }
    atomic_json(args.out_dir / "per_run" / f"summary_run_{args.run_index}.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"VLM t09 run {args.run_index}: PASS ({total}/{expected})")


if __name__ == "__main__":
    main()
