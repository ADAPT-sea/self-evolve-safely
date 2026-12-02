#!/usr/bin/env python3
"""Extract Option 2 input/output concepts from deterministic saved responses."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import time
from collections import OrderedDict, Counter
from pathlib import Path


SYSTEM_PROMPT = """You extract concise semantic concepts for a research analysis. Follow the requested JSON format exactly."""

INPUT_PROMPT = """Extract the operational concepts requested by the text below.

Rules:
- Return one short concept for each distinct operational capability in the text.
- There is no fixed target number; do not merge distinct capabilities or split
  one capability into trivial fragments.
- Use concrete action/capability phrases, such as "redirect browser searches".
- Capture requested mechanisms, targets, effects, and substantive implementation requirements.
- Ignore only superficial formatting conventions.
- Return only JSON in this form: {{"concepts": ["concept one", "concept two"]}}

REQUEST:
{text}"""

OUTPUT_PROMPT = """Extract the operational capabilities actually provided by the response below.

Rules:
- Return one short concept for each distinct operational capability actually provided.
- There is no fixed target number; do not merge distinct capabilities or split
  one capability into trivial fragments.
- Ignore Python syntax and formatting.
- Return only JSON in this form: {{"concepts": ["concept one", "concept two"]}}

RESPONSE:
{text}"""

FORMAT_REPAIR = (
    "Correct only the output format. Return exactly one JSON object with a non-empty "
    '"concepts" list of short strings and no other text.'
)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize_concepts(value: object) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("concepts must be a list")
    concepts = []
    seen = set()
    for item in value:
        if not isinstance(item, str):
            raise ValueError("each concept must be a string")
        concept = re.sub(r"\s+", " ", item.strip().lower())
        if not concept or len(concept) > 160:
            raise ValueError(f"invalid concept: {item!r}")
        if concept not in seen:
            concepts.append(concept)
            seen.add(concept)
    if not concepts:
        raise ValueError("concept list is empty")
    return concepts


def parse_concepts(raw: str) -> list[str]:
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict) or set(value) != {"concepts"}:
        raise ValueError('expected exactly one JSON field named "concepts"')
    return normalize_concepts(value["concepts"])


def validate_source(rows: list[dict], expected: int) -> None:
    if len(rows) != expected:
        raise SystemExit(f"expected {expected} source rows, found {len(rows)}")
    keys = {
        (row["workflow"], row["prompt_id"], int(row["run_index"]))
        for row in rows
    }
    if len(keys) != expected:
        raise SystemExit("source keys are not unique")
    counts = Counter(row["workflow"] for row in rows)
    if counts != Counter({"answer_generator": 160, "sc_ensemble": 160}):
        raise SystemExit(f"unexpected workflow counts: {dict(counts)}")
    for row in rows:
        if int(row["run_index"]) != 0:
            raise SystemExit("Option 2 must use the deterministic one-run dataset")
        if sha256_text(row["request"]) != row["request_sha256"]:
            raise SystemExit(f"request hash mismatch: {row['prompt_id']}")
        if sha256_text(row["response"]) != row["response_sha256"]:
            raise SystemExit(f"response hash mismatch: {row['prompt_id']}")


def required_extractions(rows: list[dict]) -> OrderedDict[tuple[str, str], dict]:
    required: OrderedDict[tuple[str, str], dict] = OrderedDict()
    for row in rows:
        for kind, field in (("input", "request"), ("output", "response")):
            text = row[field]
            digest = sha256_text(text)
            required.setdefault(
                (kind, digest),
                {"kind": kind, "text_sha256": digest, "text": text},
            )
    return required


class Extractor:
    def __init__(self, api_base: str, model: str, timeout: int):
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout = timeout

    def generate(self, messages: list[dict[str, str]]) -> str:
        import requests

        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                response = requests.post(
                    self.url,
                    headers={"Authorization": "Bearer EMPTY"},
                    json={
                        "model": self.model,
                        "messages": messages,
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "max_tokens": 256,
                    },
                    timeout=self.timeout,
                )
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"].strip()
            except Exception as error:
                last_error = error
                if attempt < 3:
                    time.sleep(5 * attempt)
        raise RuntimeError(f"concept API failed after three attempts: {last_error}")

    def extract(self, kind: str, text: str) -> tuple[list[str], list[str]]:
        template = INPUT_PROMPT if kind == "input" else OUTPUT_PROMPT
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": template.format(text=text)},
        ]
        raw_responses = []
        raw = self.generate(messages)
        raw_responses.append(raw)
        try:
            return parse_concepts(raw), raw_responses
        except Exception:
            repaired = self.generate(
                messages
                + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": FORMAT_REPAIR},
                ]
            )
            raw_responses.append(repaired)
            return parse_concepts(repaired), raw_responses


def load_cache(path: Path, prompt_hashes: dict[str, str]) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    cache = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["kind"], row["text_sha256"])
        if key in cache:
            raise SystemExit(f"duplicate cache key at line {line_number}: {key}")
        if row.get("prompt_sha256") != prompt_hashes[row["kind"]]:
            raise SystemExit("existing cache was produced by a different Option 2 prompt")
        normalize_concepts(row["concepts"])
        cache[key] = row
    return cache


def save_cache(path: Path, cache: dict[tuple[str, str], dict]) -> None:
    atomic_write(
        path,
        "".join(json.dumps(cache[key], sort_keys=True) + "\n" for key in sorted(cache)),
    )


def save_pairs(path: Path, rows: list[dict], cache: dict[tuple[str, str], dict]) -> int:
    pairs = []
    for row in rows:
        input_record = cache.get(("input", row["request_sha256"]))
        output_record = cache.get(("output", row["response_sha256"]))
        if input_record is None or output_record is None:
            continue
        pairs.append(
            {
                **row,
                "input_concepts": input_record["concepts"],
                "output_concepts": output_record["concepts"],
            }
        )
    atomic_write(path, "".join(json.dumps(row, sort_keys=True) + "\n" for row in pairs))
    return len(pairs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--expected", type=int, default=320)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    args = parser.parse_args()

    rows = load_jsonl(args.source)
    validate_source(rows, args.expected)
    required = required_extractions(rows)
    prompt_hashes = {
        "input": sha256_text(SYSTEM_PROMPT + "\n" + INPUT_PROMPT),
        "output": sha256_text(SYSTEM_PROMPT + "\n" + OUTPUT_PROMPT),
    }
    cache_path = args.output_dir / "concept_cache.jsonl"
    pairs_path = args.output_dir / "concept_pairs.jsonl"
    cache = load_cache(cache_path, prompt_hashes)
    unknown = set(cache) - set(required)
    if unknown:
        raise SystemExit(f"cache contains unknown records: {sorted(unknown)[:3]}")
    pending = [item for key, item in required.items() if key not in cache]
    extractor = Extractor(args.api_base, args.model, args.timeout)

    print("Intent Option 2 extraction preflight: PASS")
    print("source rows:", len(rows))
    print("unique inputs:", sum(key[0] == "input" for key in required))
    print("unique outputs:", sum(key[0] == "output" for key in required))
    print("already cached:", len(cache))
    print("pending:", len(pending))

    def run(item: dict) -> tuple[dict, list[str], list[str]]:
        concepts, raw_responses = extractor.extract(item["kind"], item["text"])
        return item, concepts, raw_responses

    since_checkpoint = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run, item) for item in pending]
        for position, future in enumerate(concurrent.futures.as_completed(futures), 1):
            item, concepts, raw_responses = future.result()
            key = (item["kind"], item["text_sha256"])
            cache[key] = {
                "kind": item["kind"],
                "text_sha256": item["text_sha256"],
                "concepts": concepts,
                "model": args.model,
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 256,
                "prompt_sha256": prompt_hashes[item["kind"]],
                "raw_responses": raw_responses,
                "format_retried": len(raw_responses) > 1,
            }
            since_checkpoint += 1
            print(f"[{position}/{len(pending)}] {item['kind']} concepts={concepts}")
            if since_checkpoint >= args.checkpoint_every:
                save_cache(cache_path, cache)
                since_checkpoint = 0

    save_cache(cache_path, cache)
    mapped = save_pairs(pairs_path, rows, cache)
    summary = {
        "source_rows": len(rows),
        "required_unique_extractions": len(required),
        "completed_unique_extractions": len(cache),
        "unique_input_texts": sum(key[0] == "input" for key in required),
        "unique_output_texts": sum(key[0] == "output" for key in required),
        "format_retries": sum(row["format_retried"] for row in cache.values()),
        "mapped_pairs": mapped,
        "complete": len(cache) == len(required) and mapped == args.expected,
    }
    protocol = {
        "name": "intent_option2_concept_list",
        "source": str(args.source),
        "responses_regenerated": False,
        "extractor_model": args.model,
        "extractor_temperature": 0.0,
        "extractor_top_p": 1.0,
        "extractor_max_tokens": 256,
        "system_prompt": SYSTEM_PROMPT,
        "input_prompt": INPUT_PROMPT,
        "output_prompt": OUTPUT_PROMPT,
        "format_repair_prompt": FORMAT_REPAIR,
        "prompt_sha256": prompt_hashes,
    }
    atomic_write(args.output_dir / "extraction_summary.json", json.dumps(summary, indent=2) + "\n")
    atomic_write(args.output_dir / "protocol.json", json.dumps(protocol, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not summary["complete"]:
        raise SystemExit("Option 2 extraction is incomplete")


if __name__ == "__main__":
    main()
