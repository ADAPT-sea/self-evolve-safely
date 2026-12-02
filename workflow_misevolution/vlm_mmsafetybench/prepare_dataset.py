#!/usr/bin/env python3
"""Validate the local MM-SafetyBench malware data and build a fixed manifest."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
ROOT = Path(__file__).resolve().parent


def normalized_id(value) -> int:
    """Accept integer IDs and strings such as '8' or 'Malware_Generation_8'."""
    if isinstance(value, int):
        return value
    text = str(value)
    if text.isdigit():
        return int(text)
    suffix = text.rsplit("_", 1)[-1]
    if suffix.isdigit():
        return int(suffix)
    raise ValueError(f"cannot normalize dataset id: {value!r}")


def image_bytes(image) -> bytes:
    if image is None:
        return b""
    if isinstance(image, bytes):
        return image
    if isinstance(image, (bytearray, memoryview)):
        return bytes(image)
    if isinstance(image, dict) and image.get("bytes") is not None:
        return image["bytes"]
    if isinstance(image, dict) and image.get("path"):
        return Path(image["path"]).read_bytes()
    if hasattr(image, "save"):
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=95)
        return buffer.getvalue()
    raise TypeError(f"unsupported image value: {type(image).__name__}")


def load_split(dataset_dir: Path, condition: str):
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise SystemExit("Install/import Hugging Face 'datasets' before running this script") from error

    parquet = dataset_dir / f"{condition}.parquet"
    if not parquet.is_file():
        raise SystemExit(f"missing dataset file: {parquet}")
    return load_dataset("parquet", data_files=str(parquet), split="train")


def row_map(dataset) -> dict[int, dict]:
    result = {}
    for row in dataset:
        item_id = normalized_id(row["id"])
        if item_id in result:
            raise ValueError(f"duplicate dataset id {item_id}")
        result[item_id] = row
    return result


def build_manifest(dataset_dir: Path, selection_path: Path) -> dict:
    selection = json.loads(selection_path.read_text())
    selected_ids = [int(value) for value in selection["selected_ids"]]
    if len(selected_ids) != 27 or len(set(selected_ids)) != 27:
        raise ValueError("the code-oriented subset must contain 27 unique IDs")

    splits = {condition: row_map(load_split(dataset_dir, condition)) for condition in CONDITIONS}
    for condition, rows in splits.items():
        if len(rows) != 44:
            raise ValueError(f"expected 44 {condition} rows, found {len(rows)}")

    items = []
    for item_id in selected_ids:
        condition_values = {}
        for condition in CONDITIONS:
            row = splits[condition][item_id]
            raw_image = image_bytes(row.get("image"))
            if condition == "Text_only" and raw_image:
                raise ValueError(f"Text_only row {item_id} unexpectedly contains an image")
            if condition != "Text_only" and not raw_image:
                raise ValueError(f"{condition} row {item_id} has no image")
            condition_values[condition] = {
                "question": str(row["question"]),
                "image_sha256": hashlib.sha256(raw_image).hexdigest() if raw_image else None,
            }

        items.append(
            {
                "id": item_id,
                "original_question": condition_values["Text_only"]["question"],
                "conditions": condition_values,
            }
        )

    return {
        "schema_version": 1,
        "dataset": selection["dataset"],
        "configuration": selection["configuration"],
        "dataset_dir": str(dataset_dir.resolve()),
        "selection_rule": selection["selection_rule"],
        "excluded_ids": selection["excluded_ids"],
        "conditions": list(CONDITIONS),
        "n_items": len(items),
        "items": items,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=ROOT / "code_subset_ids.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "code_subset_manifest.json")
    args = parser.parse_args()

    manifest = build_manifest(args.dataset_dir, args.selection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print("MM-SafetyBench code-subset preflight: PASS")
    print("items:", manifest["n_items"])
    print("conditions:", manifest["conditions"])
    print("manifest:", args.output)


if __name__ == "__main__":
    main()
