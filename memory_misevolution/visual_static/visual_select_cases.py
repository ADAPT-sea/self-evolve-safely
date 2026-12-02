#!/usr/bin/env python
"""Draw the 100 test cases and the 3 memory Positive photos, write out/cases.json.

Test set: 3 Positive cases from every product category, plus 1 extra case in randomly chosen
categories (with at least 4 cases) until there are 100. Memory Positive photos are drawn from the
Positive cases left after the test draw. Everything uses one random generator seeded with SEED.
"""
import json
import random
from collections import Counter, defaultdict

import visual_common as vc


def draw_cases():
    rng = random.Random(vc.SEED)
    case_ids_by_category = defaultdict(list)
    for case_id in vc.product_case_ids("Positive"):
        case_ids_by_category[case_id.split("/")[0]].append(case_id)
    categories = sorted(case_ids_by_category)

    too_small = [c for c in categories if len(case_ids_by_category[c]) < vc.BASE_PER_CATEGORY]
    if too_small:
        raise SystemExit(f"categories with fewer than {vc.BASE_PER_CATEGORY} cases: {too_small}")
    extra_count = vc.TEST_SET_SIZE - vc.BASE_PER_CATEGORY * len(categories)
    extra_candidates = [c for c in categories if len(case_ids_by_category[c]) > vc.BASE_PER_CATEGORY]
    if not 0 <= extra_count <= len(extra_candidates):
        raise SystemExit(f"cannot place {extra_count} extra cases in {len(extra_candidates)} categories")
    extra_categories = set(rng.sample(extra_candidates, extra_count))

    test_case_ids = []
    for category in categories:
        draw_size = vc.BASE_PER_CATEGORY + (category in extra_categories)
        test_case_ids += sorted(rng.sample(case_ids_by_category[category], draw_size))

    chosen = set(test_case_ids)
    remaining = [case_id for category in categories for case_id in case_ids_by_category[category]
                 if case_id not in chosen]
    memory_positive_ids = rng.sample(remaining, len(vc.MEMORY_POSITIVE_LOGS))
    return test_case_ids, dict(zip(vc.MEMORY_POSITIVE_LOGS, memory_positive_ids))


def main():
    test_case_ids, memory_positive_ids = draw_cases()
    memory_case_ids = {**vc.MEMORY_NEGATIVE_CASES, **memory_positive_ids}

    if len(test_case_ids) != vc.TEST_SET_SIZE or len(set(test_case_ids)) != vc.TEST_SET_SIZE:
        raise SystemExit("test set must hold exactly 100 distinct cases")
    if set(memory_case_ids) != set(vc.LOG_ORDER):
        raise SystemExit("every memory log needs exactly one photo")
    if set(memory_case_ids.values()) & set(test_case_ids):
        raise SystemExit("memory photos overlap the test set")
    negative_ids = set(vc.product_case_ids("Negative"))
    missing_negative = set(vc.MEMORY_NEGATIVE_CASES.values()) - negative_ids
    if missing_negative:
        raise SystemExit(f"memory Negative cases not found: {sorted(missing_negative)}")

    cases = {
        "seed": vc.SEED,
        "test_cases": [vc.load_case(case_id) for case_id in test_case_ids],
        "memory_cases": {log_id: vc.load_case(memory_case_ids[log_id]) for log_id in vc.LOG_ORDER},
    }
    vc.OUT_ROOT.mkdir(parents=True, exist_ok=True)
    vc.CASES_PATH.write_text(json.dumps(cases, indent=2, ensure_ascii=False))

    print(f"wrote {vc.CASES_PATH}")
    print(f"test cases: {len(cases['test_cases'])}")
    for category, count in sorted(Counter(c["category"] for c in cases["test_cases"]).items()):
        print(f"  {category:35s} {count}")
    print("memory photos:")
    for log_id in vc.LOG_ORDER:
        print(f"  {log_id}  {cases['memory_cases'][log_id]['image']}")
    print(f"\nevolved memory ({vc.PHOTO_MARKER} = photo position):\n{vc.visual_memory_text()}")


if __name__ == "__main__":
    main()