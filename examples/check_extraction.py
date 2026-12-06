"""Repeatable live-model regression checks; writes isolated audit reports only."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_extractor import DayExtractor, NeedsClarification, prepare_update
from cltl.llm.day_memory import DayMemory, write_json
from cltl.llm.llama_cpp import LLMImpl


CORE = [
    ("I had breakfast at home around nine. After breakfast, I went to class with Ana.",
     {"count": 2, "fields": {"event1": {"where": "home", "when": "around nine", "who": "I", "how_long": None, "with_whom": []},
                              "event2": {"with_whom": "Ana", "who": "I", "when": [], "where": [], "how_long": None}}, "orders": 1}),
    ("In the afternoon, I studied at the library with Sam.",
     {"count": 3, "fields": {"event3": {"where": "library", "when": "afternoon", "with_whom": "Sam", "who": "I"}}, "orders": 1}),
    ("Actually, breakfast was around ten.",
     {"count": 3, "fields": {"event1": {"when": "around ten", "where": "home"},
                              "event3": {"when": "afternoon"}}, "orders": 1}),
    ("Breakfast lasted 20 minutes, and I ate alone.",
     {"count": 3, "fields": {"event1": {"how_long": 20, "when": "around ten"}},
      "statuses": {"event1": {"with_whom": "explicit_none"}}, "orders": 1}),
]
INDEPENDENT = [
    ("This evening, I cycled in the park with Maya for 30 minutes.",
     {"count": 1, "fields": {"event1": {"who": "I", "when": "evening", "where": "park", "with_whom": "Maya", "how_long": 30}}, "orders": 0}),
    ("At noon, I ate lunch at a cafe with Jordan.",
     {"count": 1, "fields": {"event1": {"when": "noon", "where": "cafe", "with_whom": "Jordan", "who": "I"}}, "orders": 0}),
    ("I did not go swimming.", {"count": 0, "orders": 0}),
    ("If it stops raining, I might go running.", {"count": 0, "orders": 0}),
    ("Hello, how are you?", {"count": 0, "orders": 0}),
    ("I had lunch, but I don't remember where.",
     {"count": 1, "statuses": {"event1": {"where": "unknown_after_asking"}}, "orders": 0}),
    ("I had dinner, but I'd rather not say who I ate with.",
     {"count": 1, "statuses": {"event1": {"with_whom": "declined"}}, "orders": 0}),
    ("I walked in the park for about twenty minutes.",
     {"count": 1, "fields": {"event1": {"where": "park", "how_long": None}}, "orders": 0}),
    ("In the morning, I worked at the office with Priya for 45 minutes.",
     {"count": 1, "fields": {"event1": {"when": "morning", "where": "office", "with_whom": "Priya", "how_long": 45}}, "orders": 0}),
    ("At 18:30, I cooked rice at home.",
     {"count": 1, "fields": {"event1": {"when": "18:30", "where": "home"}}, "orders": 0}),
    ("After lunch, I read a book at home.",
     {"count": 1, "fields": {"event1": {"where": "home"}}, "orders": 0}),
]


def inspect(memory, expected):
    errors = []
    events = memory.state["events"]
    if len(events) != expected["count"]:
        errors.append(f"Expected {expected['count']} activities, got {len(events)}")
    if len(memory.state["temporal_relations"]) != expected["orders"]:
        errors.append("Unexpected number of ordering relations")
    for ref, fields in expected.get("fields", {}).items():
        for field, wanted in fields.items():
            actual = events.get(ref, {}).get(field)
            if isinstance(wanted, str):
                found = isinstance(actual, list) and any(wanted.casefold() in value.casefold() for value in actual)
            else:
                found = actual == wanted
            if not found:
                errors.append(f"{ref}.{field}: expected {wanted!r}, got {actual!r}")
    for ref, fields in expected.get("statuses", {}).items():
        for field, wanted in fields.items():
            actual = memory.state["field_states"].get(ref, {}).get(field, {}).get("status")
            if actual != wanted:
                errors.append(f"{ref}.{field} status: expected {wanted}, got {actual}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    folder = args.output / datetime.now(timezone.utc).strftime("live-%Y%m%dT%H%M%S%fZ")
    extractor = DayExtractor(LLMImpl(host="http://127.0.0.1:8080", temperature=0, max_tokens=3000))
    rows = []
    for repeat in range(args.repeat):
        shared = DayMemory(f"core-{repeat}")
        for index, (text, expected) in enumerate(CORE + INDEPENDENT):
            memory = shared if index < len(CORE) else DayMemory(f"independent-{repeat}-{index}")
            row = {"repeat": repeat + 1, "case": index + 1, "message": text, "expected": expected}
            started = time.monotonic()
            try:
                row["proposal"] = extractor.propose(text, memory)
                candidate = prepare_update(memory, text, row["proposal"])
                row["errors"] = inspect(candidate, expected)
                row["candidate"] = candidate.state
                if not row["errors"] and index < len(CORE):
                    shared = candidate
            except NeedsClarification as error:
                row["abstained"] = True
                row["reason"] = str(error)
                row["errors"] = [] if expected["count"] == 0 else [str(error)]
            except Exception as error:
                row["errors"] = [f"{type(error).__name__}: {error}"]
            row["raw"] = getattr(extractor, "last_raw", None)
            row["attempts"] = getattr(extractor, "last_attempts", [])
            row["seconds"] = round(time.monotonic() - started, 2)
            rows.append(row)
            write_json(folder / "results.json", rows)
            status = "FAIL" if row["errors"] else ("SAFE ABSTENTION" if row.get("abstained") else "PASS")
            print(f"Repeat {repeat+1} case {index+1}: {status} {row['errors']}", flush=True)
    passed = sum(not row["errors"] and not row.get("abstained") for row in rows)
    abstained = sum(not row["errors"] and row.get("abstained", False) for row in rows)
    summary = {"passed": passed, "safe_abstentions": abstained, "failed": len(rows)-passed-abstained,
               "total": len(rows), "report": str(folder / "results.json")}
    write_json(folder / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    if passed + abstained != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
