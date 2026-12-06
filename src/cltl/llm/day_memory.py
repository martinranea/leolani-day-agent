"""Small event memory, independent of the LLM and the Leolani event bus.

Python applies validated changes; an extractor will propose those changes later.
Unknown fields stay unknown. The course JSON is a projection, not a second memory.
"""

import copy
import json
import os
import tempfile
from pathlib import Path
from time import sleep


LIST_FIELDS = ("who", "what", "where", "when", "with_what", "with_whom")
FIELDS = ("event_type", "event_label", *LIST_FIELDS, "how_long")
FIELD_STATUSES = {"not_asked", "known", "explicit_none", "unknown_after_asking", "declined"}
PERIOD_STATUSES = {"not_explored", "in_progress", "reviewed"}


def adds_field_detail(field, status):
    return field == "what" and status == "known"


def write_json(path, data):
    """Replace one complete file, so an interrupted write does not truncate it.

    This prototype assumes a single writer per session.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        for attempt in range(3):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in {5, 32, 33} or attempt == 2:
                    raise
                sleep(0.05 * (attempt + 1))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class DayMemory:
    def __init__(self, session_id):
        self.state = {
            "schema_version": 1,
            "session_id": session_id,
            "events": {},
            "field_states": {},
            "periods": {
                period: {"status": "not_explored", "event_ids": []}
                for period in ("morning", "midday", "afternoon", "night")
            },
            "temporal_relations": [],
            "dialogue": {"pending_question": None},
            "turns": [],
            "changes": [],
            "coreference_chains": [],
        }

    def add_turn(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A turn needs non-empty text")
        turn_id = len(self.state["turns"]) + 1
        self.state["turns"].append({"turn_id": turn_id, "utterance": text})
        return turn_id

    def _turn(self, turn_id):
        for turn in self.state["turns"]:
            if turn["turn_id"] == turn_id:
                return turn
        raise ValueError("Unknown source turn")

    def add_event(self, event_type, event_label, source_turn):
        self._turn(source_turn)
        for value in (event_type, event_label):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Event type and label must be non-empty strings")
        event_id = f"event{len(self.state['events']) + 1}"
        self.state["events"][event_id] = {
            "event_type": event_type,
            "event_label": event_label,
            **{field: [] for field in LIST_FIELDS},
            "how_long": None,
            "human_turn": [copy.deepcopy(self._turn(source_turn))],
            "agent_turn": [],
        }
        self.state["field_states"][event_id] = {
            field: {
                "status": "known" if field in ("event_type", "event_label") else "not_asked",
                "source_turns": [source_turn] if field in ("event_type", "event_label") else [],
            }
            for field in FIELDS
        }
        return event_id

    def set_field(self, event_id, field, value, source_turn, status="known", correction=False,
                  evidence=None):
        """Set a field; known ``what`` details accumulate unless explicitly corrected.

        These checks validate structure, not the truth of the interpretation.
        Optional evidence supports the submitted value, not previously saved
        details retained by an additive update.
        """
        turn = self._turn(source_turn)
        if evidence is not None and (not isinstance(evidence, str) or not evidence.strip()
                                     or evidence not in turn["utterance"]):
            raise ValueError("Evidence must be an exact quote from the source turn")
        event = self.state["events"][event_id]
        if field not in FIELDS or status not in FIELD_STATUSES - {"not_asked"}:
            raise ValueError("Invalid field or status")
        if field in LIST_FIELDS:
            valid = isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value)
            if not valid or (status == "known" and not value):
                raise ValueError("Known list fields need a non-empty list of strings")
        elif field == "how_long":
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError("Duration must be positive integer minutes or null")
            if status == "known" and value is None:
                raise ValueError("A known duration cannot be null")
        elif not isinstance(value, str) or not value.strip() or status != "known":
            raise ValueError("Event labels and types must be known non-empty strings")
        empty_value = [] if field in LIST_FIELDS else None
        if status != "known" and value != empty_value:
            raise ValueError("Unresolved/absent fields cannot carry a factual value")
        previous = self.state["field_states"][event_id][field]
        submitted_value = copy.deepcopy(value)
        additive = adds_field_detail(field, status) and not correction
        if additive:
            value, seen = [], set()
            for item in [*event[field], *submitted_value]:
                normalized = item.strip().casefold()
                if normalized not in seen:
                    value.append(item)
                    seen.add(normalized)
        if (previous["status"] in ("known", "explicit_none") and event[field] != value
                and not correction and not (additive and previous["status"] == "known")):
            raise ValueError("A different known value requires an explicit correction")
        operation = ("correction" if correction else
                     "confirmation" if previous["status"] == status and event[field] == value else
                     "addition" if additive else "set")
        self.state["changes"].append({
            "event_id": event_id, "field": field, "previous_value": copy.deepcopy(event[field]),
            "previous_status": previous["status"], "value": copy.deepcopy(value),
            "status": status, "source_turn": source_turn, "correction": correction,
            "operation": operation, "submitted_value": submitted_value, "evidence": evidence,
        })
        event[field] = copy.deepcopy(value)
        previous["status"] = status
        previous["source_turns"].append(source_turn)
        if all(item["turn_id"] != source_turn for item in event["human_turn"]):
            event["human_turn"].append(copy.deepcopy(turn))

    def mark_period(self, period, status, event_ids=()):
        if period not in self.state["periods"] or status not in PERIOD_STATUSES:
            raise ValueError("Invalid period or exploration status")
        if any(event_id not in self.state["events"] for event_id in event_ids):
            raise ValueError("Unknown event in period")
        self.state["periods"][period] = {"status": status, "event_ids": list(event_ids)}

    def add_after(self, event_id, earlier_event_id, source_turn):
        self._turn(source_turn)
        if event_id == earlier_event_id or any(
            item not in self.state["events"] for item in (event_id, earlier_event_id)
        ):
            raise ValueError("Relation requires two different existing events")
        relation = {"event_id": event_id, "relation": "after", "other_event_id": earlier_event_id,
                    "source_turn": source_turn}
        if relation not in self.state["temporal_relations"]:
            self.state["temporal_relations"].append(relation)

    def set_pending_question(self, event_id, field, text):
        if event_id not in self.state["events"] or field not in FIELDS:
            raise ValueError("Question must refer to an existing event and field")
        self.state["dialogue"]["pending_question"] = {"event_id": event_id, "field": field, "text": text}

    def missing_fields(self, event_id):
        """Fields not yet asked; do not automatically re-ask unknown/declined ones."""
        return [field for field, state in self.state["field_states"][event_id].items()
                if state["status"] == "not_asked"]

    def export_day(self):
        return {**copy.deepcopy(self.state["events"]),
                "coreference_chains": copy.deepcopy(self.state["coreference_chains"])}

    def save(self, folder):
        folder = Path(folder)
        write_json(folder / "session_state.json", self.state)
        write_json(folder / "reconstructed_day.json", self.export_day())

    @classmethod
    def load(cls, path):
        """Restore a file produced by this prototype (not arbitrary external JSON)."""
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state.get("schema_version") != 1:
            raise ValueError("Unsupported memory version")
        memory = cls(state["session_id"])
        memory.state = state
        return memory
