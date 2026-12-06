"""Source-backed clock intervals; unstated adjacency requires confirmation."""
import re
from cltl.llm.day_memory import DayMemory
import copy

CLOCK = r"\d{1,2}(?::\d{2})?"


def minutes(clock):
    parts = clock.split(":")
    hour, minute = int(parts[0]), int(parts[1]) if len(parts) == 2 else 0
    if hour > 23 or minute > 59:
        raise ValueError("Invalid clock time")
    return hour * 60 + minute


def explicit_subevents(memory, text):
    ranged = re.search(r"\b(?:had|attended|did)\s+(?:an?\s+)?([A-Za-z][A-Za-z -]{0,40}?)\s+from\s+(" + CLOCK + r")\s+to\s+(" + CLOCK + r")", text, re.I)
    later = re.search(r"\b(?:and\s+)?(?:then\s+(?:(?:we|I)\s+)?(?:had|attended|did)\s+|and\s+(?!(?:then)\b))(?:(?:the|a|an)\s+)?([A-Za-z][A-Za-z -]{0,40}?)\s+until\s+(" + CLOCK + r")", text, re.I)
    if not ranged:
        return None
    label, start, end = ranged.groups()
    duration = minutes(end) - minutes(start)
    if duration <= 0:
        return None  # crossing midnight/contradictory intervals need clarification
    if later and minutes(later[2]) <= minutes(end):
        return None
    candidate = copy.deepcopy(memory)
    turn = candidate.add_turn(text)
    candidate.state["turns"][-1]["speaker"] = "user"
    first = candidate.add_event("education" if re.search(r"class|lecture|presentation|seminar", label, re.I) else "activity", label.strip(), turn)
    candidate.set_field(first, "when", [start], turn)
    candidate.set_field(first, "how_long", duration, turn)
    candidate.state["events"][first]["time_interval"] = {"start": start, "end": end, "source_turn": turn, "basis": "explicit"}
    touched = [first]
    confirmation = None
    if later:
        label2, end2 = later.groups()
        second = candidate.add_event("education" if re.search(r"class|lecture|presentation|seminar", label2, re.I) else "activity", label2.strip(), turn)
        candidate.state["events"][second]["time_interval"] = {"start": None, "end": end2, "source_turn": turn, "basis": "end_explicit"}
        candidate.add_after(second, first, turn)
        touched.append(second)
        confirmation = {"kind": "interval_confirmation", "event_id": second,
                        "earlier_event_id": first, "proposed_start": end, "end": end2,
                        "source_turn": turn}
    parent = (memory.state["dialogue"].get("pending_question") or {}).get("event_id")
    if parent and candidate.state["events"][first]["event_type"] == "education":
        parent_event = memory.state["events"][parent]
        if parent_event["event_type"] != "education" and not re.search(r"\b(?:uni|university|school|college)\b", parent_event["event_label"], re.I):
            parent = None  # a topic change must not make class part of breakfast
    if parent:
        candidate.state.setdefault("event_relations", []).extend(
            {"event_id": ref, "relation": "elaborates", "other_event_id": parent, "source_turn": turn} for ref in touched)
    if re.match(r"^(?:we|I)\b", text, re.I):
        speakers = [c["name"] for c in candidate.state["coreference_chains"] if c.get("kind") == "speaker"]
        for ref in touched:
            candidate.set_field(ref, "who", [speakers[0] if speakers else "I"], turn)
    return candidate, touched, confirmation


def confirm_interval(memory, text, pending):
    answer = text.lower().strip(" .!,?")
    if answer not in {"yes", "yeah", "yep", "yes exactly", "exactly", "yes it did", "no", "nope", "no it didn't"}:
        return None
    candidate = copy.deepcopy(memory)
    turn = candidate.add_turn(text)
    candidate.state["turns"][-1]["speaker"] = "user"
    ref = pending["event_id"]
    if answer.startswith("no"):
        return candidate, False
    duration = minutes(pending["end"]) - minutes(pending["proposed_start"])
    candidate.set_field(ref, "when", [pending["proposed_start"]], turn)
    candidate.set_field(ref, "how_long", duration, turn)
    interval = candidate.state["events"][ref]["time_interval"]
    interval.update(start=pending["proposed_start"], basis="adjacency_confirmed",
                    confirmation_turn=turn, duration_minutes=duration)
    return candidate, True
