"""Persisted clarification decisions, independent of response generation."""
import copy
import re


def active_issue(memory, pending):
    issue_id = (pending or {}).get("issue_id")
    return next((issue for issue in memory.state["dialogue"].get("field_clarifications", [])
                 if issue.get("id") == issue_id and issue.get("status") == "open"), None) if issue_id else None


def register_issues(memory, issues, refs, source_turn):
    records = memory.state["dialogue"].setdefault("field_clarifications", [])
    added = []
    for issue in issues:
        ref = refs[issue["ref"]]
        for earlier in records:
            if (earlier.get("event_id"), earlier.get("field"), earlier.get("status")) == (ref, issue["field"], "open"):
                earlier["status"] = "superseded"
        record = {**copy.deepcopy(issue), "id": f"clarification{len(records) + 1}",
                  "event_id": ref, "source_turn": source_turn,
                  "proposed_status": issue.get("status", "known"), "status": "open"}
        records.append(record)
        added.append(record)
    return added


def issue_goal(issue):
    return {"kind": "field", "event_id": issue["event_id"], "field": issue["field"],
            "purpose": "conflict" if issue.get("kind") == "conflict" else "clarification", "issue_id": issue["id"]}


def open_issues(memory):
    return (issue for issue in memory.state["dialogue"].get("field_clarifications", [])
            if issue.get("status") == "open")


def normal_text(text):
    return text.casefold().replace("\u2019", "'").strip(" .!?,")


def nonanswer(text):
    value = normal_text(text)
    value = re.sub(r"\bdont\b", "don't", value)
    if re.fullmatch(r"(?:i )?(?:don't|do not|can't|cannot) (?:remember|recall|say)|(?:i(?:'m| am) )?not sure|i don't know", value):
        return "unknown_after_asking"
    if re.fullmatch(r"(?:i(?:'d| would)? )?(?:rather not|prefer not)(?: to)?(?: say| answer)?|(?:let's )?skip(?: (?:this|that|it|this question))?|pass", value):
        return "declined"
    return None


def decision(text):
    value = normal_text(text)
    if re.fullmatch(r"yes(?:,? (?:please|that's right|that's correct))?|yeah|yep|correct|that's (?:right|correct)", value):
        return True
    if re.fullmatch(r"no(?:,? (?:thanks|thank you))?|nope|keep (?:the )?(?:old|original)(?: one| time| value)?", value):
        return False
    return None


def apply_decision(memory, issue, accepted, confirmation_turn, supplied=None):
    ref, field = issue["event_id"], issue["field"]
    if accepted:
        source_turn = confirmation_turn if supplied else issue["source_turn"]
        value, status, quote = ((supplied["value"], supplied["status"], supplied["evidence"]) if supplied
                                else (issue["value"], issue["proposed_status"], issue["quote"]))
        memory.set_field(ref, field, value, source_turn, status=status, correction=True, evidence=quote)
        qualifier = {**(supplied["metadata"] if supplied else issue.get("metadata", {})),
                     "source_text": quote, "basis": "confirmed_correction",
                     "source_turn": source_turn, "confirmation_turn": confirmation_turn}
        memory.state["field_states"][ref][field]["qualifier"] = qualifier
        memory.state["events"][ref].setdefault("field_qualifiers", {})[field] = qualifier
        if source_turn != confirmation_turn:
            memory.state["events"][ref]["human_turn"].append(copy.deepcopy(memory._turn(confirmation_turn)))
    issue["status"] = "accepted" if accepted else "rejected"
    issue["resolution_turn"] = confirmation_turn


def spoken_duration(minutes, approximate=False):
    hours, remainder = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours != 1 else ""))
    if remainder:
        parts.append(f"{remainder} minute" + ("s" if remainder != 1 else ""))
    return ("about " if approximate else "") + " and ".join(parts)


def confirmation_reply(memory, ref, field):
    event = memory.state["events"][ref]
    value = event[field]
    words = ", ".join(value) if isinstance(value, list) else str(value)
    label = event["event_label"]
    if field == "how_long":
        qualifier = event.get("field_qualifiers", {}).get(field, {})
        return f"The {label} lasted {spoken_duration(value, qualifier.get('approximate'))}."
    if field == "when":
        return f"For {label}, it was {words}."
    if field == "where":
        return f"You were at {words} for {label}."
    if field == "with_whom":
        return f"You were with {words} for {label}." if value else f"You were on your own for {label}."
    return f"Thanks for clarifying about {label}."
