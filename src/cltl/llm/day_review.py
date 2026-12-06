"""Review known activities in sequence and find gaps in clock-time coverage."""

import re

from cltl.llm.dialogue_timeline import minutes

WAKE = re.compile(r"\b(?:wake|woke|waking|get(?:ting)? up|got up)\b", re.I)


def stored_range(event):
    """Read an explicit range saved as a single 'when' value by older versions."""
    ranges = set()
    for candidate in event["when"]:
        match = re.fullmatch(r"(?:from\s+)?(\d{1,2}:\d{2})\s*(?:to|[-–])\s*(\d{1,2}:\d{2})",
                             candidate.strip(), re.I)
        if match:
            try:
                first, last = map(minutes, match.groups())
            except ValueError:
                continue
            if first < last:
                ranges.add((first, last))
    return next(iter(ranges)) if len(ranges) == 1 else None

def event_name(event):
    label = event["event_label"].strip().rstrip(".")
    label = re.sub(r"^(?:(?:went|go) to|had|ate|started|attended)\s+(?:the\s+)?", "", label, flags=re.I)
    if event["with_whom"]:
        label = re.sub(r"\s+with\s+" + re.escape(", ".join(event["with_whom"])) + r"$", "", label, flags=re.I)
    if label.casefold() == "gym":
        return "the gym"
    return label


def is_lunch(event):
    label = event_name(event)
    return bool(re.fullmatch(r"(?:(?:having|eating|grabbed)\s+)?(?:lunch|lunchtime)"
                             r"(?:\s+(?:break|meal|with .+))?", label, re.I))


def event_start(event):
    interval = event.get("time_interval", {})
    candidates = [interval["start"]] if interval.get("start") else event["when"]
    qualifier = event.get("field_qualifiers", {}).get("when", {})
    if qualifier.get("approximate") or qualifier.get("uncertain"):
        return None
    span = stored_range(event) if not interval.get("start") else None
    clocks = []
    for candidate in candidates:
        match = re.fullmatch(r"(?:at\s+)?(\d{1,2}:\d{2})(?:\s*([ap])\.?m\.?)?", candidate.strip(), re.I)
        if not match:
            continue
        try:
            clock = minutes(match[1])
        except ValueError:
            continue
        if match[2]:
            if not 60 <= clock < 13 * 60:
                continue
            clock = clock % (12 * 60) + (12 * 60 if match[2].lower() == "p" else 0)
        clocks.append(clock)
    unique = set(clocks) | ({span[0]} if span else set())
    return next(iter(unique)) if len(unique) == 1 else None


def event_end(event, start):
    if start is None:
        return None
    end = event.get("time_interval", {}).get("end")
    if end:
        try:
            return minutes(end)
        except ValueError:
            return None
    span = stored_range(event)
    if span and start == span[0]:
        return span[1]
    if re.search(r"\bflight\b", event["event_label"], re.I) and any(
            re.search(r"\bfrom\b.+\bto\b", place, re.I) for place in event["where"]):
        return None  # The departure and arrival may have different local clocks.
    duration = event.get("how_long")
    if duration and not event.get("field_qualifiers", {}).get("how_long", {}).get("approximate"):
        return start + duration
    return None


def morning_coverage(memory):
    events = memory.state["events"]
    ids = memory.state["periods"]["morning"]["event_ids"]
    wake_times = [event_start(events[ref]) for ref in ids if WAKE.search(events[ref]["event_label"])]
    lunch_times = [event_start(event) for event in events.values() if is_lunch(event)]
    start = min((value for value in wake_times if value is not None), default=None)
    end = min((value for value in lunch_times if value is not None and (start is None or value > start)), default=None)
    intervals, unplaced = [], []
    for ref in ids:
        event = events[ref]
        if WAKE.search(event["event_label"]) or is_lunch(event):
            continue
        first = event_start(event)
        last = event_end(event, first)
        if start is not None and end is not None and first is not None and (first >= end or (last is not None and last <= start)):
            continue
        if first is None or last is None or last <= first:
            unplaced.append(ref)
        else:
            intervals.append((first, last, ref))
    intervals.sort()
    gaps = []
    if start is not None and end is not None:
        cursor = start
        idle = [(item["start"], item["end"], "") for item in memory.state.get("morning_idle", [])]
        for first, last, _ in sorted([*intervals, *idle]):
            if last <= start or first >= end:
                continue
            if first > cursor:
                gaps.append((cursor, min(first, end)))
            cursor = max(cursor, last)
        if cursor < end:
            gaps.append((cursor, end))
    return start, end, intervals, unplaced, gaps


def clock_text(value):
    return f"{value // 60:02d}:{value % 60:02d}"


def describe_gap(memory, first, last, start, end, intervals):
    events = memory.state["events"]
    previous = next((event_name(events[ref]) for _, finish, ref in reversed(intervals) if finish == first), None)
    following = next((event_name(events[ref]) for begin, _, ref in intervals if begin == last), None)
    if first == start:
        previous = "waking up"
    if last == end:
        following = "lunch"
    if previous and following:
        if previous in {"breakfast", "lunch", "dinner"}:
            previous = "finishing " + previous
        if following == "the gym":
            following = "getting to the gym"
        return f"What did you do between {previous} and {following} ({clock_text(first)}–{clock_text(last)})?"
    return f"What were you doing between {clock_text(first)} and {clock_text(last)}, if you remember?"


def asked_window(pending):
    if not pending or pending.get("purpose") != "morning_gap":
        return None
    window = pending.get("window")
    if window is None:
        match = re.search(r"between (\d{2}:\d{2}) and (\d{2}:\d{2})", pending.get("text", ""))
        window = [minutes(clock) for clock in match.groups()] if match else None
    if window and 0 <= window[0] < window[1] < 24 * 60:
        return window
    return None


def gap_answer_window(pending, source, proposal):
    """Return the question's window for a single activity with no finer timing."""
    if not pending or pending.get("purpose") != "morning_gap" or len(proposal["events"]) != 1:
        return None
    fields = proposal["events"][0]["fields"]
    if {"when", "how_long"} & fields.keys() or re.search(
            r"\b(?:then|after that|followed by|for a (?:bit|while)|part of (?:it|the time)|"
            r"(?:before|after|around)\s+\d|\d{1,2}:\d{2}|(?:minutes?|hours?|mins?|hrs?)\b)", source, re.I):
        return None
    return asked_window(pending)


def place_gap_answer(memory, ref, window, question_turn, source_turn, evidence):
    if any(memory.state["field_states"][ref][field]["status"] != "not_asked"
           for field in ("when", "how_long")):
        return
    start, end = window
    qualifier = {"basis": "question_window", "question_turn": question_turn, "source_turn": source_turn,
                 "start": clock_text(start), "end": clock_text(end), "source_text": evidence}
    for field, value in (("when", [clock_text(start)]), ("how_long", end - start)):
        memory.set_field(ref, field, value, source_turn, evidence=evidence)
        memory.state["field_states"][ref][field]["qualifier"] = qualifier
        memory.state["events"][ref].setdefault("field_qualifiers", {})[field] = qualifier


def timeline_summary(memory):
    start, end, intervals, unplaced, gaps = morning_coverage(memory)
    events = memory.state["events"]
    wake = clock_text(start) if start is not None else "unknown"
    lunch = clock_text(end) if end is not None else "unknown"
    lines = [f"Morning timeline — wake-up {wake}, lunch {lunch}."]
    entries = [(first, last, event_name(events[ref])) for first, last, ref in intervals]
    entries.extend((item["start"], item["end"], "no activity reported (confirmed)")
                   for item in memory.state.get("morning_idle", []))
    entries.extend((first, last, "not accounted for yet") for first, last in gaps)
    lines.extend(f"{clock_text(first)}–{clock_text(last)}  {label}" for first, last, label in sorted(entries))
    lines.extend(f"Time or duration still unclear — {event_name(events[ref])}" for ref in unplaced)
    return "\n".join(lines)
