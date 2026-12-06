"""Text interviewer: contextual dialogue, quoted extraction, durable turns.

Not a complete course agent: no images or automatic coreference resolution.
Automatic saving validates structure/provenance, not semantic truth.
"""
import copy
import logging
import re
from hashlib import sha256
from pathlib import Path

from cltl.llm.day_extractor import NeedsClarification, prepare_update, _check_order_cycles
from cltl.llm.dialogue_interpreter import DialogueInterpreter, duration_minutes, eligible_events, same_field_value
from cltl.llm.dialogue_timeline import explicit_subevents, confirm_interval, minutes
from cltl.llm.day_memory import DayMemory
from cltl.llm.day_preview import DayMemoryPreview
from cltl.llm.day_review import (WAKE, asked_window, describe_gap, event_name, event_start,
                                gap_answer_window, is_lunch, morning_coverage, place_gap_answer, timeline_summary)
from cltl.llm.dialogue_repairs import (active_issue, register_issues, issue_goal, open_issues, nonanswer,
                                     decision, apply_decision, confirmation_reply, spoken_duration)

logger = logging.getLogger(__name__)
PERIODS = ("morning", "midday", "afternoon", "night")
OPENINGS = {
    "morning": "Hi, I'm Leolani. Lets talk about your day, at what time did you wake up?",
    "midday": "What did you do around lunchtime?",
    "afternoon": "How did you spend your afternoon?",
    "night": "What did you do in the evening or at night?",
}
DETAIL_QUESTION = re.compile(
    r"^(?:and\s+)?(?:where\b|when\b|what time\b|how long\b|who (?:was|were) (?:with|there)\b|"
    r"were you (?:alone|on your own|with)\b|did (?:you|anyone) (?:go with|come with|travel with|join)\b)", re.I)
MOOD_CHECKIN = re.compile(
    r"\bhow(?:'s| is| was| has| did) (?:your|the) (?:day|morning)\b(?!.*\b(?:spent|spend|filled)\b)", re.I)


class DayDialogue:
    def __init__(self, llm, output):
        self.llm = llm
        self.extractor = DialogueInterpreter(llm)
        self.output = Path(output)
        self.memories = {}
        self.failed_saves = set()

    def folder(self, session):
        return self.output / sha256(str(session).encode()).hexdigest()

    def memory(self, session):
        if session not in self.memories:
            path = self.folder(session) / "session_state.json"
            memory = DayMemory.load(path) if path.exists() else DayMemory(str(session))
            memory.state["dialogue"].setdefault("controller", {
                "started": False, "period": 0, "asked": {}, "retries": 0, "finished": False,
            })
            self.memories[session] = memory
        return self.memories[session]

    @staticmethod
    def _turn(memory, text, speaker):
        number = memory.add_turn(text)
        memory.state["turns"][-1]["speaker"] = speaker
        return number

    def _answer(self, session, memory, text, pending):
        if session in self.failed_saves:
            raise OSError("Session stopped after a save failure; inspect saved files before restarting.")
        turn = self._turn(memory, text, "agent")
        memory.state["dialogue"]["pending_question"] = (
            {**pending, "text": text, "turn_id": turn} if pending else None)
        if pending:
            questions = re.findall(r"[^.!?]*\?", text)
            memory.state["dialogue"]["pending_question"]["text"] = (
                questions[-1].strip() if questions else pending.get("text", text))
        control = memory.state["dialogue"]["controller"]
        detail = pending and (pending.get("kind") == "interval_confirmation" or (
            pending.get("kind") == "field" and pending.get("field") != "what"))
        control["detail_streak"] = control.get("detail_streak", 0) + 1 if detail else 0
        try:
            memory.save(self.folder(session))
        except OSError:
            self.failed_saves.add(session)
            raise
        self.memories[session] = memory
        return text

    def start(self, session):
        return self.respond(session, "/start")

    @staticmethod
    def _social_feedback(text):
        """Recognise complete social answers, never a clause within an activity.

        Full-message matching deliberately leaves mixed mood/activity messages
        to the extractor, so 'Great! I had breakfast' still contributes facts.
        """
        clean = text.lower().replace("\u2019", "'").strip(" .!?,")
        clean = re.sub(r"[, ]*\b(?:to be honest|honestly|to be fair)$", "", clean).strip(" .!?,")
        clean = re.sub(r"[,!.?]*\s*(?:and |what about |how about )?you\??$", "", clean).strip(" .!?,")
        clean = re.sub(r"[,!.?]*\s*(?:thanks|thank you)$", "", clean).strip(" .!?,")
        positive = r"great|good|pretty good|very good|really good|really great|wonderful|lovely|nice|amazing|fantastic|excellent|happy|well|fine|not bad"
        negative = r"bad|not good|not great|terrible|awful|rough|stressful|difficult|sad|tired|exhausted|a bit tired|very tired|really tired"
        neutral = r"okay|ok|alright|all right|busy|quiet|normal|so-so"
        prefix = r"(?:(?:my (?:morning|day|afternoon|evening|night)|it) (?:has been|was|is|went)|(?:i am|i'm|im|i feel|i felt|i'm doing|i am doing))\s+"
        for pattern, feedback in (
                (positive, "Glad to hear that!"),
                (negative, "That sounds tough. We can take our time."),
                (neutral, "Thanks for sharing.")):
            if re.fullmatch(r"(?:" + prefix + r")?(?:(?:a bit|quite|rather|really|very|pretty)\s+)?(?:" + pattern + r")", clean):
                if re.search(r"\bbusy\b", clean):
                    return "Sounds like you had a lot going on."
                return feedback
        return None

    @staticmethod
    def _fragment(text, pending, memory):
        """Only narrow single-field answers; never fabricate a source sentence."""
        if not pending or pending.get("kind") != "field":
            return None
        field, ref = pending["field"], pending["event_id"]
        if ref not in memory.state["events"]:
            return None
        clean = text.strip().rstrip(".! ")
        lowered = clean.lower()
        lowered = re.sub(r"\bdont\b", "don't", lowered)
        lowered = re.sub(r"\bcant\b", "can't", lowered)
        if field == "when":
            aliases = {memory.state["events"][ref]["event_label"], "it", "that"}
            for alias in sorted(aliases, key=len, reverse=True):
                shortened = re.sub(r"^" + re.escape(alias) + r"\s+(?:was|started|began|starts|is)\s+", "", clean, flags=re.I)
                if shortened != clean:
                    clean, lowered = shortened, shortened.lower()
                    break
            if re.search(r"\bso\s+(?:at\s+)?", lowered):
                clean = re.split(r"\bso\s+", clean, flags=re.I)[-1]
                lowered = clean.lower()
        value, status = None, "known"
        if re.fullmatch(r"(?:i )?(?:don't|do not|can't|cannot) (?:remember|recall|say)|not sure|i don't know", lowered):
            status = "unknown_after_asking"
        elif re.fullmatch(r"(?:i )?(?:would )?(?:rather not|prefer not)(?: to say| say)?", lowered):
            status = "declined"
        elif field == "when" and re.fullmatch(
                r"(?:(?:it was|at|around|about|roughly)\s+)*(?:\d{1,2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)(?:\s+(?:in the )?(?:morning|afternoon|evening|night))?", lowered):
            value = [clean]
        elif field == "with_whom" and lowered in {"alone", "on my own", "by myself", "no one", "nobody", "i was alone", "i was on my own"}:
            status = "explicit_none"
        elif field == "with_whom" and (companion := re.fullmatch(
                r"(?:(?:I|i) was with |[Ww]ith )?([A-Z][\w\u00c0-\u024f'-]*(?: [A-Z][\w\u00c0-\u024f'-]*)?)(?:,? my [\w'-]+)?", clean)) and companion[1].lower() not in {
                    "maybe", "actually", "someone", "somebody", "yes", "no", "thanks", "okay", "hello", "hi", "sorry", "i"}:
            if companion[1].lower() in {"she", "her", "he", "him", "they", "them", "we", "it", "there"}:
                return None
            value = [companion[1]]
        elif field == "with_whom" and lowered not in {"maybe", "actually", "someone", "somebody", "yes", "no", "thanks", "okay", "hello", "hi", "sorry"} and re.fullmatch(r"(?:with )?[A-Z][a-z]+(?: [A-Z][a-z]+)?", clean):
            if lowered in {"she", "her", "he", "him", "they", "them", "we", "it", "there"}:
                return None
            value = [clean[5:] if clean.startswith("with ") else clean]
        elif field == "how_long" and (duration := duration_minutes(clean)) is not None:
            value = duration[0]
        elif field == "where" and (re.fullmatch(r"(?:at |in )?(?:home|the library|the park|school|uni|university|work)", lowered)
                                  or re.fullmatch(r"(?:at|in|inside|outside|near)\s+[\w' -]{1,60}", clean, re.I)):
            value = [re.sub(r"^(?:at|in|inside|outside|near)\s+", "", clean, flags=re.I)]
        else:
            return None
        if status != "known":
            value = None if field == "how_long" else []
        if field == "when" and status == "known":
            clock = re.search(r"\b(\d{1,2})(?::(\d{2}))?", lowered)
            if clock and (int(clock[1]) > 23 or (clock[2] and int(clock[2]) > 59)):
                return None
        if field == "how_long" and status == "known" and value <= 0:
            return None
        return {"events": [{"ref": ref, "fields": {field: {
            "value": value, "status": status, "correction": False, "evidence": text,
        }}}], "after": []}

    @staticmethod
    def _time_and_duration(text, pending):
        if not pending or pending.get("kind") != "field" or pending.get("field") not in {"when", "how_long"}:
            return None
        clock = r"(?:[01]?\d|2[0-3]):[0-5]\d"
        span = re.fullmatch(rf"\s*(?:from\s+)?({clock})\s*(?:to|[-–])\s*({clock})\s*[.!]?\s*", text, re.I)
        if span:
            start, end = (minutes(value) for value in span.groups())
            if end <= start:
                return None
            return {"events": [{"ref": pending["event_id"], "fields": {
                "when": {"value": [span[1]], "status": "known", "correction": False, "evidence": span[1]},
                "how_long": {"value": end - start, "status": "known", "correction": False, "evidence": text},
            }}], "after": []}
        if pending.get("purpose") != "timeline_review":
            return None
        match = re.fullmatch(
            r"\s*((?:at\s+)?(?:about\s+|around\s+)?(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*[ap]m)?)"
            r"(?:\s*[,;]\s*(?:and\s+)?|\s+and\s+|\s+(?=for\b))(.+?)\s*[.!]?\s*", text, re.I)
        if not match or (duration := duration_minutes(match[2])) is None:
            return None
        fields = {}
        for field, value, quote in (("when", [match[1]], match[1]), ("how_long", duration[0], match[2])):
            fields[field] = {"value": value, "status": "known", "correction": False, "evidence": quote}
        return {"events": [{"ref": pending["event_id"], "fields": fields}], "after": []}

    @staticmethod
    def _named_duration(text, memory):
        """Parse a single duration stated for one clearly identified activity."""
        match = re.fullmatch(r"(?:(actually|sorry|i meant)[, ]+)?(.+?)\s+(?:took|lasted)\s+(.+)",
                             text, re.I)
        if not match or (parsed := duration_minutes(match[3])) is None:
            return None
        ref_options = eligible_events(text, memory)
        if len(ref_options) != 1:
            return None
        ref = ref_options[0]
        subject = re.sub(r"^the\s+", "", match[2], flags=re.I).casefold()
        event = memory.state["events"][ref]
        if subject not in {"it", "that", event["event_type"].casefold(), event["event_label"].casefold()}:
            return None
        return {"events": [{"ref": ref, "fields": {"how_long": {
            "value": parsed[0], "status": "known", "correction": bool(match[1]), "evidence": match[3],
        }}}], "after": []}

    @staticmethod
    def _field_metadata(field, quote):
        metadata = {"source_text": quote}
        if field == "how_long" and (parsed := duration_minutes(quote)):
            metadata["approximate"] = parsed[1]
        elif field == "when":
            metadata["approximate"] = bool(re.search(r"\b(?:about|around|roughly|approximately)\b", quote, re.I))
        return metadata

    def _after_clarification(self, session, memory, reply, goal):
        upcoming = next(open_issues(memory), None)
        if upcoming:
            return self._answer(session, memory, f"{reply} {upcoming['question']}", issue_goal(upcoming))
        return self._answer(session, memory, reply, goal)

    @staticmethod
    def _repeats_question(memory, question):
        previous = next((turn["utterance"] for turn in reversed(memory.state["turns"])
                         if turn.get("speaker") == "agent"), "")
        recent = re.findall(r"[^.!?]*\?", previous)
        return bool(recent and question.strip().casefold() == recent[-1].strip().casefold())

    def _continue_day(self, memory, focus=None, *, anchor=None):
        control = memory.state["dialogue"]["controller"]
        if focus:
            control["focus"] = focus
        earlier = anchor or focus
        if earlier and not control.get("review_queue"):
            ids = memory.state["periods"][PERIODS[control["period"]]]["event_ids"]
            successors = {link["event_id"] for link in memory.state["temporal_relations"]
                          if link["relation"] == "after" and link["other_event_id"] == earlier}
            ordered = [ref for ref in ids if ref in successors]
            if ordered:
                control["review_queue"] = ordered
                return self._review_next(memory)
        candidates = ["What happened next?", "What else did you do that day?"]
        if anchor:
            label = memory.state["events"][anchor]["event_label"].casefold()
            if label in {"breakfast", "lunch", "dinner", "class", "work", "school"}:
                candidates.insert(0, f"What did you do after {label}?")
            elif label == "gym":
                candidates.insert(0, "What did you do after the gym?")
            elif label in {"flight", "walk", "meeting", "presentation", "workout"}:
                candidates.insert(0, f"What did you do after your {label}?")
        question = next(
            (option for option in candidates
             if not self._repeats_question(memory, option)),
            "What else would you like to tell me about your day?",
        )
        return question, {"kind": "broad", "period": PERIODS[control["period"]], "planned": True}

    def _review_next(self, memory):
        state = memory.state
        control = state["dialogue"]["controller"]
        pending = state["dialogue"].get("pending_question") or {}
        queue = control.get("review_queue", [])
        if queue:
            while queue:
                ref = queue[0]
                event = state["events"][ref]
                name = event_name(event)
                state_fields = state["field_states"][ref]
                asked = control["asked"].setdefault(ref, [])
                same_topic = pending.get("event_id") == ref and control.get("focus") == ref
                point = re.search(r"\b(?:woke|wake|waking|get(?:ting)? up|got up)\b", event["event_label"], re.I)
                is_lunch_boundary = control["period"] == 0 and is_lunch(event)
                if state_fields["when"]["status"] == "not_asked" and "when" not in asked:
                    field = "when"
                    question = ("What time was that?" if same_topic else
                                "What time did you get to the gym?" if name == "the gym" else
                                f"What time did {name} start?")
                elif not point and not is_lunch_boundary and state_fields["how_long"]["status"] == "not_asked" and "how_long" not in asked:
                    field = "how_long"
                    question = ("How long did it last?" if same_topic else
                                "How long were you at the gym?" if name == "the gym" else
                                f"How long did {name} last?")
                else:
                    queue.pop(0)
                    continue
                asked.append(field)
                return question, {"kind": "field", "event_id": ref, "field": field,
                                  "purpose": "timeline_review", "planned": True}
            control.pop("review_queue", None)
            # Anchor continuation to the last known event, even when the user
            # just went back to correct an earlier one.
            if control["period"] != 0:
                return self._continue_day(memory, anchor=ref)
            coverage = self._morning_question(memory)
            return coverage or self._continue_day(memory, anchor=ref)
        if control["period"] == 0:
            return self._morning_question(memory)
        return None

    def _morning_question(self, memory):
        start, end, intervals, unplaced, gaps = morning_coverage(memory)
        if start is None or end is None:
            return None
        control = memory.state["dialogue"]["controller"]
        asked = control.setdefault("asked_morning_gaps", [])
        for first, last in (() if unplaced else gaps):
            if [first, last] not in asked:
                asked.append([first, last])
                return (describe_gap(memory, first, last, start, end, intervals),
                        {"kind": "broad", "period": "morning", "purpose": "morning_gap", "planned": True,
                         "window": [first, last]})
        if not gaps and not unplaced and not control.get("morning_covered"):
            control["morning_covered"] = True
            memory.mark_period("morning", "reviewed", memory.state["periods"]["morning"]["event_ids"])
            control["period"] = 1
            memory.mark_period("midday", "in_progress", memory.state["periods"]["midday"]["event_ids"])
            question, goal = self._lunch_question(memory, end)
            return timeline_summary(memory) + ".\n" + question, goal
        if gaps or unplaced:
            return ("There are still a few times open in the morning. Would you like to add anything or move on to lunch?",
                    {"kind": "broad", "period": "morning", "purpose": "morning_open", "planned": True})
        return None

    @staticmethod
    def _lunch_question(memory, boundary=None):
        state = memory.state
        control = state["dialogue"]["controller"]
        for ref, event in state["events"].items():
            if not is_lunch(event) or (boundary is not None and event_start(event) != boundary):
                continue
            asked = control["asked"].setdefault(ref, [])
            if state["field_states"][ref]["with_whom"]["status"] == "not_asked" and "with_whom" not in asked:
                asked.append("with_whom")
                control["focus"] = ref
                return ("Who did you have lunch with, if anyone?",
                        {"kind": "field", "event_id": ref, "field": "with_whom",
                         "purpose": "meal_followup", "period": "midday", "planned": True})
            break
        return "What did you do after lunch?", {"kind": "broad", "period": "midday", "planned": True}

    def _next(self, memory, touched, conversation_intent=None):
        control = memory.state["dialogue"]["controller"]
        focus_ids = memory.state["periods"][PERIODS[control["period"]]]["event_ids"]
        planner = getattr(self.llm, "plan_dialogue", None)
        if planner and conversation_intent != "clarify":
            if control["period"] == 0 and not control.get("review_queue"):
                _, end, _, unplaced, _ = morning_coverage(memory)
                if end is not None:
                    event_fields = memory.state["field_states"]
                    needs_time = [ref for ref in unplaced if any(
                        event_fields[ref][field]["status"] == "not_asked" and field not in control["asked"].get(ref, [])
                        for field in ("when", "how_long"))]
                    if needs_time:
                        control["review_queue"] = needs_time
            review = self._review_next(memory)
            if review:
                return review
        # A first wake-up time is an opening anchor. Ask for the next real
        # activity rather than requesting plans or judging the hour.
        if (control["period"] == 0 and conversation_intent is None and len(touched) == 1
                and len(memory.state["events"]) == 1 and not control.get("asked_after_waking")):
            event = memory.state["events"][touched[0]]
            if WAKE.search(event["event_label"]) and event["when"]:
                control["asked_after_waking"] = True
                return ("What did you do after waking up?",
                        {"kind": "broad", "period": "morning", "planned": True})
        if planner:
            options = ["broad"]
            explored = control.setdefault("explored", [])
            relevant = list(dict.fromkeys([*touched, *focus_ids]))
            pending = memory.state["dialogue"].get("pending_question") or {}
            focus = pending.get("event_id")
            answered_followup = (pending.get("kind") == "field" and
                                 pending.get("purpose") not in {"clarification", "conflict"} and
                                 not any(ref != focus for ref in touched))
            latest_turn = next((t["turn_id"] for t in reversed(memory.state["turns"])
                                if t.get("speaker") == "user"), None)
            latest_changes = [change for change in memory.state["changes"] if change.get("source_turn") == latest_turn]
            supplied = len(latest_changes)
            if supplied == 1 and latest_changes[0].get("operation") == "confirmation":
                change = latest_changes[0]
                if change["field"] == "how_long":
                    ref = change["event_id"]
                    question, goal = self._continue_day(memory, ref)
                    return confirmation_reply(memory, ref, "how_long") + " " + question, goal
            elaborated = {change["event_id"] for change in latest_changes
                          if change.get("field") == "what" and change.get("operation") == "addition"}
            allow_details = control.get("detail_streak", 0) < 1 and len(touched) < 2 and supplied < 3
            for ref in ([] if conversation_intent in {"social", "clarify"} else touched):
                asked = control["asked"].setdefault(ref, [])
                if ref not in explored and ref not in asked and ref not in elaborated:
                    options.append("explore:" + ref)
                if len(asked) < 2 and allow_details:
                    options.extend("field:" + ref + ":" + field for field in ("when", "where", "with_whom", "how_long")
                                   if field not in asked and memory.state["field_states"][ref][field]["status"] == "not_asked")
            if latest_changes and all(change.get("correction") for change in latest_changes):
                # Confirmation is derived from accepted values, not a model's
                # invented narrative about why the person corrected them.
                labels = {"when": "time", "where": "place", "with_whom": "company",
                          "who": "person", "what": "details", "with_what": "equipment"}
                confirmations = []
                for change in latest_changes:
                    event = memory.state["events"][change["event_id"]]
                    value, field = change["value"], change["field"]
                    value = ", ".join(value) if isinstance(value, list) else str(value)
                    if field == "how_long" and change["value"] is not None:
                        confirmations.append(confirmation_reply(memory, change["event_id"], field))
                    else:
                        confirmations.append(f"For {event['event_label']}, the {labels.get(field, 'detail')} was {value}.")
                reply = " ".join(dict.fromkeys(confirmations))
                question, goal = self._continue_day(memory, touched[-1] if touched else latest_changes[-1]["event_id"])
                control["last_plan"] = {"choice": "broad", "question": question, "mode": "confirmed_facts"}
                return reply + " " + question, goal
            if answered_followup and options == ["broad"]:
                return self._continue_day(memory, focus)
            reaction_scope = (touched[0] if touched else focus or control.get("focus")) or PERIODS[control["period"]]
            reacted = control.setdefault("reacted", [])
            allow_reaction = reaction_scope not in reacted
            try:
                plan = planner({"options": options, "turn_intent": conversation_intent,
                                "period": PERIODS[control["period"]],
                                "elaborated_events": sorted(elaborated),
                                "latest_event_ids": touched,
                                "allow_acknowledgement": allow_reaction,
                                "answered_followup": answered_followup,
                                "events": {ref: {key: value for key, value in memory.state["events"][ref].items()
                                                 if key not in {"human_turn", "agent_turn", "field_qualifiers"}}
                                           for ref in relevant},
                                "pending_question": memory.state["dialogue"].get("pending_question"),
                                "detail_streak": control.get("detail_streak", 0),
                                "recent_turns": memory.state["turns"][-8:]})
                choice, followup = plan["choice"], plan["question"].strip()
                acknowledgement = plan.get("acknowledgement", "").strip()
                # When the question field is usable, keep it and discard any
                # extra question the model put in the acknowledgement field.
                if followup.count("?") == 1 and "?" in acknowledgement:
                    sentences = re.findall(r"[^.!?]+[.!?]", acknowledgement)
                    acknowledgement = next((part.strip() for part in sentences if not part.endswith("?")), "")
                if "?" not in acknowledgement and len(acknowledgement.split()) > 12:
                    acknowledgement = ""
                question = (acknowledgement + " " + followup).strip()
                # Some local models put the complete reply in acknowledgement.
                # Validate the actual question, regardless of which key holds it.
                questions = list(re.finditer(r"[^.!?]*\?", question))
                followup = questions[-1].group().strip() if questions else ""
                if (choice not in options or question.count("?") != 1
                        or len(question.split()) > 60):
                    raise ValueError("Invalid conversational plan")
                if choice == "broad" and DETAIL_QUESTION.match(followup):
                    raise ValueError("Broad invitation became a detail question")
                if choice == "broad" and (answered_followup or (
                        touched and not re.search(r"\b(?:next|after(?:ward|wards)?|else|rest|later)\b", followup, re.I))):
                    # Preserve a first, grounded question even if the model
                    # used the wrong option name. It still uses the event budget.
                    if not answered_followup and len(touched) == 1:
                        ref = touched[0]
                        label = memory.state["events"][ref]["event_label"]
                        if (f"explore:{ref}" in options and not DETAIL_QUESTION.match(followup)
                                and re.search(r"\b" + re.escape(label) + r"\b", followup, re.I)):
                            choice = f"explore:{ref}"
                    if choice == "broad":
                        followup, _ = self._continue_day(memory, focus, anchor=touched[-1] if touched else None)
                if choice == "broad" and touched and not answered_followup:
                    label = memory.state["events"][touched[-1]]["event_label"]
                    if re.fullmatch(r"[a-z]+", label, re.I) and not re.search(
                            r"\b" + re.escape(label) + r"\b", followup, re.I):
                        followup, _ = self._continue_day(memory, focus, anchor=touched[-1])
                if followup and self._repeats_question(memory, followup):
                    raise ValueError("Question repeats the previous turn")
                if conversation_intent == "social" and MOOD_CHECKIN.search(followup):
                    raise ValueError("Social response repeated a general mood check-in")
                if choice != "broad":
                    ref = choice.split(":")[1]
                    label = memory.state["events"][ref]["event_label"]
                    words = [word for word in re.findall(r"\w+", label) if len(word) > 2]
                    if words and not any(re.search(r"\b" + re.escape(word) + r"\b", followup, re.I) for word in words):
                        raise ValueError("Question lost its activity")
                    if choice.startswith("explore:") and re.search(r"\b(?:what time|how long|who.*with|where)\b", followup, re.I):
                        raise ValueError("Exploration became a checklist question")
                    if choice.startswith("field:"):
                        field = choice.split(":")[2]
                        cues = {"when": r"\b(?:when|time|early|late)\b", "where": r"\b(?:where|place|location)\b",
                                "how_long": r"\b(?:long|duration|minutes|hours)\b",
                                "with_whom": r"\b(?:who|with|alone|own|someone|anyone)\b"}
                        if not re.search(cues[field], followup, re.I):
                            raise ValueError("Question does not match the answer field")
                    if re.search(r"\b(?:uni|university)\b", label, re.I):
                        followup = re.sub(r"\bhave\s+(uni|university)\b", r"go to \1", followup, flags=re.I)
                # The model can place both parts in either field. Split the
                # actual reply so the reaction limit also applies in that case.
                reaction = question[:questions[-1].start()].strip()
                if allow_reaction and reaction and len(reaction.split()) <= 12:
                    reacted.append(reaction_scope)
                    question = reaction + " " + followup
                else:
                    question = followup
                goal = {"kind": "broad", "period": PERIODS[control["period"]], "planned": True}
                if choice.startswith("explore:"):
                    ref = choice.split(":")[1]
                    explored.append(ref)
                    goal.update(kind="field", event_id=ref, field="what", purpose="experience")
                elif choice.startswith("field:"):
                    _, ref, field = choice.split(":")
                    control["asked"][ref].append(field)
                    goal.update(kind="field", event_id=ref, field=field)
                control["last_plan"] = {"choice": choice, "question": question, "mode": "model"}
                return question, goal
            except Exception as error:
                control["last_plan"] = {"mode": "fallback", "reason": str(error), "proposal": locals().get("plan")}
                logger.debug("Agent planning unavailable; using bounded fallback", exc_info=True)
            # A failed model plan must not silently resume an interrogation.
            if not allow_details:
                return self._continue_day(memory, anchor=touched[-1] if touched else None)
        if conversation_intent in {"social", "clarify"}:
            latest = next((turn["utterance"] for turn in reversed(memory.state["turns"])
                           if turn.get("speaker") == "user"), "")
            feedback = self._social_feedback(latest)
            question = "What happened?" if feedback else "What would you like to tell me about that part of your day?"
            if self._repeats_question(memory, question):
                question, _ = self._continue_day(memory)
            return (f"{feedback} {question}" if feedback else question,
                    {"kind": "broad", "period": PERIODS[control["period"]]})
        for ref in dict.fromkeys([*touched, *focus_ids]):
            asked = control["asked"].setdefault(ref, [])
            if len(asked) >= 2:
                continue
            event = memory.state["events"][ref]
            for field in ("when", "with_whom", "how_long", "where"):
                if field in asked or memory.state["field_states"][ref][field]["status"] != "not_asked":
                    continue
                if planner and f"field:{ref}:{field}" not in options:
                    continue
                asked.append(field)
                label = event["event_label"]
                label = re.sub(r"^(?:had|have|having|ate|went to|go to|going to|went for|attended)\s+(?:the\s+)?", "", label, flags=re.I)
                questions = {
                    "when": f"Roughly what time was {label}?",
                    "with_whom": f"Were you on your own for {label}, or with someone?",
                    "how_long": f"About how long did {label} last?",
                    "where": f"Where were you for {label}?",
                }
                speaker_names = {"I", *[chain["name"] for chain in memory.state["coreference_chains"]
                                        if chain.get("kind") == "speaker"]}
                actors = event.get("who", [])
                if field == "with_whom" and actors and not any(actor in speaker_names for actor in actors):
                    questions[field] = f"Who was with {', '.join(actors)} during {label}?"
                goal = {"kind": "field", "event_id": ref, "field": field}
                if planner:
                    goal["planned"] = True
                return questions[field], goal
        period = PERIODS[control["period"]]
        return ("What else did you do during that part of the day? If that's everything, we can move on.",
                {"kind": "broad", "period": period})

    @staticmethod
    def _references(memory, touched, text):
        """Register named people/aliases and event-field mentions with provenance."""
        chains = memory.state["coreference_chains"]
        for ref in touched:
            event = memory.state["events"][ref]
            for field in ("who", "with_whom"):
                for mention in event[field]:
                    chain = next((c for c in chains if c["name"].lower() == mention.lower() or
                                  mention.lower() in [a.lower() for a in c.get("aliases", [])]), None)
                    if chain is None:
                        chain = {"entity_id": f"person{len(chains) + 1}", "name": mention,
                                 "kind": "speaker" if mention == "I" else "person",
                                 "aliases": [], "mentions": []}
                        chains.append(chain)
                    occurrence = {"event": ref, "field": field, "mention": mention}
                    if occurrence not in chain["mentions"]:
                        chain["mentions"].append(occurrence)
                    if field == "with_whom":
                        match = re.search(re.escape(mention) + r",?\s+(my\s+[\w'-]+)", text, re.I)
                        if match and match[1] not in chain["aliases"]:
                            chain["aliases"].append(match[1])

    def _advance(self, session, memory, text):
        control = memory.state["dialogue"]["controller"]
        self._turn(memory, text, "user")
        for issue in open_issues(memory):
            issue.update(status="unresolved", resolution_turn=memory.state["turns"][-1]["turn_id"])
        period = PERIODS[control["period"]]
        memory.mark_period(period, "reviewed", memory.state["periods"][period]["event_ids"])
        control.pop("review_queue", None)
        memory.state["dialogue"].pop("clarification", None)
        if control["period"] == len(PERIODS) - 1:
            return self._finish(session, memory, None)
        control["period"] += 1
        period = PERIODS[control["period"]]
        memory.mark_period(period, "in_progress")
        if period == "midday" and any(is_lunch(event) for event in memory.state["events"].values()):
            question, goal = self._lunch_question(memory)
            return self._answer(session, memory, question, goal)
        return self._answer(session, memory, OPENINGS[period], {"kind": "broad", "period": period})

    def _finish(self, session, memory, text):
        memory.state["dialogue"]["controller"]["finished"] = True
        memory.state["dialogue"].pop("clarification", None)
        if text:
            self._turn(memory, text, "user")
            for issue in open_issues(memory):
                issue.update(status="unresolved", resolution_turn=memory.state["turns"][-1]["turn_id"])
        return self._answer(session, memory, "Here is what I have saved:\n" + DayMemoryPreview.summary(memory)
                            + "\nIs anything missing or incorrect? You can still add details or corrections.", None)

    def _wording(self, memory, text, question, goal):
        """Let Qwen phrase a planned goal; never use its reply to update facts."""
        if goal and goal.get("planned"):
            return question

        method = getattr(self.llm, "phrase_dialogue", None)
        if method is None:
            return "Thanks for telling me. " + question
        event = memory.state["events"].get(goal.get("event_id"), {}) if goal else {}
        context = {"user_message": text, "goal": goal, "activity": event.get("event_label"),
                   "activity_description": event.get("what", []), "activity_type": event.get("event_type"),
                   "default_question": question,
                   "recent_turns": memory.state["turns"][-6:]}
        try:
            reply = method(context)
            ack, followup = reply["acknowledgement"].strip(), reply["question"].strip()
            if "?" in ack:
                ack = ""
            if self._repeats_question(memory, followup):
                return question
            field = goal.get("field") if goal else None
            cues = {"when": r"\b(?:when|time)\b", "where": r"\b(?:where|place|location)\b",
                    "how_long": r"\b(?:long|duration|minutes|hours)\b",
                    "with_whom": r"\b(?:who|with|alone|own|someone)\b"}
            if len((ack + " " + followup).split()) > 55 or followup.count("?") != 1:
                raise ValueError("Reply too long or not a single question")
            if field in cues and not re.search(cues[field], followup, re.I):
                raise ValueError("Question changed the goal")
            if not field and (DETAIL_QUESTION.match(followup)
                              or not re.search(r"\b(?:do|did|morning|afternoon|day|lunchtime|evening|night)\b", followup, re.I)):
                raise ValueError("Broad question lost the day-reconstruction goal")
            label = event.get("event_label", "")
            if re.search(r"\b(?:uni|university|school|college)\b", label, re.I) and re.search(r"\b(?:have|had)\s+(?:uni|university|school|college)\b", followup, re.I):
                followup = re.sub(r"\b(?:have|had)\s+(uni|university|school|college)\b",
                                  r"go to \1", followup, flags=re.I)
            if label and not any(re.search(r"\b" + re.escape(word) + r"\b", followup, re.I)
                                 for word in re.findall(r"\w+", label) if len(word) > 2):
                raise ValueError("Question lost the activity")
            recent = [turn["utterance"] for turn in memory.state["turns"][-6:] if turn.get("speaker") == "agent"]
            if ack and any(turn.lower().startswith(ack.lower()) for turn in recent):
                ack = ""
            return (ack + " " + followup).strip()
        except Exception:
            logger.debug("Natural wording unavailable; using planned question", exc_info=True)
            return question

    def _explain_question(self, session, memory, text):
        """Answer metaconversation using the stored target, without extracting facts."""
        pending = memory.state["dialogue"].get("pending_question")
        self._turn(memory, text, "user")
        issue = active_issue(memory, pending)
        if issue and issue.get("kind") == "conflict":
            return self._answer(session, memory, issue["question"], pending)
        if pending and pending.get("event_id") in memory.state["events"]:
            event = memory.state["events"][pending["event_id"]]
            label = event["event_label"]
            field = pending.get("field")
            questions = {
                "how_long": f"I meant {label}: roughly how long did it last?",
                "when": f"I meant {label}: roughly when did that happen?",
                "where": f"I meant {label}: where did that happen?",
                "with_whom": f"I meant {label}: were you with anyone?",
                "what": f"I was asking about {label}. What was that like?",
            }
            reply = questions.get(field, f"I mean {label}. " + pending["text"])
            return self._answer(session, memory, reply, pending)
        reply, goal = self._next(memory, [], conversation_intent="clarify")
        return self._answer(session, memory, reply, goal)

    def respond(self, session, text):
        if not session:
            return "A conversation session is needed first."
        if not isinstance(text, str) or not text.strip():
            return "Take your time. Tell me whenever you're ready."
        if len(text) > 4000:
            return "Could you tell me a smaller part at a time? That will help me keep the details together."
        if session in self.failed_saves:
            raise OSError("Session stopped after save failure; inspect files before restarting.")
        original = self.memory(session)
        memory = copy.deepcopy(original)
        control = memory.state["dialogue"]["controller"]
        command = text.strip().lower().replace("\u2019", "'").rstrip(".!?")
        if command == "/memory":
            return DayMemoryPreview.summary(memory)
        if command == "/timeline":
            return timeline_summary(memory)
        if command == "/help":
            return "Tell me about your day. /start begins or repeats the current question; /next moves to the next part; /finish reviews your day; /memory shows saved facts; /timeline shows morning coverage."
        if command == "/start":
            if not control["started"]:
                control["started"] = True
                memory.mark_period("morning", "in_progress")
            pending = memory.state["dialogue"]["pending_question"]
            if pending:
                return pending["text"]
            if control["finished"]:
                return "Your session is saved. You can still tell me a correction or check /memory."
            return self._answer(session, memory, OPENINGS[PERIODS[control["period"]]],
                                {"kind": "broad", "period": PERIODS[control["period"]]})
        if not control["started"]:
            # Do not discard a first substantive message; process it below.
            control["started"] = True
            memory.mark_period("morning", "in_progress")
        if command == "/finish":
            return self._finish(session, memory, text)
        if command == "/next" or command in {"that's all", "that is all", "nothing else", "let's move on", "move on", "next", "let's continue"} or (
                control["period"] == 0 and command in {"move on to lunch", "let's move on to lunch", "let's talk about lunch"}):
            return self._advance(session, memory, text)
        if command.startswith("/"):
            return "Unknown command. Use /help for the available commands."
        pending = memory.state["dialogue"]["pending_question"]
        issue = active_issue(memory, pending)
        refusal = nonanswer(text)
        window = asked_window(pending)
        if window:
            idle = re.fullmatch(r"(?:nothing(?: really| much)?|i did nothing|i didn't do anything|"
                                r"i just did nothing|i wasn't doing anything)", command)
            if idle or refusal or command in {"no idea", "i can't recall"}:
                turn = self._turn(memory, text, "user")
                if idle:
                    memory.state.setdefault("morning_idle", []).append(
                        {"start": window[0], "end": window[1], "question_turn": pending["turn_id"],
                         "source_turn": turn, "evidence": text})
                continuation = self._morning_question(memory)
                if continuation:
                    return self._answer(session, memory, *continuation)
                return self._answer(session, memory, *self._continue_day(memory))
        if refusal and (issue or memory.state["dialogue"].get("clarification") or (
                pending and pending.get("kind") == "field" and (
                    refusal == "declined" or memory.state["field_states"][pending["event_id"]][pending["field"]]["status"] == "known"))):
            turn = self._turn(memory, text, "user")
            if issue:
                issue.update(status="unresolved", resolution_turn=turn)
            memory.state["dialogue"].pop("clarification", None)
            if pending and pending.get("event_id") and pending.get("field"):
                control["asked"].setdefault(pending["event_id"], []).append(pending["field"])
            reply = "That's okay. We can leave that detail open."
            if next(open_issues(memory), None):
                return self._after_clarification(session, memory, reply, None)
            return self._answer(session, memory, reply + " What happened next?",
                                {"kind": "broad", "period": PERIODS[control["period"]]})
        if issue and issue.get("kind") == "conflict":
            accepted = decision(text)
            supplied = None
            fragment = self._fragment(text, pending, memory) if accepted is None else None
            if fragment:
                update = fragment["events"][0]["fields"][issue["field"]]
                field, value = issue["field"], update["value"]
                if update["status"] in {"known", "explicit_none"}:
                    accepted = not same_field_value(field, value, issue["previous_value"])
                    if accepted:
                        supplied = {**update, "metadata": self._field_metadata(field, update["evidence"])}
            if accepted is not None:
                turn = self._turn(memory, text, "user")
                apply_decision(memory, issue, accepted, turn, supplied)
                reply = confirmation_reply(memory, issue["event_id"], issue["field"])
                if next(open_issues(memory), None):
                    return self._after_clarification(session, memory, reply, None)
                question, goal = self._continue_day(memory, issue["event_id"])
                return self._answer(session, memory, reply + " " + question, goal)
        if re.match(r"^why (?:are you asking|do you ask)", command):
            self._turn(memory, text, "user")
            if issue:
                return self._answer(session, memory, "I wanted to check what you meant. We can skip it if you like.", pending)
            period = PERIODS[control["period"]]
            return self._answer(session, memory, "I'm trying to understand your day, but you can skip any detail. What would you like to tell me about next?",
                                {"kind": "broad", "period": period})
        if (re.match(r"^(?:do )?you mean\b", command)
                or re.match(r"^(?:which|what) (?:activity|one|event) do you mean", command)
                or re.fullmatch(r"(?:the )?(?:duration|time|location) of (?:what|which one)|how long (?:for )?what|what do you mean", command)):
            return self._explain_question(session, memory, text)
        if pending and pending.get("kind") == "interval_confirmation":
            confirmed = confirm_interval(memory, text, pending)
            if confirmed:
                candidate, accepted = confirmed
                ref = pending["event_id"]
                if accepted:
                    for field in ("when", "how_long"):
                        candidate.state["field_states"][ref][field]["qualifier"] = {
                            "basis": "confirmed_interval", "source_turns": [pending["source_turn"], candidate.state["turns"][-1]["turn_id"]]}
                    question, goal = self._next(candidate, [ref])
                    return self._answer(session, candidate,
                        confirmation_reply(candidate, ref, "how_long") + " " + question, goal)
                label = candidate.state["events"][ref]["event_label"]
                return self._answer(session, candidate, f"What time did {label} start?",
                                    {"kind": "field", "event_id": ref, "field": "when"})
        # Explicit source intervals are handled before generic duration extraction.
        try:
            timeline = explicit_subevents(memory, text)
        except ValueError:
            self._turn(memory, text, "user")
            return self._answer(session, memory, "Could you check those start and end times?", pending)
        if timeline:
            candidate, touched, confirmation = timeline
            if pending:
                for ref in touched:
                    candidate.state["events"][ref]["agent_turn"].append(
                        {"turn_id": pending["turn_id"], "utterance": pending["text"]})
            period = PERIODS[control["period"]]
            candidate.state["periods"][period]["event_ids"].extend(touched)
            candidate.state["dialogue"]["controller"]["focus"] = touched[-1]
            self._references(candidate, touched, text)
            if confirmation:
                first, second = (candidate.state["events"][ref] for ref in touched)
                question = (f"The {first['event_label']} lasted {spoken_duration(first['how_long'])}. "
                            f"Did {second['event_label']} start straight after it, at {confirmation['proposed_start']}?")
                return self._answer(session, candidate, question, confirmation)
            question, goal = self._next(candidate, touched)
            return self._answer(session, candidate, self._wording(candidate, text, question, goal), goal)
        if (not issue and not memory.state["dialogue"].get("clarification")
                and ((pending or {}).get("kind") in {None, "broad", "reflection"} or
                     (pending or {}).get("purpose") == "experience")
                and re.fullmatch(r"(?:yes|yeah|yep|no|nope)(?:[,! ]+(?:a lot|absolutely|definitely|not really))?", command)):
            self._turn(memory, text, "user")
            question, goal = self._continue_day(memory, (pending or {}).get("event_id"))
            return self._answer(session, memory, question, goal)
        identity = re.fullmatch(r"My name is ([A-Z][\w'-]+(?: [A-Z][\w'-]+)?)[.! ]*", text.strip(), re.I)
        if identity and self._social_feedback(text) is None and identity[1].lower() not in {"good", "great", "fine", "tired", "okay", "ok", "alone"}:
            name = identity[1]
            self._turn(memory, text, "user")
            chains = memory.state["coreference_chains"]
            speaker = next((chain for chain in chains if chain.get("kind") == "speaker"), None)
            if speaker:
                speaker["aliases"] = list(dict.fromkeys([*speaker.get("aliases", []), speaker["name"], "I", "me"]))
                speaker["name"] = name
            else:
                chains.append({"entity_id": f"person{len(chains)+1}", "name": name,
                               "kind": "speaker", "aliases": ["I", "me"], "mentions": []})
            question = pending["text"] if pending and pending.get("kind") == "field" else "What did you get up to this morning?"
            return self._answer(session, memory, f"Nice to meet you, {name}. " + question,
                                pending or {"kind": "broad", "period": PERIODS[control["period"]]})
        social_feedback = self._social_feedback(text)
        if social_feedback:
            self._turn(memory, text, "user")
            if issue:
                return self._answer(session, memory, social_feedback, pending)
            if hasattr(self.llm, "plan_dialogue"):
                question, goal = self._next(memory, [], conversation_intent="social")
                return self._answer(session, memory, question, goal)
            if pending and pending.get("kind") == "field":
                question = pending["text"]
                goal = pending
            elif control["finished"]:
                question, goal = "Would you like to add or correct anything about your day?", None
            else:
                period = PERIODS[control["period"]]
                question = {"morning": "What did you get up to this morning?",
                            "midday": "What did you do around lunchtime?",
                            "afternoon": "What did you do this afternoon?",
                            "night": "What did you do in the evening or at night?"}[period]
                if re.search(r"\bbusy\b", text, re.I):
                    question = "What kept you busy?"
                goal = {"kind": "broad", "period": period}
            return self._answer(session, memory, social_feedback + " " + question, goal)
        if re.fullmatch(r"(?:i )?(?:already (?:said|told|answered)(?: you)?(?: that| this)?(?: before)?|(?:said|told)(?: you)? that (?:already|before))", command):
            self._turn(memory, text, "user")
            refs = list(memory.state["events"])
            if pending and pending.get("event_id"):
                ref = pending["event_id"]
                # Do not turn feedback about repetition into a new activity.
                # Skip the disputed question without fabricating its answer.
                if pending.get("field"):
                    control["asked"].setdefault(ref, []).append(pending["field"])
                refs = [ref] + [item for item in refs if item != ref]
            question, goal = self._next(memory, refs)
            return self._answer(session, memory, "Thanks for pointing that out. Let's move on. " + question, goal)
        if command in {"thanks", "thank you", "hello", "hi", "how are you", "and you", "what about you", "how about you"}:
            self._turn(memory, text, "user")
            feedback = "You're welcome." if command in {"thanks", "thank you"} else "I'm here and ready to listen."
            if issue:
                return self._answer(session, memory, feedback, pending)
            if pending and pending.get("kind") == "field":
                question, goal = pending["text"], pending
            elif control["finished"]:
                question, goal = "Would you like to add or correct anything?", None
            else:
                period = PERIODS[control["period"]]
                question = "What did you do during that part of your day?"
                goal = {"kind": "broad", "period": period}
            return self._answer(session, memory, feedback + " " + question, goal)
        source_text, source_turn = text, None
        self.extractor.metadata = {}
        self.extractor.relations = []
        self.extractor.review_order = []
        self.extractor.clarifications = []
        self.extractor.intent = "facts"
        self.extractor.overrides = {}
        deferred = memory.state["dialogue"].get("clarification")
        try:
            if deferred:
                names = [chain["name"] for chain in memory.state["coreference_chains"]
                         if chain.get("kind") != "speaker"]
                places = [place for event in memory.state["events"].values() for place in event["where"]]
                options = places if deferred["field"] == "where" else names
                matches = {option for option in options
                           if re.search(r"\b" + re.escape(option) + r"\b", text, re.I)}
                if len(matches) != 1:
                    self._turn(memory, text, "user")
                    return self._answer(session, memory, "Which one do you mean: " + ", ".join(dict.fromkeys(options)) + "?", pending)
                self._turn(memory, text, "user")
                source_text, source_turn = deferred["message"], deferred["source_turn"]
                self.extractor.overrides = {deferred["quote"]: [next(iter(matches))]}
                proposal = self.extractor.convert(deferred["raw"], source_text, memory)
                memory.state["dialogue"].pop("clarification", None)
            else:
                proposal = (self._time_and_duration(text, pending) or self._named_duration(text, memory)
                            or self._fragment(text, pending, memory))
                if proposal:
                    # The contextual fast path obeys the same conflict contract
                    # as Qwen; a different known value is not an implicit edit.
                    item = proposal["events"][0]
                    ref = item["ref"]
                    for field, update in list(item["fields"].items()):
                        quote = update["evidence"]
                        metadata = self._field_metadata(field, quote)
                        if self.extractor.permits_update(memory, ref, field, update["value"], update["status"],
                                                         update["correction"], quote, metadata):
                            self.extractor.metadata[(ref, field)] = metadata
                        else:
                            del item["fields"][field]
                    item["evidence"] = text
            if proposal is None:
                proposal = self.extractor.propose(text, memory)
                intent = self.extractor.intent
                if intent == "move_on" and re.search(
                        r"\b(?:move on|next (?:part|period|topic)|skip (?:it|this|ahead)|nothing (?:else|more)|"
                        r"that's (?:all|it)|covered (?:that|my|the)|(?:i'm|i am) done|let's (?:continue|go on))\b", command):
                    return self._advance(session, memory, text)
                if intent == "finish" and re.search(
                        r"\b(?:finish|wrap (?:it )?up|stop (?:here|for today)|"
                        r"end (?:it|this|the (?:session|conversation))|summary|summari[sz]e|review (?:it|my day))\b", command):
                    return self._finish(session, memory, text)
                if intent == "clarify":
                    return self._explain_question(session, memory, text)
                if intent in {"social", "move_on", "finish"}:
                    self._turn(memory, text, "user")
                    if issue:
                        return self._answer(session, memory, "Thanks for telling me.", pending)
                    question, goal = self._next(memory, [], conversation_intent="social")
                    return self._answer(session, memory, question, goal)
                if intent == "repeat":
                    self._turn(memory, text, "user")
                    if pending and pending.get("kind") == "field":
                        control["asked"].setdefault(pending["event_id"], []).append(pending["field"])
                    question, goal = self._next(memory, list(memory.state["events"]))
                    return self._answer(session, memory, "Let's move on. " + question, goal)
                # An answer to a detail question must not become a new event
                # merely because the extractor lacks conversational context.
                for event in proposal["events"]:
                    if event["ref"] not in memory.state["events"]:
                        label = event.get("event_label", "").strip().lower()
                        if label in {"with", "being with", "was with", "answer", "reply", "said", "saying", "talking", "conversation"}:
                            raise ValueError("No independently described activity")
                        if self._social_feedback(label) or self._social_feedback(event.get("evidence", "")):
                            raise ValueError("A mood or greeting is not an activity")
            # Relations are handled below, after new references become real IDs.
            relations = self.extractor.relations
            candidate = prepare_update(memory, source_text, proposal, source_turn=source_turn)
            if source_turn is None:
                candidate.state["turns"][-1]["speaker"] = "user"
            new_refs = [item["ref"] for item in proposal["events"] if item["ref"] not in memory.state["events"]]
            new_ids = [ref for ref in candidate.state["events"] if ref not in memory.state["events"]]
            refs = {ref: ref for ref in memory.state["events"]}
            refs.update(zip(new_refs, new_ids))
            factual_turn = source_turn or candidate.state["turns"][-1]["turn_id"]
            for relation in relations:
                if relation["ref"] in refs and relation["earlier_ref"] in refs:
                    candidate.add_after(refs[relation["ref"]], refs[relation["earlier_ref"]], factual_turn)
            _check_order_cycles(candidate.state["temporal_relations"])
            for item in proposal["events"]:
                ref = refs[item["ref"]]
                for field, update in item["fields"].items():
                    metadata = self.extractor.metadata.get((item["ref"], field), {"source_text": update["evidence"]})
                    candidate.state["field_states"][ref][field]["qualifier"] = metadata
                    candidate.state["events"][ref].setdefault("field_qualifiers", {})[field] = metadata
            window = gap_answer_window(pending, source_text, proposal)
            if window and not self.extractor.clarifications:
                item = proposal["events"][0]
                place_gap_answer(candidate, refs[item["ref"]], window, pending["turn_id"], factual_turn,
                                 item.get("evidence") or source_text)
        except NeedsClarification as error:
            turn = self._turn(memory, text, "user") if source_turn is None else source_turn
            unresolved = self.extractor.unresolved
            if unresolved and hasattr(self.extractor, "last_raw"):
                memory.state["dialogue"]["clarification"] = {**unresolved, "raw": self.extractor.last_raw,
                                                           "message": source_text, "source_turn": turn}
            return self._answer(session, memory, str(error), pending)
        except Exception as error:
            logger.debug("Dialogue interpretation rejected", exc_info=True)
            self._turn(memory, text, "user")
            memory.state["dialogue"].setdefault("diagnostics", []).append(
                {"turn_id": memory.state["turns"][-1]["turn_id"], "error_type": type(error).__name__, "message": str(error),
                 "model_output": getattr(self.extractor, "last_raw", None)})
            control["retries"] = control.get("retries", 0) + 1
            if type(error).__name__ in {"APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout"}:
                reply = "I couldn't finish processing that. Could you try again in a moment?"
                goal = pending
            elif control["retries"] >= 2 and pending and pending.get("kind") == "field":
                question, goal = self._next(memory, [pending["event_id"]])
                reply = "Let's leave that detail open for now. " + question
                control["retries"] = 0
            else:
                reply, goal = self._next(memory, [], conversation_intent="clarify")
            return self._answer(session, memory, reply, goal)
        # New IDs and updated IDs are known only after preparing the copy.
        touched = list(dict.fromkeys([change["event_id"] for change in
                       candidate.state["changes"][len(memory.state["changes"]):]] +
                       [ref for ref in candidate.state["events"] if ref not in memory.state["events"]]))
        for ref in touched:
            if pending:
                candidate.state["events"][ref]["agent_turn"].append(
                    {"turn_id": pending["turn_id"], "utterance": pending["text"]})
        self._references(candidate, touched, source_text)
        candidate.state["dialogue"]["controller"]["retries"] = 0
        if touched:
            candidate.state["dialogue"]["controller"]["focus"] = touched[0]
        control = candidate.state["dialogue"]["controller"]
        if pending and pending.get("purpose") == "timeline_review" and touched and pending["event_id"] not in touched:
            interrupted = control["asked"].get(pending["event_id"], [])
            if pending["field"] in interrupted:
                interrupted.remove(pending["field"])
        period = PERIODS[control["period"]]
        ids = candidate.state["periods"][period]["event_ids"]
        # Coverage links identify conversation focus, not an asserted event time.
        ids.extend(ref for ref in touched if ref not in ids)
        if self.extractor.review_order:
            queue = control.setdefault("review_queue", [])
            queue.extend(refs[ref] for ref in self.extractor.review_order if refs[ref] not in queue)
        elif control.get("review_queue"):
            queue = control["review_queue"]
            queue.extend(ref for ref in new_ids if ref not in queue)
        elif len(new_ids) > 1 or (new_ids and (pending or {}).get("purpose") == "morning_gap"):
            # Use explicit times when all are known, otherwise review in
            # mention order without asserting that this was the actual order.
            times = {ref: event_start(candidate.state["events"][ref]) for ref in new_ids}
            control["review_queue"] = (sorted(new_ids, key=times.get) if None not in times.values() else new_ids)
        issues = self.extractor.clarifications
        previous_issue = active_issue(candidate, pending)
        if previous_issue:
            changed = any(change["event_id"] == previous_issue["event_id"] and change["field"] == previous_issue["field"]
                          for change in candidate.state["changes"][len(memory.state["changes"]):])
            if changed:
                previous_issue.update(status="resolved", resolution_turn=factual_turn)
        if issues:
            # Keep independently validated facts, with unresolved fields explicitly
            # recorded. Never lose a whole message over a single unclear duration.
            register_issues(candidate, issues, refs, factual_turn)
            upcoming = next(open_issues(candidate))
            return self._answer(session, candidate, upcoming["question"], issue_goal(upcoming))
        if previous_issue:
            if previous_issue["status"] == "open":
                return self._answer(session, candidate, "Thanks for telling me.", pending)
            if next(open_issues(candidate), None):
                reply = confirmation_reply(candidate, previous_issue["event_id"], previous_issue["field"])
                return self._after_clarification(session, candidate, reply, None)
        if not touched:
            question, goal = self._next(candidate, [], conversation_intent="social")
            return self._answer(session, candidate, question, goal)
        if control["finished"]:
            return self._answer(session, candidate, "I've updated the saved details. Is there anything else to correct or add?", None)
        if window and not new_ids and tuple(window) in morning_coverage(candidate)[-1]:
            # An update about another known event does not answer this gap.
            # Keep the gap active after saving the user's update.
            asked = control.get("asked_morning_gaps", [])
            if window in asked:
                asked.remove(window)
            continuation = self._morning_question(candidate)
            if continuation:
                return self._answer(session, candidate, *continuation)
        question, goal = self._next(candidate, touched)
        return self._answer(session, candidate, self._wording(candidate, text, question, goal), goal)
