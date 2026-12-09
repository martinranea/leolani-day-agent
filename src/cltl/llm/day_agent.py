"""Day reconstruction agent for Leolani (version 2).

Division of work
----------------
* Python keeps the memory of the day and decides WHAT the next turn must achieve:
  which activity is being discussed, which details are missing, which activities
  the person already mentioned but we have not discussed yet, and which time
  windows of the day are still unaccounted for.
* The LLM (Qwen) does the language: it INTERPRETS each message in context and
  PHRASES the question that Python chose. Its wording never changes the memory.

Every turn:  user message -> interpret (LLM) -> validate + update memory (Python)
             -> choose goal (Python) -> phrase goal (LLM, checked by Python) -> reply

Files per session (folder <output>/<session hash>):
* session_state.json   - the full working memory (events, field states, people,
                         turns, change history, agenda)
* reconstructed_day.json - the day in the course format (data/example_days),
                         ready for the course evaluator (day_evaluation.py)
"""
import copy
import json
import logging
import re
import unicodedata
from hashlib import sha256
from pathlib import Path

from cltl.llm.day_agent_prompts import (EVENT_TYPES, INTERPRET_INSTRUCTION, INTERPRET_SCHEMA, LIST_INSTRUCTION,
                                        LIST_SCHEMA, PHRASE_INSTRUCTION, PHRASE_SCHEMA)
from cltl.llm.day_memory import write_json

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "day-agent-1"
# Field states, as in the first memory prototype
STATUSES = ("not_asked", "known", "explicit_none", "unknown_after_asking", "declined")
ASKABLE = ("start", "how_long", "where", "with_whom")
# Questions per activity: at most two turns, so the conversation never becomes an interrogation
MAX_QUESTIONS = {"major": 2, "minor": 1}
# Up to 30 minutes between two activities is transition time (getting ready, travelling,
# washing your face): Leolani does not ask about it. Only longer gaps are worth a question.
MIN_GAP = 31  # minutes
# A trip is assumed to fill the time between two activities only up to an hour; a longer
# window probably contains something else, so Leolani asks about it.
MAX_TRIP = 60  # minutes
# Activity types that only need a place in the timeline (no questions about duration or company).
# Python decides this from the type, so it does not depend on the LLM's judgement.
MINOR_TYPES = ("personal_care", "travel")
# What the person must have said before a time proposed by the LLM is kept. Start, end and
# duration are checked separately: "It was at 13:00" gives a start, not a duration, and
# "a movie that lasted 2 hours" gives a duration, not a start (the LLM must not work them out).
_NUM = r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
CLOCK_EVIDENCE = re.compile(r"\d{1,2}[:.]\d{2}|\b\d{1,2}\s*(am|pm|a\.m\.|p\.m\.)|\b(at|around|about|by|from|until|till|"
                            r"to|since|before|after)\s+(half past |quarter (past|to) )?" + _NUM + r"\b|o'?clock|\bnoon\b|"
                            r"\bmidday\b|\bmidnight\b|\bhalf past\b|\bquarter (past|to)\b", re.I)
# ("the flight left at 7:40 and landed at 11:55", live chat 18)
END_EVIDENCE = re.compile(r"\b(until|till|to)\s+(?:about\s+|around\s+|roughly\s+)?(?:half\s+(?:past\s+)?)?" + _NUM + r"|\d\s*(-|–)\s*\d|\bfinish(ed)?\b|\bend(ed)?\b|"
                          r"\buntil (noon|midnight)|\b(landed|arrived|got in)\s+(?:at|around|about)\s+" + _NUM, re.I)
DURATION_EVIDENCE = re.compile(r"\b(hours?|hrs?|minutes?|mins?|h)\b|half an hour|\bquarter of an hour\b|"
                               r"\b(for|took|lasted|takes)\s+(a|an|about|around|roughly)?\s*" + _NUM, re.I)
# Words that show the person is correcting something already known.
CORRECTION_CUE = re.compile(r"\b(actually|sorry|wrong|mistake|i mean|i meant|correct|instead|rather|not at|no,)",
                            re.I)
NOT_NAMES = {"fine", "good", "great", "ok", "okay", "well", "tired", "here", "back", "ready", "hi", "hello", "hey",
             "yes", "no", "not", "so", "very", "doing", "a", "the", "just", "really", "pretty", "there", "everyone",
             "leolani", "again", "you", "all", "robot", "sunshine", "friend"}
STOPWORDS = {"the", "a", "an", "at", "in", "on", "to", "my", "our", "his", "her", "their", "of", "and"}
MAX_GAP = 120  # longer gaps are a part of the day we have not talked about: continue the story instead
# (not a child's 'bath and bedtime routine', live chat 41)
END_OF_DAY = re.compile(r"\b(went|go|going|get|got) (to )?(bed|sleep)\b|\bbedtime\b(?!\s+(?:routine|story|stories|bath))|"
                        r"\bgoing to sleep\b|\bwent to sleep\b", re.I)
WAKE = re.compile(r"\b(wake|woke|waking|got up|get up|getting up)\b", re.I)
PARTS = [("night", 0, 5), ("morning", 5, 12), ("midday", 12, 14), ("afternoon", 14, 18), ("evening", 18, 24)]
PART_PHRASES = [(5, "in the middle of the night", "night"), (9, "early in the morning", "morning"),
                (11, "in the morning", "morning"), (12, "late in the morning", "morning"),
                (13, "around noon", "midday"), (15, "early in the afternoon", "afternoon"),
                (17, "late in the afternoon", "afternoon"), (19, "early in the evening", "evening"),
                (21, "in the evening", "evening"), (24, "late in the evening", "evening")]
NUMBER_WORDS = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]
MINUTE_WORDS = {5: "five", 10: "ten", 15: "quarter", 20: "twenty", 25: "twenty-five", 30: "half"}
# A message that only greets: "Hi", "hello Leolani!", "good morning"
BARE_GREETING = re.compile(r"^\s*(?:hi+|hello+|hey+|hiya|yo|howdy|good\s+(?:morning|afternoon|evening|day))"
                           r"(?:\s+(?:there|leolani|again))?\s*[!.,?]*\s*$", re.I)
# What the microphone catches before anyone tells anything ("Bye.", "and"): a conversation that opens with it starts
# with the greeting
CAUGHT = re.compile(r"^\s*(?:(?:bye|goodbye|ok|okay|thanks|thank you|and|so|um+|uh+|yes|yeah|no|hm+|mm+)[\s.,!?-]*)+$",
                    re.I)
# A message cut at a pause, as speech recognition sends it: it stops on a word that needs more ("And then I...",
# "so we went to")
FRAGMENT = re.compile(r"\b(?:and|(?<!by )(?<!since )(?<!until )(?<!till )(?<!from )(?<!back )(?<!before )then|i|to|the"
                      r"|a|an|my|at|with|because|um|uh|we|around|about|for|until|till|from|like|of|was|took)\s*(?:\.\.\.|…|,|-+)?\s*$",
                      re.I)
# (not "she had already left by then": live chats 23 and 34)

HELP = ("Just tell me about your day in your own words. Commands: /memory shows what I saved, "
        "/timeline shows the day in order, /next skips to the next part, /finish ends and saves.")


# ---------------------------------------------------------------- time helpers
def to_minutes(clock):
    match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", str(clock or ""))
    return int(match.group(1)) * 60 + int(match.group(2)) if match else None


def to_clock(minutes):
    minutes %= 24 * 60
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def part_of_day(minutes):
    hour = (minutes // 60) % 24
    return next(name for name, start, end in PARTS if start <= hour < end)


def course_when(start):
    """'when' as in the course example days: ['10:15', 'quarter past ten', "10 o'clock", 'in the morning', 'morning']."""
    hour, minute = divmod(to_minutes(start), 60)
    when = [start]
    if minute:
        if minute <= 30:
            when.append(f"{MINUTE_WORDS.get(minute, f'{minute} minutes')} past {NUMBER_WORDS[hour % 12]}")
        else:
            when.append(f"{MINUTE_WORDS.get(60 - minute, f'{60 - minute} minutes')} to {NUMBER_WORDS[(hour + 1) % 12]}")
    when.append(f"{(hour + (1 if minute > 30 else 0)) % 12 or 12} o'clock")
    phrase, part = next((p, q) for before, p, q in PART_PHRASES if hour < before)
    return when + [phrase, part]


def slug(text):
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", plain.lower()).strip("_") or "entity"


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


class DayAgent:
    def __init__(self, llm, output):
        self.llm = llm
        self.output = Path(output)
        self.states = {}

    # ------------------------------------------------------------- persistence
    def folder(self, session):
        return self.output / sha256(str(session).encode("utf-8")).hexdigest()

    def memory(self, session):
        if session not in self.states:
            path = self.folder(session) / "session_state.json"
            if path.exists():
                state = json.loads(path.read_text(encoding="utf-8"))
                if state.get("schema_version") != SCHEMA_VERSION:
                    raise ValueError("This session was saved by another agent version")
                self.states[session] = state
            else:
                self.states[session] = new_state(session)
        return self.states[session]

    def save(self, session, state):
        folder = self.folder(session)
        write_json(folder / "session_state.json", state)
        write_json(folder / "reconstructed_day.json", export_day(state))
        self.states[session] = state

    # -------------------------------------------------------------- dialogue
    def start(self, session):
        return self.respond(session, "/start")

    def respond(self, session, text):
        if not session:
            return "A conversation session is needed first."
        text = (text or "").strip()
        if not text:
            return "Take your time, tell me whenever you're ready."
        # (a stutter the speech recognizer wrote down: "took half a an hour", Martín's spoken test 8 December, where
        # the cooking lost its 30 minutes)
        text = re.sub(r"\bhalf\s+an?\s+an?\s+hour\b", "half an hour", text, flags=re.I)
        state = copy.deepcopy(self.memory(session))
        command = text.lower().rstrip(".!? ")
        if command == "/memory":
            return memory_summary(state)
        if command == "/timeline":
            return timeline_summary(state)
        if command == "/help":
            return HELP
        if command == "/start":
            if state["turns"]:
                return state["agenda"]["goal"].get("text") or "Tell me about your day."
            return self._say(session, state, {"kind": "greet"}, None)
        if command == "/finish":
            return self._say(session, state, {"kind": "finish"}, None)
        if not any(t["speaker"] == "user" for t in state["turns"]) and not state.get("name") and (
                BARE_GREETING.match(text) or CAUGHT.match(text)):
            # A conversation the person opens with "Hi" (Leolani's chat UI, where no /start comes first): Leolani
            # introduces herself and asks the name, as after /start (live test 7 December). Also when what opens it
            # is a few words the microphone caught ("Bye.", "and"): speech test, 8 December, where a new
            # conversation opened with "How about lunchtime?"
            add_turn(state, "user", text)
            return self._say(session, state, {"kind": "greet"}, None)

        # A message cut at a pause ("And then I..." / "went for a run in the park."): Leolani waits for the rest and
        # reads both as one (speech test, 7 December: the fragment got "How about lunchtime?" and the run was lost)
        fragment = state["agenda"].pop("fragment", None)
        if fragment is None and state["phase"] == "day" and command != "/next" and len(text.split()) <= 8 \
                and FRAGMENT.search(text):
            add_turn(state, "user", text)
            state["agenda"]["fragment"] = text
            add_turn(state, "agent", "Mm-hm?")
            self.save(session, state)
            return "Mm-hm?"
        heard = normalize_times(text)
        if fragment:
            text = re.sub(r"\s*(?:\.\.\.|…|,|-+)\s*$", "", fragment) + " " + text
        # (the clocks and lengths as Qwen and the rules read them: "17h-17h30", "half 12", live chats 30-31)
        text = normalize_times(text)
        # (the dot of a title is no sentence end: "At 9:15 Dr. Visser came for the doctor's visit" lost its 9:15 to
        # a sentence of its own, live test as Daan, 8 December)
        text = re.sub(r"\b(Dr|Mr|Mrs|Ms|Prof|St)\.\s", r"\1 ", text)
        ahead = highlights_ahead(state, text)
        turn = add_turn(state, "user", heard)
        if command == "/next":
            reading = {"intent": "move_on", "name": None, "new_activities": [], "updates": []}
        else:
            reading = self._interpret(state, text)
            # What Qwen read, for debugging live conversations (Qwen's answers vary between runs)
            try:
                self.folder(session).mkdir(parents=True, exist_ok=True)
                with open(self.folder(session) / "readings.jsonl", "a", encoding="utf-8") as log:
                    log.write(json.dumps({"turn_id": turn, "text": text, "reading": reading}, ensure_ascii=False) + "\n")
                write_json(self.folder(session) / "state_before_last_turn.json",
                           {**state, "events": {**state["events"], **ahead}})
            except OSError:
                pass
        touched = highlights_back(state, ahead, apply_reading(state, reading, turn, text), turn)
        # What they told about a photo is a highlight of their day: the photo stays with it
        asked = state["agenda"].get("goal") or {}
        if asked.get("kind") == "photo":
            photo = state["photos"][asked["photo"]]
            for ref in touched:
                state["events"][ref]["photo"] = photo["description"]
                photo["events"].append(ref)
        # (but a window to ask about ends at a photo's activity in it: without the lunch of a photo, Leolani asked
        # what came "between the morning rounds and giving first aid at 15:45", live test as Daan, 8 December)
        trial = choose_goal(copy.deepcopy(state), reading, list(touched)) if ahead else {}
        window = trial.get("window") if trial.get("kind") in ("gap", "continue") else None
        if window and any(interval(e) and window[0] <= interval(e)[0] < window[1] for e in ahead.values()):
            state["events"].update(ahead)
        goal = choose_goal(state, reading, touched)
        state["events"].update(ahead)
        state["agenda"].pop("ahead", None)
        return self._say(session, state, goal, reading)

    def see(self, session, description, scene=None):
        """A photo the person shares (uploaded in the chat UI and described by the platform's VLM).

        The course starts the conversation from a couple of photos of the day's highlights: Leolani asks about each
        one first (what they were doing there, and when), then goes through the day from waking up."""
        description = " ".join((description or (f"a {scene}" if scene else "")).split())
        if not session or not description:
            return None
        state = copy.deepcopy(self.memory(session))
        photos = state.setdefault("photos", [])
        if any(p["description"] == description for p in photos):
            return None    # the same picture again
        photos.append({"description": description, "scene": scene, "asked": False, "events": []})
        if state["phase"] == "finished":
            state["phase"] = "day"
        if not state["name"] and (state["agenda"].get("goal") or {}).get("kind") in (None, "greet"):
            # (before the name: thank, and ask the name; the photos come right after it)
            return self._say(session, state, {"kind": "greet", "photo": True}, None)
        # (while a photo question is still unanswered the new photo waits its turn: the second photo came in as
        # the first was asked about, both questions were sent at once, and the answer about the lunch was saved
        # as the street scene's, live test as Daan, 8 December)
        if (state["agenda"].get("goal") or {}).get("kind") == "photo" and state["turns"] \
                and state["turns"][-1]["speaker"] == "agent":
            self.save(session, state)
            return None
        # (a photo that comes in while the question of when they woke up waits for its answer: that question is
        # asked again later. The dinner photo came in right after it, and the morning was never asked about, live
        # test as Henk, 8 December)
        if (state["agenda"].get("goal") or {}).get("kind") == "wake" and state["turns"] \
                and state["turns"][-1]["speaker"] == "agent":
            state["agenda"]["asked_wake"] = False
        goal = next_photo(state)
        return self._say(session, state, goal, None)

    def _say(self, session, state, goal, reading):
        text = self._phrase(state, goal, reading)
        # Remember whether this reply started with a reaction, so the next one goes straight to the point
        state["agenda"]["reacted_last"] = len(re.split(r"(?<=[.!])\s+", text.split("\n")[0])) > 1
        state["agenda"]["reactions_in_row"] = (state["agenda"].get("reactions_in_row", 0) + 1
                                               if state["agenda"]["reacted_last"] else 0)
        if goal["kind"] == "continue":
            state["agenda"]["continues"] = state["agenda"].get("continues", 0) + 1
        turn = add_turn(state, "agent", text)
        goal = {**goal, "text": text, "turn_id": turn}
        state["agenda"]["goal"] = goal
        for ref in goal_events(goal):
            state["events"][ref]["agent_turn"].append({"turn_id": turn, "utterance": text})
        if goal["kind"] in ("finish", "goodbye"):
            state["phase"] = "finished"
        self.save(session, state)
        return text

    # ------------------------------------------------------------ LLM calls
    def _interpret(self, state, text):
        prompt = interpret_prompt(state, text)
        failed = False
        try:
            reading = clean_reading(self.llm.extract_json(prompt, INTERPRET_INSTRUCTION, INTERPRET_SCHEMA))
        except Exception:
            # Not the end: the short listing below still reads the activities of a story
            logger.warning("Interpretation failed; trying the short listing", exc_info=True)
            reading, failed = clean_reading(None), True
        wrong = suspicious_updates(state, reading, text) if not failed else []
        if wrong:
            # One more try, telling the LLM what looked wrong. If it insists, those updates are dropped.
            labels = ", ".join(state["events"][u["event_id"]]["event_label"] for u in wrong)
            note = (f"\nNOTE: your previous answer changed the time of: {labels}. "
                    "The person did not correct anything and did not talk about that. What they tell now "
                    "goes in new_activities. Activities later in the day are NEW activities "
                    "(dinner is not lunch, a second shower is a new shower). Answer again.\nJSON:")
            try:
                retry = clean_reading(self.llm.extract_json(prompt + note, INTERPRET_INSTRUCTION, INTERPRET_SCHEMA))
                reading = retry if not suspicious_updates(state, retry, text) else reading
            except Exception:
                logger.warning("Second interpretation failed", exc_info=True)
            wrong = suspicious_updates(state, reading, text)
            reading["updates"] = [u for u in reading["updates"] if u not in wrong]
            # New times for a known activity that the person names: a second time of that activity
            # ("from 6 to 7 in the evening I was relaxing" read as new times for the morning relaxing)
            for update in wrong:
                event = state["events"][update["event_id"]]
                named = mentioned_at({"label": event["event_label"], "description": ""}, text) < len(text) and \
                    not re.search(rf"\b(after|before|since)\s+(the\s+|my\s+|your\s+)?{re.escape(event['event_label'])}",
                                  text, re.I)    # "After the gym I went home...": the gym is only a reference
                second = {"label": event["event_label"], "refer_as": event["event_label"],
                          "type": event["event_type"], "importance": event["importance"], "description": "",
                          **{k: v for k, v in update.items() if k not in ("event_id", "correction")}}
                if update["start"] and named and another_time(state, second, text) and not any(
                        same_activity(second["label"], a["label"]) for a in reading["new_activities"]):
                    reading["new_activities"].append(second)
        goal = state["agenda"].get("goal") or {}
        # "I just chilled in my room and texted my mom", asked who was at the gym: Qwen read only 'mom' as company
        # of the gym (live chat 9). Someone texted or called is not company; what was told is then read again.
        for update in reading["updates"]:
            update["with_whom"] = [p for p in update["with_whom"] if not re.search(
                rf"\b(?:texted|texting|called|calling|phoned|messaged|emailed|facetimed|wrote to)\s+(?:with\s+)?"
                rf"(?:my\s+|our\s+|the\s+)?{re.escape(person_name(p).split()[-1] if person_name(p) else '-')}\b",
                text, re.I)]
        # (only what the message says counts as a change: Qwen's 'alone' and the gym's own times for "I just chilled
        # in my room and texted my mom" made the message look read, live chat 9)
        heard = set(words(text))
        said_updates = [{**u, "alone": u["alone"] and bool(ALONE.search(text)),
                         "start": u["start"] if u["start"] and clock_said(u["start"], text) else None,
                         "duration": u["duration"] if u["duration"] and duration_said(u, text) else None,
                         "where": [p for p in u["where"] if (set(words(p)) - STOPWORDS) & heard]}
                        for u in reading["updates"]]
        lost = goal.get("kind") in ("continue", "part", "gap", "fields") and not reading["new_activities"] \
            and not any(changes_something(state, u) for u in said_updates) and len(text.split()) >= 6 \
            and reading["intent"] not in ("nothing", "finish", "decline", "question", "move_on") \
            and not (re.search(r"\b(nothing|that'?s (all|it)|no more|don'?t remember)\b", text, re.I)
                     # ("nothing much, scrolled on my phone and ordered pizza" tells what was done, live chat 24)
                     and not re.search(r"\bnothing(?:\s+(?:much|special|really|big|interesting))?\s*[,.;:-]\s*"
                                       r"(?:I\s+)?(?:just\s+)?(?:\w{3,}ed|went|had|ate|did|took|got|made|met|read|slept|"
                                       r"watched|sat|played|called)\b", text, re.I))
        # A long story (several times or many words): Qwen 7B often keeps only one activity, or one from the
        # previous message (a simulated nurse told six activities in one message and one was saved)
        then_more = len(text.split()) >= 10 and not reading["new_activities"] and bool(THEN.search(text))
        # "at my desk in my room, alone. between getting home and the nap I just scrolled on my phone in bed": an
        # answer, then a new sentence that tells something done (live chat 6, 4 December: the scrolling was lost)
        later = re.split(r"[.;!?]\s+", text.strip(), maxsplit=1)
        then_more = then_more or (len(text.split()) >= 10 and not reading["new_activities"] and len(later) == 2
                                  and bool(re.search(r"\b(\w{3,}ed|went|had|ate|did|took|got|made|met|read|slept|ran|"
                                                     r"swam|drove|rode|came|left|saw|sat|spent|played|called|hung|lay)\b",
                                                     later[1], re.I)))
        long_story = goal.get("kind") not in (None, "greet") and (
            len(re.findall(r"\d{1,2}[:.]\d{2}|\b\d{1,2}\s*(?:am|pm)\b", text, re.I)) >= 2 or len(text.split()) >= 25
            # An answer and then more of the story ("The gym was an hour. Then I went home and cooked dinner
            # with Ines": live test 3 December, only the gym's duration was read)
            or then_more)
        # (or a doing said that nothing read covers: "between that and bed I read a bit and texted my sister" gave no
        # texting, live chat 13)
        # (not what a description says came before or after it: 'drove after packing up from the gig' does not cover
        # the packing up, live chat 46)
        named = {w[:4] for a in reading["new_activities"]
                 for w in words(a["label"] + " " + re.sub(r"\b(?:after|before)\b.*", "", a.get("description", ""),
                                                          flags=re.I))}
        named |= {w[:4] for e in state["events"].values() for w in words(e["event_label"])}
        # (also the common irregular ones: "I just hung around at home doing nothing", live chat 25)
        uncovered = [v for v in re.findall(r"\b(\w{3,}ed|hung|sat|lay|swam|drank|wrote|rode|drove|spent|slept|ran)\b",
                                           text, re.I)
                     if v.lower()[:4] not in named and v.lower() not in ("started", "needed", "wanted", "tired", "used",
                                                                         "seemed", "finished", "ended", "decided",
                                                                         "supposed", "excited", "bored", "worried")]
        # (and "made eggs and coffee, ate on the balcony" answering when they woke up: nothing read, live chat 46;
        # a meal or anything labelled 'making' covers them)
        made = {PAST_FORMS.get(w, w) for a in reading["new_activities"] for w in words(a["label"])}
        if not any(a["type"] == "meal" for a in reading["new_activities"]):
            uncovered += [v for v in re.findall(r"\b(made|ate)\b", text, re.I) if v.lower() not in made]
        # (and a thing had or eaten that nothing read names: "then showered and had eggs" lost the breakfast, live
        # chat 25)
        named |= {w[:4] for a in reading["new_activities"] for t in a["what"] + a["with_what"] for w in words(t)}
        uncovered += [m.group(1) for m in re.finditer(r"\b(?:had|ate|grabbed)\s+(?:some\s+|a\s+|an\s+|my\s+|the\s+)?"
                                                      r"([a-z]{4,})\b", text, re.I)
                      if m.group(1).lower()[:4] not in named and m.group(1).lower() not in STOPWORDS
                      and m.group(1).lower() not in ("time", "chat", "talk", "look", "nice", "good", "great", "busy",
                                                    "long", "lots", "much", "been", "said", "told", "kind", "quick",
                                                    "little", "couple", "bit", "more", "fun", "rest", "nothing", "done")]
        long_story = long_story or (goal.get("kind") not in (None, "greet") and bool(uncovered)
                                    and len(text.split()) >= 10)
        # (a short answer that goes on with 'then' and a doing nothing read names: "an hour maybe, then read till
        # bed", live chat 27)
        # (also an irregular one, and next to what the reading has: "the dance itself 5 min, then I shot the party
        # until I left", live chat 29)
        # (also "and after that I fell asleep on the couch", live chat 32)
        then_verb = re.search(r"\b(?:then|after\s+that|afterwards)\s*,?\s+(?:I\s+|we\s+)?(?:just\s+)?"
                              r"(\w{3,}ed|went|had|ate|did|took|got|made|met|read|"
                              r"slept|ran|swam|drove|rode|came|left|saw|sat|spent|played|called|hung|lay|fell|"
                              + "|".join(sorted({v for v in PAST_FORMS.values() if v.isalpha()}, key=len, reverse=True))
                              + r")\b", text, re.I)
        if then_verb and goal.get("kind") not in (None, "greet") \
                and then_verb.group(1).lower()[:4] not in named \
                and then_verb.group(1).lower() not in ("went", "had", "did", "got", "came", "left"):
            then_more = long_story = True
        if lost or long_story:
            try:
                listed = self.llm.extract_json(f'PERSON SAID: "{text}"\nJSON:', LIST_INSTRUCTION, LIST_SCHEMA)
                # Each listed activity must be named in the message: from "06:45 to 07:00, 15 minutes" the
                # context-free listing invented 'sleeping' and 'commuting' (round r3)
                said = {w[:5] for w in words(text)}
                found = [a for a in clean_reading({"intent": "story", "new_activities": listed.get("activities")
                                                   or []})["new_activities"]
                         if not already_known(state, a, text)
                         and any(w[:5] in said or (w.endswith("ing") and len(w) > 5 and w[:-3][:5] in said)
                                 # ('text' is named by "texted my sister", live chat 13)
                                 or (len(w) == 4 and any(s.startswith(w) for s in said))
                                 # ('bathing' is named by "I bathed the little one", live chat 10)
                                 # ('biking' by "biked", live chat 25)
                                 or (w.endswith("ing") and len(w) > 5 and any(s.startswith(w[:-3]) for s in said))
                                 or PAST_FORMS.get(w, "-")[:5] in said
                                 for w in words(a["label"]) if w not in STOPWORDS and len(w) > 2)
                         # (or by the word it is called by: 'photographing' called 'shot' for "then I shot the party",
                         # live chat 29)
                         or any(w in words(text) for w in words(a.get("refer_as") or "")
                                if w not in STOPWORDS and len(w) > 3 and not w.isdigit())
                         # (or by its description, every word of it said: 'sleeping' for "fell asleep on the couch",
                         # live chat 32)
                         or (len([w for w in words(a.get("description") or "") if w not in STOPWORDS and len(w) > 3])
                             >= 2 and all(w in words(text) for w in words(a.get("description") or "")
                                          if w not in STOPWORDS and len(w) > 3))
                         # (a meal named by what was eaten: 'eat' with 'eggs' for "had eggs", live chat 25)
                         or (a["type"] == "meal" and any(w[:5] in said for t in a["what"] for w in words(t)
                                                         if len(w) > 3 and w not in STOPWORDS))]
                # ('reading' is named by "I read a bit of my novel", live chat 8: it was dropped)
                if not reading["new_activities"]:
                    # (also an answer followed by a long story: "till 6, with a lunch break at 1 where I walked to the
                    # bakery ..., and at 3:30 I had a call with a client ..." was read as the work's end only, live
                    # chat 7)
                    # (or what was listed with its own clock said: "prep till 17:00, staff meal 17:00 - 17:30 with
                    # the whole brigade, service 18:00 to 23:00", asked about the prep, live chat 31)
                    clocked = [a for a in found if a["start"] and clock_said(a["start"], text)
                               and not any(u["start"] == a["start"] or u["end"] == a["start"] for u in said_updates)]
                    if found and (lost or then_more or len(text.split()) >= 25 or clocked):
                        reading["new_activities"], reading["intent"] = found, "story"
                else:
                    # Only add what the full reading missed; it has the context (who 'her' is, what is known).
                    # Replacing it made duplicates in round r3 ('working on slides' three times).
                    extra = [a for a in found if not any(same_activity(a["label"], b["label"])
                                                         for b in reading["new_activities"])]
                    merged = reading["new_activities"] + extra
                    # (in the order told when every one is named in the message: 'cooking' listed after the
                    # breakfast and the lecture of "made scrambled eggs and ate them ..., then biked to uni", live
                    # chat 9)
                    if extra and all(mentioned_at(a, text) < len(text) for a in merged):
                        reading["new_activities"] = sorted(merged, key=lambda a: mentioned_at(a, text))
                    elif extra:
                        reading["new_activities"] = sorted(
                            merged, key=lambda a: to_minutes(a["start"]) if a["start"] else 10 ** 6)
            except Exception:
                logger.warning("Listing activities failed", exc_info=True)
        return activity_from_answer(state, reading, text)

    def _phrase(self, state, goal, reading):
        template = fallback_text(state, goal)
        if goal["kind"] in ("greet", "finish", "goodbye", "clarify_person", "photo", "overlap") \
                or not hasattr(self.llm, "extract_json"):
            return template
        description = describe_goal(state, goal)
        if description is None:
            return template
        last_user = next((t["utterance"] for t in reversed(state["turns"]) if t["speaker"] == "user"), "")
        allow_reaction = goal.get("react", False) or goal["kind"] == "wake"
        prompt = "\n".join([
            "RECENT CONVERSATION:",
            *[f"{'Leolani' if t['speaker'] == 'agent' else 'Person'}: {t['utterance']}" for t in state["turns"][-6:]],
            "",
            f"GOAL: {description}",
            f"REACTION ALLOWED: {'yes' if allow_reaction else 'no'}",
            f"MENTION ACTIVITY: {'yes' if goal.get('mention') else 'no'}",
            f"EXAMPLE OF A GOOD REPLY (do not copy it word for word): {template}",
        ])
        try:
            reply = self.llm.extract_json(prompt, PHRASE_INSTRUCTION, PHRASE_SCHEMA)["reply"]
            return check_reply(reply, last_user, goal, state, allow_reaction)
        except Exception as error:
            # (Tried in bench r8: keeping Qwen's reaction in front of the planned question. More reactions,
            # but more repeated questions and lower task scores; reverted. See PROJECT-CHANGELOG.md.)
            logger.info("Using the planned wording (%s)", error)
            return template


# ===================================================================== state
def new_state(session):
    return {
        "schema_version": SCHEMA_VERSION,
        "session_id": str(session),
        "phase": "greeting",          # greeting -> day -> finished
        "name": None,
        "events": {},                 # event id -> event (internal format)
        "people": {},                 # person name -> {"name", "mentions": [...]}
        "idle": [],                   # [start, end] windows the person confirmed as "nothing"
        "skipped_gaps": [],           # windows the person could not remember or skipped
        "turns": [],
        "changes": [],
        "agenda": {"queue": [], "focus": None, "reacted": [], "goal": {}, "part": "morning",
                   "continue_misses": 0},
    }


def add_turn(state, speaker, text):
    turn_id = len(state["turns"]) + 1
    state["turns"].append({"turn_id": turn_id, "speaker": speaker, "utterance": text})
    return turn_id


def new_event(state, activity, turn, text):
    # (a new number, never one in use: after two activities were joined (same_thing), the count gave the number of a
    # saved one, and four new activities overwrote it and each other, live chat 26)
    # (nor one of a photo's activity taken out for this message, see highlights_ahead)
    numbers = [int(r[5:]) for r in list(state["events"]) + state["agenda"].get("ahead", [])
               if r.startswith("event") and r[5:].isdigit()]
    ref = f"event{max(numbers, default=0) + 1}"
    state["events"][ref] = {
        "event_type": activity["type"] if activity["type"] in EVENT_TYPES else "special",
        "event_label": activity["label"].strip() or "activity",
        "refer_as": activity["refer_as"].strip() or activity["label"].strip(),
        "importance": activity["importance"],
        "description": activity["description"].strip(),
        "what": [], "where": [], "with_whom": [], "with_what": [],
        "start": None, "how_long": None, "approximate": False, "time_words": None,
        "after": None,
        "part": state["agenda"].get("part", "morning"),
        "status": {field: "not_asked" for field in ASKABLE},
        "questions": 0,
        "human_turn": [{"turn_id": turn, "utterance": text}],
        "agent_turn": [],
    }
    # Importance follows from the type: personal care and travel only need a place in the
    # timeline; everything else (meals, work, study, sport, leisure such as a movie...) gets
    # questions about time, duration and company.
    event = state["events"][ref]
    if activity.get("told_before"):
        event["told_before"] = True       # (told "before that" the activity asked about, see fill_between)
    # (and small chores by their name: "took my temperature, made tea, called in sick" was asked start and length of
    # each, live chat 12)
    event["importance"] = "minor" if (event["event_type"] in MINOR_TYPES
                                      or WAKE.search(event["event_label"])
                                      or SMALL_CHORE.search(event["event_label"])) else "major"
    return ref


SMALL_CHORE = re.compile(r"^(taking|took|checking)\s+(my\s+|the\s+)?(temperature|meds|medicine|pills?|vitamins)\b"
                         r"|^(making|made)\s+(a\s+|some\s+)?(tea|coffee)$|^calling in sick\b|^brushing (my )?teeth\b"
                         r"|^(feeding|fed)\s+(the\s+)?(cat|cats|fish)\b|^taking out the (trash|bins?|rubbish)\b", re.I)


# Companions are saved by one scheme, the person alone: "my friend Laura" -> "Laura", "my classmates" -> "classmates",
# "your roommate" -> "roommate" (Martín's spoken test, 8 December: "with my friend Laura" next to "with Maria", and
# "your roommate", taken from Leolani's own question, next to "my roommate")
PERSON_LEAD = re.compile(r"^(?:(?:my|your|our|his|her|their|the|a|an|some)\s+)+", re.I)
RELATION_NAMED = re.compile(r"^(?:best\s+)?(?:friends?|colleagues?|co-?workers?|classmates?|room-?mates?|flatmates?|"
                            r"teammates?|sisters?|cats?|dogs?|brothers?|cousins?|boyfriend|girlfriend|partner|wife|husband|"
                            r"neighbou?rs?|mom|mum|mother|dad|father|aunt|uncle|son|daughter|boss|teacher)\s+"
                            r"(?=(?-i:[A-Z]))", re.I)


def short_person(person):
    return RELATION_NAMED.sub("", PERSON_LEAD.sub("", " ".join(person.split()))).strip() or person


def record(state, ref, field, value, turn, correction=False):
    """Set a field and keep the change history (old value, new value, source turn)."""
    event = state["events"][ref]
    old = copy.deepcopy(event[field])
    if old == value:
        return False
    if field == "how_long" and event.pop("how_long_guessed", None):
        event["reanchor"] = True
    if field == "where" and isinstance(value, list):
        # (a task is what was done, not where: 'on a group project' was saved as the place, Martín, 8 December)
        task = [v for v in value if TASK_NOT_PLACE.search(v) and not ROOM.search(v)]
        if task:
            event["what"] = list(dict.fromkeys(event["what"] + [re.sub(r"^(?:on\s+)?(?:the|a|an|my|our)\s+", "", t,
                                                                         flags=re.I) for t in task]))
            value = [v for v in value if v not in task]
            if re.fullmatch(r"(?:working|studying|work|study)", event["event_label"].strip(), re.I):
                event["event_label"] = f"{event['event_label'].strip()} on the {event['what'][-1]}"
            if not value:
                return False
    if field == "with_whom" and isinstance(value, list):
        value = list(dict.fromkeys(short_person(p) if isinstance(p, str) else p for p in value))
        if old == value:
            return False
    if field in ("what", "where", "with_what") and not correction:
        value = list(dict.fromkeys([*old, *value]))
    if field == "what":
        # (not the whole clause next to its parts told before: 'busy one, two admissions and a patient who fell' after
        # 'two admissions' and 'a patient who fell', live chat 22)
        parts = [t for t in value if len(words(t)) <= 4]
        value = [t for t in value if t in parts or not (
            sum(p.lower() in t.lower() for p in parts if p != t) >= 2)]
        # (nor a part again without the time it was told with: 'ceremony' after 'ceremony at 11:00', live chat 34)
        value = [t for t in value if not any(q.lower().startswith(t.lower() + " at ") for q in value)]
        # (nor a part that a fuller one starts with: 'pasta' next to 'pasta with tomato sauce', simple live test as
        # Sara, 8 December)
        value = [t for t in value if not any(q != t and q.lower().startswith(t.lower() + " ") for q in value)]
        # (nor an activity told with its clock: 'watching movie at 19:00' as what the movie was, same test)
        own = {root(w) for w in words(event["event_label"]) if w not in STOPWORDS}
        value = [t for t in value if not (re.search(r"\bat\s+\d{1,2}[:.]\d{2}\b", t) and {
            root(w) for w in words(re.sub(r"\bat\s+\d{1,2}[:.]\d{2}\b", "", t)) if w not in STOPWORDS} <= own)]
        if value == old:
            return False
    if field == "where":
        # ('the market' and 'market', 'on the way home' and 'the way home': one place, live chats 6 and 8)
        bare = lambda p: re.sub(r"^(?:on\s+)?(?:the|a|an|my|our)\s+", "", p.strip().lower())  # noqa: E731
        value = [p for i, p in enumerate(value) if bare(p) not in {bare(q) for q in value[:i]}]
        # ('bride's place' and 'Zeist' next to 'bride's place in Zeist': the longer one says both, live chat 34)
        value = [p for p in value if not any(q != p and re.search(rf"(?<![\w']){re.escape(bare(p))}(?![\w'])", bare(q))
                                             for q in value)] or value
        if value == old:
            return False
    event[field] = value
    if field in ("what", "where", "with_what") and not correction:
        kind = "addition"
    else:
        kind = "set" if old in (None, []) else "correction"
    state["changes"].append({"event_id": ref, "field": field, "old": old, "new": copy.deepcopy(value),
                             "kind": kind, "turn_id": turn})
    if field in event["status"]:
        event["status"][field] = "known"
    if all(t["turn_id"] != turn for t in event["human_turn"]):
        event["human_turn"].append({"turn_id": turn, "utterance": state["turns"][turn - 1]["utterance"]})
    return True


def clean_mention(text):
    """The words that name the companion, without the rest of the sentence:
    'I was alone with my dog' -> 'my dog' (a live test saved the whole sentence as the companion)."""
    text = " ".join(str(text).split())
    text = re.sub(r"^(i was|we were|i went|we went|i did it|i did that)\s+", "", text, flags=re.I)
    text = re.sub(r"^(alone|on my own|by myself|just)\s+", "", text, flags=re.I)
    text = re.sub(r"^(together\s+)?with\s+", "", text, flags=re.I)
    # 'Laura came at 8' -> 'Laura' (live chat 4, night 3 December)
    text = re.split(r"\s+(?:came|come|comes|arrived|was|were|is|joined|left|went|had|did|at|around|from|until)\b",
                    text, maxsplit=1, flags=re.I)[0]
    return text.strip(" .,!")


# Labels in the style of the course days: 'walking the dog', 'lunch', 'cooking dinner'.
# The evaluator compares label words, so 'walked my dog' only half matches 'walking the dog'.
IRREGULAR_ING = {"went": "going", "took": "taking", "ate": "eating", "made": "making", "met": "meeting",
                 "ran": "running", "swam": "swimming", "drove": "driving", "rode": "riding", "wrote": "writing",
                 "did": "doing", "got": "getting", "gave": "giving", "sat": "sitting", "slept": "sleeping",
                 "bought": "buying", "brought": "bringing", "spent": "spending", "fed": "feeding", "saw": "seeing",
                 "read": "reading", "chatted": "chatting", "shopped": "shopping", "jogged": "jogging"}
MEAL_NAMES = re.compile(r"\b(breakfast|brunch|lunch|dinner|supper|snack|coffee|tea|drinks?|cook\w*|bbq|barbecue|"
                        r"pizza|pasta|sushi|burger|sandwich)\b", re.I)


def meal_name(minutes):
    """A meal without a name ('something to eat') is named by the time of day."""
    if minutes is None or minutes < 11 * 60:
        return "breakfast"
    # (late at night, after the evening: "ate some leftover pasta before bed" at 03:15 after a gig, live chat 46)
    if minutes >= 23 * 60:
        return "late-night snack"
    return "lunch" if minutes < 16 * 60 else "snack" if minutes < 17 * 60 + 30 else "dinner"


def tidy_label(activity, around):
    """Course-style label and a natural way to refer to it.
    'had something to eat' at 12:40 -> 'lunch'; 'walked my dog' -> 'walking the dog'.
    `around` is the time (minutes) the activity probably happened, or None."""
    label = " ".join(activity["label"].replace("_", " ").split())   # 'code_review' -> 'code review'
    refer_as = activity["refer_as"].replace("_", " ")
    # 'cycling to home' -> 'cycling home'
    label, refer_as = re.sub(r"\bto home\b", "home", label), re.sub(r"\bto home\b", "home", refer_as)
    # ('getting ready' for "got dressed" is getting dressed, live chat 48)
    if re.fullmatch(r"getting ready", label, re.I) and re.search(r"\b(?:got|get|getting)\s+dressed\b",
                                                                 activity.get("description") or "", re.I):
        label = refer_as = "getting dressed"
    # its length is no part of its name: '15 minute call' (live chat 19)
    length = r"^(?:a\s+|an\s+)?(?:\d+|half an?|an?|one|two|ten|five|fifteen|twenty|thirty)[\s-]*(?:minutes?|mins?|hours?)\s+"
    if re.match(length, label, re.I) and re.sub(length, "", label, flags=re.I).strip():
        label = re.sub(length, "", label, flags=re.I).strip()
        refer_as = re.sub(r"^(the|a|an)\s+" + length[1:], r"\1 ", refer_as, flags=re.I).strip() or label
    # 'putting someone to bed' with refer_as 'putting Lina to bed': the name said (live chat 26)
    if re.search(r"\b(someone|somebody|the baby|the child|the kid)\b", label, re.I) and \
            re.sub(r"\b(someone|somebody|the baby|the child|the kid)\b", "", label, flags=re.I).split()[:1] \
            == refer_as.split()[:1] and len(refer_as.split()) == len(label.split()):
        label = refer_as
    # a bare verb is the doing: 'text' -> 'texting' (live chat 13)
    # (only these: 'call' and 'read' are names other rules know)
    bare_verb = re.fullmatch(r"(text|knit|paint|draw|play)", label.strip(), re.I)
    if bare_verb:
        verb = bare_verb.group(1).lower()
        label = verb + "ing"
        refer_as = label if refer_as.strip().lower() == verb else refer_as
    # (any other bare verb whose description tells what was done: 'edit' for "edited a few sneak peeks" -> 'editing
    # sneak peeks', live chat 29)
    # (not the names other rules know: call, read, nap, walk, work...)
    elif re.fullmatch(r"[a-z]{3,}", label.strip()) and not label.strip().endswith("ing") and not re.fullmatch(
            r"call|read|nap|walk|work|run|swim|cook|shop|ride|drive|sleep|rest|study|lunch|dinner|breakfast|coffee|"
            r"meeting|class|lecture|shower|bath|gym|yoga|movie|film|party|visit", label.strip(), re.I):
        verb = label.strip().lower()
        done = re.match(rf"(?:i\s+|we\s+)?(?:{re.escape(verb)}e?d|{re.escape(PAST_FORMS.get(verb + 'ing', '-'))})\s+"
                        r"(?:(?:a\s+few|a|an|the|some|my|our|a\s+couple\s+of)\s+)?([a-z]+(?:\s+[a-z]+)?)",
                        activity.get("description", ""), re.I)
        if done and not set(words(done.group(1))) & STOPWORDS:
            label = f"{verb}ing {done.group(1).lower()}"
            refer_as = label
    # a past form as name: 'drank coffee' -> 'drinking coffee', so a later 'drink coffee' is the same one (live chat
    # 38: saved twice)
    past = re.match(r"([a-z]+)\s+(?=\S)", label, re.I)
    if past and len(label.split()) >= 2 and (past.group(1).lower() in PAST_FORMS.values() and past.group(1).lower()
                                             not in ("read", "put", "cut", "set", "let", "hit", "run", "come")
                                             or re.fullmatch(r"[a-z]{3,}ed", past.group(1).lower())
                                             and past.group(1).lower() not in ("bed", "shed", "red")):
        doing = doing_of(past.group(1))
        if doing.endswith("ing") and doing != past.group(1).lower() + "ing":
            same_refer = refer_as.strip().lower() == label.strip().lower()
            label = doing + label[past.end() - 1:]
            refer_as = label if same_refer else refer_as
    # a generic trip name for a trip told as such: 'taking public transport' for "took the metro to the hospital"
    # (live chat 39)
    trip = TRIP_SAID.search(activity.get("description") or "")
    if trip and re.fullmatch(r"(?:taking\s+)?public\s+transport|travel(?:l?ing)?|commut\w*", label.strip(), re.I):
        verb = trip.group(1).lower()
        doing = TRIP_VERB.get(verb) or re.sub(r"^took\b", "taking", verb)
        place = trip.group(2) if trip.group(2)[:1].isupper() else trip.group(2).lower()
        article = "the " if re.search(r"\bto\s+the\s+", trip.group(0), re.I) else ""
        label = refer_as = f"{doing} to {article}{place}"
    # a bare past form as the way to refer to it: "And showered: what time did that start?" (live chat 39)
    # (also its first word: "So handed her over started around 7:10", live chat 41)
    bare_past = (refer_as.strip().lower().split() or [""])[0]
    if re.fullmatch(r"[a-z]{3,}ed", bare_past) and bare_past not in ("bed", "shed") \
            and label.strip().lower() != bare_past and label.lower().startswith(bare_past[:4]):
        refer_as = label
    # a doing without what was done, told in its description: 'watching' for "watched one episode of a show" ->
    # 'watching a show' (live chat 24). Only watching and playing: bare, they say nothing
    told = re.match(r"(?:i\s+|we\s+)?(watched|played)\s+"
                    r"(?:(?:one|an?|two|some|a\s+few)\s+(?:episodes?|bits?|pages?|rounds?|games?|chapters?)\s+of\s+)?"
                    r"((?:the|a|an|my|our|some)\s+)?([a-z]+(?:\s+(?!with|at|in|on|for|until|till|and|then|from|to)[a-z]+)?)",
                    activity.get("description", ""), re.I)
    # (also the past form as label: 'watched', live chat 35)
    if told and re.fullmatch(r"[a-z]+(?:ing|ed)", label.strip(), re.I) \
            and label.lower().startswith(told.group(1).lower()[:4]) and told.group(3).lower() not in STOPWORDS:
        doing = told.group(1).lower()[:-2] + "ing"
        label = f"{doing} {(told.group(2) or '').lower()}{' '.join(w if w[:1].isupper() else w.lower() for w in told.group(3).split())}"
    # "alarm at 5:10" answering when they woke up is the waking, not 'setting alarm' (live chat 10)
    if re.fullmatch(r"(setting|set|hearing|turning off)?\s*(the\s+|an?\s+|my\s+)?alarm(\s+(went off|rang|ringing|clock))?",
                    label, re.I):
        label = refer_as = "waking up"
    # 'taking to the playground' (who was taken got lost, live chat 8) -> 'going to the playground'
    if re.match(r"(taking|bringing|took|brought)\s+to\s+", label, re.I):
        label = re.sub(r"^\w+\s+to\s+", "going to ", label)
        refer_as = re.sub(r"^(?:\w+\s+)?(taking|bringing|took|brought)\s+(?:\w+\s+)?to\s+", "going to ", refer_as,
                          flags=re.I) if re.search(r"\b(taking|bringing|took|brought)\b", refer_as, re.I) else refer_as
    # 'staying' at someone's place is a visit: "we stayed there until 4" at my parents' house (live chat 5)
    if re.fullmatch(r"(staying|stayed|stay)( there)?", label, re.I):
        place = next((re.sub(r"^(my|the|our)\s+", "", p, flags=re.I) for p in activity.get("where") or []), None)
        if place:
            place = re.sub(r"'s?\s+(house|place|home|flat|apartment)$", "", place, flags=re.I)
            place = re.sub(r"s'\s+(house|place|home|flat|apartment)$", "s", place, flags=re.I)
            label = refer_as = f"visiting {place}" if re.search(r"\b(parents?|mom|mum|dad|grand\w*|friends?|"
                                                                 r"aunt|uncle|sister|brother|family)\b", place, re.I) \
                else f"staying at {place}"
    # 'cooking dinner' referred to as 'the dinner' was asked "What time was the dinner?" (live chat 3 December)
    if COOKING.search(label) and not COOKING.search(refer_as):
        refer_as = label
    if re.fullmatch(r"going home", label, re.I) and activity["description"] and \
            not re.search(r"\bhome\b", activity["description"], re.I):
        # 'going home' copied from an example for "rode an e-bike to the hospital"
        label = refer_as = activity["description"]
        activity["label"] = label
    # (made for someone, without a time of its own: "he napped from 1 to 3 and I made him pancakes" while looking
    # after a grandson was named 'breakfast' from the 8:30 start of the day there, live chat 23)
    made = re.match(r"(?:make|made|making)\s+(?:him\s+|her\s+|them\s+)?(?:some\s+|a\s+)?(\w+(?:\s+\w+)?)$", label, re.I)
    if activity["type"] == "meal" and made and to_minutes(activity.get("start")) is None \
            and not MEAL_NAMES.search(label) and re.search(
                r"\b(?:make|made|making|cook|cooked)\s+(?:him|her|them)\b|\bfor\s+(?:him|her|them|the\s+kids)\b",
                (activity.get("description") or "") + " " + label, re.I):
        label = f"making {made.group(1)}"
        return label, label
    # a meal with a name of its own is kept: 'staff meal', 'family meal' (live chat 31)
    if activity["type"] == "meal" and re.fullmatch(r"(?!(?:a|an|the|my|our|some|big|small|quick|light|late|early)\s)"
                                                   r"[a-z]+(?:-[a-z]+)?\s+meal", label.strip(), re.I):
        return label.strip(), f"the {label.strip()}"
    # (warming food up is getting it ready, not a meal: 'reheating curry' was named 'dinner', live chat 44)
    if activity["type"] == "meal" and re.match(r"(?:re)?heat(?:ing|ed)?\b|warming\b|warmed\b|microwav", label, re.I):
        activity["type"] = "household"
        label = re.sub(r"^(?:reheated|heated|warmed)\b", lambda m: {"reheated": "reheating", "heated": "heating",
                                                                      "warmed": "warming"}[m.group(0).lower()],
                       label, flags=re.I)
        return label, label
    if activity["type"] == "meal" and not MEAL_NAMES.search(label):
        start = to_minutes(activity.get("start"))
        # (a morning hour when the story is long past it is the evening one, read so later: "we ate at 7:30" after
        # tea until 17:30 was named 'breakfast', live chat 41)
        if start is not None and around is not None and start < 12 * 60 and around >= start + 9 * 60:
            start += 12 * 60
        name = meal_name(start if start is not None else around)
        # (a drink alone is that drink, not a meal: 'drinking' "coffee from my thermos" was named 'breakfast', live
        # chat 43)
        drink = re.search(r"\b(coffee|tea|espresso|cappuccino|latte|beer|wine|juice|smoothie|cocoa)\b",
                          activity.get("description") or "", re.I)
        if drink and re.fullmatch(r"(?:drinking|drink|drank|having|had)(?:\s+(?:a|some|my))?", label.strip(), re.I) \
                and not re.search(r"\b(ate|eat|eating|food|breakfast|lunch|dinner|sandwich|toast)\b",
                                  activity.get("description") or "", re.I):
            return drink.group(1).lower(), f"the {drink.group(1).lower()}"
        # ('ate' alone is no food; 'made scrambled eggs' is the eggs, live chat 9)
        food = re.sub(r"^(had|have|ate|eat|eating|made|making|cooked|cooking|prepared|preparing)\b\s*"
                      r"(a |an |some |my |the )?", "", label, flags=re.I)
        if food and not re.search(r"\b(something|anything|food|meal|bite|eat)\b", food, re.I):
            activity["what"] = list(dict.fromkeys([*activity.get("what", []), food]))  # 'had pancakes'
        # (a pastry or a piece of fruit on its own is a snack: 'buying pastel de nata' at the gate, live chat 18)
        food = re.sub(r"^(buying|bought|grabbing|grabbed|getting|got)\s+(a |an |some |the )?", "", food, flags=re.I)
        if re.search(r"\b(pastel|pastry|pastries|croissant|cookie|biscuit|cake|muffin|donut|doughnut|apple|banana|"
                     r"fruit|chocolate|candy|bar|crisps|chips|nuts|yogh?urt)\b", food, re.I) \
                and not re.search(r"\b(and|with)\b", food, re.I):
            activity["what"] = [w for w in activity.get("what", []) if not re.match(r"(buying|grabbing)\b", w, re.I)]
            activity["what"] = list(dict.fromkeys(activity["what"] + [food]))
            return "snack", "the snack"
        return name, name
    had = re.match(r"(had|have|having|ate|eat|eating)\s+(a |an |some |my |the )?(.+)", label, re.I)
    if had and MEAL_NAMES.search(had.group(3)):
        label = had.group(3)  # 'had lunch' -> 'lunch'
    else:
        first, _, rest = label.partition(" ")
        verb = first.lower()
        if verb in IRREGULAR_ING:
            first = IRREGULAR_ING[verb]
        elif verb.endswith("ied") and len(verb) > 4:
            first = verb[:-3] + "ying"   # studied -> studying
        elif verb.endswith("ed") and len(verb) > 4 and verb not in ("bed", "shed"):
            first = verb[:-2] + "ing"    # walked -> walking, baked -> baking, shopped -> shopping
        label = (first + " " + rest).strip()
        if re.match(r"\w+ing\b", label):
            label = re.sub(r"\bmy (dog|cat|puppy|pet)\b", r"the \1", label, flags=re.I)
    if refer_as.strip().casefold() == activity["label"].strip().casefold():
        refer_as = label
    # Leolani speaks to the person: "And after staying at my parents' house" -> 'your' (live chat 5)
    refer_as = re.sub(r"\bmy\b", "your", refer_as, flags=re.I)
    return label, refer_as


def fuller_label(activity, text):
    """A terse answer is itself the best label: Qwen shortened "Drove to bakery." to 'driving' and
    "TV crew visiting." to 'visiting' (bench r6), which loses what the activity was. Only for a short answer
    (at most 6 words, one activity, no times) that contains the label word."""
    said = text.strip().rstrip(".!").strip()
    tokens = said.split()
    label = activity["label"].replace("_", " ").strip()
    if not 2 <= len(tokens) <= 6 or len(label.split()) != 1 or re.search(r"\d|,|\band\b|\bthen\b", said, re.I) \
            or re.match(r"(i|we|my|our|he|she|they|it|then|after|and|so|with|at|alone)\b", said, re.I):
        return
    first = tokens[0].lower()
    tokens[0] = IRREGULAR_ING.get(first, tokens[0])
    stem = label.lower()[:4]
    if any(w.lower().startswith(stem) for w in words(" ".join(tokens))):
        activity["label"] = (said[0].lower() + said[1:]) if not said[:2].isupper() else said
        if activity["refer_as"].replace("_", " ").strip().casefold() == label.casefold():
            activity["refer_as"] = activity["label"]


def object_label(activity, text):
    """'checked the tires and the load' was read as a bare 'checking' (live chat 42/43). A one-word -ing label whose
    past form is said with an object right after it gets that object: 'checking the tires and the load'."""
    label = activity["label"].replace("_", " ").strip()
    # (a call by whom it was to: "called Rui while eating" read as 'calling', live chat 43)
    if re.fullmatch(r"(calling|phoning|ringing|facetiming|called|phoned|rang|facetimed)", label, re.I):
        label = {"called": "calling", "phoned": "phoning", "rang": "ringing", "facetimed": "facetiming"}.get(
            label.lower(), label)
        said = re.search(r"\b(?:called|phoned|rang|facetimed)\s+((?:my\s+[a-z]+\s+)?[A-Z][a-zÀ-ÿ]+|my\s+[a-z]+)", text)
        if said and said.group(1).split()[-1].lower() not in STOPWORDS:
            told = f"{label.lower()} {said.group(1)}"
            if activity["refer_as"].replace("_", " ").strip().casefold() == label.casefold():
                activity["refer_as"] = told
            activity["label"] = told
        return
    # (only verbs that say little without their object: 'bathing', 'writing', 'packing' are kept as they are)
    if not re.fullmatch(r"(checking|doing|fixing|making|getting|sorting|preparing|organi[sz]ing|handling|picking|"
                        r"setting|putting|taking|finishing|starting|changing|loading|unloading|filling|emptying|"
                        r"moving|carrying|sending|paying|booking|collecting|dropping|replacing|inspecting|testing|"
                        r"repairing|updating|answering)", label, re.I):
        return
    pasts = {label[:-3] + "ed", PAST_FORMS.get(label.lower(), "-")}
    for past in pasts:
        one = r"(?:the|my|our|his|her|their|some)\s+[a-z]+(?:\s+(?!and\b|then\b|to\b|at\b|in\b|on\b|with\b|for\b|from\b|" \
              r"till\b|until\b|before\b|after\b)[a-z]+)?"
        said = re.search(rf"\b{re.escape(past)}\s+({one}(?:\s+and\s+{one})?)\b", text, re.I)
        if said and not set(words(said.group(1))[-1:]) & (STOPWORDS | {"phone", "time"}):
            told = f"{label.lower()} {said.group(1).lower()}"
            if activity["refer_as"].replace("_", " ").strip().casefold() == label.casefold():
                activity["refer_as"] = told
            activity["label"] = told
            activity.setdefault("told_as", label)
            return


TRAVEL_LABEL = re.compile(r"\b(biking|cycling|driving|riding|commuting|walking|travel+ing|bike ride|train ride|"
                          r"bus ride)\b", re.I)
ANIMALS = re.compile(r"\b(dog|dogs|cat|cats|puppy|kitten|pet|pets|horse|rabbit|hamster)\b", re.I)


def clean_reading(reading):
    """Make the LLM output safe to use: drop malformed parts instead of crashing."""
    empty = {"intent": "small_talk", "name": None, "new_activities": [], "updates": []}
    if not isinstance(reading, dict):
        return empty
    result = {"intent": reading.get("intent") if reading.get("intent") in (
        "story", "answer", "small_talk", "dont_know", "decline", "nothing", "move_on", "finish", "question")
        else "small_talk",
              "name": reading.get("name") if isinstance(reading.get("name"), str) and reading.get("name").strip() else None,
              "new_activities": [], "updates": []}

    def details(item):
        clean = {}
        for key in ("start", "end"):
            clean[key] = item.get(key) if to_minutes(item.get(key)) is not None else None
        duration = item.get("duration")
        clean["duration"] = duration if isinstance(duration, int) and 0 < duration < 24 * 60 else None
        clean["time_words"] = item.get("time_words") if isinstance(item.get("time_words"), str) else None
        clean["approximate"] = bool(item.get("approximate"))
        for key in ("where", "what", "with_what"):
            # (not the word 'null': Qwen's with_what for the chat with Mr. Vos, live chat 14)
            clean[key] = [v.strip() for v in item.get(key) or [] if isinstance(v, str) and v.strip()
                          and v.strip().lower() not in ("null", "none", "n/a")]
        # "at home" and "home" are the same place
        # ('the way home' / 'way home' -> 'on the way home', the form places_from_text gives; live chat 6)
        clean["where"] = list(dict.fromkeys(re.sub(r"^(?:the\s+)?way\s+(home|back)\b", r"on the way \1",
                                                   # ('around the lake' -> 'the lake', live chat 8)
                                                   re.sub(r"^(at|in|on|inside|around|near|by|to)\s+", "", v, flags=re.I),
                                                   flags=re.I)
                                            for v in clean["where"]))
        # A task is not a place: "worked on a group project from 2 to 5" saved 'at the group project' (Martín's
        # spoken test, 8 December); it is what was done
        task = [v for v in clean["where"] if TASK_NOT_PLACE.search(v) and not ROOM.search(v)]
        clean["where"] = [v for v in clean["where"] if v not in task]
        clean["what"] = list(dict.fromkeys(clean["what"] + [re.sub(r"^(?:on\s+)?(?:the|a|an|my|our)\s+", "", t,
                                                                   flags=re.I) for t in task]))
        # Nor is the activity itself with its company something done: 'lecture with my classmates' in the lecture's
        # 'what' (same test)
        clean["what"] = [v for v in clean["what"] if not re.match(
            rf"(?:the\s+|a\s+)?{re.escape(clean.get('label') or item.get('label') or '#')}\b.*\bwith\b", v, re.I)]
        clean["with_whom"] = [{"mention": clean_mention(p["mention"]),
                               "person": clean_mention(p.get("person") or p["mention"])}
                              for p in item.get("with_whom") or []
                              if isinstance(p, dict) and isinstance(p.get("mention"), str)
                              and clean_mention(p["mention"])]
        # People are company, not what was done: "a lecture from 9 to 11 with my classmates" gave 'my classmates' as
        # the lecture's 'what' (simulated spoken test, 8 December)
        people = [v for v in clean["what"] if re.fullmatch(r"(?:my|our|his|her|their)\s+(?:best\s+)?(?:friends?|"
                                                            r"colleagues?|co-?workers?|classmates?|room-?mates?|"
                                                            r"flatmates?|teammates?|sisters?|brothers?|cousins?|"
                                                            r"boyfriend|girlfriend|partner|wife|husband|parents|"
                                                            r"neighbou?rs?|mom|mum|mother|dad|father|family|kids)", v, re.I)]
        clean["what"] = [v for v in clean["what"] if v not in people]
        if not clean["with_whom"]:
            clean["with_whom"] = [{"mention": v, "person": v} for v in people]
        # 'Lisa and her boyfriend Tim' is two people (live chat 9: saved as one)
        split = []
        for p in clean["with_whom"]:
            parts = re.split(r"\s+and\s+|\s*,\s*", p["mention"])
            if len(parts) > 1 and all(re.search(r"(?-i:[A-Z])[a-z]+", part) for part in parts):
                split += [{"mention": part.strip(), "person": part.strip()} for part in parts]
            else:
                split.append(p)
        clean["with_whom"] = split
        clean["alone"] = bool(item.get("alone"))
        return clean

    for item in reading.get("new_activities") or []:
        # Preparing a meal is not the meal: "And at 7.45, I prepared dinner" read as 'dinner' (described "prepared
        # dinner") was saved as a second dinner before the one at 8 (simulated spoken test, 8 December)
        if isinstance(item, dict) and isinstance(item.get("label"), str) and isinstance(item.get("description"), str) \
                and re.fullmatch(r"\s*(breakfast|brunch|lunch|dinner|supper)\s*", item["label"], re.I) \
                and re.match(rf"\s*(?:prepared|preparing|cooked|cooking|made|making)\s+(?:the\s+|a\s+|my\s+|our\s+)?"
                             rf"{re.escape(item['label'].strip())}\b", item["description"], re.I):
            # (not "Agnieszka cooked pierogi, we ate ... at 18:00", read as 'dinner': the meal, live chat 47)
            item = {**item, "label": f"preparing {item['label'].strip().lower()}",
                    "refer_as": f"preparing {item['label'].strip().lower()}"}
        if isinstance(item, dict) and isinstance(item.get("label"), str) and item["label"].strip():
            result["new_activities"].append({
                # ('team_meeting', 'answering_emails': Qwen sometimes writes labels as identifiers)
                # ('bedding' for "I went to bed at 11", simulated spoken test 8 December)
                "label": re.sub(r"^bedding$", "going to bed", item["label"].replace("_", " ").strip(), flags=re.I),
                "refer_as": re.sub(r"^bedding$", "going to bed",
                                   (item.get("refer_as") or item["label"]).replace("_", " ").strip(), flags=re.I),
                "type": item.get("type") if item.get("type") in EVENT_TYPES else "special",
                "importance": item.get("importance") if item.get("importance") in ("major", "minor") else "major",
                "description": item.get("description") or "", **details(item)})
    for item in reading.get("updates") or []:
        if isinstance(item, dict) and isinstance(item.get("event_id"), str):
            result["updates"].append({"event_id": item["event_id"], "correction": bool(item.get("correction")),
                                      **details(item)})
    return result


# ============================================================ checks on the LLM reading
HOUR_WORDS = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]
MINUTE_SAID = {15: ("15", "quarter", "fifteen"), 30: ("30", "half", "thirty"), 45: ("45", "quarter", "forty"),
               5: ("05", "five"),
               10: ("10", "ten"), 20: ("20", "twenty"), 40: ("40", "forty"), 50: ("50", "fifty")}


def clock_said(clock, text):
    """Can this HH:MM come from the message? 'at 1' -> 13:00 and 'half past ten' -> 10:30 can;
    13:30 cannot come from 'It was at 13:00' (the LLM made it up)."""
    minutes = to_minutes(clock)
    if minutes is None:
        return False
    hour, minute = divmod(minutes, 60)
    # (a length is not a clock: "10 minutes, then I ate" gave the eating 10:00, live chat 9)
    text = re.sub(r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty|fifty)"
                  r"(?:\s+or\s+so)?\s*(?:minutes?|mins?|hours?|hrs?)\b", " ", text, flags=re.I)
    said = words(text) + re.findall(r"\d+", text)
    hours = {str(hour), f"{hour:02d}", str(hour % 12 or 12), HOUR_WORDS[hour % 12]}
    hours |= {"noon", "midday"} if hour == 12 else {"midnight"} if hour == 0 else set()
    near = {str((hour + 1) % 12 or 12), HOUR_WORDS[(hour + 1) % 12]} if minute > 30 else set()  # "quarter to ten"
    if not (hours | near) & set(said):
        return False
    if minute == 0:
        return True
    # The minutes go with the hour: "6:30" and "two new patients" do not say 14:30 (live chat 10)
    minutes = set(MINUTE_SAID.get(minute, (str(minute), f"{minute:02d}")))
    tokens = re.findall(r"[a-z]+|\d+", text.lower())
    for i, token in enumerate(tokens):
        if token in hours and any(t in minutes for t in tokens[i + 1:i + 3]):
            return True             # "6:30", "6.30", "six thirty"
        if token in minutes and any(t in hours | near for t in tokens[i + 1:i + 4]) \
                and any(t in ("past", "to", "after", "before") for t in tokens[i + 1:i + 3]):
            return True             # "half past six", "quarter to ten"
        # ("till half 12", British for 12:30, live chat 23)
        if minute == 30 and token == "half" and i + 1 < len(tokens) and tokens[i + 1] in hours:
            return True
    return False


HOURS_SAID = {1: ("1", "one", "an", "a"), 2: ("2", "two"), 3: ("3", "three"), 4: ("4", "four"), 5: ("5", "five"),
              6: ("6", "six"), 7: ("7", "seven"), 8: ("8", "eight"), 9: ("9", "nine"), 10: ("10", "ten")}


def duration_said(item, text):
    """Can this duration come from the message? A live test gave dinner 60 minutes because the
    message said '30 minutes' about the bike ride. Accepted: the minutes ('45 minutes', '45 min'),
    the hours ('2 hours', 'an hour and a half', '1h30', '1 hour and 30 minutes'), 'half an hour',
    or a start and an end that were both said ('from 16:00 to 19:00')."""
    duration, lowered = item["duration"], text.lower()
    # (time between two activities is no length: "an hour later i was at the dentist" gave breakfast 60 minutes,
    # live chat 21)
    # (but "took 10 minutes before the story" is one, chat 19)
    # (nor "ate the pizza in like 20 min before mum called": 'in' gives a length, live chat 24)
    lowered = re.sub(r"(?<!took )(?<!lasted )(?<!was )(?<!for )(?<!took about )(?<!took like )(?<!for about )"
                     r"(?<!in )(?<!in like )(?<!in about )(?<!for like )"
                     r"\b(?:about\s+|around\s+|like\s+|maybe\s+)?(?:\d+|an?|half an?|one|two|ten|twenty)\s*"
                     r"(?:minutes?|mins?|hours?|hrs?)(?:\s+or\s+so)?\s+(?:later|after(?:wards)?|before|earlier)\b",
                     " ", lowered)
    numbers = set(re.findall(r"\d+", lowered))
    tokens = set(words(lowered)) | numbers
    hours, minutes = divmod(duration, 60)
    hour_words = set(HOURS_SAID.get(hours, (str(hours),)))
    has_minutes = re.search(r"\d\s*m\b|\bmin(ute)?s?\b", lowered)
    has_hours = re.search(r"\b(" + "|".join(hour_words) + r")(\s+and a half)?\s*(h\b|h\d|hours?|hrs?)", lowered)
    if str(duration) in numbers and has_minutes:
        return True
    # (or in words: "that takes two minutes", live test as Henk, 8 December)
    if has_minutes and duration < 60 and re.search(
            rf"\b{NUMBER_WORDS[duration] if duration < 12 else '_'}\s+min(?:ute)?s?\b", lowered):
        return True
    # (a moment, see minutes_in: "lol a second", live chat 41)
    if duration == 1 and minutes_in(lowered) == 1:
        return True
    # (minutes in words: "we had ten minutes together", live chat 33)
    said_as = {5: "five", 10: "ten", 15: "fifteen", 20: "twenty", 25: "twenty-five", 30: "thirty", 40: "forty",
               45: "forty-five"}.get(duration)
    if said_as and re.search(rf"\b{said_as}\s*(?:minutes?|mins?)\b", lowered):
        return True
    if has_hours:
        if minutes == 0:
            return True
        if minutes == 30 and re.search(r"and a half|[.,]5\b", lowered):
            return True
        if str(minutes) in numbers:
            return True
    # ("like an hour and a bit": a little more than the hours said, live chat 24)
    if hours and 0 < minutes <= 30 and re.search(
            r"\b(" + "|".join(hour_words) + r")\s*(?:hours?|hrs?)?\s+(?:and\s+a\s+bit|and\s+something|or\s+more|plus)\b"
            r"|\b(?:a\s+bit|a\s+little|just)\s+(?:over|more\s+than)\s+(" + "|".join(hour_words) + r")\b", lowered):
        return True
    # ("just a couple of minutes", live chat 24)
    if hours == 0 and (2 <= minutes <= 5 and re.search(r"\bcouple (?:of )?min", lowered)
                       or 3 <= minutes <= 10 and re.search(r"\bfew min", lowered)):
        return True
    # ("a couple hours maybe", live chat 30; "a few hours")
    if minutes == 0 and (2 <= hours <= 3 and re.search(r"\bcouple (?:of )?(?:hours?|hrs?)\b", lowered)
                         or 2 <= hours <= 4 and re.search(r"\bfew (?:hours?|hrs?)\b", lowered)):
        return True
    if hours == 0 and re.search({30: r"half an hour|half hour", 15: r"quarter of an hour",
                                 45: r"three quarters"}.get(minutes, r"$^"), lowered):
        return True
    if duration == 90 and re.search(r"an hour and a half|one and a half hours?|1[.,]5 hours?", lowered):
        return True
    start, end = to_minutes(item["start"]), to_minutes(item["end"])
    if start is not None and end is not None:
        return duration in ((end - start) % (24 * 60), (end + 12 * 60 - start) % (24 * 60))
    return False


def until_is_end(item, text):
    """'I relaxed at home until 9:30': Qwen gave 09:30 as the START (live test 3 December). A start that the
    message only gives after 'until/till' is the end."""
    clock = to_minutes(item.get("start"))
    # (an end made up does not count: "study for the exam until 6" read as 18:00-20:00, live chat 9)
    if clock is None or (item.get("end") and clock_said(item["end"], text)):
        return
    hour, minute = divmod(clock, 60)
    hours = "|".join({str(hour), str(hour % 12 or 12)})
    said_as = rf"(?:{hours})(?:[:.]{minute:02d})?" if minute else rf"(?:{hours})(?:[:.]00)?"
    until = re.search(rf"\b(?:until|till|til)\s+(?:about\s+|around\s+|roughly\s+)?{said_as}\b", text, re.I)
    # (not the 'about' of the until itself: "until about 3:15", live chat 33)
    # (not another clock of that hour: "until 14:15. From 14:30 to 16:00 ...", live chat 47)
    other = next((m for m in re.finditer(rf"\b(?:at|from|since|around|about)\s+{said_as}\b(?![:.]\d)", text, re.I)
                  if not (until and until.start() <= m.start() < until.end())), None)
    # (also "emails until I left for the pickup at 3", live chat 19: the emails were a new one at 15:00)
    leaving = re.search(rf"\b(?:until|till|til)\s+(?:I|we)\s+(?:left|went|headed|had\s+to\s+(?:leave|go))\b"
                        rf"[^.,;!?]{{0,40}}?\bat\s+(?:about\s+|around\s+)?{said_as}\b", text, re.I)
    if until is None and leaving:
        until = leaving
        other = next((m for m in re.finditer(rf"\b(?:at|from|since|around|about)\s+{said_as}\b", text, re.I)
                      if not leaving.start() <= m.start() < leaving.end()), None)
    # Only for the activity the 'until' is about: named just before it ("relaxed at home until 9:30"), not
    # "I relaxed until 9:30, and then the ride ..." for the ride
    label = [w[:4] for w in words(item.get("label", "")) if w not in STOPWORDS and len(w) > 2]
    # (irregular verbs by their -ing form: "I slept in until 9:30" for 'sleeping', live chat 14)
    before = [IRREGULAR_ING.get(w, w) for w in words(text[max(0, until.start() - 60):until.start()])] if until else []
    if until and not other and label and any(w[:4] in label for w in before):
        item["end"], item["start"] = item["start"], None


# Where a message moves to another clause. Not the 'and' between two names ("lunch with Pieter and Sara until
# 13:15": the 'until' lost its activity, live chat 4, night 3 December).
# (not the dot of a clock: "back at 5.30 for dinner service" lost its 17:30, live chat 25)
CLAUSE_CUT = re.compile(r"[,;!?]|\.(?!\d)|\band\b(?!\s+(?-i:[A-Z][a-z]))|\bthen\b", re.I)


RANGE = re.compile(r"\b(?:from|between)\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\s*(?:to|until|till|and|-)\s*"
                   r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?", re.I)


# (also "done at 7": "croissants after that, those take forever, done at 7", live chat 42)
UNTIL = re.compile(r"\b(?:until|till|til|(?:done|finished)\s+(?:at|by|around))\s+(?:about\s+|around\s+|like\s+|maybe\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)
# "at 8", "around 7:30", "about 9 pm" -- not "about 20 minutes", "at 2 hours"
AT = re.compile(r"\b(?:at|around|about)\s+(?:about\s+|around\s+|like\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|o'?clock)?\b"
                r"(?!\s*(?:min|minutes?|hours?|hrs?|h\b|people|of\b|times?\b|km|euros?|%))", re.I)


def clock_in_context(hour, minute, meridiem, around):
    """24-hour minutes for a spoken hour: 'pm' adds 12; without am/pm an hour before 12 that would fall well
    before `around` (the time the story has reached) is the afternoon/evening one ('from 6 to 7' after the gym)."""
    # (past midnight the story goes on in the night: after drinks until 1 am, "home at 1:20" is 01:20 of the next
    # day, not 13:20, live chat 16)
    if not meridiem and around is not None and around >= 24 * 60 and hour < 12 \
            and around - 60 <= hour * 60 + minute + 24 * 60 <= around + 6 * 60:
        return hour * 60 + minute + 24 * 60
    # (12 late in the evening is just after midnight: "so bed around 12:30" after getting home at midnight, live chat
    # 34: 12:30)
    if not meridiem and hour == 12 and around is not None and 20 * 60 <= around % (24 * 60) + (
            24 * 60 if around % (24 * 60) < 60 else 0):
        return 24 * 60 + minute
    if meridiem and meridiem.lower() == "pm" and hour < 12:
        hour += 12
    elif not meridiem and hour < 12 and around is not None and hour * 60 + minute < around - 60:
        hour += 12
    return hour * 60 + minute


UNTIL_MEAL_AT = re.compile(r"\b(?:until|till|til)\s+(breakfast|lunch|dinner)\s+(?:at|around|about)\s+(\d{1,2})"
                           r"(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


# (also in a later sentence, by what was had: "the pastel de nata was right after security", live chat 18)
NAMED_RIGHT_AFTER = re.compile(r"(?:^|[.;!?]\s*)\W*(?:the\s+|my\s+)?([a-z]+(?:\s+[a-z]+){0,2}?)\s+(?:was\s+|were\s+|came\s+|"
                               r"started\s+)?(?:right|just|straight|directly)\s+after\s+(?:the\s+|my\s+|i\s+)?"
                               r"([a-z]+(?:\s+up)?)\b", re.I)


def named_right_after(state, reading, text):
    """'yoga right after waking up' (asked about something else): Qwen gave the waking up a place 'yoga', and the
    yoga kept a start worked back from breakfast (live chat 16). A known activity named 'right after' another known
    one starts when that one ends (or when it happened, for a moment like waking up)."""
    match = NAMED_RIGHT_AFTER.search(text)
    if not match:
        return
    first = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])
             or any(re.sub(r"^(a|an|the|some)\s+", "", w.lower()) == match.group(1).lower()
                    for w in state["events"][r]["what"])]
    second = [r for r in chronological(state) if names_event(match.group(2), state["events"][r])
              or (WAKE.search(match.group(2)) and WAKE.search(state["events"][r]["event_label"]))]
    if len(first) != 1 or not second or first[0] == second[-1]:
        return
    ref, span = first[0], interval(state["events"][second[-1]])
    event = state["events"][ref]
    # (a start worked out is replaced; one said is not)
    if not span or (event["start"] and not event.get("start_inferred") and not event.get("approximate")):
        return
    begin = span[1] if state["events"][second[-1]]["how_long"] else span[0]
    # (nor a start said in this message: "the shower was right after handing her over, so 7:10 till 7:30", live
    # chat 41: replaced by 7:11 and no end)
    if any(u["event_id"] == ref and u["start"] and clock_said(u["start"], text) for u in reading["updates"]):
        return
    kept = None
    for update in list(reading["updates"]):
        # (and the name of that activity is no place of the other: 'yoga' as where the waking up was)
        update["where"] = [p for p in update["where"] if not names_event(p, event)]
        if update["event_id"] == ref:
            reading["updates"].remove(update)
            # (a length read for it stays: "the groceries were right after the vet, maybe 40 minutes", live chat 17)
            kept = kept or (update["duration"] if update["duration"] and not update["start"] else None)
    # (or said right after it: "the pastel de nata was right after security, 10 minutes", live chat 18)
    length = re.match(r"\s*,?\s*(?:about\s+|around\s+|like\s+|maybe\s+)?(\d+\s*(?:minutes?|mins?)|half an hour|an hour)\b",
                      text[match.end():], re.I)
    kept = kept or (minutes_in(length.group(1)) if length and not event["how_long"] else None)
    update = blank_update(ref)
    update.update(start=to_clock(begin % (24 * 60)), time_words=match.group(0).strip(), approximate=True,
                  correction=bool(event.get("start_inferred")), duration=kept)
    reading["updates"].append(update)


def until_meal_at(state, reading, text):
    """'and then worked on a bug until lunch at 12:30': the 12:30 was read as the start of the work, and the lunch was
    lost (live chat 15). The activity told before it ends then, and the meal starts then."""
    match = UNTIL_MEAL_AT.search(text)
    if not match or int(match.group(2)) >= 24:
        return
    meal = match.group(1).lower()
    hour = int(match.group(2))
    if match.group(4):
        hour = hour % 12 + (12 if match.group(4).lower() == "pm" else 0)
    elif (meal != "breakfast" and hour < 7) or (meal == "dinner" and hour < 12):
        hour += 12            # ("until dinner at 7" is 19:00, live chat 35: 07:00)
    clock = to_clock(hour * 60 + int(match.group(3) or 0))
    told = [a for a in reading["new_activities"] if mentioned_at(a, text) < match.start() and a["type"] != "meal"]
    goal = state["agenda"].get("goal") or {}
    if told:
        doing = max(told, key=lambda a: mentioned_at(a, text))
        doing.update(end=clock, duration=None)
        if doing["start"] == clock:
            doing["start"] = None
    # (an answer opening with it is about the activity asked about: "until dinner at 7, so 3 hours", asked how long
    # the studying took, live chat 35: lost)
    elif goal.get("kind") == "fields" and goal.get("event_id") in state["events"] \
            and not text[:match.start()].strip(" ,.-"):
        update = next((u for u in reading["updates"] if u["event_id"] == goal["event_id"]), None)
        if update is None:
            update = blank_update(goal["event_id"])
            reading["updates"].append(update)
        update.update(end=clock, time_words=match.group(0))
        if update.get("start") and to_minutes(update["start"]) == to_minutes(clock):
            update["start"] = None
    # (the meal read without that time: Qwen's dinner kept a clock of its own)
    for activity in reading["new_activities"]:
        if activity["label"].lower() == meal and activity["type"] == "meal":
            activity.update(start=clock, handed_start=True)
    known = [a for a in reading["new_activities"] if a["label"].lower() == meal] + \
        [e for e in state["events"].values() if e["event_label"] == meal]
    if not known:
        reading["new_activities"].append({
            "label": meal, "refer_as": meal, "type": "meal", "importance": "major", "description": match.group(0),
            "start": clock, "end": None, "duration": None, "time_words": match.group(0), "approximate": False,
            "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False})


def between_until_clock(state, reading, text):
    """'between the walk and 5:30 I did code reviews': nothing known starts at 5:30, so it is the end of what was done
    (live chat 15: the 17:30 was lost)."""
    match = BETWEEN_KNOWN.search(text)
    clock = re.fullmatch(r"(\d{1,2})(?:[:.](\d{2}))?", match.group(2).strip()) if match else None
    if not clock or int(clock.group(1)) >= 24:
        return
    said = (int(clock.group(1)) % 12) * 60 + int(clock.group(2) or 0)
    if any(interval(e) and interval(e)[0] % (12 * 60) == said for e in state["events"].values()):
        return
    after = [a for a in reading["new_activities"] if mentioned_at(a, text) > match.end(2)]
    if not after:
        return
    doing = min(after, key=lambda a: mentioned_at(a, text))
    known = [interval(e)[1] if e["how_long"] else interval(e)[0] for e in state["events"].values() if interval(e)]
    end = clock_in_context(int(clock.group(1)), int(clock.group(2) or 0), None, max(known) if known else None) \
        % (24 * 60)
    if not doing["end"]:
        doing.update(end=to_clock(end), duration=None)
        if doing["start"] and to_minutes(doing["start"]) >= end:
            doing["start"] = None


def then_after_until(reading, text):
    """'I taught 3 classes back to back until 10:15. then a 20 min break in the staff room': the break was put
    before the classes (live chat 38). What is told right after "until X. then" starts at X, the end of what came
    before it."""
    for match in UNTIL.finditer(text):
        then = re.match(r"\s*[.,;]?\s*(?:and\s+)?then\s+", text[match.end():], re.I)
        if not then:
            continue
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        ended = next((a for a in reading["new_activities"] if to_minutes(a["end"]) is not None
                      and to_minutes(a["end"]) % 720 == hour % 12 * 60 + minute), None)
        begin = match.end() + then.end()
        stop = re.search(r"[,;!?]|\.(?!\d)|\bthen\b", text[begin:])
        told = [a for a in reading["new_activities"]
                if begin <= mentioned_at(a, text) < begin + (stop.start() if stop else len(text))]
        # (one thing Qwen gave twice there, 'break' and 'took a break', is merged later: both)
        for activity in told if ended is not None else []:
            if not activity["start"] and activity is not ended:
                activity.update(start=ended["end"], handed_start=True, approximate=False)


FROM_CLOCK = re.compile(r"\bfrom\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b(?![:.]\d)"
                        r"(?!\s*(?:to|until|till|til|and|-|–|on\b|onwards?\s+(?:to|until)))", re.I)


def from_clock(state, reading, text):
    """'Then from 9:30 I worked in the back garden for an hour and a quarter': Qwen left the gardening without its
    start (live test as Henk, 8 December). A lone 'from <clock>' next to a new activity without a start is its
    start."""
    for match in FROM_CLOCK.finditer(text):
        placed = [(abs(mentioned_at(a, text) - match.start()), a) for a in reading["new_activities"]
                  if mentioned_at(a, text) < len(text) and not re.search(
                      r"[.;!?]\s", text[min(match.end(), mentioned_at(a, text)):max(match.start(), mentioned_at(a, text))])]
        if not placed:
            continue
        distance, activity = min(placed, key=lambda item: item[0])
        if distance > 60 or activity["start"]:
            continue
        # (the clock as said: the latest time of the day is not where the story is. "After breakfast I read the
        # newspaper and did the crossword, from 8:30 for 45 minutes", dinner at 18:00 known from a photo, was put at
        # 20:30; the clock fix in apply_reading knows the time the story has reached, live test as Henk, 8 December)
        hour = int(match.group(1))
        pm = (match.group(3) or "").lower() == "pm" and hour < 12
        start = (hour + 12 * pm) * 60 + int(match.group(2) or 0)
        if hour < 24:
            activity["start"] = to_clock(start % (24 * 60))


def times_from_ranges(state, reading, text):
    """'from 6 to 7 I was relaxing': when Qwen leaves a new activity without the times said right next to it
    (live test 3 December, three times), the program reads them. Only 'from/between X to/and Y', next to the
    activity (at most 60 characters away), and only for an activity without any time yet."""
    ranges = list(RANGE.finditer(text))
    if not ranges and not UNTIL.search(text) and not AT.search(text) and not re.search(r"\bback\s+(?:home\s+)?by\b",
                                                                                         text, re.I):
        return
    last = latest_event(state)
    span = interval(state["events"][last]) if last else None
    around = span[1] if span else None
    # Each range goes to the activity mentioned closest to it ("cycled to university, and from 10 to 12 I had a
    # lecture": the lecture), and only if that activity has no time yet
    # Clauses: "I went home | and from 6 to 7 I was relaxing": the range goes to the activity of its own clause
    cuts = [0] + [m.end() for m in CLAUSE_CUT.finditer(text)] + [len(text) + 1]
    clause = lambda pos: next(i for i in range(len(cuts) - 1) if cuts[i] <= pos < cuts[i + 1])  # noqa: E731
    for match in ranges:
        # (a range already given to a known activity by known_ranges: "Class was from 9:30 to 11:30" after "I walked
        # to uni" gave the walk the class times, live chat 3 December)
        if any(u.get("time_words") == match.group(0) for u in reading["updates"]):
            continue
        # (nor one a new activity already has: "After lunch, from 12:50 to 1:50, I did paperwork" gave the
        # paperwork's range to the lunch named right before it too, live test 8 December)
        if any(a.get("time_words") and match.group(0) in a["time_words"] and (a["start"] or a["end"])
               for a in reading["new_activities"]):
            continue
        # (not another person's: "he napped from 1 to 3 and I made him pancakes" gave the pancakes 13:00-15:00, live
        # chat 23)
        if someone_else(text, match.start()):
            continue
        placed = [(abs(mentioned_at(a, text) - match.start()), i) for i, a in enumerate(reading["new_activities"])
                  if mentioned_at(a, text) < len(text)]
        own = [(d, i) for d, i in placed if clause(mentioned_at(reading["new_activities"][i], text))
               == clause(match.start())]
        if own:
            placed = own
        # (a range closing its sentence is not of the next sentence: "lunch, menu del dia at a little bar ..., from 3
        # to 4. then I loaded the return cargo" gave the loading 15:00-16:00, live chat 43)
        elif any(mentioned_at(a, text) < match.start() for a in reading["new_activities"]):
            placed = [(d, i) for d, i in placed if not re.search(
                r"[.;!?]\s", text[match.end():max(match.end(), mentioned_at(reading["new_activities"][i], text))])]
        if not placed:
            continue
        distance, index = min(placed)
        activity = reading["new_activities"][index]
        if distance > 60 or activity["start"] or activity["end"] or activity["duration"]:
            continue
        h1, m1, p1, h2, m2, p2 = match.groups()
        start = clock_in_context(int(h1), int(m1 or 0), p1 or p2, around)
        end = clock_in_context(int(h2), int(m2 or 0), p2, start)
        if end <= start:
            end += 12 * 60
        if int(h1) < 24 and int(h2) < 24 and 0 < end - start <= 12 * 60:
            activity.update(start=to_clock(start), end=to_clock(end), duration=end - start,
                            time_words=match.group(0))
    # "breakfast with Ines until 10:15 and then studied at home until 1": Qwen put 10:15 on waking up and left
    # both without an end (live test 3 December). An 'until X' in the clause of a new activity is its end.
    for match in UNTIL.finditer(text):
        if any(r.start() <= match.start() < r.end() for r in ranges):
            continue
        own = [a for a in reading["new_activities"]
               if mentioned_at(a, text) < len(text) and clause(mentioned_at(a, text)) == clause(match.start())]
        # ("after the nap I just read in bed until 9": the 'until' ends what is named right before it, live chat 12)
        if len(own) > 1:
            own = sorted([a for a in own if mentioned_at(a, text) < match.start()],
                         key=lambda a: mentioned_at(a, text))[-1:]
        # (the only activity told, before it in another clause: "more studying honestly, flashcards till like 11",
        # live chat 35: the 23:00 was lost)
        sentence = max(text.rfind(".", 0, match.start()), text.rfind(";", 0, match.start())) + 1
        # (in that sentence: "lunch at my desk ... then a department meeting at 1:30pm, lasted forever, til 3", live
        # chat 38)
        told_before = [a for a in reading["new_activities"] if sentence <= mentioned_at(a, text) < match.start()]
        # (in an answer to what was done next: not "a 12 hour shift, until 6:30 pm", asked about the shift, chat 10)
        # (a sentence of its own that only goes on with it: "dinner ... with Mateo and Jordi. we talked till like 10",
        # live chat 43)
        if not own and not told_before and re.match(
                r"\s*(?:and\s+|then\s+)?we\s+(?:just\s+)?(?:talked|chatted|stayed|sat|hung\s+out|kept\s+\w+ing|lingered)\b",
                text[sentence:match.start()], re.I):
            earlier = sorted([a for a in reading["new_activities"] if mentioned_at(a, text) < sentence],
                             key=lambda a: mentioned_at(a, text))
            own = earlier[-1:]
        if not own and len(told_before) == 1 and mentioned_at(told_before[0], text) >= sentence \
                and not told_before[0]["end"] \
                and (state["agenda"].get("goal") or {}).get("kind") in ("continue", "gap", "part"):
            own = told_before
        # (the until clock put on the start, a length made up from it: "a nap till half two" read 14:30-16:30, live
        # chat 36; only the until clock in its sentence)
        if len(own) == 1 and own[0]["start"] and to_minutes(own[0]["start"]) is not None \
                and not WAKE.search(own[0]["label"]) \
                and to_minutes(own[0]["start"]) % 720 == int(match.group(1)) % 12 * 60 + int(match.group(2) or 0) \
                and not (own[0]["duration"] and duration_said(own[0], text)) \
                and len(re.findall(r"\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b(?!\s*(?:min|hour|h\b))",
                                   text[sentence:].split(".")[0] if "." in text[sentence:] else text[sentence:],
                                   re.I)) == 1:
            own[0]["start"] = own[0]["end"] = own[0]["duration"] = None
        # (a length Qwen made up does not stop it: "read in bed until 9" given 180 minutes, live chat 12)
        if len(own) != 1 or own[0]["end"] or (own[0]["duration"] and duration_said(own[0], text)):
            continue
        hour, minute, meridiem = int(match.group(1)), int(match.group(2) or 0), match.group(3)
        if hour >= 24:
            continue
        own[0]["duration"] = None
        start = to_minutes(own[0]["start"])
        end = clock_in_context(hour, minute, meridiem, start if start is not None else around)
        own[0]["end"] = to_clock(end % (24 * 60))
        own[0]["time_words"] = own[0]["time_words"] or match.group(0)
        # "...until 10:15 and then studied until 1": the story moves on, so 'until 1' is 13:00, not 01:00
        around = end
    # "went to the supermarket around the corner to get the veggies, back by 6:25": the end of what was told before
    # it (live chat 13: the shopping filled the window until the cooking at 18:30)
    for match in re.finditer(r"\bback\s+(?:home\s+)?(?:by|at|around)\s+(?:about\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b",
                             text, re.I):
        told = [a for a in reading["new_activities"] if mentioned_at(a, text) < match.start()]
        own = max(told, key=lambda a: mentioned_at(a, text), default=None)
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if own is None or own["end"] or own["duration"] or hour >= 24 or minute >= 60:
            continue
        start = to_minutes(own["start"])
        own["end"] = to_clock(clock_in_context(hour, minute, match.group(3), start if start is not None else around)
                              % (24 * 60))
        own["time_words"] = own["time_words"] or match.group(0)
        # (and it was not at home: "then we grabbed sushi together, back home around 9" saved 'at home', live chat
        # 38; for every activity told with it)
        if re.match(r"back\s+home", match.group(0), re.I) \
                and not re.search(r"\b(?:at|from)\s+home\b", text[:match.start()], re.I):
            for activity in told:
                activity["where"] = [p for p in activity["where"] if not re.fullmatch(r"(?:back\s+)?home", p.strip(), re.I)]
    # 3 December), and the program guessed 19:00 from the relaxing before. A clock time in the clause of exactly one
    # new activity without a start is its start.
    for match in AT.finditer(text):
        if any(r.start() <= match.start() < r.end() for r in ranges):
            continue
        # (nor the clock of an until: "shaped the sourdough with Lotte till about 5:30" started at 5:30, live chat 42)
        if any(u.start() <= match.start() < u.end() for u in UNTIL.finditer(text)):
            continue
        own = [a for a in reading["new_activities"]
               if mentioned_at(a, text) < len(text) and clause(mentioned_at(a, text)) == clause(match.start())]
        # (one activity given twice by Qwen, 'bathing the kids' and 'giving the kids a bath': both get the time)
        stems = lambda a: {w[:4] for w in words(a["label"]) if len(w) > 3 and w not in LIGHT_VERBS}  # noqa: E731
        # (not the cooking and the meal: 'cooking dinner' and 'dinner' from "At 6 I cooked dinner")
        if len(own) > 1 and all(abs(mentioned_at(own[0], text) - mentioned_at(other, text)) <= 25
                                and stems(own[0]) & stems(other)
                                and bool(COOKING.search(own[0]["label"])) == bool(COOKING.search(other["label"]))
                                for other in own[1:]):
            own = [a for a in own if not a["start"]][:1] or own[:1]
        if len(own) != 1 or own[0]["start"]:
            continue
        hour, minute, meridiem = int(match.group(1)), int(match.group(2) or 0), match.group(3)
        meridiem = meridiem if meridiem and meridiem.lower() in ("am", "pm") else None
        if hour >= 24 or minute >= 60:
            continue
        start = clock_in_context(hour, minute, meridiem, around)
        # ("more emails until I left at 17:30": the time is already the end)
        if to_minutes(own[0]["end"]) is not None and to_minutes(own[0]["end"]) % (12 * 60) == start % (12 * 60):
            continue
        own[0]["start"] = to_clock(start % (24 * 60))
        own[0]["time_words"] = own[0]["time_words"] or match.group(0)
        own[0]["approximate"] = own[0]["approximate"] or match.group(0).lower().startswith(("around", "about"))



# ("just me and the recruiter on zoom" is not alone, live chat 30)
ALONE = re.compile(r"\b(alone|(?:on|in) my own|by myself|nobody|no one|no-one|noone|just me(?!\s+and\b)|solo|single-handed|"
                   r"without (anyone|anybody|company))\b", re.I)


def person_name(person):
    return str(person.get("person") or person.get("mention") or "") if isinstance(person, dict) else str(person)


TRIP_TO = re.compile(r"(cycling|biking|walking|driving|riding|going|running|taking the \w+)\s+to\s+(?:the\s+)?(.+)$",
                     re.I)


def bought_there(reading, text):
    """'I cycled to the market, bought vegetables and cheese': Qwen gave one activity, the ride, with what was
    bought as its 'what' (live chat 14). The buying is shopping of its own, at the place the ride went to."""
    if not re.search(r"\b(bought|buy|buying|shopped|picked up)\b", text, re.I) or any(
            re.search(r"\b(shop\w*|buy\w*|grocer\w*)\b", a["label"], re.I) for a in reading["new_activities"]):
        return
    for trip in list(reading["new_activities"]):
        trip_to = TRIP_TO.match(trip["label"].strip())
        if not trip_to or not trip["what"]:
            continue
        place = trip_to.group(2).strip()
        shop = copy.deepcopy(trip)
        shop.update(label=f"shopping at the {place}", refer_as=f"shopping at the {place}", type="shopping",
                    description="bought " + " and ".join(trip["what"]), start=None, end=None, duration=None,
                    time_words=None, where=[place])
        trip.update(what=[], type="travel")
        reading["new_activities"].insert(reading["new_activities"].index(trip) + 1, shop)
        return


LIGHTS_OFF = re.compile(r"\b(lights?\s+(?:went\s+|go\s+|going\s+)?(?:off|out)|turn\w*\s+(?:off\s+)?the\s+lights?"
                        r"(?:\s+off)?|lights? off)\b", re.I)


def lights_off(state, reading):
    """'and the lights went off at midnight', with going to bed at 00:00 known: Qwen added 'lights went off' as a new
    activity (live chat 14). The lights going off is the known going to bed; its time goes there if it has none."""
    known = [r for r in chronological(state) if END_OF_DAY.search(state["events"][r]["event_label"])
             or re.search(r"\b(sleep\w*|asleep)\b", state["events"][r]["event_label"], re.I)]
    for activity in list(reading["new_activities"]):
        # (by its name only: "read in bed until 9 when I turned off the light" is the reading, live chat 12)
        if not LIGHTS_OFF.search(activity["label"]) or not known:
            continue
        reading["new_activities"].remove(activity)
        event = state["events"][known[-1]]
        if activity["start"] and (not event["start"] or event.get("start_inferred")):
            update = blank_update(known[-1])
            update.update(start=activity["start"], time_words=activity["time_words"], approximate=True)
            reading["updates"].append(update)


# (also "bed by 9", live chat 36)
LIGHTS_OFF_AT = re.compile(r"\b(?:lights?\s+(?:went\s+|were\s+)?(?:off|out)\s+(?:by|at|around|about)|bed\s+by)\s+"
                           r"(?:about\s+|around\s+)?"
                           r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


def lights_off_at(state, reading, text):
    """'then I showered and went straight to bed, lights off by 2': Qwen gave 'sleeping' 20:00-22:00 and 'going to bed'
    22:00, both with "lights off by 2" (live chat 16). The going to bed is one activity at that time; a 'sleeping'
    told with the same words is the same one."""
    match = LIGHTS_OFF_AT.search(text)
    if not match or int(match.group(1)) >= 24:
        return
    sleepy = [a for a in reading["new_activities"] if END_OF_DAY.search(a["label"])
              or re.search(r"\b(sleep\w*|asleep)\b", a["label"], re.I)]
    if not sleepy:
        return
    bed = next((a for a in sleepy if END_OF_DAY.search(a["label"])), sleepy[0])
    for other in sleepy:
        if other is not bed and (other.get("time_words") or "") == (bed.get("time_words") or ""):
            reading["new_activities"].remove(other)
    last = latest_event(state)
    span = interval(state["events"][last]) if last else None
    start = clock_in_context(int(match.group(1)), int(match.group(2) or 0), match.group(3), span[1] if span else None)
    # (not before the last activity ends: "after service ... was in bed by 1" is 01:00, not 13:00, live chat 25)
    if span and not match.group(3) and int(match.group(1)) <= 12 and start < span[1] % (24 * 60) \
            and span[1] % (24 * 60) - start <= 12 * 60:
        start = (start + 12 * 60) % (24 * 60)
    bed.update(start=to_clock(start), end=None, duration=None, time_words=match.group(0),
               approximate=match.group(0).lower().find(" by ") >= 0 or bool(re.search(r"around|about", match.group(0))))


def we_company(state, reading, text):
    """'dinner wasn't that long, 45 minutes, then we watched TV': Qwen gave the TV nobody, and Daan of the dinner was
    lost (live chat 20). An activity told with 'we' and read without company has the company of the activity before
    it: the one told before it in the message, or the known one it follows."""
    news = sorted(reading["new_activities"], key=lambda a: mentioned_at(a, text))
    for i, activity in enumerate(news):
        spot = mentioned_at(activity, text)
        if activity["with_whom"] or activity["alone"] or spot >= len(text) \
                or not re.search(r"\bwe\s+(?:\w+\s+)?$", text[max(0, spot - 25):spot], re.I):
            continue
        # ("Mehmet and I video-called my mum and the kids ... Then we walked home": 'we' is Mehmet, not the ones called,
        # live test as Sofia, 9 December)
        pair = [m.group(1) for m in re.finditer(r"\b((?-i:[A-Z][a-z]+))\s+and\s+I\b", text[:spot])
                if m.group(1) not in ("Then", "So", "And", "But", "After", "Before")]
        if pair:
            activity["with_whom"] = [{"mention": pair[-1], "person": pair[-1]}]
            continue
        before = news[i - 1] if i > 0 else None
        source = before["with_whom"] if before is not None else \
            (state["events"].get(activity.get("follows") or "") or {}).get("with_whom", [])
        # (only one person: 'we' is then the two of them; with more, someone may have left: "Joost had gone home by
        # then", chat 17)
        if len(source or []) != 1:
            continue
        # (the people of a known activity are saved as names; a new one needs mention/person)
        activity["with_whom"] = [dict(p) if isinstance(p, dict) else {"mention": p, "person": p} for p in source]


RELATIVE_AFTER = re.compile(r"\b(?:about\s+|around\s+|like\s+|maybe\s+|roughly\s+)?((?:\d+|an?|half an?)\s*"
                            r"(?:minutes?|mins?|hours?|hrs?))(?:\s+or\s+so)?\s+(after|later\s+than)\s+(?:the\s+|my\s+|"
                            r"our\s+)?([^,.;!?]{2,30})", re.I)


def relative_start(state, reading, text):
    """'like 10 min after i got up', asked when the run was: Qwen gave 07:40, dropped as a clock nobody said (live chat
    21). A time said as a length after a known activity ("10 min after I got up", "half an hour after lunch") is a
    start: the end of that activity (its start when it has no length) plus that length. It goes to the activity told
    right after it, or to the one asked about."""
    goal = state["agenda"].get("goal") or {}
    for match in RELATIVE_AFTER.finditer(text):
        said = match.group(3)
        if WAKE.search(said):
            named = [r for r in chronological(state) if WAKE.search(state["events"][r]["event_label"])]
        else:
            named = [r for r in chronological(state) if any(
                names_event(w, state["events"][r]) for w in words(said)[:3] if len(w) > 2 and w not in STOPWORDS
                and w not in LIGHT_VERBS and w not in ("i", "we"))]
        span = interval(state["events"][named[0]]) if len(named) == 1 else None
        minutes = minutes_in(match.group(1))
        if not span or not minutes:
            continue
        base = span[1] if state["events"][named[0]]["how_long"] or state["events"][named[0]].get("end_known") \
            else span[0]
        clock = to_clock((base + minutes) % (24 * 60))
        told = [a for a in reading["new_activities"] if 0 <= mentioned_at(a, text) - match.end() <= 30
                or 0 <= match.start() - mentioned_at(a, text) <= 30]
        if len(told) == 1 and not (told[0]["start"] and exact_clock_said(told[0]["start"], text)):
            told[0].update(start=clock, approximate=True, time_words=match.group(0))
            continue
        focus = goal.get("event_id")
        if not told and goal.get("kind") == "fields" and focus in state["events"] and focus != named[0] \
                and "start" in goal.get("fields", []):
            update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
            if update is None:
                update = blank_update(focus)
                reading["updates"].append(update)
            update.update(start=clock, approximate=True, time_words=match.group(0))
    # ("pretty much right after waking, half an hour or so", asked when breakfast was and how long: the breakfast
    # starts at 10:00, when the person woke, live chat 22). Only as the opening of an answer about the start.
    opening = re.match(r"\W*(?:pretty\s+much\s+|basically\s+|just\s+|like\s+)?(?:right|straight|directly|immediately)"
                       r"\s+after\s+(?:the\s+|my\s+|our\s+)?([^,.;!?]{2,30})", text, re.I)
    focus = goal.get("event_id")
    if not opening or goal.get("kind") != "fields" or focus not in state["events"] \
            or "start" not in goal.get("fields", []):
        return
    said = opening.group(1)
    named = [r for r in chronological(state) if r != focus and (
        WAKE.search(state["events"][r]["event_label"]) if WAKE.search(said) or re.match(r"waking\b", said, re.I)
        else any(names_event(w, state["events"][r]) for w in words(said)[:3] if len(w) > 2 and w not in STOPWORDS
                 and w not in LIGHT_VERBS and w not in ("i", "we")))]
    span = interval(state["events"][named[0]]) if len(named) == 1 else None
    if not span:
        return
    base = span[1] if state["events"][named[0]]["how_long"] or state["events"][named[0]].get("end_known") else span[0]
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    if not (update["start"] and exact_clock_said(update["start"], text)):
        update.update(start=to_clock(base % (24 * 60)), approximate=True, time_words=opening.group(0))


def known_way_home(state):
    """The latest known trip home, when it is the last activity told with a time before what is untimed."""
    homes = [r for r in chronological(state) if state["events"][r]["event_type"] == "travel"
             and re.search(r"\bhome\b", state["events"][r]["event_label"], re.I) and interval(state["events"][r])]
    return homes[-1] if homes else None


def between_named(state, reading, text):
    """'between lunch and the puppies I wrote up patient records': the records were put after the dinner told later in
    the message (live chat 20). What is told right after "between <known> and <known>" follows the first of them."""
    for match in re.finditer(r"\bbetween\s+(?:the\s+|my\s+|our\s+)?(\w+)\s+and\s+(?:the\s+|my\s+|our\s+)?(\w+)",
                             text, re.I):
        first = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
        second = [r for r in chronological(state) if names_event(match.group(2), state["events"][r])]
        # (or "between loading and leaving": leaving is the trip after it, live chat 46)
        if len(first) != 1 or len(second) != 1 and not re.fullmatch(r"leaving|heading|going|getting", match.group(2),
                                                                     re.I):
            continue
        end = min([i for i in (text.find(".", match.end()), text.find(";", match.end())) if i >= 0] or [len(text)])
        # (only the first told there: "between swimming and dinner we biked home and I gave the twins a bath", the
        # bath follows the ride, chat 19)
        told = sorted([a for a in reading["new_activities"] if match.end() <= mentioned_at(a, text) < end],
                      key=lambda a: mentioned_at(a, text))
        if told and not told[0].get("follows") and not told[0].get("start"):
            told[0]["follows"] = first[0]


def done_first(state, reading, text):
    """'oh wait no, i actually left at 12:30 not right after the episode, i showered first': the shower was put after
    the lecture (live chat 35). Something told as done "first", in a message that sets when a known activity started,
    comes right before that activity."""
    timed = [u["event_id"] for u in reading["updates"] if u["event_id"] in state["events"] and u.get("start")]
    if len(timed) != 1 or state["events"][timed[0]].get("after") not in state["events"]:
        return
    for activity in reading["new_activities"]:
        spot = mentioned_at(activity, text)
        if spot < len(text) and not activity.get("start") and not activity.get("follows") \
                and re.match(r"[^.,;!?]{0,30}\bfirst\b", text[spot:], re.I):
            activity.update(follows=state["events"][timed[0]]["after"], precedes=timed[0])
            # (and what is joined to it with 'and': "i had a quick shower first and ate a sandwich", live chat 46)
            close = re.search(r"[.;!?]", text[spot:])
            for other in reading["new_activities"]:
                at = mentioned_at(other, text)
                if other is not activity and not other.get("start") and not other.get("follows") \
                        and spot < at < spot + (close.start() if close else len(text)) \
                        and re.search(r"\band\s+(?:then\s+)?(?:i\s+)?\S*\s*$", text[spot:at], re.I):
                    other.update(precedes=timed[0])


BETWEEN_CLOCKS = re.compile(r"(?:^|[.;!?]\s*)(?:and\s+)?between\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\s+and\s+(\d{1,2})"
                            r"(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


def between_range(state, reading, text):
    """'Between 16:55 and 17:30 Kuba had a snack and I answered emails': Qwen's 16:55-17:30 for the emails was taken
    away, the clocks not being in the emails' own clause (live chat 47). A sentence opening with "between <clock> and
    <clock>" gives that range to what the person did in it ('I ...'), when that is one new activity."""
    for match in BETWEEN_CLOCKS.finditer(text):
        close = re.search(r"[;!?]|\.(?!\d)", text[match.end():])
        end = match.end() + (close.start() if close else len(text) - match.end())
        mine = [a for a in reading["new_activities"] if match.end() <= mentioned_at(a, text) < end
                and re.search(r"\b(?:I|we)\s+(?:also\s+|just\s+)?$", text[max(0, mentioned_at(a, text) - 12):mentioned_at(a, text)])]
        if len(mine) != 1 or int(match.group(1)) >= 24 or int(match.group(4)) >= 24:
            continue
        around = max([interval(e)[0] for e in state["events"].values() if interval(e)] or [None]) \
            if any(interval(e) for e in state["events"].values()) else None
        start = clock_in_context(int(match.group(1)), int(match.group(2) or 0), match.group(3) or match.group(6),
                                 around and around - 6 * 60)
        stop = clock_in_context(int(match.group(4)), int(match.group(5) or 0), match.group(6), start)
        if stop <= start:
            continue
        mine[0].update(start=to_clock(start), end=to_clock(stop), duration=stop - start, approximate=False,
                       time_words=match.group(0).strip(" .;"))
        # (the range is that one's: Qwen gave the dinner asked about 16:55 too)
        for update in reading["updates"]:
            if update["start"] == mine[0]["start"]:
                update.update(start=None, end=None if update["end"] in (mine[0]["end"], None) else update["end"])


def before_that_new(reading, text):
    """'we ate the three of us at 18:00. Before that I helped Kuba with his homework for half an hour. After dinner I
    did the dishes': the homework was put after the bike ride at 16:40 and the dishes after it (live chat 47). What is
    told after "Before that" with a length, the sentence before it having a new activity with its clock, ends when
    that one starts and comes before it in the message's order."""
    news = reading["new_activities"]
    for match in re.finditer(r"(?:^|[.;!?]\s*)before\s+(?:that|this|it)\b", text, re.I):
        sentence = max([m.end() for m in re.finditer(r"[;!?]|\.(?!\d)", text[:match.start() + 1])][:-1] or [0]) \
            if re.match(r"[.;!?]", text[match.start():]) else 0
        anchors = [a for a in news if sentence <= mentioned_at(a, text) < match.start() and a["start"]
                   and exact_clock_said(a["start"], text[sentence:match.start() + 1])]
        close = re.search(r"[.;!?]", text[match.end():])
        end = match.end() + (close.start() if close else len(text) - match.end())
        told = sorted([a for a in news if match.end() <= mentioned_at(a, text) < end and a["duration"]
                       and not (a["start"] and exact_clock_said(a["start"], text[match.end():end]))],
                      key=lambda a: mentioned_at(a, text))
        if len(anchors) != 1 or not told or not duration_said(told[0], text):
            continue
        anchor, activity = anchors[0], told[0]
        start = to_minutes(anchor["start"]) - activity["duration"]
        activity.update(start=to_clock(start), end=anchor["start"], approximate=True, time_words=match.group(0).strip(". "),
                        before_new=True)
        news.remove(activity)
        news.insert(news.index(anchor), activity)


def before_known(state, reading, text):
    """'getting them into pajamas took 10 minutes before the story', the story known without a time after putting the
    twins to bed: the pajamas were put after the series at the end of the evening (live chat 19). A new activity told
    right before "before the <known activity>", that one told without a time of its own, goes in front of it."""
    # (also one with a time, named by what happened: "ate the pizza in like 20 min before mum called", the call with
    # mum known at 19:00, live chat 24: the dinner was put after the call)
    # ("and before that I just hung around at home", asked about the ride: in front of the activity asked about, live
    # chat 25 -- it was put at the end of the day)
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id") if goal.get("kind") in ("fields", "continue") else None
    for match in re.finditer(r"\bbefore\s+(?:that|this|it)\b", text, re.I):
        end = min([i for i in (text.find(".", match.end()), text.find(";", match.end())) if i >= 0] or [len(text)])
        # (a start copied from the clock of the sentence before is no start of its own: "Around 8:45, I packed my bag
        # and changed. Before that we watched the news", the news got 20:45, live chat 33)
        told = sorted([a for a in reading["new_activities"] if match.end() <= mentioned_at(a, text) < end
                       and not a.get("follows") and not a.get("before_new")
                       and (not a.get("start") or not clock_said(a["start"], text[match.start():end]))],
                      key=lambda a: mentioned_at(a, text))
        if focus in state["events"] and told and state["events"][focus].get("after") in state["events"]:
            if told[0].get("start"):
                told[0].update(start=None, end=None, approximate=True)
            previous = state["events"][state["events"][focus]["after"]]
            told[0].update(follows=state["events"][focus]["after"], precedes=focus, told_before=True)
            # (the time between the two is its time, when it is not long and it has no length of its own)
            span, after = interval(previous), interval(state["events"][focus])
            if span and previous["how_long"] and after and not told[0]["duration"] \
                    and 0 < after[0] - span[1] <= 120:
                told[0].update(start=to_clock(span[1]), duration=after[0] - span[1], approximate=True,
                               time_words=match.group(0))
    for match in re.finditer(r"\bbefore\s+(?:the\s+|my\s+|our\s+)?(\w+)(\s+\w+)?", text, re.I):
        phrase = {"label": match.group(1) + (match.group(2) or ""), "with_whom": [], "description": ""}
        known = [r for r, e in state["events"].items() if e.get("after") in state["events"]
                 and (not e["start"] or not e.get("start_said", True) or e["approximate"])
                 and (any(root(w) == root(match.group(1)) for w in words(e["event_label"]) if w not in STOPWORDS)
                      or same_kind_told(phrase, {"label": e["event_label"], "with_whom": [], "description": ""}, ""))]
        sentence = max(text.rfind(".", 0, match.start()), text.rfind(";", 0, match.start())) + 1
        told = [a for a in reading["new_activities"] if sentence <= mentioned_at(a, text) < match.start()
                and not a.get("follows") and not a.get("start")]
        if len(known) != 1 or not told:
            continue
        activity = max(told, key=lambda a: mentioned_at(a, text))
        # (a timed one: after what comes right before it in the day, not what it was told after)
        order = chronological(state)
        follows = state["events"][known[0]]["after"] if not state["events"][known[0]]["start"] or known[0] not in order \
            or order.index(known[0]) == 0 else order[order.index(known[0]) - 1]
        activity.update(follows=follows, precedes=known[0])


LEADING_LENGTH = re.compile(r"\W*(?:about\s+|around\s+|maybe\s+|like\s+|roughly\s+|only\s+|just\s+)?"
                            r"(?:\d+\s*(?:minutes?|mins?|hours?)|half an hour|an hour(?: and a half)?)\b", re.I)


def leading_length(state, reading, text):
    """'about 20 minutes with the bike and the cargo bike seat. getting them into pajamas took 10 minutes', asked how
    long the pickup took: Qwen gave the pickup 30 minutes, dropped as a copy, and the 20 was lost (live chat 19). An
    answer that starts with a length, asked how long, is the length of the activity asked about."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = LEADING_LENGTH.match(text)
    if goal.get("kind") != "fields" or focus not in state["events"] or "how_long" not in goal.get("fields", []) \
            or not match:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    if update["duration"] or update["end"]:
        return
    update.update(duration=minutes_in(match.group(0)), time_words=match.group(0).strip(),
                  approximate=bool(re.search(r"\b(about|around|maybe|like|roughly)\b", match.group(0), re.I)))


STAY_KIND = [(r"school|uni|university|college|class|classes|lectures?", "study"),
             (r"work|office|shift|job", "work")]


# The verbs of each question about what an activity was about, as an answer repeats them
CONTENT_VERBS = [(r"meeting about", r"talk|discuss|chat|meet|work|brainstorm|plan"),
                 (r"talk about", r"talk|discuss|chat|call"),(r"buy", r"buy|bought|shop|grocer"),
                 (r"watch", r"watch|series|movie|film"), (r"read", r"read"), (r"play", r"play"),
                 (r"work on", r"work"), (r"study", r"stud|summari|review|revis"), (r"cook", r"cook|mak|prepar"),
                 (r"have|eat", r"eat|ate|having|had|meal"), (r"do exactly", r"do")]


def content_answer(state, reading):
    """Asked what an activity was about, "We talked about my day" or "I worked on patient records" was read as a new
    activity ('talk', 'work on patient records') next to the one asked about (course evaluation, 8 December: a
    duplicate call, the work asked about again). A new activity of the question's own verb is the answer: its
    content, tools and times go to the activity asked about."""
    goal = state["agenda"].get("goal") or {}
    ref = goal.get("event_id")
    if goal.get("kind") != "fields" or "what" not in (goal.get("fields") or []) or ref not in state["events"]:
        return
    event = state["events"][ref]
    question = (content_question(event) or "").lower()
    verbs = next((v for q, v in CONTENT_VERBS if re.search(q, question)), None)
    if not verbs:
        return
    for activity in list(reading["new_activities"]):
        # (not something done at another time: "Bread. Then at 9 I watched TV")
        start = to_minutes(activity.get("start"))
        if not re.match(rf"(?:\w+\s+)?(?:{verbs})", activity["label"], re.I) or (
                start is not None and interval(event) and abs(start - interval(event)[0]) > 30):
            continue
        # (the activity itself told again with its time, "I buy vegetables ... back home at 5" read as 'shopping'
        # from 16:00, is left to the retold rules: live chat 49)
        if " " not in activity["label"].strip() and (start is not None or (
                activity["type"] == event["event_type"] and activity["label"].lower() == event["event_type"])):
            continue
        reading["new_activities"].remove(activity)
        told = activity["what"] or ([re.sub(rf"^\W*(?:\w+\s+)?(?:{verbs})\w*\s+(?:on\s+|about\s+)?", "",
                                            activity["label"], flags=re.I)] if " " in activity["label"] else [])
        update = {k: activity.get(k) for k in ("start", "end", "duration", "time_words", "approximate", "where",
                                                "with_what", "with_whom", "alone")}
        update.update(event_id=ref, correction=False, what=[t for t in told if t],
                      # (not its place: "During the call, we chatted about..." gave the call the place 'during
                      # the call', course evaluation)
                      where=[], with_what=update["with_what"] or [],
                      with_whom=update["with_whom"] or [], alone=bool(update["alone"]))
        if event["start"]:
            update.update(start=None, end=None)
        if event["how_long"]:
            update.update(duration=None)
        reading["updates"].append(update)
        if reading["intent"] in ("story",):
            reading["intent"] = "answer"


def stay_not_trip(state, reading, text):
    """'mom drove me to school', then "school from 8:15 to 3": Qwen gave 8:15-15:00 to the drive (live chat 28). A
    span said with the place a known trip went to, and no way of going said, is the time spent there: a new
    activity at that place, and the trip keeps its own times."""
    for update in list(reading["updates"]):
        trip = state["events"].get(update["event_id"])
        if not trip or trip["event_type"] != "travel" or not (update["start"] or update["end"]):
            continue
        places = [w for p in trip["where"] for w in words(p) if w not in STOPWORDS and len(w) > 2] + [
            m.group(1).lower() for m in re.finditer(r"\bto\s+(?:the\s+|my\s+)?(\w+)", trip["event_label"] + " "
                                                    + trip["description"], re.I)]
        said = next((m for p in places for m in [re.search(
            rf"\b(?:at\s+|in\s+)?(?:the\s+)?(?P<place>{re.escape(p)})\s+(?:was\s+|is\s+)?(?:from|until|till|til)\s+\d",
            text, re.I)] if m), None)
        # ("From 9 to 1, I worked at the office with my colleagues", asked what came after the train to the
        # office: the span was given to the train, Martín's spoken day, 8 December)
        said = said or next((m for p in places for m in [re.search(
            rf"\b(?:at|in)\s+(?:the\s+|my\s+)?(?P<place>{re.escape(p)})\b", text, re.I)] if m
                             and re.search(r"\b(?:from|at|until|till|til)\s+\d", text, re.I)
                             # (not a stay told after going: "took the bus home ... At home I showered", chat 50)
                             and p != "home" and not MOVEMENT.search(text)), None)
        if not said or MOVEMENT.search(text[max(0, said.start() - 30):said.end() + 30]) \
                or not any(update[k] and clock_said(update[k], text) for k in ("start", "end")):
            continue
        place = said.group("place").lower()
        kind = next((k for pattern, k in STAY_KIND if re.fullmatch(pattern, place, re.I)), "special")
        reading["updates"].remove(update)
        worked = kind == "work" and re.search(r"\bwork(?:ed|ing)?\b", text, re.I)
        reading["new_activities"].insert(0, {
            "label": "working" if worked else f"at {place}" if kind == "special" else place,
            "refer_as": "work" if worked else place, "type": kind,
            "importance": "major", "description": said.group(0), "start": update["start"], "end": update["end"],
            "duration": update["duration"], "time_words": said.group(0), "approximate": update["approximate"],
            "where": [place], "what": [], "with_what": [], "with_whom": update["with_whom"], "alone": update["alone"]})
        if reading["intent"] not in ("story", "answer"):
            reading["intent"] = "story"


def copied_update(state, reading, text):
    """Asked about the shopping, "Lunch was just a sandwich at home around 1, alone because Marta went to her
    sister's": Qwen also gave the lunch's words to the shopping, as an update with the lunch's clause as its
    time words, and the shopping was saved 'alone' (live chat 14). An update whose time words name a new activity
    of the message and not its own event is a copy of that activity: dropped."""
    for update in list(reading["updates"]):
        # (the same time words as a new activity: "after the quiz we just read in bed, ..., an hour and a half
        # maybe" gave the film asked about the reading's 90 minutes, live chat 14)
        # (only over a length already known: an answer's length is the focus's, live chat 8)
        if update.get("time_words") and (state["events"].get(update["event_id"]) or {}).get("how_long") \
                and not update.get("correction") and any(a.get("time_words") == update["time_words"]
                                            and a.get("duration") == update.get("duration")
                                            # (told after that activity: "from 8 until about 9, then I did the
                                            # crossword" are the news's, live chat 8)
                                            and mentioned_at(a, text) < text.find(update["time_words"])
                                            for a in reading["new_activities"]):
            update.update(start=None, end=None, duration=None, time_words=None)
        # (not what it lasted until, nor the sentences after its first: "until dinner at 7, so 3 hours. dinner was
        # instant ramen ..." is the studying's, live chat 35)
        # (only for an answer opening with it: two sentences of time words are otherwise a copy, "about 20 minutes
        # with the bike ... getting them into pajamas took 10 minutes", chat 19)
        own_words = update.get("time_words") or ""
        if re.match(r"\W*(?:until|till|til)\b", own_words, re.I):
            own_words = re.split(r"[.;!?](?:\s|$)", own_words)[0]
            own_words = re.sub(r"\b(?:until|till|til)\s+(?:the\s+|my\s+|our\s+)?\w+", " ", own_words, flags=re.I)
        said = {w[:4] for w in words(own_words) if w not in STOPWORDS and len(w) > 2}
        event = state["events"].get(update["event_id"])
        if not said or not event:
            continue
        # (its own by up to 4 first letters: 'nap' is told as 'napped', live chat 8; 'market' is not 'Marta')
        own = {w[:4] for w in words(event["event_label"]) if w not in STOPWORDS and len(w) > 2}
        if any(w.startswith(o) for w in words(update.get("time_words") or "") for o in own):
            continue
        # (of another kind: "shopping took maybe 45 minutes" for the known 'buying fish' is its own, Qwen's new
        # 'shopping' is that one told again, live chat 8)
        if any({w[:4] for w in words(a["label"]) if w not in STOPWORDS and len(w) > 2} & said
               and a.get("type") != event.get("event_type") for a in reading["new_activities"]):
            reading["updates"].remove(update)


def same_clock(one, other):
    """The same time, also when read once as morning and once as evening: "At 8 Ahmed and I did the dishes" after
    dinner gave 'dishes' at 20:00 and 'doing the dishes' at 08:00 (live test as Emma, 9 December)."""
    if one == other:
        return True
    one, other = to_minutes(one), to_minutes(other)
    return one is not None and other is not None and abs(one - other) == 12 * 60


def twin_activities(reading):
    """"At 7 I had the handover with the night nurse Fatima, half an hour": Qwen gave 'handover' and 'shift handover',
    both 07:00-07:30 and both referred to as 'the handover' (live test as Daan, 8 December: saved twice). Two new
    activities at the same times, one named inside the other or by the same words, are one: the first is kept,
    with the other's people and things."""
    # (by the first letters: 'discharging patient' and 'discharge a patient', live test as Daan, 8 December)
    stems = lambda label: {w[:5] for w in words(label) if w not in STOPWORDS}  # noqa: E731
    same_told = lambda a, b: bool(a.get("time_words")) and a["time_words"] == b.get("time_words") \
        and re.search(r"\d", a["time_words"]) is not None and len(a["time_words"]) > 12  # noqa: E731
    # (two bedtimes in one message are one, whatever times Qwen gave them: "At 10:15 we went to sleep" gave
    # 'sleeping' 20:15-21:15 and 'going to sleep' 22:10, live test as Henk, 8 December)
    # (only from one same clock said: "at 10:15" in both)
    clock = lambda a: re.findall(r"\d{1,2}[:.]\d{2}|\d{1,2}", a.get("time_words") or "")  # noqa: E731
    bedtimes = [a for a in reading["new_activities"] if re.fullmatch(
        r"(?:sleeping|going to sleep|went to sleep|falling asleep|fell asleep)", a["label"].strip().lower())]
    bedtimes = [a for a in bedtimes if clock(a) and clock(a) == clock(bedtimes[0])]
    for other in bedtimes[1:]:
        reading["new_activities"].remove(other)
        keep = bedtimes[0]
        keep["with_whom"] = (keep.get("with_whom") or []) + [p for p in other.get("with_whom") or []
                                                             if p not in (keep.get("with_whom") or [])]
        # (the clock is the one said: the time words with the bedtime clock)
        if other.get("time_words") and not keep.get("time_words"):
            keep.update(time_words=other["time_words"], start=other.get("start"))
    # (one without a time, called by the other's name: 'taking medication', referred to as 'taking blood pressure
    # pills', next to 'taking blood pressure pills' at 9:15, live test as Henk, 8 December: saved twice)
    for loose in list(reading["new_activities"]):
        named = next((a for a in reading["new_activities"] if a is not loose and a.get("start") and not loose.get("start")
                      and (loose.get("refer_as") or "").strip().lower() == a["label"].strip().lower()
                      # (of the same length: not 'napping' and a 'taking a nap' given the clock of the next activity,
                      # live chat 8)
                      and loose.get("duration") and loose.get("duration") == a.get("duration")), None)
        if named:
            reading["new_activities"].remove(loose)
            for key in ("with_whom", "with_what", "what"):
                named[key] = (named.get(key) or []) + [x for x in loose.get(key) or [] if x not in (named.get(key) or [])]
            if not named.get("duration") and loose.get("duration"):
                named["duration"] = loose["duration"]
    for second in list(reading["new_activities"]):
        first = next((a for a in reading["new_activities"] if a is not second and a.get("start")
                      and same_clock(a.get("start"), second.get("start"))
                      and reading["new_activities"].index(a) < reading["new_activities"].index(second)
                      and (same_clock(a.get("end"), second.get("end")) and (
                          (a.get("refer_as") or "").lower() == (second.get("refer_as") or "").lower()
                          or set() < stems(a["label"]) <= stems(second["label"])
                          or set() < stems(second["label"]) <= stems(a["label"]))
                           # (or both from the very same time words: "We were there from about 2:35 for an hour and
                           # a half" gave 'visiting the hospital' and 'meeting the granddaughter', live test as
                           # Henk, 8 December)
                           or same_told(a, second))), None)
        if not first:
            continue
        reading["new_activities"].remove(second)
        # (the fuller name is kept: 'basketball training' over 'training', live chat 3 December)
        # (only a word that says which: 'having a lecture' is the 'lecture', live chat 13; 'took a break' the 'break',
        # live chat 38)
        which = re.fullmatch(rf"([a-z]+)\s+{re.escape(first['label'].strip().lower())}", second["label"].strip().lower())
        # (and the name of a doing over a told verb: 'sleeping' over 'went to sleep', live chat 20)
        told = r"(?:went|had|did|took|made|got|was|were)\b"
        if which and which.group(1) not in LIGHT_VERBS | STOPWORDS and not re.search(r"(?:ed|ing)$", which.group(1)) \
                or re.match(told, first["label"].strip(), re.I) and not re.match(told, second["label"].strip(), re.I):
            first.update(label=second["label"], refer_as=second.get("refer_as") or first.get("refer_as"))
        # (what was done there over being there: 'meeting the granddaughter' over 'visiting the hospital')
        elif re.match(r"(?:visiting|going to|being at|at)\s+the\s+\w+$", first["label"].strip(), re.I) \
                and not re.match(r"(?:visiting|going to|being at|at)\s+the\s", second["label"].strip(), re.I):
            first.update(label=second["label"], refer_as=second.get("refer_as") or first.get("refer_as"),
                         type=second.get("type", first.get("type")))
        # (a 'doing the crossword' merged into the newspaper is what was done there, live test as Henk, 8 December)
        else:
            done = re.fullmatch(r"(?:doing|did|do)\s+(?:the\s+|my\s+|some\s+)?([a-z][a-z ]+)",
                                second["label"].strip().lower())
            if done and done.group(1) not in [t.lower() for t in first.get("what") or []]:
                first["what"] = (first.get("what") or []) + [done.group(1)]
        for key in ("with_whom", "with_what"):
            first[key] = (first.get(key) or []) + [x for x in second.get(key) or [] if x not in (first.get(key) or [])]
        if first["with_whom"]:
            first["alone"] = False


def hour_of_known(state, reading, text):
    """Asked when the hospital visit was, "From 2:35 until about 4" was saved at 02:35-04:00, while the photo's
    meeting with the granddaughter there was known at 14:35 (live test as Henk, 8 December). A bare morning hour
    whose afternoon one is the very start of a known activity is that afternoon hour."""
    if re.search(r"(?:\b|(?<=\d))(a\.?m\.?|morning|night)\b", text, re.I):
        return
    starts = {interval(e)[0] % (24 * 60) for e in state["events"].values() if interval(e)}
    for item in reading["new_activities"] + reading["updates"]:
        start = to_minutes(item.get("start"))
        if start is None or not 60 <= start < 12 * 60 or start in starts or start + 12 * 60 not in starts:
            continue
        if item is not None and END_OF_DAY.search(item.get("label") or ""):
            continue
        item["start"] = to_clock(start + 12 * 60)
        end = to_minutes(item.get("end"))
        if end is not None and end < 12 * 60:
            item["end"] = to_clock(end + 12 * 60)


def other_trip_moved(state, reading):
    """"After breakfast I cycled to the hospital at 6:30, 20 minutes on my e-bike": Qwen read the new ride and also
    moved the known ride home (16:20, after the first aid) to 06:30 as a correction (live test 8 December). An
    update that moves a known timed trip by hours, to the start of a new trip of this message that goes somewhere
    else, is that new trip: dropped."""
    for update in list(reading["updates"]):
        event = state["events"].get(update["event_id"])
        new = to_minutes(update.get("start"))
        if not event or event["event_type"] != "travel" or not interval(event) or new is None:
            continue
        moved = abs(new - interval(event)[0] % (24 * 60))
        if min(moved, 24 * 60 - moved) < 3 * 60:
            continue
        if any(a["type"] == "travel" and a.get("start") == update["start"]
               and a["label"].strip().lower() != event["event_label"].strip().lower()
               and re.search(r"\bto\s+\w+", a["label"], re.I) for a in reading["new_activities"]):
            reading["updates"].remove(update)


def what_once(reading, text):
    """'drove home, got there at 7, my husband had made soup so we ate together': Qwen gave 'soup' to the drive and
    to the meal (live chat 10). A thing given to several new activities belongs to the one told nearest to it."""
    activities = reading["new_activities"]
    # (nor two doings: 'cooking and eating' as what the breakfast was, of "cooking and eating took like 40 minutes",
    # live chat 50)
    for told in activities + reading["updates"]:
        told["what"] = [t for t in told["what"] if not re.fullmatch(r"[a-z]+ing(?:\s*(?:and|,)\s*[a-z]+ing)+", t.strip(),
                                                                       re.I)]
    for activity in activities:
        for thing in list(activity["what"]):
            holders =[a for a in activities if thing.lower() in (t.lower() for t in a["what"])]
            spot = re.search(re.escape(thing), text, re.I)
            if len(holders) < 2 or not spot:
                continue
            owner = min(holders, key=lambda a: abs(mentioned_at(a, text) - spot.start()))
            if activity is not owner:
                activity["what"] = [t for t in activity["what"] if t.lower() != thing.lower()]
    # (nor as a thing used by another: 'football match on tv' was also what the drive home used, live chat 23)
    for activity in activities:
        theirs = {t.lower() for a in activities if a is not activity for t in a["what"]}
        # (nor a word of what was eaten: 'pasta' used, by the drive and the eating, of "leftover pasta", live chat 46)
        eaten = {w for a in activities if a["type"] == "meal" for t in a["what"] for w in words(t)}
        activity["with_what"] = [t for t in activity["with_what"] if t.lower() not in theirs
                                 and not (set(words(t)) and set(words(t)) <= eaten)]
    # (nor what is another activity of the message: the shift's 'gave medication' next to 'giving medication', nor
    # 'together', which is company, live chat 10)
    for activity in activities:
        others = [{root(w) for w in words(a["label"]) if len(w) > 2} for a in activities if a is not activity]

        def another_activity(thing):
            # without its verb (a single word is itself: 'temperature', 'tea' as what the waking was, live chat 12)
            rest = {root(w) for w in (words(thing)[1:] or words(thing)) if len(w) > 2 and w not in STOPWORDS}
            return bool(rest) and any(rest <= labels for labels in others)
        own = {root(w) for w in words(activity["label"]) if w not in STOPWORDS}
        # (but what was cooked is kept: 'pasta' of 'cooking pasta', or "What did you cook?" was asked after "I cooked
        # pasta", simple live test as Sara, 8 December)
        cooked = re.match(r"(?:cook|mak|bak|prepar)\w*\s+(.+)", activity["label"].strip(), re.I)
        dish = {root(w) for w in words(cooked.group(1)) if w not in STOPWORDS} if cooked else set()
        # (nor its own name: 'lunch' as what the lunch was, 'packing up' as what the packing up was, live chat 11)
        activity["what"] = [t for t in activity["what"]
                            if t.strip().lower() not in ("together", "alone") and not another_activity(t)
                            and (not {root(w) for w in words(t) if w not in STOPWORDS} <= own
                                 or bool(dish) and {root(w) for w in words(t) if w not in STOPWORDS} <= dish)]
    # (an update's what that is a new activity: the stall's 'selling vegetables', told as its own activity)
    labels = [{root(w) for w in words(a["label"]) if len(w) > 3} for a in activities]
    for update in reading["updates"]:
        update["what"] = [t for t in update["what"] if not any(
            {root(w) for w in words(t) if len(w) > 3 and w not in STOPWORDS} <= label and len(words(t)) > 1
            for label in labels)]
    # (nor what a new activity told before it has: "then I just sat by the window with some tea" gave the tea to the
    # snack asked about too, live chat 12)
    told = [mentioned_at(a, text) for a in activities if mentioned_at(a, text) < len(text)]
    for update in reading["updates"]:
        update["what"] = [t for t in update["what"] if not (
            told and (spot := re.search(re.escape(re.sub(r"^with\s+", "", t.strip(), flags=re.I)), text, re.I))
            and spot.start() > min(told)
            and any({w for w in words(t) if w not in STOPWORDS and w != "with"}
                    <= {w for x in a["what"] for w in words(x)} for a in activities))]


def keep_what_was_said(state, reading, text):
    """Drop details the LLM proposed but the person did not say.

    * A start needs a clock time in the message ("at 2", "13:00", "half past ten"), an end needs
      "until"/"to"/"from...to", a duration needs "minutes"/"hours"/"for an hour". "After lunch we
      watched a movie that lasted 2 hours" gives only a duration: the program works out the start.
    * A place must appear in the message ("basketball training at 20:00" says nothing
      about a gym, so no place is saved).
    * Updates for activities that do not exist are ignored.
    """
    said = set(words(text))
    # A device is what was used, not what it was about: "the movie was from 7 to 9, on the TV" gave the movie 'the
    # TV' as its what, which was then dropped (simple live test as Sara, 8 December)
    for item in reading["new_activities"] + reading["updates"]:
        devices = [t for t in item.get("what") or [] if re.fullmatch(
            r"(?:the\s+|my\s+|our\s+|a\s+)?(?:tv|television|telly|laptop|computer|pc|phone|smartphone|tablet|ipad|radio)",
            str(t).strip(), re.I)]
        if devices:
            item["what"] = [t for t in item["what"] if t not in devices]
            item["with_what"] = (item.get("with_what") or []) + [t for t in devices if t not in (item.get("with_what") or [])]
    # (nor a thing with a word not in the message: 'toweld guy on lunch' for "the forklift guy was on lunch", live
    # chat 43; by the first 4 letters, so 'checking tires' for "checked the tires" stays)
    heads = {w[:4] for w in said}
    for item in reading["new_activities"]:
        item["what"] = [t for t in item["what"] if all(w[:4] in heads for w in words(str(t)) if len(w) >= 5)]
    # (nor a tool of a known activity not said now: the dinner got 'my phone camera' of the other photo, told two
    # turns before, in the answer about the cooking, live test as Henk, 8 December)
    for item in reading["updates"]:
        item["with_what"] = [t for t in item.get("with_what") or []
                             if not [w for w in words(str(t)) if len(w) >= 3 and w not in STOPWORDS]
                             or any(w[:4] in heads for w in words(str(t)) if len(w) >= 3 and w not in STOPWORDS)]
    # (nor the activity's own name: 'skincare' (skincare), 'reading' (reading), live chat 44)
    for item in reading["new_activities"] + reading["updates"]:
        label = item.get("label") or (state["events"].get(item.get("event_id")) or {}).get("event_label", "")
        item["what"] = [t for t in item["what"] if str(t).strip().lower() not in (label.strip().lower(), "")]
    # (nor another activity's thing said once: 'reading' got the 'econometrics' of "more econometrics problem sets",
    # live chat 44)
    for item in reading["new_activities"]:
        item["what"] = [t for t in item["what"] if not (
            len(re.findall(rf"\b{re.escape(str(t))}\b", text, re.I)) <= 1 and any(
                other is not item and any(str(t).lower() in str(o).lower() and str(t).lower() != str(o).lower()
                                          for o in other["what"]) for other in reading["new_activities"]))]
    for item in reading["new_activities"] + reading["updates"]:
        until_is_end(item, text)
        # "I slept in until 9:30": the morning waking up at 9:30, not a sleep with an unknown start (live chat 14)
        # (also given as 10:00-10:00: "I slept till 10", live chat 22)
        if re.fullmatch(r"(sleeping|sleep|slept)( in)?", item.get("label", "").strip(), re.I) and item.get("end") \
                and (not item.get("start") or item["start"] == item["end"]) and (to_minutes(item["end"]) or 0) < 13 * 60 \
                and re.search(r"\b(slept|sleep|sleeping)\s+(?:in\s+)?(?:until|till|til)\b", text, re.I):
            item.update(label="waking up", refer_as="waking up", start=item["end"], end=None, duration=None)
        # "alarm at 6:20 but I snoozed until 6:45": the waking up is when they got up, 6:45 (live chat 15)
        if WAKE.search(item.get("label", "")) and item.get("start") and item.get("end") \
                and re.search(r"\b(snooz\w*|stayed in bed|lay in bed|lying in bed|dozed)\b[^.;!?]{0,20}?"
                              r"\b(until|till|til)\b", text, re.I):
            item.update(start=item["end"], end=None, duration=None)
        # "then I went to sleep at like 12:30": going to sleep has one time, its start (Qwen gave it as the end,
        # live chat 9)
        if re.search(r"\b(sleep\w*|asleep|bed)\b", item.get("label", ""), re.I) and item.get("end") \
                and not item.get("start") and not re.search(r"\b(until|till|til)\b", text, re.I):
            item["start"], item["end"] = item["end"], None
        elif re.search(r"\b(sleep\w*|asleep|bed)\b", item.get("label", ""), re.I) and item.get("end") \
                and not item.get("start") and re.search(
                    rf"\b(?:sleep|bed|asleep)\w*\s+(?:at|around|about)\s+(?:like\s+|about\s+|around\s+)?"
                    rf"0?{(to_minutes(item['end']) // 60) % 12 or 12}\b", text, re.I):
            item["start"], item["end"] = item["end"], None
        if not CLOCK_EVIDENCE.search(text):
            item.update(start=None, end=None, time_words=None)
        for key in ("start", "end"):
            if item[key] and not clock_said(item[key], text):
                item[key] = None
        if not END_EVIDENCE.search(text):
            item["end"] = None
        if item["start"] and item["start"] == item["end"]:
            # "we read until 21:45": an end, not a start; but "a coffee with Pieter around 11" is a start (live
            # chat 4, night 3 December)
            # (said either way: "went to bed for real at 21:30", live chat 32)
            hour = "(?:" + "|".join({str(int(item["start"][:2]) % 12 or 12), str(int(item["start"][:2]))}) + ")"
            # (with its minutes: "until 1" is not the lunch "around 1:30", live chat 11)
            minute = int(item["start"][3:5])
            clock = rf"0?{hour}(?:[:.]{minute:02d}\b)" if minute else rf"0?{hour}\b(?![:.]\d)"
            if re.search(rf"\b(?:at|around|about|from|by)\s+(?:about\s+|around\s+)?{clock}", text, re.I) \
                    and not re.search(rf"\b(?:until|till|til|to)\s+(?:about\s+|around\s+)?{clock}", text, re.I):
                item["end"] = None
            else:
                item["start"] = None
        # ("emails until I left for the pickup at 3": with Qwen's made-up end gone, that 'at 3' ends the emails,
        # live chat 19)
        if item["start"] and not item["end"]:
            until_is_end(item, text)
        if item["duration"] and not duration_said(item, text) and not item.pop("_kept_end", False):
            item["duration"] = None
        # (not "with coffee": Qwen's place for "Lea came by with coffee", live chat 11)
        # (and not only by the activity's own name: 'laundry room' for "the laundry was quick", live chat 22)
        own_name = {root(w) for w in words(item.get("label") or state["events"].get(item.get("event_id"), {})
                                           .get("event_label", ""))}
        # (as a place: after at/in/to..., "at the gym" for the gym)
        # (or a noun said whose activity was named after it: "then the garden all morning" is 'gardening' in the
        # garden, live chat 27; not 'the laundry' for 'doing laundry', the same word)
        label_words = set(words(item.get("label") or state["events"].get(item.get("event_id"), {})
                                .get("event_label", "")))
        as_place = lambda w: root(w) not in own_name or (w not in label_words and re.search(  # noqa: E731
            rf"\bthe\s+{re.escape(w)}\b", text, re.I)) or re.search(  # noqa: E731
            rf"\b(?:at|in|to|on|from|into|inside)\s+(?:the\s+|my\s+|our\s+|a\s+|his\s+|her\s+)?(?:\w+\s+)?{re.escape(w)}",
            text, re.I)
        # (a route is where it went: 'from home to school' is school, live chat 28)
        item["where"] = [re.sub(r"^\s*from\s+.+?\s+to\s+", "", p, flags=re.I) for p in item["where"]]
        item["where"] = [place for place in item["where"]
                         if any(w in said and as_place(w) for w in words(place) if w not in STOPWORDS)
                         and not re.match(r"\s*with\b", place, re.I)
                         and not NOT_PLACES.match(re.sub(r"^\s*(the|my|our|a)\s+", "", place, flags=re.I))
                         # (nor a return: "I was back home by 12" is not where the talk was, live chat 14)
                         and not re.match(r"\s*back\b", place, re.I)
                         # (nor a distance: 'at 5 minutes walk from my home office' for the gym, live chat 47)
                         and not re.search(r"\b\d+\s*(?:minutes?|mins?|km|kilometers?|miles?)\b", place, re.I)]
        # Same for what was done and for company (live test 3 December: "I relaxed for another 30 minutes" got
        # "with Ines" from the lunch before, the training got "assignments" from the work before). Company also
        # with "we/together"; a 'what' word is compared by its first 4 letters (watched / watching).
        heard = {w[:4] for w in said}
        item["what"] = [thing for thing in item["what"]
                        if any(w[:4] in heard for w in words(thing) if w not in STOPWORDS and len(w) > 2)
                        # (not a companion: 'Max' the dog as what, live chat 5)
                        and not re.search(r"(?-i:[A-Z])[a-z]+$", thing.strip())
                        # (not another activity: 'walked to the bakery', 'had a call with a client' as what the
                        # work was, live chat 7)
                        and not re.match(r"(\w+ed|had|ate|went|took|made|did|got|met|ran|drove|rode|saw)\s+\w+\s+\w+",
                                         thing.strip(), re.I)
                        # (nor another known activity with a clock: 'showering at 07:10' as what logging on was, live
                        # chat 41; 'ceremony at 11:00' of a wedding shoot stays)
                        and not (re.search(r"\b\d{1,2}[:.]\d{2}\b", thing) and any(
                            r != item.get("event_id") and names_event((words(thing) or [""])[0], e)
                            for r, e in state["events"].items()))
                        # (nor a doing to someone: 'changed her' as what the waking was, live chat 41)
                        and not re.fullmatch(r"\w+ed\s+(?:her|him|them|it|us)", thing.strip(), re.I)
                        # (nor the doing itself: 'cooked pasta' as what 'cooking pasta' was, live chat 9)
                        # ('scrambled eggs' stays: only when the rest is the activity's own name)
                        and not (re.match(r"(\w+ed|had|ate|made|did|got)\s+\w+$", thing.strip(), re.I)
                                 and words(thing)[-1] in words(item.get("label") or state["events"].get(item.get("event_id"), {}).get("event_label", "")))]
        # (nor the activity's own name: 'work on a bug' as what 'work on a bug' was, live chat 15)
        item["what"] = [t for t in item["what"] if t.strip().lower() != (item.get("label") or "").strip().lower()]
        # (nor the whole clause next to its parts: 'two admissions', 'a patient who fell' and 'busy one, two admissions
        # and a patient who fell', live chat 22)
        item["what"] = [t for t in item["what"] if not any(
            o.strip().lower() != t.strip().lower() and o.strip().lower() in t.lower() for o in item["what"])]
        # (a thing used is not what was made: 'using pasta' for the cooked pasta)
        item["with_what"] = [t for t in item["with_what"] if t.strip().lower() not in
                             {w.strip().lower() for w in item["what"]} and t.strip().lower() not in
                             {w.lower() for w in words(item.get("label") or state["events"].get(item.get("event_id"), {}).get("event_label", ""))}]
        # ("between work and Sam coming home I just played with Lina": Qwen gave Sam as company and Lina as what, live
        # chat 26. A name said right after 'with' is company; one said only inside the 'between' is not.)
        if "label" in item:
            for thing in list(item["what"]):
                if re.fullmatch(r"[A-Z][a-z]+", thing.strip()) and re.search(
                        rf"\bwith\s+(?:my\s+\w+\s+)?{re.escape(thing.strip())}\b", text):
                    item["what"].remove(thing)
                    if thing.strip() not in [person_name(p) for p in item["with_whom"]]:
                        item["with_whom"].append({"mention": thing.strip(), "person": thing.strip()})
            between = re.search(r"\bbetween\b[^.;!?]*?\b(?:I|we)\b", text, re.I)
            if between:
                item["with_whom"] = [p for p in item["with_whom"] if not (
                    person_name(p) and re.search(rf"\b{re.escape(person_name(p))}\b", between.group(0))
                    and not re.search(rf"\b{re.escape(person_name(p))}\b", text[between.end():]))]
        # (a 'we' alone is nobody named: 'we both' saved as a person, live chat 26; see we_company)
        item["with_whom"] = [p for p in item["with_whom"] if not (
            isinstance(p, dict) and set(words(str(p.get("mention", "")))) <= {"we", "both", "us", "of", "the", "two",
                                                                               "all", "together", "three"}
            and not re.search(rf"\b{re.escape(person_name(p))}\b", text, re.I))]
        # (the one person asked about, said as "with her" or "yes": "kitchen, yeah with her", asked "was Inès with
        # you?", live chat 31)
        # (or, said "with her", the one known person named in the message before: "in bed, alone, Inès was already
        # up working")
        asked = state["agenda"].get("goal") or {}
        before = [t["utterance"] for t in state.get("turns", []) if t.get("speaker") == "user"][-2:-1]
        known = {person_name(q).split()[-1] for e in state["events"].values() for q in e.get("with_whom", [])
                 if person_name(q).split()}
        named = [n for n in known if n[:1].isupper() and before and re.search(rf"\b{re.escape(n)}\b", before[0])]
        hinted = lambda p: asked.get("kind") == "fields" and item.get("event_id") == asked.get("event_id") \
            and person_name(p).strip().lower() in (
                [str(asked["hint"]).strip().lower()] if asked.get("hint")
                else [named[0].lower()] if len(named) == 1 and re.search(r"\bwith\s+(?:him|her)\b", text, re.I)
                else []) \
            and re.search(r"\bwith\s+(?:him|her|them)\b|^\W*(?:\w+\W+)?(?:yes|yeah|yep|yup)\b", text, re.I)  # noqa: E731
        if not re.search(r"\b(we|us|our|together|both)\b", text, re.I):
            item["with_whom"] = [p for p in item["with_whom"]
                                 if any(w in said for w in words(str(p.get("mention", ""))) if w not in ("the", "a", "my"))
                                 or ALONE.search(str(p.get("mention", ""))) or hinted(p)]
        # "alone" only when the person said it (live test 3 December: relaxing, studying and the ride home were
        # saved as "alone"; only the gym was told so)
        if item["alone"] and not ALONE.search(text):
            item["alone"] = False
        # "kitchen, alone, my boyfriend Marco had already left for work": Marco is named, but not as company (live
        # chat 7). Told alone, nobody said 'with' or 'we': no companion.
        # (but "Ilse and I took the dog to the vet" is company, live chat 17; so is "no just me ... after the exam I
        # met my friend Selin for lunch", live chat 24)
        if ALONE.search(text) and not re.search(r"\b(with|we|us|together|both|joined|helped|at first|met|meet)\b|\band\s+I\b",
                                                text, re.I):
            # (not a person named in another sentence than the 'alone': "same warehouse, Paco again. then the drive
            # alone", live chat 43)
            sentences = re.split(r"(?<=[.;!?])\s+", text)
            item["with_whom"] = [p for p in item["with_whom"] if ALONE.search(str(p.get("mention", ""))) or (
                person_name(p).strip() and person_name(p).split()[-1][:1].isupper()
                and any(re.search(rf"\b{re.escape(person_name(p).split()[-1])}\b", s) and not ALONE.search(s)
                        for s in sentences))]
        # Two people in one: "with two clients from Rotterdam and my colleague Bas" as mention 'two clients', person
        # 'Bas' (live chat 18). Both said, they are two.
        split = []
        for p in item["with_whom"]:
            name, mention = person_name(p).strip() if isinstance(p, dict) else "", str(p.get("mention", "")) \
                if isinstance(p, dict) else ""
            if name and mention and re.fullmatch(r"[A-Z][a-z]+", name) and name.lower() not in mention.lower() \
                    and re.search(rf"\b{re.escape(name)}\b", text) and mention.lower() in text.lower() \
                    and re.search(rf"\b{re.escape(mention)}\b.*\band\b.*\b{re.escape(name)}\b", text, re.I):
                split += [{"mention": mention, "person": mention}, {"mention": name, "person": name}]
            else:
                split.append(p)
        item["with_whom"] = split
        # A mention that is not in the message, for another person ('our daughter' -> 'Carmen', live chat 8), is a
        # mix-up, also with 'we'
        item["with_whom"] = [p for p in item["with_whom"] if not isinstance(p, dict)
                             or str(p.get("mention", "")).strip().lower() == person_name(p).strip().lower()
                             or all(w in said for w in words(str(p.get("mention", ""))) if w not in STOPWORDS)
                             # ('my wife Ilse' from an earlier message, now told as "Ilse and I", live chat 17)
                             or (re.fullmatch(r"[A-Z][a-z]+", person_name(p).strip()) and re.search(
                                 rf"\b{re.escape(person_name(p).strip())}\b", text)
                                 and person_name(p).strip().lower() in str(p.get("mention", "")).lower())
                             or ALONE.search(str(p.get("mention", "")))]
        # the speaker is not company: "the twins and the person speaking" (live chat 19)
        for p in item["with_whom"]:
            if isinstance(p, dict) and p.get("person"):
                p["person"] = re.sub(r"(\s*,\s*|\s+and\s+)?\bthe (person speaking|speaker|user|narrator)\b", "",
                                     p["person"], flags=re.I).strip()
        # 'we' is not a person (live chat 5: dinner "with the kids, we")
        item["with_whom"] = [p for p in item["with_whom"] if person_name(p).strip() and not re.fullmatch(
            r"(we|us|our|ourselves|together|everyone|both|all of us|me|i|myself)", person_name(p).strip(), re.I)]
        # one person said twice: 'my sister in Bergen' and 'my sister' (live chat 33)
        names = [person_name(p).strip().lower() for p in item["with_whom"]]
        item["with_whom"] = [p for i, p in enumerate(item["with_whom"]) if not any(
            j != i and names[i] and names[i] != other and re.search(rf"(?:^|\s){re.escape(names[i])}(?:\s|$)", other)
            for j, other in enumerate(names))]
        # "on my own" is not a person (live test 3 December: saved as 'In my own' and then asked
        # "Was In your own there too?" for every later activity)
        if any(ALONE.search(person_name(p)) for p in item.get("with_whom") or []):
            item["with_whom"] = [p for p in item["with_whom"] if not ALONE.search(person_name(p))]
            item["alone"] = True
    # "Class was until 12 and then I had lunch with my friend Ines": Ines belongs to the activity told just before
    # her, not to every activity of the message (live chat 3 December: class got Ines too)
    def place(item):
        label = item.get("label") or state["events"].get(item.get("event_id"), {}).get("event_label", "")
        desc = item.get("description") or state["events"].get(item.get("event_id"), {}).get("description", "")
        return mentioned_at({"label": label, "description": desc}, text)
    items = [i for i in reading["new_activities"] + reading["updates"] if place(i) < len(text)]
    # "around 7:10, like 10 minutes. Then breakfast with Ana from 7:30 to 8" (asked about the shower): Ana went to
    # the shower too (live chat 4, night 3 December). A person named after another activity of the message is not
    # given to an activity the message does not name.
    goal = state["agenda"].get("goal") or {}
    head_end = re.search(r"[.;!?]\s", text)
    for item in reading["updates"]:
        if place(item) < len(text) or not item["with_whom"]:
            continue
        # (not the answer to "was anyone with you?" in its first sentence: "yes at the stall with Jonas. at home I
        # napped ...", asked about the packing up, live chat 11: 'the stall' looked like another activity)
        if goal.get("kind") == "fields" and goal.get("event_id") == item["event_id"] \
                and "with_whom" in goal.get("fields", []) and head_end:
            continue
        # (other activities of the message: new ones, and known ones it names, such as the breakfast here)
        # (not one named only to compare: "same hall as the rehearsal, the whole orchestra ...", live chat 40)
        # (nor one named only by this activity's own place: "At the university, with Peter and Max", asked about the
        # group project, gave Peter and Max to 'cycling to the university', simulated spoken test 8 December)
        own_place = {w[:4] for p in item.get("where") or [] for w in words(p) if len(w) > 3}
        # (nor by this activity's own food: "about half an hour, the pasta, with Tom", asked about dinner, gave Tom
        # to the known 'cooking pasta', simple live test as Sara, 8 December)
        own_place |= {w[:4] for t in item.get("what") or [] for w in words(t) if len(w) > 3}
        others = [place(other) for other in items] + [
            spot for spot in (mentioned_at({"label": e["event_label"], "description": ""}, text)
                              for ref, e in state["events"].items() if ref != item["event_id"])
            if not re.search(r"\b(?:as|like|than)\s+(?:the\s+|my\s+|our\s+|at\s+the\s+)?$", text[:spot], re.I)
            and not (spot < len(text) and (words(text[spot:]) or [""])[0][:4] in own_place)]
        item["with_whom"] = [p for p in item["with_whom"]
                             if not any(spot < max(text.lower().find(w) for w in words(person_name(p)) or [""])
                                        for spot in others)]
    # "We watched a series until 23:00, then I read in bed": the 'we' is the series', not the reading's (live chat
    # 3 December). A companion not named in the message stays only on activities told in a clause with we/together.
    cuts = [0] + [m.end() for m in CLAUSE_CUT.finditer(text)] + [len(text) + 1]
    clause_of = lambda pos: next(i for i in range(len(cuts) - 1) if cuts[i] <= pos < cuts[i + 1])  # noqa: E731
    together = {clause_of(m.start()) for m in re.finditer(r"\b(we|us|together|both)\b", text, re.I)}
    # ("we brushed our teeth and chatted a bit": a doing after 'and' with no subject of its own is the same 'we',
    # live chat 14). Only when nobody is named: with names, who was there is read from them (live chat 9).
    names_said = re.search(r"(?<![.!?]\s)(?<!^)\b(?-i:[A-Z][a-z]+)\b", text)
    for i in sorted(together) if not names_said else []:
        while i + 1 < len(cuts) - 1 and re.search(r"\band\s*$", text[:cuts[i + 1]], re.I) \
                and re.match(r"\s*(?:then\s+|also\s+)?(?:\w+ed|ate|went|had|made|did|got|read|saw|ran|took)\b",
                             text[cuts[i + 1]:], re.I):
            i += 1
            together.add(i)
    if len(items) > 1 and together:
        for item in items:
            if clause_of(place(item)) in together:
                continue
            item["with_whom"] = [p for p in item["with_whom"]
                                 if any(w in set(words(text)) for w in words(str(p.get("mention", "")))
                                        if w not in ("the", "a", "my"))]
    if len(items) > 1:
        for person in {str(p.get("mention")) for i in items for p in i["with_whom"]}:
            spot = text.lower().find(person.lower().split()[-1]) if person.split() else -1
            holders = [i for i in items if any(str(p.get("mention")) == person for p in i["with_whom"])]
            if spot < 0 or len(holders) < 2:
                continue
            owner = max((i for i in items if place(i) <= spot), key=place, default=None)
            # ("Lea and I cooked a curry": named as a subject with I, she belongs to the doing that follows, live
            # chat 11: she was given to the nap before)
            if re.match(r"\s+and\s+I\b", text[spot + len(person.split()[-1]):] if person.split() else ""):
                owner = min((i for i in items if place(i) > spot), key=place, default=owner)
            for item in holders:
                # ("dinner with Laura at 20:00 and we watched a movie": the movie keeps Laura, live chat 4)
                if owner is not None and item is not owner and clause_of(place(item)) not in together:
                    item["with_whom"] = [p for p in item["with_whom"] if str(p.get("mention")) != person]
    # "I studied at home, and from 3 to 4:30 I went to the gym, alone": alone belongs to the activity told just
    # before it, not to every activity of the message
    told = [a for a in reading["new_activities"] if a["alone"] and mentioned_at(a, text) < len(text)]
    if len(told) > 1:
        spots = [m.start() for m in ALONE.finditer(text)]
        owners = {id(max((a for a in told if mentioned_at(a, text) <= spot), key=lambda a: mentioned_at(a, text),
                         default=told[0])) for spot in spots}
        for activity in told:
            if id(activity) not in owners:
                activity["alone"] = False
    reading["updates"] = [u for u in reading["updates"] if u["event_id"] in state["events"]]
    # "17:20" in answer to "what time did you start cooking?" was given to three activities.
    # One clock time belongs to one activity: the one asked about, otherwise the first.
    focus = (state["agenda"].get("goal") or {}).get("event_id")
    items = reading["updates"] + reading["new_activities"]
    for clock in {i["start"] for i in items if i["start"]}:
        same = [i for i in items if i["start"] == clock]
        if len(same) > 1 and len(re.findall(r"\d{1,2}[:.]\d{2}|\b\d{1,2}\s*(?:am|pm)\b", text, re.I)) < len(same):
            where = text.find(clock.lstrip("0")) if clock.lstrip("0") in text else text.find(clock)
            if where < 0:
                # "at 5" for 17:00 (live test 3 December: the gym's "at 5" went to the studying before it)
                hour = int(clock[:2]) % 12 or 12
                spoken = re.search(rf"\b(?:at|around|about|by|from)\s+{hour}\b", text, re.I)
                where = spoken.start() if spoken else -1
            # (the activity of the clause of the time first: "a coffee with Pieter around 11 and worked on the
            # report" -- 11 is the coffee's, although 'worked' is nearer; live chat 4, night 3 December)
            nearest = min((i for i in same if "label" in i), default=same[0],
                          key=lambda i: (where < 0 or clause_of(mentioned_at(i, text)) != clause_of(where),
                                         abs(mentioned_at(i, text) - where) if where >= 0 else 0))
            # (`focus and`: with no activity in focus, new activities have no event_id either and the first
            # one was always kept)
            # (not when a new activity sharing it is told before the time: "and I called work around 10:15", asked
            # about the tea, live chat 12)
            told_first = where >= 0 and any("label" in j and mentioned_at(j, text) < where for j in same)
            keep = next((i for i in same if focus and i.get("event_id") == focus and not told_first), nearest)
            # ("8:15, I skipped breakfast and ran to catch the bus", asked when they woke up: the waking's, live
            # chat 13)
            opening = re.match(r"\W*(?:at\s+|around\s+|about\s+)?\d", text, re.I)
            if (state["agenda"].get("goal") or {}).get("kind") == "wake" and opening:
                keep = next((i for i in same if WAKE.search(i.get("label", ""))), keep)
            for item in same:
                if item is not keep:
                    # The same duration goes with the time ('from 10 to 12' gave the bike ride 120 minutes)
                    if item["duration"] == keep["duration"]:
                        item["duration"] = None
                    item.update(start=None, end=None, time_words=None)
    # "Gym from 11:00 to 12:30": the LLM created the gym and also gave those times to the bike ride
    # before it. Times given to a new activity of this message are not copied to another one.
    # ... except for the activity we asked about: the answer is its own, and the new activity told after it loses
    # them ("It started at 9:20 and lasted 20 minutes. After that I biked to Uni", asked about breakfast: the times
    # went to the bike ride and breakfast stayed without a time, live test 3 December)
    asked = {(u["start"], u["duration"]) for u in reading["updates"]
             if focus and u["event_id"] == focus and (u["start"] or u["duration"])}
    def clock_at(clock):
        """Where the clock is said in the message (len(text) when not found)."""
        minutes = to_minutes(clock)
        if minutes is None:
            return len(text)
        hour, minute = (minutes // 60) % 12 or 12, minutes % 60
        found = re.search(rf"\b0?{hour}[:.]{minute:02d}\b" if minute else rf"\b0?{hour}\b(?![:.]\d)", text)
        return found.start() if found else len(text)
    for activity in reading["new_activities"]:
        # (not a time said after the new activity: "just after the temperature, and I called work around 10:15",
        # asked about the tea: 10:15 is the call's, live chat 12)
        if (activity["start"], activity["duration"]) in asked \
                and not (activity["start"] and clock_at(activity["start"]) > mentioned_at(activity, text)):
            activity.update(start=None, end=None, duration=None, time_words=None)
        elif (activity["start"], activity["duration"]) in asked:
            for update in reading["updates"]:
                if update["event_id"] == focus and update["start"] == activity["start"]:
                    update.update(start=None, time_words=None)
    # (the activity asked about told again by another name: 'drinking coffee' 5 minutes next to the update of the
    # 'grabbing a coffee' asked about, "coffee was like 5 min", live chat 24: the focus keeps it)
    own = {root(w) for w in words(state["events"][focus]["event_label"]) if len(w) > 3 and w not in STOPWORDS
           and w not in LIGHT_VERBS} if focus in state["events"] else set()
    told = next((u for u in reading["updates"] if u["event_id"] == focus and (u["start"] or u["duration"])), None)
    for activity in list(reading["new_activities"]):
        same_name = own & {root(w) for w in words(activity["label"]) if len(w) > 3}
        if told and activity["start"] in (None, told["start"]) and activity["duration"] == told["duration"] and same_name:
            reading["new_activities"].remove(activity)
        # (or by its end read as a start: 'working' at 10:15 for "worked till about 10.15", the end of the work
        # asked about, live chat 26)
        elif any(u["event_id"] == focus and u.get("end") == activity["start"] for u in reading["updates"]) \
                and activity["start"] and not activity["duration"] and not activity["end"] and same_name:
            reading["new_activities"].remove(activity)
    new_times = {(a["start"], a["duration"]) for a in reading["new_activities"] if a["start"] or a["duration"]}
    for update in reading["updates"]:
        if (update["start"], update["duration"]) in new_times:
            update.update(start=None, end=None, duration=None, time_words=None)
        # A trip does not start when the activity it leads to starts ("Gym from 11:00 to 12:30" gave 'biking to gym'
        # 11:00 too)
        elif update["start"] and state["events"].get(update["event_id"], {}).get("event_type") == "travel" and \
                update["start"] in {a["start"] for a in reading["new_activities"]}:
            update.update(start=None, end=None, duration=None, time_words=None)
    return reading


GLUED = re.compile(r"\b(pick|drop|check|sign|log|clean|wake)-?(up|off|in|out)\b", re.I)


def unglue(label):
    """'pickup' / 'drop-off' -> 'pick up' / 'drop off', and 'dropping' -> 'drop': so 'the pickup' is the known
    'pick up' and 'drop-off' the known 'dropping off' (live chat 19)."""
    label = GLUED.sub(r"\1 \2", label.replace("_", " "))
    label = re.sub(r"\bwoke\b", "wak", label, flags=re.I)        # ('woke up' / 'waking up', live chat 20)
    return re.sub(r"\b(pick|drop|check|sign|log|clean|wak)(?:p?ing|p?ed|e)\b", r"\1", label, flags=re.I)


def same_label(a, b):
    """Two labels for the same thing: half of their words in common ('cooking' / 'cooking dinner',
    'working on slides' / 'work on slides')."""
    a, b = unglue(a), unglue(b)
    mine = {w.rstrip("s") for w in words(a.replace("_", " ")) if w not in STOPWORDS}
    theirs = {w.rstrip("s") for w in words(b.replace("_", " ")) if w not in STOPWORDS}
    stems = lambda ws: {undouble(w[:-3]) if w.endswith("ing") and len(w) > 5 else w for w in ws}  # noqa: E731
    mine, theirs = stems(mine), stems(theirs)
    return bool(mine and theirs) and len(mine & theirs) / len(mine | theirs) >= 0.5


# (also "then two more classes till 12:30", live chat 38: dropped as the classes told before)
AGAIN = re.compile(r"\b(again|second|another|twice|once more|(?:two|three|four|a few|\d)\s+more)\b", re.I)


def not_again(text):
    """The message without an 'again' about the company or the place: "I was with my dog Bobbie again" (bench r9),
    "at the dining table again, alone" (live chat 19) say nothing about doing an activity a second time."""
    text = re.sub(r"\bwith\b[^.,;!?]*?\bagain\b", "", text, flags=re.I)
    return re.sub(r"\b(?:at|in)\s+(?:the|my|our)\s+[a-z]+(?:\s+[a-z]+)?\s+again\b", "", text, flags=re.I)


def event_part(state, event):
    """Part of the day of a saved activity: from its start, else from the end of the activity before it."""
    span = interval(event)
    if span:
        return part_of_day(span[0])
    before = state["events"].get(event.get("after") or "")
    if before and before.get("end_known"):
        return part_of_day(to_minutes(before["end_known"]))     # "studied until 18:00"
    before_span = interval(before) if before else None
    if before_span:
        return part_of_day(before_span[1])
    return event.get("part")


def another_time(state, activity, text):
    """Is this activity with the name of a known one a SECOND time of it? Martín, 3 December: "relaxing" in the
    morning 9:30-9:45 and again 18:00-19:00 are two activities and must never be mixed.
    Yes when: the person says again/another/second; or its start is away from every known one with that name
    (more than 15 minutes outside its time); or, without a time, the person names another part of the day."""
    same = [e for e in state["events"].values() if same_activity(activity["label"], e["event_label"])]
    if not same:
        return True
    # "I was with my dog Bobbie again" answers "were you with Bobbie again?": that 'again' is about the company
    # (bench r9: a second dog walk was created)
    if AGAIN.search(not_again(text)):
        return True
    start = to_minutes(activity.get("start"))
    if start is not None:
        for event in same:
            span = interval(event)
            if not span:
                return False      # a known one without a time: this may be its time
            high = (span[1] if event["how_long"] else span[0]) + 15
            if span[0] - 15 <= start <= high or span[0] - 15 <= start + 24 * 60 <= high:
                return False
        return True
    named = set(re.findall(r"\b(morning|afternoon|evening|night|tonight)\b", text.lower()))
    named = {"night" if p == "tonight" else p for p in named}
    known = {event_part(state, e) for e in same}
    return bool(named) and not (named & known)


def already_known(state, activity, text=""):
    """Is this listed activity one we already have? Same name (`same_activity`: 'dinner' is not known because
    'cooking dinner' is) and not a second time of it (`another_time`: relaxing at 18:00 is not the relaxing at 9:30)."""
    return any(same_activity(activity["label"], event["event_label"]) for event in state["events"].values()) \
        and not another_time(state, activity, text)


def same_activity(a, b):
    """Stricter than same_label: also the first word must match ('cooking dinner' is not 'dinner')."""
    def first(label):
        word = next((w.rstrip("s") for w in words(unglue(label)) if w not in STOPWORDS), "")
        # ('napping' -> 'nap': undoubled, live chat 22)
        return undouble(word[:-3]) if word.endswith("ing") and len(word) > 5 else word   # 'working' -> 'work'
    return same_label(a, b) and first(a)[:5] == first(b)[:5]


LIGHT_VERBS = {"taking", "take", "doing", "do", "having", "have", "going", "go", "getting", "get", "making", "giving",
               "enjoying", "attending", "spending", "my", "his", "her", "our", "their"}


def to_place(label):
    """Where a label says it goes: 'cycling to school' -> 'school'."""
    match = re.search(r"\bto\s+(?:the\s+|my\s+|our\s+)?([a-z]+)\b", label, re.I)
    return match.group(1).lower() if match else None


def contained_label(a, b):
    """One label is the other with more words: 'reading' / 'reading a thriller novel', 'meeting' / 'meeting my
    granddaughter Noor', 'discharge' / 'discharging a patient', 'running' / 'going running' (bench r9: each saved
    twice at the same time). Light verbs (going, doing, giving...) do not count."""
    def stems(label):
        out = set()
        for w in words(unglue(label)):
            if w in STOPWORDS or w in LIGHT_VERBS:
                continue
            w = w.rstrip("s")
            w = undouble(w[:-3]) if w.endswith("ing") and len(w) > 5 else w
            out.add(w.rstrip("e"))
        return out
    mine, theirs = stems(a), stems(b)
    return bool(mine and theirs) and (mine <= theirs or theirs <= mine)


def duplicate_of(state, activity):
    """A known activity with a similar label at the same time is the same activity told again
    (bench r4: 'doing the dishes 19:00-19:20' twice, 'going to bed 22:05' three times, 'cooking pasta' at 18:15
    twice). A similar label at another time is a new activity (a second shower, a second coffee)."""
    start = to_minutes(activity.get("start"))
    if start is None:
        return None
    for ref, event in state["events"].items():
        span = interval(event)
        if not span or not (same_activity(activity["label"], event["event_label"])
                            or contained_label(activity["label"], event["event_label"])):
            continue
        # (the gym is not the ride to the gym)
        if (event.get("event_type") == "travel") != (activity.get("type", event.get("event_type")) == "travel"):
            continue
        low, high = span[0] - 15, (span[1] if event["how_long"] else span[0]) + 15
        if low <= start <= high or low <= start + 24 * 60 <= high:
            return ref
    return None


MAIN_MEAL = re.compile(r"^(breakfast|brunch|lunch|dinner|supper)$", re.I)
MEAL_HOURS = {"breakfast": (0, 11 * 60 + 30), "brunch": (9 * 60, 14 * 60), "lunch": (11 * 60, 16 * 60),
              "dinner": (16 * 60, 24 * 60), "supper": (16 * 60, 24 * 60)}


def about_when(state, ref, depth=0):
    """Minutes the event starts, or roughly (the end of the timed event it follows) when untold."""
    event = state["events"][ref]
    span = interval(event)
    if span:
        return span[0]
    if event.get("after") in state["events"] and depth < 20:
        before = about_when(state, event["after"], depth + 1)
        known = interval(state["events"][event["after"]])
        return known[1] if known else before
    # (or the start of the timed event it leads to: "around 7:40" for the ride to the training at 20:00 is 19:40,
    # photo test 7 December)
    leads_to = [interval(e)[0] for e in state["events"].values() if e.get("after") == ref and interval(e)]
    return min(leads_to) if leads_to and event["event_type"] == "travel" else None


def meal_named(state, reading, text):
    """'had coffee and toast' and then 'breakfast until 7:40': the meal told earlier without its name is that
    breakfast (live chat 6, 4 December: a second event 'breakfast' was saved at 19:00-19:40). A new activity named
    after a main meal is the known meal of that time of day that has no meal name and no end yet."""
    if AGAIN.search(text):
        return
    for activity in list(reading["new_activities"]):
        name = MAIN_MEAL.match(activity["label"].strip())
        if not name:
            continue
        meal = name.group(1).lower()
        low, high = MEAL_HOURS[meal]
        if any(re.search(rf"\b{meal}\b", e["event_label"], re.I) for e in state["events"].values()):
            continue
        # (cooking it is not eating it: "I cooked dinner with Tom", then "We had dinner with Tom and Lucia" turned the
        # cooking into the dinner, Martín's spoken test 8 December)
        known = [ref for ref, e in state["events"].items() if e["event_type"] == "meal"
                 and not re.search(r"\b(?:cook|prepar|mak|bak|grill)", e["event_label"], re.I)
                 and not MEAL_WORD.search(e["event_label"]) and not e["how_long"] and not e.get("end_known")
                 and about_when(state, ref) is not None and low <= about_when(state, ref) < high]
        if len(known) != 1:
            continue
        event = state["events"][known[0]]
        if event["event_label"] not in event["what"] and len(event["event_label"].split()) <= 4:
            event["what"] = list(dict.fromkeys([*event["what"], *[w for w in re.split(r"\s+and\s+|,\s*", event["event_label"]) if w]]))
        event["event_label"], event["refer_as"] = meal, f"your {meal}"
        for key in ("start", "end"):
            if activity[key] and not exact_clock_said(activity[key], text):
                activity[key] = None
        # (only a duration said after the meal is its own: "10 minutes, and then breakfast until 7:40")
        if activity["duration"] and not duration_said(activity, text[max(0, text.lower().find(meal)):]):
            activity["duration"] = None
        reading["new_activities"].remove(activity)
        reading["updates"].append({"event_id": known[0], **activity, "correction": False})


def drop_references(state, reading, text):
    """'After cycling to the hospital, I had a shift handover from 07:00 to 07:30': the known activity named after
    'after/since' only says where the story goes on. Qwen gave it again as a new activity with the handover's times
    (bench r9, Daan: 'cycling to the hospital 07:00-07:30' and 'cycling home 17:00-17:45' saved twice)."""
    for activity in list(reading["new_activities"]):
        known = [e for e in state["events"].values()
                 if same_label(activity["label"], e["event_label"]) or contained_label(activity["label"], e["event_label"])]
        content = [w for w in words(activity["label"]) if w not in STOPWORDS and w not in LIGHT_VERBS]
        # (or by its thing: 'telling a story' for the known 'reading a story', named "before the story", live chat 19)
        thing = content[-1] if len(content) >= 2 else None
        if not known and thing and re.search(rf"\b(?:after|before|since)\s+(?:the|my|our)\s+{re.escape(thing)}\b",
                                             text, re.I):
            known = [e for e in state["events"].values() if thing in words(e["event_label"])]
            content = [thing] if known else content
        # (or of the same kind: 'receiving a call' for the known 'talking on the phone' with mum, named "before mum
        # called", live chat 24)
        if not known:
            known = [e for e in state["events"].values() if same_kind_told(
                activity, {"label": e["event_label"], "with_whom": e["with_whom"], "description": ""}, "")]
        if not known:
            continue
        if not content:
            continue
        # (any word of the name: 'morning rounds' is named "after the rounds", live chat 10)
        for word in content:
            stem = word[:-3] if word.endswith("ing") and len(word) > 5 else word.rstrip("s")
            # (also "between that and bed" for the known going to bed, live chat 13)
            pattern = (rf"\b(after|since|before|between\s+(?:the\s+|my\s+)?\w+\s+and|between)\s+(the\s+|my\s+|a\s+|our\s+)?(\w+\s+)?"
                       rf"{re.escape(stem[:5])}\w*")
            # (an 'again' of that name only: not "after dinner I called Rui again", live chat 43)
            again = any(AGAIN.search(text[m.end():m.end() + 12])
                        for m in re.finditer(rf"\b{re.escape(stem[:5])}\w*", text, re.I))
            references = list(re.finditer(pattern, text, re.I)) if not again else []
            reference = references[-1] if references else None
            # Only when the message names it just there (not "after lunch I cycled home, then cycled home again");
            # named only as references it is fine: "between the walk and the pickup ... after pickup" (live chat 19)
            mentions = len(re.findall(rf"\b{re.escape(stem[:5])}", text, re.I))
            if reference and mentions - len(references) == 0:
                break
        else:
            continue
        # "after the rounds I gave medication until 11": what is told right after the reference is what Qwen meant
        # (live chat 10: the medication was lost and the rounds got its 11:00)
        told = re.match(r"\s*,?\s*(?:i|we)\s+([a-z]+)\s+([a-z]+(?:\s+(?!until|till|for|from|at|and|then|with)[a-z]+)?)",
                        text[reference.end():], re.I)
        verb = told.group(1).lower() if told else ""
        doing = {past: ing for ing, past in PAST_FORMS.items()}.get(verb) or (
            verb[:-2] + "ing" if verb.endswith("ed") and len(verb) > 4 and not verb.endswith("ted") else None)
        # (what is told there may be a new activity of its own, named a few words on: "after practicing I had a late
        # lunch" has 'lunch', live chat 16)
        reach = (told.end() if told else 0) + (12 if told and re.match(r"(a|an|the|some)\s", told.group(2), re.I) else 0)
        named = told.group(2).lower() if told else ""
        # ("we had a light dinner together": not 'having a light', live chat 40)
        more = re.match(r"\s+(?!until|till|for|from|at|and|then|with|in|on|together\b)([a-z]+)",
                        text[reference.end() + told.end():], re.I) if told and re.fullmatch(
            r"(?:a|an|the|some)\s+[a-z]+", named) else None
        named = f"{named} {more.group(1).lower()}" if more else named
        if doing and not any(reference.end() < mentioned_at(a, text) < reference.end() + reach
                             for a in reading["new_activities"] if a is not activity):
            activity.update(label=f"{doing} {named}", refer_as=f"{doing} {named}",
                            description=told.group(0).strip(), where=[], what=[],
                            # ("after the rehearsal we had a light dinner together", Sem read for it, live chat 40)
                            with_whom=activity["with_whom"] if re.match(r"\s*,?\s*we\b", told.group(0), re.I)
                            else [],
                            importance="major",
                            follows=next((r for r, e in reversed(list(state["events"].items())) if e is known[-1]),
                                         None))
            if activity["start"] and not clock_said(activity["start"], text[reference.end():]):
                activity["start"] = None
            # ("between swimming and dinner we biked home": it follows the swimming, not the dinner, live chat 19)
            first = re.match(r"between\s+(?:the\s+|my\s+)?(\w+)\s+and\b", reference.group(1), re.I)
            since = [r for r, e in state["events"].items()
                     if first and contained_label(first.group(1), e["event_label"])] if first else []
            if len(since) == 1:
                activity["follows"] = since[0]
            # (no longer the meal it was read as: "between swimming and dinner we biked home" turned 'dinner' into
            # 'biking home', then back into 'dinner' as a meal, live chat 19)
            if activity["type"] == "meal" and not MEAL_NAMES.search(activity["label"]):
                activity["type"] = "travel" if re.match(r"(biking|cycling|walking|driving|riding|going|running)\s+"
                                                        r"(home|to|back)\b", activity["label"], re.I) else "other"
        else:
            reading["new_activities"].remove(activity)


def the_known(state, reading, text):
    """'Then the report until 12:30' after 'worked on the budget report until lunch' (live chat 4, night 3
    December): Qwen made a new 'report writing'. 'the <word>' naming a recent known activity that is still open
    is that activity: its new details become an update."""
    recent = chronological(state)[-4:]
    # (the activity asked about first: asked about the admission, "only the patient and her daughter" went to the
    # paperwork with 'patient records' told after it, live test as Daan, 8 December)
    asked = (state["agenda"].get("goal") or {}).get("event_id")
    order = [r for r in recent if r != asked] + [asked] if asked in recent else recent
    for activity in list(reading["new_activities"]):
        if activity.get("made_for"):
            continue    # ("to make the pasta" is not the dinner with pasta, see meal_made_and_eaten)
        # (an 'again' of its own sentence: not "same warehouse, Paco again. then the drive alone", live chat 43)
        spot = min(mentioned_at(activity, text), len(text))
        sentence = re.split(r"[.;!?]\s", text[:spot])[-1] + re.split(r"[.;!?](?:\s|$)", text[spot:])[0]
        if AGAIN.search(sentence) or (spot >= len(text) and AGAIN.search(text)):
            continue
        content = {w[:5] for w in words(activity["label"]) if len(w) > 3 and w not in LIGHT_VERBS}
        # (also by its root and after his/her/our: "then I gave Lucas his bath" is the known 'bathing', live chat 10)
        roots = {root(w) for w in words(activity["label"]) if len(w) > 3 and w not in LIGHT_VERBS}
        for match in re.finditer(r"\b(?:the|that|my|his|her|our|their)\s+(\w+)", text, re.I):
            stem = match.group(1).lower()[:5]
            if stem not in content and root(match.group(1)) not in roots:
                continue

            # (or by its company, named with it: "then the chat with Mr. Vos" is the known 'talking' with "my old
            # teacher Mr. Vos", live chat 14; also when its length is known)
            def same_company(ref, match=match):
                names = [person_name(p).lower() for p in activity["with_whom"] if person_name(p)]
                # (not one told with its own clock: "at 11:25 Jeroen called ... Gerda and I were on the phone with
                # him" went to the breakfast with Gerda, live test as Henk, 8 December)
                if activity["start"] and interval(state["events"][ref]) \
                        and to_minutes(activity["start"]) != interval(state["events"][ref])[0]:
                    return False
                return bool(re.match(r"\s+with\b", text[match.end():], re.I)) and any(
                    name in str(known).lower() for name in names for known in state["events"][ref]["with_whom"])
            # (also by what it was: "the show" is the 'watching tv' of "two episodes of a show", live chat 7)
            # (a trip's place is not what it was: "my basketball training" is not the known 'biking to the
            # basketball court', live test 6 December)
            def label_of(ref):
                label = state["events"][ref]["event_label"]
                if state["events"][ref]["event_type"] == "travel" and activity.get("type") != "travel":
                    label = re.split(r"\s+(?:to|towards|into)\s+", label)[0]
                return label
            ref = next((r for r in reversed(order)
                        if (stem in {w[:5] for w in words(label_of(r) + " "
                                                          + " ".join(state["events"][r]["what"])) if len(w) > 3}
                            or root(match.group(1)) in {root(w) for w in words(label_of(r)) if len(w) > 3}
                            or same_company(r))
                        # (or one told again only for its details, no time: "then the drive alone", live chat 43)
                        and (not state["events"][r]["how_long"] or same_company(r)
                             or (not (activity["start"] or activity["end"] or activity["duration"])
                                 and r in (recent[-1], asked) and (activity["alone"] or activity["with_whom"])))
                        and not (state["events"][r].get("end_known") and activity["end"])), None)
            if ref is None:
                continue
            event = state["events"][ref]
            reading["new_activities"].remove(activity)
            reading["updates"].append({
                "event_id": ref, "correction": False,
                "start": None if event["start"] else activity["start"], "end": activity["end"],
                "duration": activity["duration"] if not activity["end"] and not event["how_long"] else None,
                "time_words": activity["time_words"], "approximate": activity["approximate"],
                "where": activity["where"], "what": activity["what"], "with_what": activity["with_what"],
                "with_whom": activity["with_whom"], "alone": activity["alone"]})
            break


# (a name with a hyphen: "the stand-up was 15 minutes", live chat 15)
KNOWN_TOOK = re.compile(r"(?:\b(?:the|that|my)\s+|(?:^|[.;!?]\s*|\band\s+))(?!(?:the|that|my|it|this)\b)(\w+(?:-\w+)?)((?:\s+\w+){0,4}?)\s+"
                        # (also without a verb: "the story about 20 minutes", live chat 19)
                        # (and "lunch maybe 15 min", live chat 42)
                        r"(?:(?:was|took|lasted|is|takes)\s+|(?=(?:about|around|maybe|roughly)\s+\d))"
                        r"(?:only\s+|just\s+|actually\s+|really\s+|also\s+|the same\s+)?(?:about\s+|around\s+|"
                        # (a spoken number: "the walk back is also twenty minutes", live chat 49)
                        r"like\s+|maybe\s+)?((?:\d+|five|ten|fifteen|twenty|thirty|forty|forty-five)\s*"
                        r"(?:minutes?|mins?|hours?)|half an hour|an hour(?: and a half)?)", re.I)


BARE_KNOWN_LENGTH = re.compile(r"(?:^|[.;!?,]\s*)(?:the|my|our)\s+(\w+)\s+(?:was\s+|took\s+)?(?:about\s+|around\s+|maybe\s+|"
                               r"like\s+|roughly\s+)?(\d{1,3})\s*(?=[.;!?,]|$)", re.I)
# (without 'the', with a verb: "sandwich took like 15", live chat 46)
BARE_TOOK_LENGTH = re.compile(r"(?:^|[.;!?,]\s*)(\w+)\s+(?:was|took)\s+(?:about\s+|around\s+|maybe\s+|like\s+|roughly\s+)"
                              r"(\d{1,3})\s*(?=[.;!?,]|$)", re.I)
# "the groceries were right after the vet, maybe 40 minutes" (live chat 17)
LENGTH_LATER = re.compile(r"(?:^|[.;!?]\s*)(?:the|my|our)\s+(\w+)\s+(?:was|were)\s+[^.;!?,]{0,40},\s*(?:about\s+|around\s+|"
                          r"like\s+|maybe\s+|roughly\s+)?(\d+\s*(?:minutes?|mins?|hours?)|half an hour|an hour)\b", re.I)
# "oh and dinner wasn't that long, 45 minutes" (live chat 20)
WASNT_LONG = re.compile(r"\b(?:the\s+|my\s+|our\s+)?(\w+)\s+(?:wasn'?t|wasn’t|was\s+not|didn'?t\s+take)\s+(?:that|so|very)\s+"
                        r"long\b,?\s*(?:only\s+|just\s+|about\s+|around\s+|like\s+|maybe\s+|more\s+like\s+)?"
                        r"(\d+\s*(?:minutes?|mins?|hours?)|half an hour|an hour)\b", re.I)
LENGTH_NAMED = re.compile(r"\b(?:a|an)\s+((?:\d+|half an?|an?)[\s-]*(?:minutes?|mins?|hours?))[\s-]+(?:long\s+)?(\w+)"
                          # (also without 'a': "ten minutes shower and ten minutes coffee", live chat 49)
                          r"|(?:^|[,.;]\s*|\band\s+)((?:\d+|ten|five|fifteen|twenty|thirty|forty|forty-five)\s+minutes?)\s+"
                          r"(?!later\b|after\b|before\b|ago\b|of\b|to\b|by\b|from\b|walk\b|drive\b|ride\b)(\w+)",
                          re.I)


def root(word):
    """'biking'/'bike' -> 'bik', 'walked'/'walk' -> 'walk': a rough stem to compare words of a label."""
    word = word.lower()
    for end in ("ing", "ed", "e", "s"):
        if word.endswith(end) and len(word) - len(end) >= 3:
            return undouble(word[:-len(end)]) if end in ("ing", "ed") else word[:-len(end)]
    return word


def undouble(stem):
    """'runn' (running) -> 'run', 'swimm' -> 'swim', 'shopp' -> 'shop' ("straight after the run" is the known
    'running', live chat 21); not 'fall'/'pass'/'buzz', whose double letter is their own."""
    return stem[:-1] if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] in "bdgmnprt" else stem


# (also "then 20 min walk back", live chat 35: lost)
NEW_TRIP = re.compile(r"\b(?:(?:a|an)\s+|then\s+(?:a\s+)?)(\d+|half an?|an?)[\s-]*(minutes?|mins?|hours?)[\s-]+(walk|ride|"
                      r"bike ride|drive|cycle)\s+(?:to\s+(?:the\s+|my\s+)?([a-z]+)|(back|home))\b", re.I)


# ("scooter to work takes 10", live chat 31: the way told by how long it takes)
TRIP_TAKES = re.compile(r"\b(?:the\s+|my\s+|a\s+)?(walk|ride|bike(?:\s+ride)?|cycle|drive|scooter|bus|train|tram|metro|"
                        r"commute)\s+(?:ride\s+)?to\s+(?:the\s+|my\s+)?([a-z]+)\s+(?:takes|took|is|was)\s+(?:about\s+|like\s+|"
                        r"around\s+|maybe\s+|only\s+|just\s+)?(\d+|half an?|an?)\s*(minutes?|mins?|hours?)?\b", re.I)


def new_trip(state, reading, text):
    """'then a 10 minute walk to the office', after 'walked to the station' was known: Qwen gave the 10 minutes and
    the office to the walk to the station (live chat 15). A trip of a given length to a place that no known or new
    trip goes to is a new trip."""
    for taken in TRIP_TAKES.finditer(text):
        place = taken.group(2).lower()
        trips = [a["label"] for a in reading["new_activities"] if a["type"] == "travel" or TRIP_TO.match(a["label"])] + \
            [e["event_label"] for e in state["events"].values() if e["event_type"] == "travel"]
        if any(place[:4] in {w[:4] for w in words(label)} for label in trips):
            continue
        minutes = minutes_in(f"{taken.group(3)} {taken.group(4) or ('minutes' if taken.group(3).isdigit() else 'hour')}")
        doing = {"walk": "walking", "ride": "riding", "bike": "cycling", "bike ride": "cycling", "cycle": "cycling",
                 "drive": "driving", "scooter": "riding the scooter", "bus": "taking the bus",
                 "train": "taking the train", "tram": "taking the tram", "metro": "taking the metro",
                 "commute": "commuting"}[taken.group(1).lower()]
        label = f"{doing} to {place}" if place in ("work", "school", "uni", "home", "town") else f"{doing} to the {place}"
        trip = {"label": label, "refer_as": label, "type": "travel", "importance": "minor", "description": taken.group(0),
                "start": None, "end": None, "duration": minutes, "time_words": taken.group(0), "approximate": False,
                "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False}
        # (it goes right before the known activity at that place: the prep at the restaurant, for 'work')
        there = [r for r in chronological(state) if state["events"][r]["start"] and (
            any(place[:4] == w[:4] for p in state["events"][r]["where"] for w in words(p))
            or (place == "work" and state["events"][r]["event_type"] == "work"))
            and (state["events"].get(state["events"][r]["after"]) or {}).get("event_type") != "travel"]
        if there:
            trip["precedes"] = there[0]
            if state["events"][there[0]]["after"] in state["events"]:
                trip["follows"] = state["events"][there[0]]["after"]
        reading["new_activities"].append(trip)
    for match in NEW_TRIP.finditer(text):
        place = (match.group(4) or match.group(5)).lower()
        trips = [a["label"] for a in reading["new_activities"] if a["type"] == "travel" or TRIP_TO.match(a["label"])] + \
            [e["event_label"] for e in state["events"].values() if e["event_type"] == "travel"]
        if any(place[:4] in {w[:4] for w in words(label)} for label in trips):
            continue
        minutes = minutes_in(f"{match.group(1)} {match.group(2)}")
        doing = {"walk": "walking", "ride": "riding", "bike ride": "cycling", "drive": "driving",
                 "cycle": "cycling"}[match.group(3).lower()]
        for update in reading["updates"]:
            event = state["events"].get(update["event_id"]) or {}
            if event.get("event_type") == "travel" and update["duration"] == minutes:
                update.update(duration=None, end=None, time_words=None,
                              where=[p for p in update["where"] if place[:4] not in p.lower()])
        label = f"{doing} {place}" if match.group(5) else f"{doing} to the {place}"
        spot = next((i for i, a in enumerate(reading["new_activities"]) if mentioned_at(a, text) > match.start()),
                    len(reading["new_activities"]))
        reading["new_activities"].insert(spot, {
            "label": label, "refer_as": label, "type": "travel", "importance": "minor", "description": match.group(0),
            "start": None, "end": None, "duration": minutes, "time_words": match.group(0), "approximate": False,
            "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False})


LEFT_AT = re.compile(r"\b(?:i\s+|we\s+)?left(?:\s+home|\s+the house)?\s+(?:at|around|about)\s+(\d{1,2})(?:[:.](\d{2}))?"
                     r"\s*(am|pm)?\b(?!\s*(?:min|hour))", re.I)


def left_at(state, reading, text):
    """Asked when the shopping was, "left around 11, the ride is 10 minutes, shopping maybe half an hour" (live chat
    14: Qwen gave the shopping 11:10, which was not said, and the 11 was lost). Leaving at H is the start of the
    known trip without a start, the one just before the activity asked about (or the latest one)."""
    match = LEFT_AT.search(text)
    goal = state["agenda"].get("goal") or {}
    # (a new ride "there", told in this answer, is the one they left for: "I biked there first, that also took 15
    # minutes. So I left home at 16:15", asked about picking up Kuba from school; Qwen typed it a sport at 16:00 and
    # the 16:15 went to the known ride home, live chat 47)
    there = [a for a in reading["new_activities"] if re.match(r"(?:biking|cycling|driving|walking|riding|running)\b",
                                                              a["label"], re.I)
             and re.search(r"\b(?:biked|cycled|drove|walked|rode|ran)\s+(?:over\s+)?there\b", text, re.I)
             and not (a["start"] and exact_clock_said(a["start"], text))]
    if match and len(there) == 1 and int(match.group(1)) < 24:
        focus = state["events"].get(goal.get("event_id"))
        trip = there[0]
        start = clock_in_context(int(match.group(1)), int(match.group(2) or 0), match.group(3),
                                 interval(focus)[0] - 60 if focus and interval(focus) else None) % (24 * 60)
        verb = re.match(r"\w+", trip["label"]).group(0).lower()
        place = focus["where"][0] if focus and focus["where"] else None
        trip.update(type="travel", start=to_clock(start), end=None, time_words=match.group(0),
                    label=f"{verb} to {re.sub(r'^(?:the|my|our)\s+', '', place)}" if place else f"{verb} there",
                    where=[place] if place else [])
        trip["refer_as"] = trip["label"]
        if focus and interval(focus) and trip["duration"] and start + trip["duration"] == interval(focus)[0]:
            trip["precedes"] = goal["event_id"]
        return
    # (a bare 'drive' is the known trip told again: "Left home at 7:30, it's a 40 minute drive", live chat 34)
    if not match or any((a["type"] == "travel" or TRIP_TO.match(a["label"])) and not re.fullmatch(
            r"(?:the\s+)?(?:drive|ride|trip|journey|commute|driving|riding)", a["label"], re.I)
            for a in reading["new_activities"]):
        return
    goal = state["agenda"].get("goal") or {}
    order = chronological(state)
    # (also a start that was only worked out, put right: "oh wait no, i actually left at 12:30 not right after the
    # episode", live chat 35)
    worked_out = lambda e: e.get("start_inferred") and CORRECTION_CUE.search(text)  # noqa: E731
    trips = [r for r in order if state["events"][r]["event_type"] == "travel"
             and (not state["events"][r]["start"] or worked_out(state["events"][r]))]
    if goal.get("event_id") in order:
        trips = [r for r in trips if order.index(r) < order.index(goal["event_id"])] or trips
    if not trips or int(match.group(1)) >= 24:
        return
    ref = trips[-1]
    start = clock_in_context(int(match.group(1)), int(match.group(2) or 0), match.group(3),
                             about_when(state, ref)) % (24 * 60)
    for update in reading["updates"]:
        if update["event_id"] != ref and update["start"] and to_minutes(update["start"]) == start:
            update["start"] = None
    update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
    if update is None:
        update = {"event_id": ref, "correction": False, "start": None, "end": None, "duration": None,
                  "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                  "with_whom": [], "alone": False}
        reading["updates"].append(update)
    update.update(start=f"{start // 60:02d}:{start % 60:02d}", time_words=match.group(0),
                  approximate=bool(re.search(r"\b(around|about)\b", match.group(0), re.I)))
    if state["events"][ref]["start"]:
        update["correction"] = True
        # (what Qwen made of the same trip with that clock is the trip: 'bike ride' 12:30)
        for activity in list(reading["new_activities"]):
            if activity.get("start") == update["start"] and same_activity(activity["label"],
                                                                         state["events"][ref]["event_label"]):
                reading["new_activities"].remove(activity)
                if activity["duration"] and not update["duration"]:
                    update["duration"] = activity["duration"]


LEFT_FOR = re.compile(r"\b(?:i\s+|we\s+)?(?:left|headed\s+(?:out|off))\s+for\s+(?:the\s+|my\s+|our\s+|a\s+)?"
                      r"([a-z]+(?:\s+[a-z]+)?)\s+(?:at|around|about)\s+(?:about\s+|around\s+)?(\d{1,2})(?:[:.](\d{2}))?"
                      r"\s*(am|pm)?\b(?!\s*(?:min|hour))", re.I)


def left_for(state, reading, text):
    """'Then I got ready and left for my night shift at 9:15, it started at 10': no trip was read and the 21:15 was
    lost (live chat 33). Leaving for something at a clock is a trip there that starts then, before it."""
    match = LEFT_FOR.search(text)
    if not match or int(match.group(2)) >= 24 or any(
            a["type"] == "travel" or TRIP_TO.match(a["label"]) for a in reading["new_activities"]):
        return
    ends = [interval(e)[0] + (e["how_long"] or 0) for e in state["events"].values() if interval(e)]
    start = clock_in_context(int(match.group(2)), int(match.group(3) or 0), match.group(4),
                             max(ends) if ends else 12 * 60) % (24 * 60)
    if ends and not match.group(4) and start < max(ends) and start + 12 * 60 < 24 * 60:
        start += 12 * 60
    goal = match.group(1).lower()
    place = re.sub(r"^(night|day|early|late|evening|morning)\s+", "", goal)
    trip = {"label": f"going to {place}", "refer_as": "the way there",
            "type": "travel", "importance": "minor", "description": match.group(0).strip(), "start": to_clock(start),
            "end": None, "duration": None, "time_words": match.group(0).strip(), "approximate": True,
            "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False, "handed_start": True,
            "told_as": "left for"}      # (where it is told: not at the 'shift' of the shift itself)
    there = [a for a in reading["new_activities"] if names_event(goal, {"event_label": a["label"]})]
    if there:
        reading["new_activities"].insert(reading["new_activities"].index(there[0]), trip)
    else:
        reading["new_activities"].append(trip)
    # (what Qwen gave the clock to is not it: the 'getting ready' at 21:15)
    for activity in reading["new_activities"]:
        if activity is not trip and activity.get("start") == trip["start"]:
            activity.update(start=None, end=None if activity.get("end") == trip["start"] else activity.get("end"))


SCREEN_TOOK = re.compile(r"\b(?:one|an?|the|two|three)\s+(episodes?|series|show|film|movie|documentary)\b[,\s]+"
                         r"(?:about\s+|like\s+|maybe\s+|around\s+)?(\d+\s*(?:minutes?|mins?|hours?)|half an hour|"
                         r"an hour(?: and a half)?)([^.;!?]*)", re.I)


def screen_took(state, reading, text):
    """'dinner took half an hour, then one episode, 45 minutes, on the couch with Anne': the known 'watching' of "an
    episode of a series" got nothing, and the couch went to the dinner (live chat 15). What was watched, with its
    length, is the latest known watching; the place and people told right after it are its own."""
    for match in SCREEN_TOOK.finditer(text):
        if any(re.search(rf"\b{match.group(1)[:4]}", a["label"] + " " + " ".join(a["what"]), re.I)
               for a in reading["new_activities"]):
            continue
        known = [r for r in chronological(state) if re.search(r"\bwatch", state["events"][r]["event_label"], re.I)
                 or any(re.search(r"\b(episode|series|show|film|movie|documentary)", t, re.I)
                        for t in state["events"][r]["what"])]
        if not known:
            continue
        ref = known[-1]
        update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
        if update is None:
            update = blank_update(ref)
            reading["updates"].append(update)
        update.update(duration=minutes_in(match.group(2)), end=None, time_words=match.group(0)[:60],
                      correction=bool(state["events"][ref].get("how_long")))
        rest = match.group(3)
        place = re.search(r"\b(?:on|in|at)\s+(?:the\s+|my\s+|our\s+)?(couch|sofa|bed|living room|bedroom|cinema)\b", rest,
                          re.I)
        if place:
            update["where"] = [place.group(1).lower()]
            for other in reading["new_activities"] + [u for u in reading["updates"] if u is not update]:
                other["where"] = [p for p in other["where"] if place.group(1).lower() not in p.lower()]
        people = re.search(r"\bwith\s+((?-i:[A-Z][a-z]+))\b", rest)
        if people:
            update["with_whom"] = [{"mention": people.group(1), "person": people.group(1)}]


def known_took(state, reading, text):
    """'about 45 minutes, the walk to the bakery was 10 minutes of that' (live chat 7: the 10 minutes were lost).
    'the <word> ... was/took N minutes' naming another known activity without a length gives it that length."""
    goal = state["agenda"].get("goal") or {}
    # (also "then a 10 minute shower" for the known shower, live chat 13)
    said = [(m.group(1), m.group(3), m) for m in KNOWN_TOOK.finditer(text)] + [
        (m.group(2) or m.group(4), m.group(1) or m.group(3), m) for m in LENGTH_NAMED.finditer(text)] + [
        (m.group(1), m.group(2), m) for m in LENGTH_LATER.finditer(text)] + [
        (m.group(1), m.group(2), m) for m in WASNT_LONG.finditer(text)]
    # (a bare number when the message counts in minutes: "right after waking, 10 min. the checks maybe 20", live
    # chat 43)
    if re.search(r"\b\d+\s*(?:min|mins|minutes)\b", text, re.I):
        said += [(m.group(1), m.group(2) + " minutes", m) for regex in (BARE_KNOWN_LENGTH, BARE_TOOK_LENGTH)
                 for m in regex.finditer(text) if int(m.group(2)) <= 180]
    # (a breakdown, each part named with its own length, splits a length said for them together: "shower and drink
    # coffee, twenty minutes" then "ten minutes shower and ten minutes coffee", live chat 49)
    # (only when the old length is the parts' sum: not the known walk's 15 for "a 10 minute walk to the office", live
    # chat 15)
    parts = {name.lower()[:4]: minutes_in(length) or 0 for name, length, _ in said}
    breakdown = sum(parts.values()) if len(parts) > 1 else None
    for name, length, match in said:
        stem = name.lower()[:4]
        # ("dinner was only 40 minutes" over a length worked out, not said: live chat 17)
        only = re.search(r"\b(?:was|took|lasted)\s+(?:only|just|actually)\b|\bwasn'?t\b|\bwasn’t\b|\bnot\b",
                         match.group(0), re.I)
        known = [r for r in chronological(state) if r != goal.get("event_id")
                 and (not state["events"][r]["how_long"] or state["events"][r]["how_long"] == breakdown or (only and not duration_said(
                     {"duration": state["events"][r]["how_long"], "time_words": None, "start": None, "end": None},
                     " ".join(t["utterance"] for t in state["events"][r].get("human_turn", [])))))
                 and not (state["events"][r].get("end_known") and state["events"][r]["start"])
                 # (a short word whole: 'bus' of "the bus ride is about half an hour", live chat 23)
                 and (stem in {w[:4] for w in words(state["events"][r]["event_label"]) if len(w) > 3}
                      # (a meal by its one food: "sandwich took like 15", live chat 46)
                      or state["events"][r]["event_type"] == "meal" and names_event(name, state["events"][r])
                      or (len(name) == 3 and name.lower() in words(state["events"][r]["event_label"])
                          and name.lower() not in STOPWORDS)
                      # ('the bike ride is 20 minutes' is the biking, live chat 9)
                      or root(name) in {root(w) for w in words(state["events"][r]["event_label"])
                                        if len(w) > 3}
                      # ('the ride is 10 minutes' is the known 'cycling to the market', live chat 14)
                      or ((name.lower() in ("ride", "drive", "trip", "commute", "journey") or re.match(
                          r"\w+\s+(?:ride|drive|trip|commute|journey)\b", match.group(0)[match.start(1) - match.start():],
                          re.I)) and state["events"][r]["event_type"] == "travel")
                      # ('the walk back is also twenty minutes' is the known going home, live chat 49)
                      or (re.match(r"(?:walk|ride|drive|way)\s+(?:back|home)\b",
                                   match.group(0)[match.start(1) - match.start():], re.I)
                          and state["events"][r]["event_type"] == "travel"
                          and re.search(r"\b(?:home|back)\b", state["events"][r]["event_label"], re.I)))]
        # (the one the words name, of several: "the drive to the stable", not the way home, live chat 20)
        told = {w for w in words(match.group(0)) if len(w) > 3 and w not in STOPWORDS and w != name.lower()}
        named = [r for r in known if told & set(words(state["events"][r]["event_label"]))]
        known = named or known
        minutes = minutes_in(length)
        if not known or not minutes or any(u["event_id"] == known[-1] and u["duration"] for u in reading["updates"]):
            continue
        # (with the place said right after: "the warm up was maybe 30 minutes in the dressing room", live chat 16)
        place = re.match(r"\s+(?:in|at|on)\s+(?:the|my|our)\s+([a-z]+(?:\s+(?!and\b|then\b|with\b)[a-z]+)?)\b",
                         text[match.end():], re.I)
        where = [place.group(1).lower()] if place and not NOT_PLACES.match(place.group(1)) \
            and not state["events"][known[-1]]["where"] else []
        reading["updates"].append({"event_id": known[-1], "correction": bool(state["events"][known[-1]]["how_long"]),
                                   "start": None, "end": None,
                                   "duration": minutes, "time_words": match.group(0), "approximate": True,
                                   "where": where, "what": [], "with_what": [], "with_whom": [], "alone": False})
        # (not when that length is said twice: "the ride is 20 minutes ... lunch was a sandwich, 20 minutes", live
        # chat 20)
        twice = len(re.findall(rf"\b{minutes}\s*(?:minutes?|mins?)\b", text, re.I)) > 1
        for update in reading["updates"]:
            if update["event_id"] != known[-1] and update["duration"] == minutes and not twice:
                update["duration"] = None
        # (and a new one by that name with that length is the known one told again: 'walking' 20 minutes for "the walk
        # was 20 minutes", live chat 15)
        for activity in list(reading["new_activities"]):
            # (not a meal: a known meal told again is matched by its own rules, live chat 12)
            # (Qwen's type does not count: 'cooking' typed as a meal, live chat 17)
            # (an 'again' of another part does not count: "the alarm goes at 2 again", live chat 17)
            spot = mentioned_at(activity, text)
            # (or, in a breakdown, one with no clock or length at all: 'make coffee' for "ten minutes coffee in the
            # kitchen", live chat 49)
            bare = state["events"][known[-1]]["how_long"] == breakdown and not (activity["start"] or activity["end"] or activity["duration"])
            if (activity["duration"] == minutes or bare) and not AGAIN.search(text[max(0, spot - 30):spot + 40]) \
                    and not MEAL_WORD.search(activity["label"]) \
                    and not re.match(r"(eating|having)\b", activity["label"], re.I) and any(
                    w[:4] == stem for w in words(activity["label"]) if len(w) > 3):
                reading["new_activities"].remove(activity)
                # (its company goes with it: "soundcheck was like 45 min with the whole band", live chat 46)
                told = next(u for u in reversed(reading["updates"]) if u["event_id"] == known[-1])
                if activity["with_whom"] and not told["with_whom"] \
                        and re.search(r"\bwith\b", text[spot:spot + 60].split(".")[0].split(",")[0], re.I):
                    told["with_whom"] = list(activity["with_whom"])
        # (nor a new activity: 'eating' 90 minutes for "the documentary was about an hour and a half", live chat 13)
        # (not one whose own clocks give that length: "lunch took an hour, then a call with a client from 2 to 3",
        # live chat 21)
        for activity in reading["new_activities"]:
            own = activity["start"] and activity["end"] and exact_clock_said(activity["start"], text) \
                and exact_clock_said(activity["end"], text)
            if activity["duration"] == minutes and not own and not any(
                    w[:4] == stem for w in words(activity["label"]) if len(w) > 3):
                activity["duration"] = None
                if activity["start"] and activity["end"]:
                    activity["end"] = None


KNOWN_AT = re.compile(r"\b(?:the\s+|our\s+|my\s+|a\s+)?([a-z]+)\s+(?:at|around|about|by)\s+(?:about\s+|around\s+|like\s+)?"
                      r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b(?!\s*(?:min|hour|h\b))", re.I)


KNOWN_WAS_AT = re.compile(r"\b(?:the|my|our)\s+([a-z]+)\s+(?:was|were)\s+[^.;!?]{0,40}?\b(?:at|around|about|by)\s+"
                          r"(?:about\s+|around\s+|like\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b"
                          r"(?!\s*(?:min|hour|h\b))", re.I)


def known_at(state, reading, text):
    """'until about 6:30, then we had dinner at 7, the three of us' (live chat 8): the dinner was known without a time
    and Qwen read nothing about it, so Leolani guessed 18:30. A known activity named right before 'at H' gets that
    start, when it has none or only a guessed one."""
    # (also "the pancakes were when he woke up, around 3", live chat 23)
    for match in list(KNOWN_AT.finditer(text)) + list(KNOWN_WAS_AT.finditer(text)):
        word = match.group(1).lower()
        # (not a place left: "I left the office at 5:30" is no start of the walk to the office, live chat 15)
        if re.search(r"\b(left|leave|leaving)\s+(?:the\s+|my\s+|our\s+)?$", text[:match.start(1)], re.I):
            continue
        # (nor home: "back home by 5:15" is an arrival, not the start of the morning's way home, live chat 20)
        if word == "home":
            continue
        if len(word) < (3 if word in ("bed", "nap", "gym") else 4) or word in STOPWORDS or word in LIGHT_VERBS or any(
                word[:4] in {w[:4] for w in words(a["label"])} for a in reading["new_activities"]):
            continue
        known = [r for r in chronological(state)
                 if word[:4] in {w[:4] for w in words(state["events"][r]["event_label"]) if len(w) > 2}
                 and (not state["events"][r]["start"] or state["events"][r].get("start_inferred"))]
        hour, minute = int(match.group(2)), int(match.group(3) or 0)
        if len(known) != 1 or hour >= 24 or minute >= 60:
            continue
        ref = known[0]
        if any(u["event_id"] == ref and u["start"] for u in reading["updates"]):
            continue
        start = clock_in_context(hour, minute, match.group(4), about_when(state, ref)) % (24 * 60)
        update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
        if update is None:
            update = {"event_id": ref, "correction": False, "start": None, "end": None, "duration": None,
                      "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                      "with_whom": [], "alone": False}
            reading["updates"].append(update)
        update.update(start=to_clock(start), time_words=match.group(0),
                      correction=bool(state["events"][ref].get("start_inferred")))
        # (and its length said right after: "I called my daughter at 11:15 for like 10 minutes", live chat 10)
        length = re.match(r"\s*,?\s*for\s+(?:like\s+|about\s+|around\s+|maybe\s+|just\s+)?"
                          r"(?:\d+|an?|half an?)\s*(?:minutes?|mins?|hours?)\b", text[match.end():], re.I)
        if length and not update["duration"] and not update["end"] and not state["events"][ref]["how_long"]:
            update["duration"] = minutes_in(length.group(0))


# (also a few words before the hour: "I ate it right when it arrived at 6.30", live chat 24)
MEAL_AT = re.compile(r"\b(?:we|i)\s+(?:ate|had (?:it|dinner|lunch|breakfast|food))(?:\s+it)?(?:[^.;!?,\d]{0,30}?)?\s+"
                     r"(?:at|around|about)\s+"
                     r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b(?!\s*(?:min|hour))"
                     r"(?:[^.;!?]{0,40}?\b(?:until|till|til)\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b)?", re.I)


def meal_at(state, reading, text):
    """Asked about lunch, "about an hour, the cooking took 45 minutes, we ate around 8 in front of the TV until 9:30
    or so" (live chat 14: Qwen only read the lunch's hour, and dinner was guessed at 19:45). 'we ate at H (until H2)'
    with no new meal in the message is the latest known meal without a said start."""
    match = MEAL_AT.search(text)
    # (not with a new cooking: its meal is added from it, "Lisa and I cooked pasta, we ate around 9", live chat 9)
    # (nor when the cooking is told here: that cooking and its meal are placed from it, also when known)
    if not match or any(a["type"] == "meal" or COOKING.search(a["label"] + " " + a.get("description", ""))
                        for a in reading["new_activities"]) \
            or re.search(r"\b(cooked|made (?:dinner|lunch|breakfast))\b", text, re.I):
        return
    meals = [r for r in chronological(state) if state["events"][r]["event_type"] == "meal"
             and (not state["events"][r]["start"] or state["events"][r].get("start_inferred"))]
    if not meals or int(match.group(1)) >= 24:
        return
    ref = meals[-1]
    start = clock_in_context(int(match.group(1)), int(match.group(2) or 0), match.group(3),
                             about_when(state, ref)) % (24 * 60)
    update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
    if update is None:
        update = {"event_id": ref, "correction": False, "start": None, "end": None, "duration": None,
                  "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                  "with_whom": [], "alone": False}
        reading["updates"].append(update)
    update.update(start=to_clock(start), time_words=match.group(0), approximate=True,
                  correction=bool(state["events"][ref].get("start_inferred")))
    end = None
    if match.group(4) and int(match.group(4)) < 24:
        end = clock_in_context(int(match.group(4)), int(match.group(5) or 0), match.group(6), start) % (24 * 60)
        update.update(end=to_clock(end), duration=None)
    # What was watched while eating ("ate it ... while watching a quiz show") has the meal's times too
    for other, event in state["events"].items():
        first = event["human_turn"][0]["utterance"] if event["human_turn"] else ""
        doing = re.search(r"\bwhile\s+(?:I\s+was\s+|we\s+were\s+)?(\w+)", first, re.I)
        if event["after"] == ref and (not event["start"] or event.get("start_inferred")) and doing \
                and names_event(doing.group(1), event) \
                and not any(u["event_id"] == other and u["start"] for u in reading["updates"]):
            same = blank_update(other)
            same.update(start=to_clock(start), end=to_clock(end) if end is not None else None, approximate=True,
                        time_words=match.group(0), correction=bool(event.get("start_inferred")))
            reading["updates"].append(same)


def same_kind_known(state, reading, text):
    """'shopping took maybe 45 minutes' about the known 'buying fish and vegetables' (live chat 8: a second
    'shopping' was saved and asked about). A new activity named by one general word, of the same kind as a recent
    known activity without a length, is that activity."""
    if AGAIN.search(text):
        return
    recent = chronological(state)[-4:]
    for activity in list(reading["new_activities"]):
        general = {"shopping": {"shopping", "groceries"}, "work": {"working", "work"}, "study": {"studying", "study"},
                   "household": {"cleaning", "chores", "housework"}}
        if activity["label"].strip().lower() not in general.get(activity["type"], set()):
            continue
        known = [r for r in recent if state["events"][r]["event_type"] == activity["type"]
                 and not state["events"][r]["how_long"] and state["events"][r]["event_label"] != activity["label"]
                 # (studying in the library after the lecture is not the lecture, live chat 9)
                 and not re.search(r"\b(lecture|class|seminar|lab|exam|tutorial|meeting|call|course)\b",
                                   state["events"][r]["event_label"], re.I)
                 and not (activity["where"] and state["events"][r]["where"] and not set(
                     w for p in activity["where"] for w in words(p)) & set(
                     w for p in state["events"][r]["where"] for w in words(p)))]
        if len(known) != 1:
            continue
        reading["new_activities"].remove(activity)
        update = next((u for u in reading["updates"] if u["event_id"] == known[0]), None)
        if update is None:
            reading["updates"].append({"event_id": known[0], **activity, "correction": False})
        else:
            for key in ("start", "end", "duration", "time_words"):
                update[key] = update[key] or activity[key]


def then_known(state, reading, text):
    """'about 40 minutes at the supermarket, then we cooked for like an hour' answering the shopping: Qwen read only
    the shopping, the cooking (already known, no time) was asked again (live chat 7). A known activity told after
    'then' with a duration gets that duration; it follows the activity before it."""
    goal = state["agenda"].get("goal") or {}
    for match in re.finditer(r"\bthen\s+(?:we\s+|i\s+)?(?:\w+\s+)??(\w+)([^,.;!?]*)", text, re.I):
        stem = match.group(1).lower()[:4]
        if len(match.group(1)) < 4 or any(stem in {w[:4] for w in words(a["label"])} for a in reading["new_activities"]):
            continue
        known = [r for r in chronological(state) if r != goal.get("event_id") and not state["events"][r]["how_long"]
                 and not state["events"][r].get("end_known")
                 and stem in {w[:4] for w in words(state["events"][r]["event_label"]) if len(w) > 3}]
        minutes = minutes_in(match.group(2))
        if not known or not minutes or not DURATION_EVIDENCE.search(match.group(2)) \
                or any(u["event_id"] == known[-1] for u in reading["updates"]):
            continue
        reading["updates"].append({"event_id": known[-1], "correction": False, "start": None, "end": None,
                                   "duration": minutes, "time_words": match.group(0), "approximate": True,
                                   "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False})


RETELL = re.compile(r"\b(i (just |already )?(said|told)|as i said|like i said|i told you|already (said|told)|"
                    r"not (before|after)|(was|came|happened) (before|after))\b|^\s*no\b", re.I)


def similar_events(state, label):
    return [ref for ref, e in state["events"].items()
            if same_activity(label, e["event_label"]) or contained_label(label, e["event_label"])]


APPOINTMENT = re.compile(r"\b(?:had|have)\s+(?:a\s+|an\s+|my\s+)?([a-z]+(?:\s+[a-z]+)?)\s+at\s+(\d{1,2})"
                         r"(?:[:.](\d{2}))?\b(?!\s*(?:min|minutes?|hours?))", re.I)


def add_appointment(state, reading, text):
    """'After that I biked to Uni because I had class at 10:00': the class is an activity at 10:00 (live test
    3 December: Qwen left it out, so the ride had no end and the class was never asked)."""
    # ("had a sound check at 6" after a taxi at 5 pm is 18:00, live chat 16: the hour is read where the story is)
    last = latest_event(state)
    span = interval(state["events"][last]) if last else None
    around = span[1] if span else None
    for match in APPOINTMENT.finditer(text):
        label = match.group(1).lower()
        if re.match(r"(it|that|this|breakfast|lunch|dinner|time|nothing|to)\b", label):
            continue
        clock = to_clock(clock_in_context(int(match.group(2)), int(match.group(3) or 0), None, around) % (24 * 60)) \
            if int(match.group(2)) < 24 and int(match.group(3) or 0) < 60 else None
        if clock is None:
            continue
        known = [a["label"] for a in reading["new_activities"]] + [e["event_label"] for e in state["events"].values()]
        if any(same_activity(label, k) or contained_label(label, k) for k in known):
            # Known without a time: give it the time said
            for activity in reading["new_activities"]:
                if (same_activity(label, activity["label"]) or contained_label(label, activity["label"])) \
                        and not activity["start"]:
                    activity["start"] = clock
            continue
        reading["new_activities"].append({
            "label": label, "refer_as": label, "type": "special", "importance": "major", "description": match.group(0),
            "start": clock, "end": None, "duration": None,
            "time_words": match.group(0), "approximate": False, "where": [], "what": [], "with_what": [],
            "with_whom": [], "alone": False})


MEAL_WORD = re.compile(r"\b(breakfast|brunch|lunch|dinner|supper)\b", re.I)


def add_named_meals(state, reading, text):
    """'I had a quick shower and then breakfast' -> Qwen gave only the shower; 'Breakfast' as the answer to "what came
    next?" was not taken either (live test 3 December). A meal named in the message that is neither in the reading
    nor saved yet is a new activity (told in the order of the message)."""
    # ("graded the rest of the essays and had a snack": Qwen put it in the grading's description, live chat 38; a
    # snack counts by the names only, not by descriptions)
    snack = re.search(r"\b(?:had|grabbed|ate)\s+(?:a\s+)?(?:quick\s+|little\s+|small\s+)?snack\b", text, re.I)
    # (not someone else's: "Kuba had a snack and I answered emails", live chat 47)
    if snack and re.search(r"(?:\b(?:he|she|they)|(?-i:\b(?!I\b)[A-Z][a-z]+))\s+(?:also\s+|just\s+)?$", text[:snack.start()]):
        snack = None
    if snack and not any(re.search(r"\bsnack", a["label"], re.I) for a in reading["new_activities"]) \
            and not any(re.search(r"\bsnack", u.get("label", "") or "", re.I) for u in reading["updates"]):
        later = [i for i, a in enumerate(reading["new_activities"]) if mentioned_at(a, text) > snack.start()]
        reading["new_activities"].insert(later[0] if later else len(reading["new_activities"]), {
            "label": "snack", "refer_as": "the snack", "type": "meal", "importance": "minor",
            "description": snack.group(0), "start": None, "end": None, "duration": None, "time_words": None,
            "approximate": False, "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False})
    for match in MEAL_WORD.finditer(text):
        meal = match.group(1).lower()
        told = [a["label"] + " " + a.get("description", "") for a in reading["new_activities"]]
        if any(re.search(rf"\b{meal}\b", t, re.I) for t in told) or any(
                re.search(rf"\b{meal}\b", e["event_label"], re.I) for e in state["events"].values()) \
                or re.search(rf"\b(before|after|since|until|for|from|of)\s+(the\s+|my\s+|our\s+)?{meal}\b", text, re.I) \
                or re.search(rf"\b(?:was|were|is|are|went)\s+(?:on|at|out\s+for)\s+(?:his\s+|her\s+|their\s+)?{meal}\b",
                             text, re.I) \
                or re.search(rf"\b(skipped|skip|skipping|no|without|didn'?t have|did not have|missed)\s+(the\s+|my\s+|any\s+)?"
                             rf"{meal}\b", text, re.I) \
                or any(re.search(rf"\b{meal}\b", u.get("label", "") or "", re.I) for u in reading["updates"]):
            continue
        # (a bare dish closing its sentence is what was eaten: "then lunch with Ria, soup", live chat 27)
        # (also two words: "then lunch in the back room, quick sandwich", live chat 42: given to the shift before)
        dish = re.match(r"[^.;!?]{0,30}?,\s*([a-z]+(?:\s+[a-z]+)?(?:\s+and\s+[a-z]+)?)\s*(?:[.;!?]|$)", text[match.end():])
        what = [dish.group(1)] if dish and not any(
            w in STOPWORDS or re.search(r"(ed|ly|ing)$|^(then|too|also|yes|no|ok|alone)$", w)
            for w in dish.group(1).split() if w != "and") else []
        for other in reading["new_activities"]:
            other["what"] = [w for w in other["what"] if w.lower() not in {d.lower() for d in what}]
        activity = {"label": meal, "refer_as": meal, "type": "meal", "importance": "major", "description": f"had {meal}",
                    "start": None, "end": None, "duration": None, "time_words": None, "approximate": False,
                    "where": [], "what": what, "with_what": [], "with_whom": [], "alone": False}
        # "I make breakfast for them and me, we eat all together until 7": Qwen gave only the waking (live chat 37).
        # The until of the meal's own sentence, with no other activity told after the meal, is its end; 'we' /
        # 'together' there is with the people the message names ('the kids').
        sentence = re.match(r"[^.;!?]*", text[match.end():]).group(0)
        until = UNTIL.search(sentence)
        if until and int(until.group(1)) < 24 and not any(
                match.end() < mentioned_at(a, text) < match.end() + until.start() for a in reading["new_activities"]):
            wake = next((to_minutes(a["start"]) for a in reading["new_activities"] if a.get("start")), None)
            end = clock_in_context(int(until.group(1)), int(until.group(2) or 0), until.group(3), wake)
            activity.update(end=to_clock(end % (24 * 60)), time_words=until.group(0))
        if re.search(r"\bwe\b|\btogether\b", sentence, re.I):
            group = {m.group(0).lower() for m in re.finditer(rf"\b(?:the|my|our)\s+(?:{PERSON_NOUNS})\b", text, re.I)}
            if len(group) == 1:
                who = group.pop()
                activity["with_whom"] = [{"mention": who, "person": who}]
        later = [i for i, a in enumerate(reading["new_activities"]) if mentioned_at(a, text) > match.start()]
        reading["new_activities"].insert(later[0] if later else len(reading["new_activities"]), activity)
        if reading["intent"] not in ("story", "answer"):
            reading["intent"] = "story"


# (also "ate it with a glass of wine while watching a quiz show": what came with the meal is its own, live chat 14)
ATE_WHILE = re.compile(r"\b(?:ate|eat|eating|had (?:it|dinner|lunch|food))\s+(?:it\s+|them\s+)?"
                       r"(?:with\s+(?:a\s+|an\s+|some\s+)?([^,.;!?]{1,30}?)\s+)?while\s+(?:I\s+was\s+|we\s+were\s+)?"
                       r"(?P<doing>watch\w*|listen\w*|read\w*|scroll\w*)\b", re.I)


def ate_while(reading, text):
    """'cooked rice with veggies and ate while watching a documentary': Qwen gave the cooking and the documentary,
    and the meal was lost (live chat 13). The eating is a meal of its own, told just before what was done with it;
    it starts when that starts (see `with_next`)."""
    match = ATE_WHILE.search(text)
    if not match:
        return
    news = reading["new_activities"]
    if any(a["type"] == "meal" and abs(mentioned_at(a, text) - match.start()) <= 15 for a in news):
        return
    watched = next((a for a in news if mentioned_at(a, text) >= match.start("doing") - 2), None)
    side = [match.group(1).strip()] if match.group(1) else []
    for activity in news:
        activity["with_what"] = [t for t in activity["with_what"] if not side or t.lower() not in match.group(0).lower()]
    meal = {"label": "eating", "refer_as": "eating", "type": "meal", "importance": "major",
            "description": match.group(0), "start": None, "end": None, "duration": None, "time_words": None,
            "approximate": False, "where": list(watched["where"]) if watched else [], "what": side, "with_what": [],
            "with_whom": list(watched["with_whom"]) if watched else [], "alone": bool(watched and watched["alone"]),
            "story_meal": True}     # (named by where the story is, see apply_reading)
    news.insert(news.index(watched) if watched else len(news), meal)


BREAK_FOR = re.compile(r"\bbreak\s+for\s+(?:a\s+|an\s+|some\s+|my\s+)?(sandwich|snack|bite|food|pizza|salad|soup|"
                       r"burger|wrap|kebab|something to eat|lunch|dinner)\b(?:\s+(?:around|at|about)\s+(\d{1,2})"
                       r"(?:[:.](\d{2}))?\b)?", re.I)


def break_for_food(reading, text):
    """'I wrote from 11:40 to 4 with a short break for a sandwich around 1': Qwen left the meal out (live chat 13).
    A break for food is a meal of its own, at the time said with it."""
    for match in BREAK_FOR.finditer(text):
        food = match.group(1).lower()
        if any(re.search(rf"\b{re.escape(food[:4])}", a["label"] + " " + a.get("description", "") + " "
                         + " ".join(a["what"]), re.I) for a in reading["new_activities"]):
            continue
        start = None
        if match.group(2):
            hour, minute = int(match.group(2)), int(match.group(3) or 0)
            hour = hour + 12 if hour < 7 else hour       # (a meal 'around 1' is 13:00)
            start = to_clock(hour * 60 + minute) if hour < 24 and minute < 60 else None
        label = food if food in ("lunch", "dinner") else f"eating a {food}" if food not in (
            "food", "something to eat") else "eating"
        reading["new_activities"].append({
            "label": label, "refer_as": f"the {food}" if label != food else label, "type": "meal", "importance": "major",
            "description": match.group(0), "start": start, "end": None, "duration": None,
            "time_words": match.group(0) if start else None, "approximate": bool(start), "where": [], "what": [],
            "with_what": [], "with_whom": [], "alone": False})
        if reading["intent"] not in ("story", "answer"):
            reading["intent"] = "story"


HAD_DRINK = re.compile(r"\b(?:I|we)\s+(?:had|grabbed|made|drank|got)\s+(?:a\s+|an\s+|some\s+|my\s+)?(?:quick\s+|"
                       r"first\s+|big\s+|strong\s+)?(coffee|tea|espresso|cappuccino|latte)\b", re.I)


def had_drink(reading, text):
    """'after my nap I had a quick coffee and cycled to the clinic': Qwen left the coffee out (live chat 20). A coffee
    or tea the person had, that no activity read has, is an activity of its own."""
    for match in HAD_DRINK.finditer(text):
        drink = match.group(1).lower()
        if any(re.search(rf"\b{drink}", a["label"] + " " + a.get("description", "") + " " + " ".join(a["what"]), re.I)
               for a in reading["new_activities"]):
            continue
        # (in the told order: before the ride to the clinic told after it)
        later = [i for i, a in enumerate(reading["new_activities"]) if mentioned_at(a, text) > match.start()]
        reading["new_activities"].insert(later[0] if later else len(reading["new_activities"]), {
            "label": f"having {drink}", "refer_as": f"the {drink}", "type": "meal", "importance": "minor",
            "description": match.group(0), "start": None, "end": None, "duration": None, "time_words": None,
            "approximate": False, "where": [], "what": [drink], "with_what": [], "with_whom": [], "alone": False})


PLACE_SAID = re.compile(r"\b(?:at|in|on)\s+(?:the|a|my|our|his|her)\s+([a-z]+(?:\s+(?!and\b|then\b|with\b|for\b|until\b|"
                        # (not 'couch around' of "on the couch around 9:30", live chat 20)
                        r"around\b|about\b|at\b|by\b|till\b|til\b|from\b|to\b|in\b|on\b|so\b|but\b|after\b|before\b|"
                        # (nor 'hospital this' of "at the hospital this week", live chat 39)
                        r"this\b|that\b|today\b|tonight\b|yesterday\b|all\b)"
                        r"[a-z]+)?)", re.I)
NOT_PLACES = re.compile(r"^(morning|afternoon|evening|night|end|moment|time|beginning|middle|meantime|same|first|"
                        r"weekend|day|week|mood|way|phone|call|laptop|computer|pc|tablet|screen|"
                        # (nor a body part: "splashed water on my face", live chat 42)
                        r"(?:face|hands?|head|hair|teeth|feet|foot|legs?|arms?|knees?|shoulders?|neck|eyes?)$|"
                        # (nor company: 'together' for "we had breakfast together at eight", live chat 45)
                        # (nor 'own' of "on my own", live test as Henk, 8 December)
                        r"(?:together|alone|both|everyone|everybody|own)$)\b",
                        re.I)
# ('on the way home', live chat 6; 'on the phone', 24; 'on my laptop', 30)


def places_from_text(reading, text):
    """'then I had lunch with my friend Ines at the canteen': Qwen sometimes leaves the place out (live chat
    3 December). The place said after an activity, before the next one, is its place."""
    told = sorted(reading["new_activities"], key=lambda a: mentioned_at(a, text))
    for i, activity in enumerate(told):
        if activity["where"]:
            continue
        begin = mentioned_at(activity, text)
        end = mentioned_at(told[i + 1], text) if i + 1 < len(told) else len(text)
        if begin >= len(text):
            continue
        # (not past the end of its sentence: the lecture "until 2, with my friend Noah." is not at the food truck
        # of the next sentence, live chat 9)
        stop = re.compile(r"[.;!?]\s").search(text, begin, end)
        end = stop.start() if stop else end
        # (nor the place of a reason told after it: "woke up at noon cause I'm on night shifts at the hospital",
        # live chat 39)
        reason = re.compile(r"\b(?:'?cause|because|cuz|coz)\b", re.I).search(text, begin, end)
        end = reason.start() if reason else end
        # (nor the bed of going to bed: "showered and was in bed by 11:30", live chat 13)
        bed = BEDTIME.search(text, begin, end)
        end = bed.start() if bed and not re.search(r"\b(bed|sleep)", activity["label"], re.I) else end
        match = PLACE_SAID.search(text, begin, end) or re.compile(
            r"\b(?:in|at)\s+(bed|home|work|school|uni|university|church|class)\b", re.I).search(text, begin, end)
        if match and re.match(r"way\s+(home|back)\b", match.group(1), re.I):
            # ("grabbed a kebab on the way home": where it was eaten, said as such; live chat 6)
            activity["where"] = ["on the " + match.group(1).lower()]
        elif match and not NOT_PLACES.match(match.group(1)):
            activity["where"] = [match.group(1).lower()]


BARE_RANGE = re.compile(r"\b(\d{1,2})[:.](\d{2})\s*(am|pm)?\s*(?:to|until|till|-|–)\s*(\d{1,2})(?:[:.](\d{2}))?\s*"
                        r"(am|pm)?\b", re.I)


def known_ranges(state, reading, text):
    """'Right after waking up, and then breakfast from 7:45 to 8:15': the range follows the name of an activity
    that is already saved, so it is that activity's time (live chat 3 December: Qwen gave the times to a new
    'waking up' and to the coffee, and breakfast stayed without a time). Only when no new activity is told in that
    clause; the times are taken away from anything else of the message."""
    # (also without 'from' when both are clocks: "train 9.05 to 9.35", live chat 24)
    ranges = list(RANGE.finditer(text))
    ranges += [m for m in BARE_RANGE.finditer(text) if not any(r.start() <= m.start() < r.end() for r in ranges)]
    for match in ranges:
        clause_start = max([m.end() for m in CLAUSE_CUT.finditer(text[:match.start()])]
                           or [0])
        before = text[clause_start:match.start()]
        if any(clause_start <= mentioned_at(a, text) < match.start() for a in reading["new_activities"]):
            continue
        # ('napping' is named by "napped": the -ing stem, live chat 8)
        named = [ref for ref, e in state["events"].items()
                 if any(re.search(rf"\b{re.escape(w[:-3] if w.endswith('ing') and len(w) > 5 else w[:5])}", before, re.I)
                        or re.search(rf"\b{re.escape(PAST_FORMS.get(w, w))}\b", before, re.I)
                        for w in words(e["event_label"]) if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 3)]
        if len(named) != 1:
            continue
        h1, m1, p1, h2, m2, p2 = match.groups()
        if int(h1) >= 24 or int(h2) >= 24:
            continue
        ref = named[0]
        known = interval(state["events"][ref])
        # (no time yet: in the context of what it came after -- "napped from 3 to 4" after lunch is 15:00, live chat 8)
        start = clock_in_context(int(h1), int(m1 or 0), p1 or p2, known[0] if known else about_when(state, ref))
        end = clock_in_context(int(h2), int(m2 or 0), p2, start)
        if end <= start:
            end += 12 * 60
        if not 0 < end - start <= 12 * 60:
            continue
        said = {to_clock(start), to_clock(end % (24 * 60))}
        # (an activity told after the range that starts when it ends keeps its time: "train 9.05 to 9.35 then walked
        # to the exam hall", live chat 24)
        then = [a for a in reading["new_activities"] if a["start"] == to_clock(end % (24 * 60))
                and a["end"] not in said and mentioned_at(a, text) >= match.end()]
        for item in reading["new_activities"] + reading["updates"]:
            if (item["start"] in said or item["end"] in said) and not any(item is a for a in then):
                item.update(start=None, end=None, duration=None, time_words=None)
        # (its other details stay: "the movie was from 7 to 9, on the TV" lost the TV, simple live test as Sara)
        old = next((u for u in reading["updates"] if u["event_id"] == ref), None) or {}
        reading["updates"] = [u for u in reading["updates"] if u["event_id"] != ref]
        reading["updates"].append({"event_id": ref, "correction": bool(known), "start": to_clock(start),
                                   "end": to_clock(end % (24 * 60)), "duration": end - start,
                                   "time_words": match.group(0), "approximate": False,
                                   "where": list(old.get("where") or []), "what": list(old.get("what") or []),
                                   "with_what": list(old.get("with_what") or []),
                                   "with_whom": list(old.get("with_whom") or []), "alone": bool(old.get("alone"))})


KNOWN_FROM = re.compile(r"\b(?:from|since|starting at)\s+(?:like\s+|about\s+|around\s+)?(\d{1,2})(?:[:.](\d{2}))?(?:\s*(am|pm))?\b(?!\s*(?:to|-|and)\s*\d)"
                        # (also "from 20.30 until I sleep", live chat 37)
                        r"(?:\s+(?:until|till|til)\s+(?:i\s+)?(fell asleep|went to (?:bed|sleep)|slept|sleep|"
                        r"go to (?:bed|sleep)|bed\w*))?", re.I)


def known_from(state, reading, text):
    """'and then I read from 22:45 until I fell asleep' about the reading told before (live chat 4, night 3
    December): Qwen gave 22:45 to the brushing of teeth asked about. A start after the name of a known activity is
    that activity's; 'until I fell asleep' ends it at bedtime."""
    for match in KNOWN_FROM.finditer(text):
        if any(r.start() <= match.start() < r.end() for r in RANGE.finditer(text)):
            continue
        clause_start = max([m.end() for m in CLAUSE_CUT.finditer(text[:match.start()])] or [0])
        before = text[clause_start:match.start()]
        if any(clause_start <= mentioned_at(a, text) < match.start() for a in reading["new_activities"]):
            continue
        # ('tv' counts: "the tv was from like 9:10 until I went to bed", live chat 10)
        named = [ref for ref, e in state["events"].items()
                 if any(re.search(rf"\b{re.escape(w[:4])}\b" if w == "tv" else rf"\b{re.escape(w[:4])}", before, re.I)
                        for w in words(e["event_label"])
                        if w not in STOPWORDS and w not in LIGHT_VERBS and (len(w) > 3 or w == "tv"))]
        if len(named) != 1 or state["events"][named[0]]["start"] and not state["events"][named[0]].get("start_inferred"):
            continue
        ref = named[0]
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if hour >= 24 or minute >= 60:
            continue
        last = latest_event(state)
        around = (interval(state["events"][last]) or [None])[0] if last else None
        start = clock_in_context(hour, minute, match.group(3), around) % (24 * 60)
        clock = to_clock(start)
        for item in reading["new_activities"] + reading["updates"]:
            if item["start"] == clock:
                item.update(start=None, time_words=None)
        update = {"event_id": ref, "correction": False, "start": clock, "end": None, "duration": None,
                  "time_words": match.group(0), "approximate": False, "where": [], "what": [], "with_what": [],
                  "with_whom": [], "alone": False}
        bed = next((e for e in state["events"].values() if END_OF_DAY.search(e["event_label"] + " " + e["description"])
                    or re.search(r"\b(sleep|bed)", e["event_label"])), None) if match.group(4) else None
        if bed is not None and bed["start"]:
            update["end"] = bed["start"]
        reading["updates"] = [u for u in reading["updates"] if u["event_id"] != ref] + [update]


def known_until(state, reading, text):
    """'about 20 minutes, and we ate until 11' (asked about the cooking, live chat 5): the 'until 11' is in the
    clause of the known breakfast ('ate' names a meal). An end after the name of exactly one known activity, with no
    new activity in that clause, is that activity's end."""
    for match in UNTIL.finditer(text):
        if any(r.start() <= match.start() < r.end() for r in RANGE.finditer(text)):
            continue
        clause_start = max([m.end() for m in CLAUSE_CUT.finditer(text[:match.start()])] or [0])
        before = text[clause_start:match.start()]
        if any(clause_start <= mentioned_at(a, text) < match.start() for a in reading["new_activities"]):
            continue
        named = [ref for ref, e in state["events"].items()
                 if any(re.search(rf"\b{re.escape(w[:4])}", before, re.I) for w in words(e["event_label"])
                        if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 3)
                 or (e["event_type"] == "meal" and re.search(r"\b(ate|eat|eating)\b", before, re.I))]
        if len(named) != 1:
            continue
        ref, event = named[0], state["events"][named[0]]
        if event["how_long"] or event.get("end_known"):
            continue
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if hour >= 24 or minute >= 60:
            continue
        span = interval(event)
        # (from the activity before it, not the latest of the day: "breakfast until 7:40" became 19:40 because an
        # exam at 9 was told, live chat 6)
        before = state["events"].get(event["after"]) if event["after"] else None
        for _ in range(10):                  # (back to the first activity before it with a time)
            if before is None or interval(before):
                break
            before = state["events"].get(before["after"]) if before["after"] else None
        last = latest_event(state)
        around = span[0] if span else interval(before)[0] if before and interval(before) else \
            (interval(state["events"][last]) or [None])[0] if last else None
        end = to_clock(clock_in_context(hour, minute, match.group(3), around) % (24 * 60))
        for item in reading["new_activities"] + reading["updates"]:
            if item.get("end") == end and item.get("event_id") != ref:
                item.update(end=None, duration=None if item.get("start") is None else item["duration"])
        update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
        if update is None:
            update = {"event_id": ref, "correction": False, "start": None, "end": None, "duration": None,
                      "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                      "with_whom": [], "alone": False}
            reading["updates"].append(update)
        if not update["end"] and not update["duration"]:
            update["end"], update["time_words"] = end, update["time_words"] or match.group(0)


SPAN_ANSWER = re.compile(r"^\W*(?:it was\s+|i went\s+|we went\s+)?(?:at|around|about|from|roughly)?\s*(?:about\s+|around\s+)?"
                         r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\s*(?:until|till|til|to|-)\s*(?:about\s+|around\s+)?"
                         r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


START_ANSWER = re.compile(r"^\W*(?:from|since|starting at|started at|it started at)\s+(?:about\s+|around\s+)?"
                          r"(\d{1,2})(?:[:.](\d{2}))?(?:\s*(am|pm))?\b(?!\s*(?:min|hour|h\b))", re.I)


END_ANSWER = re.compile(r"^\W*(?:it was\s+|i worked\s+|i was there\s+)?"
                        # ("a 12 hour shift, until 6:30 pm", live chat 10)
                        r"(?:(?:a|an|the|my|it was a)\s+(?:\d+|eight|ten|twelve)[- ]?hours?\s+\w+\s*,?\s*)?"
                        r"(?:until|till|til)\s+(?:about\s+|around\s+)?"
                        r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b(?!\s*(?:min|hour|h\b))", re.I)


def end_answer(state, reading, text):
    """'till 6 more or less, with a lunch break at 1 ...' asked how long work took (since 9:00): Qwen read 16:00
    (live chat 7). A message that starts with 'until H' answers the activity asked about with its end, also when
    more is told after it."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = END_ANSWER.match(text)
    if not match or goal.get("kind") != "fields" or focus not in state["events"] \
            or int(match.group(1)) >= 24 or int(match.group(2) or 0) >= 60:
        return
    span = interval(state["events"][focus])
    if not span or state["events"][focus]["how_long"]:
        return
    end = clock_in_context(int(match.group(1)), int(match.group(2) or 0), match.group(3), span[0])
    if end <= span[0]:
        end += 12 * 60
    if not 0 < end - span[0] <= 16 * 60:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = {"event_id": focus, "correction": False, "start": None, "end": None, "duration": None,
                  "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                  "with_whom": [], "alone": False}
        reading["updates"].append(update)
    update.update(start=None, end=to_clock(end % (24 * 60)), duration=None,
                  time_words=match.group(0).strip(), approximate=True)
    # (the hour is the focus's: not also another activity's of the message)
    for activity in reading["new_activities"]:
        if activity["end"] == update["end"] or activity["start"] == update["end"]:
            activity["start" if activity["start"] == update["end"] else "end"] = None


def span_answer(state, reading, text):
    """'around 5:15 until 6, it was a big shop', asked about the shopping: Qwen read 16:15-17:00 (live chat 5).
    A message that starts with 'H(:MM) until H(:MM)' answers the activity asked about with that start and end."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = SPAN_ANSWER.match(text)
    if goal.get("kind") != "fields" or focus not in state["events"] or reading["new_activities"]:
        return
    begin = START_ANSWER.match(text)
    if not match and begin and int(begin.group(1)) < 24 and int(begin.group(2) or 0) < 60:
        # "from 9 until the call" (live chat 5): the start; the end comes from until_known
        span = interval(state["events"][focus])
        last = latest_event(state)
        around = span[0] if span else (interval(state["events"][last]) or [None, None])[1] if last else None
        start = to_clock(clock_in_context(int(begin.group(1)), int(begin.group(2) or 0), begin.group(3), around)
                         % (24 * 60))
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = {"event_id": focus, "correction": False, "start": None, "end": None, "duration": None,
                      "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                      "with_whom": [], "alone": False}
            reading["updates"].append(update)
        update["start"], update["time_words"] = start, update["time_words"] or begin.group(0).strip()
        reading["intent"] = "answer"
        return
    if not match:
        return
    h1, m1, p1, h2, m2, p2 = match.groups()
    if int(h1) >= 24 or int(h2) >= 24 or int(m1 or 0) >= 60 or int(m2 or 0) >= 60:
        return
    span = interval(state["events"][focus])
    last = latest_event(state)
    around = span[0] if span else (interval(state["events"][last]) or [None])[0] if last else None
    start = clock_in_context(int(h1), int(m1 or 0), p1 or p2, around)
    end = clock_in_context(int(h2), int(m2 or 0), p2, start)
    if end <= start:
        end += 12 * 60
    if not 0 < end - start <= 12 * 60:
        return
    reading["updates"] = [u for u in reading["updates"] if u["event_id"] != focus or u["with_whom"] or u["alone"]]
    for update in reading["updates"]:
        # (not what the message says of another activity after the range: "from 5 to 5:20, and checking out took just
        # 5 minutes after that", live chat 18)
        if update["time_words"] and text.find(update["time_words"]) >= match.end():
            continue
        update.update(start=None, end=None, duration=None, time_words=None)
    reading["updates"].append({"event_id": focus, "correction": False, "start": to_clock(start % (24 * 60)),
                               "end": to_clock(end % (24 * 60)), "duration": end - start,
                               "time_words": match.group(0).strip(), "approximate": bool(re.search(
                                   r"\b(around|about|roughly)\b", match.group(0), re.I)),
                               "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False})
    reading["intent"] = "answer"


# (also a bare "after the walk, until Ria came home at 5", asked when the shed door was fixed, live chat 27)
RIGHT_AFTER = re.compile(r"^\W*(?:it was\s+|i did it\s+|that was\s+)?(?:(?:right|just|straight|directly)\s+when|"
                         r"(?:(?:right|just|straight|directly)\s+)?after(?=\s+(?:the|my)\b)|"
                         # ("After I wake up, ten minutes shower", asked when the shower was, live chat 49)
                         r"after(?=\s+i\s+(?:wake|woke|get|got)\s+up\b)|"
                         r"(?:right|just|straight|directly)\s+after|"
                         r"as soon as)\s+"   # ("right when I got up", live chat 7)
                         r"(?:the\s+|my\s+|i\s+)?([a-z]+(?:\s+[a-z]+)?)", re.I)


EACH_LENGTH = re.compile(r"\b([a-z]+)\s+(?:and|n|&|\+)\s+(?:the\s+)?([a-z]+)\s+(?:were\s+|took\s+)?(?:like\s+|about\s+|"
                         r"around\s+|maybe\s+|roughly\s+)?(\d+\s*(?:minutes?|mins?|min)|half an hour)\s+each\b", re.I)


def each_length(state, reading, text):
    """'teeth n dressing like 5 min each, rest was eating': nothing was read (live chat 48). "<A> and <B> N min each"
    gives each of the two known activities named that length."""
    for match in EACH_LENGTH.finditer(text):
        minutes = minutes_in(match.group(3))
        refs = []
        for name in (match.group(1), match.group(2)):
            named = [r for r, e in state["events"].items() if names_event(name, e) and not e["how_long"]]
            if len(named) == 1:
                refs.append(named[0])
        if len(refs) != 2 or refs[0] == refs[1] or not minutes:
            continue
        for ref in refs:
            update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
            if update is None:
                update = blank_update(ref)
                reading["updates"].append(update)
            update.update(duration=minutes, time_words=match.group(0), approximate=True)
        reading["new_activities"] = [a for a in reading["new_activities"]
                                     if not any(names_event(a["label"], state["events"][r]) for r in refs)]


def all_of_it(state, reading, text):
    """'idk like right away, all of it took maybe 25 min', asked when the teeth brushing started, getting dressed and
    the cereal told with it: Qwen gave the 25 minutes to the brushing (live chat 48). "All of it / everything took N"
    is the length of the activity asked about and the ones told with it that follow it without a time: the last of
    them ends N after the first starts."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    said = re.search(r"\b(?:all\s+of\s+(?:it|that|them)|everything|the\s+whole\s+thing|all\s+(?:that|together))\s+"
                     r"(?:took|was|lasted)\s+([^.;!?,]*)", text, re.I)
    if not said or goal.get("kind") != "fields" or focus not in state["events"] or not minutes_in(said.group(1)):
        return
    chain, ref = [focus], focus
    while True:
        nxt = [r for r, e in state["events"].items() if e.get("after") == ref and not e["start"] and not e["how_long"]]
        if len(nxt) != 1:
            break
        chain.append(nxt[0])
        ref = nxt[0]
    if len(chain) < 2:
        return
    minutes = minutes_in(said.group(1))
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update and update["duration"] == minutes:
        update["duration"] = None
    start = to_minutes(update["start"]) if update and update["start"] else \
        (interval(state["events"][focus])[0] if interval(state["events"][focus]) else None)
    if start is None:
        before = state["events"].get(state["events"][focus].get("after") or "")
        span = interval(before) if before else None
        start = span[1] if span else None
    if start is None:
        return
    last = next((u for u in reading["updates"] if u["event_id"] == chain[-1]), None)
    if last is None:
        last = blank_update(chain[-1])
        reading["updates"].append(last)
    last.update(end=to_clock((start + minutes) % (24 * 60)), approximate=True, time_words=said.group(0))


def right_after_answer(state, reading, text):
    """'Right after waking up' in answer to "What time did you start making coffee?": it starts when that known
    activity ended (live chat 3 December: lost). Only for the activity asked about, when its start was asked."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = RIGHT_AFTER.search(text)
    # ("straight away, took about 25 min", asked when the feeding started: right after what it follows, live chat 26)
    # (also a bare "went straight after, biked there in 10 min", live chat 39)
    # (also after a filler: "idk like right away, all of it took maybe 25 min", live chat 48)
    text = re.sub(r"^\W*(?:idk|i\s+dunno|dunno|i\s+think|um+|uh+|well|so|hmm+)\W+(?:like\s+)?", "", text, flags=re.I)
    away = re.match(r"\W*(?:it was\s+|i did it\s+)?(?:straight|right)\s+away\b|\W*immediately\b|\W*(?:i\s+)?(?:went\s+)?"
                    r"(?:straight|right|just|directly)\s+after(?:\s+(?:that|it|this))?(?=\s*(?:[,.;!?]|$))",
                    text, re.I)
    if away and not match and goal.get("kind") == "fields" and focus in state["events"] \
            and state["events"][focus].get("after") in state["events"]:
        # read as "right after <the activity before it>"
        label = state["events"][state["events"][focus]["after"]]["event_label"]
        said = f"right after {label}{text[away.end():]}"
        text, match = said, RIGHT_AFTER.search(said)
    if not match or goal.get("kind") != "fields" or focus not in state["events"] or "start" not in goal.get("fields", []):
        return
    named = [ref for ref, e in state["events"].items() if ref != focus and interval(e)
             and (same_activity(match.group(1), e["event_label"]) or contained_label(match.group(1), e["event_label"])
                  or (re.match(r"(got|get|getting|woke|wake|waking)\s+up\b|alarm\b", match.group(1), re.I)
                      and WAKE.search(e["event_label"]))   # ("right after the alarm", live chat 10)
                  or any(w[:4] == v[:4] for w in words(match.group(1)) for v in words(e["event_label"]) if len(w) > 3))]
    # (woken from a sleep it came after, not the morning: "right when I woke up", asked about the shower after the
    # nap on the couch, live chat 32)
    slept = state["events"].get(state["events"][focus].get("after") or "")
    if re.match(r"(got|get|getting|woke|wake|waking)\s+up\b", match.group(1), re.I) and slept and interval(slept) \
            and slept.get("how_long") and re.search(r"\b(sleep\w*|slept|nap\w*|doz\w*)\b", slept["event_label"], re.I):
        named = [state["events"][focus]["after"]]
    if not named:
        return
    span = interval(state["events"][named[-1]])
    start = span[1] if state["events"][named[-1]]["how_long"] else span[0]
    # "right after the bath, around 7:30": the clock said wins (live chat 5: dinner put at the bath's 19:00 start)
    # (also "right after the shower, so like 10.15", live chat 25)
    clock = AT.search(text) or re.search(r"\b(?:so|like)\s+(?:like\s+|about\s+|around\s+)?(\d{1,2})[:.](\d{2})()\b",
                                         text, re.I)
    # (a bare hour right after it: "Right after breakfast, 7.", live chat 37: read as 19:00 later)
    bare_clock = re.match(r"\s*,\s*(?:so\s+|like\s+|about\s+|around\s+|maybe\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?"
                          r"(?=\s*(?:[.,;!?]|$))", text[match.end():], re.I)
    if not clock and bare_clock:
        clock = re.compile(r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?", re.I).match(text, match.end() + bare_clock.start(1))
    # (in the answer's own clause: "just after the temperature, and I called work around 10:15" -- 10:15 is the
    # call's, live chat 12)
    if clock and re.search(r"[.;!?]|,\s*(?:and\s+)?(?:then\s+)?(?:I|we)\b", text[match.end():clock.start()], re.I):
        clock = None
    # (a clock after 'until' is the end: "after the walk, until Ria came home at 5", live chat 27)
    until_clock = None
    # ("right after dinner, slept till 8 when my wife woke me up, then ... at 21:30": the hour right after 'till' in
    # its own clause is the end, not the later clock, live chat 32)
    till = re.match(r"[^.;!?]{0,30}?\b(?:until|till|til)\s+(?:about\s+|around\s+|like\s+)?(\d{1,2})(?:[:.](\d\d))?"
                    r"\s*(am|pm)?\b(?!\s*(?:min|hours?))", text[match.end():], re.I)
    if till and int(till.group(1)) < 24 and not (clock and clock.start() < match.end() + till.start(1)):
        until_clock = clock_in_context(int(till.group(1)), int(till.group(2) or 0), till.group(3),
                                       start) % (24 * 60)
        while until_clock <= start % (24 * 60) and until_clock + 12 * 60 < 24 * 60:
            until_clock += 12 * 60
        clock = None
    if clock and re.search(r"\b(?:until|till|til)\b", text[match.end():clock.start()], re.I):
        until_clock = clock_in_context(int(clock.group(1)), int(clock.group(2) or 0),
                                       clock.group(3) if clock.group(3) and clock.group(3).lower() in ("am", "pm")
                                       else None, start) % (24 * 60) if int(clock.group(1)) < 24 else None
        clock = None
    if clock and int(clock.group(1)) < 24 and int(clock.group(2) or 0) < 60:
        meridiem = clock.group(3) if clock.group(3) and clock.group(3).lower() in ("am", "pm") else None
        start = clock_in_context(int(clock.group(1)), int(clock.group(2) or 0), meridiem, span[0]) % (24 * 60)
        # ... and the activity it came right after ended then (the bath 19:00-19:30)
        before = state["events"][named[-1]]
        if not before["how_long"] and not before.get("end_known") and 0 < start - span[0] <= 120:
            reading["updates"].append({"event_id": named[-1], "correction": False, "start": None,
                                       "end": to_clock(start), "duration": None, "time_words": None,
                                       "approximate": True, "where": [], "what": [], "with_what": [],
                                       "with_whom": [], "alone": False})
    # ("right after the shower, shower was 10 min and prayer maybe 10 too": the length of the one it came after is
    # that one's, live chat 32: lost with the second 'shower' Qwen made)
    its_own = next((m for m in re.finditer(
        r"\b(?:the\s+|my\s+)?([a-z]+)\s+(?:was|took|lasted)\s+(?:about\s+|like\s+|maybe\s+|around\s+|only\s+)?"
        r"(\d+\s*(?:min|mins|minutes|hours?|hrs?)\b|half an hour|an hour)", text, re.I)
        if names_event(m.group(1), state["events"][named[-1]])), None)
    if its_own and state["events"][named[-1]]["how_long"] is None:
        length = minutes_in(its_own.group(2))
        known = next((u for u in reading["updates"] if u["event_id"] == named[-1]), None)
        if known is None:
            reading["updates"].append({"event_id": named[-1], "correction": False, "start": None, "end": None,
                                       "duration": length, "time_words": its_own.group(0).strip(),
                                       "approximate": True, "where": [], "what": [], "with_what": [],
                                       "with_whom": [], "alone": False})
        elif not known.get("end"):
            known["duration"] = length
        if not clock:
            start = span[0] + length
    # Drop what Qwen made of it (a second 'waking up', times on the activity asked about)
    # (and the activity asked about, told again: 'prayer' for 'praying fajr'; 'slept' 20:00-08:00 for the sleeping
    # asked about in "right after dinner, slept till 8", live chat 32)
    reading["new_activities"] = [a for a in reading["new_activities"]
                                 if not (same_activity(a["label"], state["events"][named[-1]]["event_label"]))
                                 and not (names_event(a["label"], state["events"][focus])
                                          and match.end() <= mentioned_at(a, text) <= match.end() + 30)]
    # (the rest Qwen read for it stays: "I drank it standing in the kitchen", live chat 10)
    old = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    reading["updates"] = [u for u in reading["updates"] if u["event_id"] != focus]
    # ("Right after the run, about 15 minutes": the duration too; in its own sentence: "... so like 10.15. the ride
    # is 20 minutes" is the ride's, live chat 25)
    sentence = re.split(r"[.;!?](?=\s|$)", text[match.start():], maxsplit=1)[0]
    if its_own:
        sentence = sentence.replace(its_own.group(0), " ")
    # ("went straight after, biked there in 10 min": the way there comes first, with its own length, live chat 39)
    there = re.match(r"\s*,?\s*(?:and\s+|then\s+)?(?:I\s+)?(walked|biked|cycled|drove|rode)\s+there\b"
                     r"(?:\s+in\s+(?:about\s+|like\s+|maybe\s+|around\s+)?(\d+\s*(?:min|mins|minutes)\b|half an hour))?",
                     text[match.end():], re.I)
    if there and not clock:
        event = state["events"][focus]
        verb = TRIP_VERB[there.group(1).lower()]
        place = (event["where"] or [event["event_label"]])[0]
        place = place if re.match(r"(the|my|our|home)\b", place, re.I) else "the " + place
        length = minutes_in(there.group(2)) if there.group(2) else None
        reading["new_activities"] = [a for a in reading["new_activities"]
                                     if not same_activity(a["label"], verb) and a["type"] != "travel"]
        label = f"{verb} to {place}"
        reading["new_activities"].append({
            "label": label, "refer_as": label, "type": "travel", "importance": "minor",
            "description": there.group(0).strip(" ,"), "start": to_clock(start),
            "end": to_clock(start + length) if length else None, "duration": length, "time_words": None,
            "approximate": True, "where": [place], "what": [], "with_what": [], "with_whom": [], "alone": False,
            "precedes": focus, "follows": named[-1]})
        start += length or 0
        sentence = sentence.replace(there.group(0), " ")
    said = minutes_in(sentence)
    # (or the next sentence, about it: "Right after breakfast, 7. Takes 20 min", live chat 37)
    takes = re.match(r"[.;!?]\s*(?:it\s+|that\s+)?(?:takes|took|lasted|was)\s+(?:about\s+|like\s+|maybe\s+|around\s+)?"
                     r"(\d+\s*(?:minutes?|mins?|hours?)|half an hour|an hour)\b", text[match.start() + len(sentence):],
                     re.I)
    if not said and takes and not its_own:
        said = minutes_in(takes.group(1))
    # (or Qwen's length for it, said in the message: "Straight after getting up. The coffee machine is slow, perhaps
    # ten minutes.", live chat 45)
    if not said and not its_own and old and old.get("duration") and not old.get("end") and duration_said(
            {"duration": old["duration"], "time_words": None, "start": None, "end": None}, text) \
            and not any(a["duration"] == old["duration"] for a in reading["new_activities"]
                        if not names_event(a["label"], state["events"][focus])):
        said = old["duration"]
    # ("... and prayer maybe 10 too": the same unit)
    too = re.search(r"\b([a-z]+)\s+(?:maybe\s+|about\s+|like\s+|also\s+|around\s+)?(\d+)\s+(?:too|as\s+well)\b",
                    sentence, re.I) if its_own else None
    if too and not said and names_event(too.group(1), state["events"][focus]):
        unit = minutes_in(f"1 {re.sub(r'^[0-9 ]+', '', its_own.group(2)) or 'min'}") or 1
        said = int(too.group(2)) * unit
        sentence = sentence + f" {said} minutes"
    said = said if said and duration_said({"duration": said, "time_words": None, "start": None, "end": None},
                                          text) else None
    # (an end read from "until <known activity>" stays: "right after breakfast, until I went to bed", live chat 33)
    known_end = old["end"] if old and old.get("end") and re.match(r"(?:until|till|til)\b", old.get("time_words") or "",
                                                                   re.I) else None
    reading["updates"].append({"event_id": focus, "correction": False, "start": to_clock(start),
                               "end": to_clock(until_clock) if until_clock is not None and not said else known_end,
                               "duration": said, "time_words": match.group(0).strip(), "approximate": True,
                               "where": list(old["where"]) if old else [], "what": list(old["what"]) if old else [],
                               "with_what": list(old["with_what"]) if old else [],
                               "with_whom": list(old["with_whom"]) if old else [],
                               "alone": bool(old and old["alone"])})


# (a name with 's: "walked back to Noor's", live chat 18)
TRIP_SAID = re.compile(r"\b(walked|biked|cycled|drove|rode|took the (?:bus|train|tram|metro))\s+(?:back\s+)?to\s+"
                       r"(?:the\s+|my\s+|an?\s+)?((?-i:[A-Z][a-z]+'s)|[a-z]+)", re.I)
TRIP_VERB = {"walked": "walking", "biked": "biking", "cycled": "cycling", "drove": "driving", "rode": "riding"}


STARTS_AT = re.compile(r"(?:^|[.;!?,]\s*|\band\s+)(?:the\s+|my\s+|our\s+)?(school|class|classes|work|practice|training|"
                       r"lessons?|lectures?|shift|service|mass|church|rehearsal|kindergarten|daycare|camp)\s+"
                       r"(?:starts|started|begins|began|was|is)\s+(?:at\s+|around\s+|about\s+)?(\d{1,2})(?:[:.](\d{2}))?"
                       r"\s*(am|pm)?\b(?!\s*(?:min|minutes?|hours?))", re.I)


I_START_AT = re.compile(r"\b(?:i|we)\s+(?:start|started|begin|began)\s+(?:the\s+|my\s+|our\s+)?(school|class|classes|work|"
                        r"practice|training|lessons?|lectures?|shift|service|rehearsal|camp)\s+"
                        r"(?:at\s+|around\s+|about\s+)(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b"
                        r"(?!\s*(?:min|minutes?|hours?))", re.I)


NOUN_ENDED_AT = re.compile(r"\b(?:my|the|our)\s+([a-z]+)\s+(?:ended|finished|was\s+over)\s+(?:at\s+|around\s+|about\s+)"
                      r"(\d{1,2})(?:[:.](\d{2}))?\b", re.I)


def ended_at(state, reading, text):
    """'My shift ended at 7:30': Qwen made a 'shift end' from 7:30 to 7:30, at home (live chat 50). "my/the <X> ended
    at <clock>" with a new '<X> end' is X ending then: its start is not said."""
    for match in NOUN_ENDED_AT.finditer(text):
        noun = match.group(1).lower()
        for activity in reading["new_activities"]:
            if not re.fullmatch(rf"(?:{noun}\s+(?:end|ending|ended|over)|end\s+of\s+(?:the\s+|my\s+)?{noun})",
                                activity["label"].strip(), re.I):
                continue
            # (only before a known one this message starts soon after, the way home at 7:35, which it then precedes:
            # alone it was chained after the morning and ran into the next day, live chat 33)
            end = activity["end"] or activity["start"]
            nxt = [u for u in reading["updates"] if end and u.get("start") and u["event_id"] in state["events"]
                   and 0 <= to_minutes(u["start"]) - to_minutes(end) <= 60]
            if not nxt:
                continue
            # (its name kept: as 'shift' a later night shift could be taken for it)
            activity.update(start=None, end=end, duration=None, time_words=match.group(0),
                            precedes=nxt[0]["event_id"])
            clause = re.split(r"[.;!?,]|\bthen\b", text[match.start():], maxsplit=1)[0]
            activity["where"] = [p for p in activity["where"] if re.search(rf"\b{re.escape(p)}\b", clause, re.I)]


def yesterday_start(state, reading, text):
    """'That was last night, it started at 8 pm yesterday', asked when the shift that ended at 7:30 started: the
    20:00 put the shift in this evening (live chat 50). A start said for yesterday, after the known end, is not a
    start of this day."""
    if not re.search(r"\b(?:yesterday|last\s+night)\b", text, re.I):
        return
    for update in reading["updates"]:
        event = state["events"].get(update["event_id"])
        start, end = to_minutes(update.get("start")), to_minutes((event or {}).get("end_known"))
        if event and start is not None and end is not None and start > end and not event["start"]:
            update.update(start=None, duration=None)


AGAIN_START = re.compile(r"\b(?:tonight|today|later)?\s*(?:i|we)\s+(?:start|begin|go\s+in)\s+again\s+(?:at\s+|around\s+)"
                         r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


def start_again(state, reading, text):
    """'Tonight I start again at 8': Qwen read no new shift (live chat 50). "I start again at <clock>" is the known
    work starting once more then."""
    match = AGAIN_START.search(text)
    work = [e for r, e in state["events"].items() if e["event_type"] == "work"]
    if not match or not work or int(match.group(1)) >= 24 or any(a["type"] == "work" for a in reading["new_activities"]):
        return
    label = re.sub(r"\s+(?:end|ending|ended|over)$", "", work[-1]["event_label"].strip(), flags=re.I)
    hour = int(match.group(1))
    evening = re.search(r"\btonight\b", match.group(0), re.I) or match.group(3) and match.group(3).lower() == "pm"
    start = (hour % 12 + 12) * 60 if evening else clock_in_context(hour, int(match.group(2) or 0), match.group(3), None)
    start += int(match.group(2) or 0) if evening else 0
    reading["new_activities"].append({
        "label": label, "refer_as": f"your {label}", "type": "work", "importance": "major",
        "description": match.group(0).strip(), "start": to_clock(start % (24 * 60)), "end": None, "duration": None,
        "time_words": match.group(0).strip(), "approximate": False, "where": [], "what": [], "with_what": [],
        "with_whom": [], "alone": False, "spot": (match.start(), text), "again": True})


def before_bed(reading, text):
    """'At home I showered and had a cup of tea before bed': Qwen added a 'going to bed' that stayed untimed (live
    chat 50). Bed said only as "before bed" is when, not an activity told."""
    if not re.search(r"\bbefore\s+(?:bed|bedtime|sleep|sleeping)\b", text, re.I) \
            or re.search(r"\b(?:went|go|going|got|get|getting)\s+(?:to|in|into)\s+bed\b|\bin\s+bed\s+by\b", text, re.I):
        return
    reading["new_activities"] = [a for a in reading["new_activities"] if not (
        re.fullmatch(r"(?:going|went|go)\s+to\s+bed|bedtime", a["label"].strip(), re.I)
        and not a["start"] and not a["end"] and not a["duration"])]


def starts_at(state, reading, text):
    """'bus ride is like 20 min, school starts 8:15': Qwen read nothing of the school (live chat 48). "<school / work /
    class ...> starts <clock>", not known yet and not read, is that activity starting then (a narrow list of the
    things one is at all day)."""
    # (also "I start work at 6", live chat 49)
    for match in list(STARTS_AT.finditer(text)) + list(I_START_AT.finditer(text)):
        noun = match.group(1).lower()
        if int(match.group(2)) >= 24 or any(re.search(rf"\b{noun[:5]}", a["label"], re.I) for a in reading["new_activities"]) \
                or any(re.search(rf"\b{noun[:5]}", e["event_label"], re.I) for e in state["events"].values()):
            continue
        known = [interval(e)[0] for e in state["events"].values() if interval(e)]
        start = clock_in_context(int(match.group(2)), int(match.group(3) or 0), match.group(4),
                                 max(known) if known else None) % (24 * 60)
        label = {"classes": "class", "lessons": "lesson", "lectures": "lecture"}.get(noun, noun)
        kind = "study" if label in ("school", "class", "lesson", "lecture", "kindergarten", "daycare", "camp") \
            else "work" if label in ("work", "shift", "service") else "leisure"
        reading["new_activities"].append({
            "label": label, "refer_as": label, "type": kind, "importance": "major",
            "description": match.group(0).strip(" ,.;"), "start": to_clock(start), "end": None, "duration": None,
            "time_words": match.group(0).strip(" ,.;"), "approximate": False,
            "where": [label] if label == "school" else [], "what": [], "with_what": [], "with_whom": [], "alone": False,
            "spot": (match.start(1), text)})


BARE_VEHICLE = re.compile(r"\b(?:then|and|n)\s+(?:took\s+|caught\s+|got\s+)?(?:the\s+|a\s+)?(bus|train|tram|metro|subway|"
                          r"ferry)\s+(?:at|around|by)\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


def bare_vehicle(state, reading, text):
    """'brushed teeth got dressed n ate cereal, then bus at 7:40': Qwen read no trip (live chat 48). "then (the) bus at
    <clock>" is taking that bus then, when the reading has no trip."""
    for match in BARE_VEHICLE.finditer(text):
        if any(a["type"] == "travel" or re.search(rf"\b{match.group(1)}\b", a["label"], re.I)
               for a in reading["new_activities"]) or int(match.group(2)) >= 24:
            continue
        vehicle = match.group(1).lower()
        known = [interval(e)[0] for e in state["events"].values() if interval(e)]
        start = clock_in_context(int(match.group(2)), int(match.group(3) or 0), match.group(4),
                                 max(known) if known else None) % (24 * 60)
        label = f"taking the {vehicle}"
        later = [i for i, a in enumerate(reading["new_activities"]) if mentioned_at(a, text) > match.start()]
        reading["new_activities"].insert(min(later) if later else len(reading["new_activities"]), {
            "label": label, "refer_as": f"the {vehicle} ride", "type": "travel", "importance": "minor",
            "description": match.group(0).strip(), "start": to_clock(start), "end": None, "duration": None,
            "time_words": match.group(0).strip(), "approximate": False, "where": [], "what": [], "with_what": [],
            "with_whom": [], "alone": False, "spot": (match.start(1), text)})


def add_trip(state, reading, text):
    """'Actually, before class I walked to uni, about 15 minutes': Qwen gave only the class times and the walk was
    lost (live chat 3 December). A trip said in the message, when Qwen gave no trip, is a new travel activity."""
    # (also next to another trip Qwen gave: "then we walked to the library, studied until 6, I biked home" lost the
    # walk because the ride home was read, live chat 9; a trip to a place a trip of the reading goes to is that one)
    # (also one Qwen typed otherwise: 'walking to a bar' as leisure, live chat 16)
    trips = [a for a in reading["new_activities"] if a["type"] == "travel"
             or re.match(rf"({'|'.join(TRIP_VERB.values())})\s+to\b", a["label"], re.I)]
    for match in TRIP_SAID.finditer(text):
        verb = match.group(1).lower()
        place = match.group(2) if re.match(r"[A-Z]", match.group(2)) else match.group(2).lower()
        label = f"{TRIP_VERB.get(verb, 'taking the ' + verb.split()[-1])} to {place}"
        goes = {w[:4] for w in words(match.group(2)) if w not in STOPWORDS}
        # (a bare 'walking' Qwen gave for it takes the name: 'walking' "back to Noor's", live chat 18)
        bare = next((a for a in reading["new_activities"] if re.fullmatch(
            r"(walking|biking|cycling|driving|riding)", a["label"].strip(), re.I)
            and abs(mentioned_at(a, text) - match.start()) < 15), None)
        if bare is not None and not GOING_TO.match(bare["label"]):
            bare.update(label=label, refer_as=label, type="travel", where=[place])
            trips.append(bare)
            continue
        if any(same_activity(label, e["event_label"]) for e in state["events"].values()) \
                or re.match(r"home\b", match.group(2), re.I) or any(
                goes & {w[:4] for w in words(t["label"] + " " + " ".join(t["where"])) if w not in STOPWORDS}
                or abs(mentioned_at(t, text) - match.start()) < 15 for t in trips) \
                or (trips and not goes):
            continue                                   # (going home has its own rule, add_trip_home)
        later = [i for i, a in enumerate(reading["new_activities"]) if match.start() < mentioned_at(a, text) < len(text)]
        reading["new_activities"].insert(min(later) if later else len(reading["new_activities"]), {
            "label": label, "refer_as": label, "type": "travel", "importance": "minor", "description": match.group(0),
            "start": None, "end": None, "duration": None, "time_words": None, "approximate": False,
            "where": [place], "what": [], "with_what": [], "with_whom": [], "alone": False})


TRIP_THERE = re.compile(r"\b(walked|biked|cycled|drove|rode|took the (?:bus|train|tram|metro))\s+(?:over\s+)?there\b",
                        re.I)


def trip_there(state, reading, text):
    """'ugh like 45 min, had a filling. biked there, took 15 min or so', asked about the dentist appointment at 10:
    Qwen gave no ride and it was lost (live chat 21). A trip "there" in an answer about an activity goes to that
    activity's place, right before it; a length in its clause is its own, and it ends when that activity starts."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = TRIP_THERE.search(text)
    if not match or goal.get("kind") != "fields" or focus not in state["events"]:
        return
    if any(a["type"] == "travel" or 0 <= mentioned_at(a, text) - match.start() < 15 for a in reading["new_activities"]):
        return
    event = state["events"][focus]
    place = (event["where"] or [event["event_label"]])[0]
    verb = match.group(1).lower()
    label = f"{TRIP_VERB.get(verb, 'taking the ' + verb.split()[-1])} to {place}"
    if any(same_activity(label, e["event_label"]) for e in state["events"].values()):
        return
    clause = re.split(r"[.;!?]|\b(?:and\s+)?then\b", text[match.end():], maxsplit=1)[0]
    minutes = minutes_in(clause)
    start = to_minutes(event["start"])
    trip = {"label": label, "refer_as": label, "type": "travel", "importance": "minor",
            "description": match.group(0), "start": None, "end": None, "duration": minutes, "time_words": None,
            "approximate": True, "where": [place], "what": [], "with_what": [], "with_whom": [], "alone": False,
            "precedes": focus}
    if event.get("after") in state["events"]:
        trip["follows"] = event["after"]
    if minutes and start is not None:
        trip.update(start=to_clock(start - minutes), end=event["start"])
    reading["new_activities"].append(trip)


WORKOUT = re.compile(r"(?:working\s+out|work\s*out|exercis\w*|training|lifting|weights)\b", re.I)


def workout_of_focus(state, reading, text):
    """'went straight after, biked there in 10 min. did legs and some cardio', asked when the gym started: Qwen made a
    'working out' of its own after the gym (live chat 39). In an answer about a sport activity, a bare workout
    without clocks of its own is what was done there. Narrow: only these generic workout labels."""
    goal = state["agenda"].get("goal") or {}
    focus = state["events"].get(goal.get("event_id") or "")
    if goal.get("kind") != "fields" or not focus or focus.get("event_type") != "sport":
        return
    for activity in list(reading["new_activities"]):
        if WORKOUT.match(activity["label"]) and not activity["start"] and not activity["end"] \
                and not WORKOUT.match(focus["event_label"]):
            reading["new_activities"].remove(activity)
            said = re.sub(r"^(?:I\s+)?(?:did|do|was\s+doing)\s+", "", activity.get("description") or "", flags=re.I)
            what = [said.strip(" .")] if said.strip(" .") and len(said) < 40 else list(activity["what"])
            reading["updates"].append({"event_id": goal["event_id"], "correction": False, "start": None, "end": None,
                                       "duration": None, "time_words": None, "approximate": True, "where": [],
                                       "what": what, "with_what": [], "with_whom": [], "alone": False})


def while_doing(state, reading, text):
    """'pretty much right after waking, half an hour or so, scrolling my phone', asked about breakfast: Qwen made
    'scrolling phone' an activity without a time (live chat 22). In the first sentence of an answer about an
    activity, a bare -ing doing after a comma, without a time of its own, is what was done during that activity."""
    # "then coffee in the kitchen, maybe 10 min, while checking my lesson plans": Qwen made the checking an
    # activity of its own, later put at school (live chat 38). What is told after 'while', with no time of its own, is
    # done during the new activity told before it in that sentence.
    for activity in list(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        if spot >= len(text) or not re.search(r"\bwhile\s+(?:I\s+was\s+|we\s+were\s+)?$", text[max(0, spot - 20):spot], re.I) \
                or activity["start"] or activity["end"] \
                or re.match(r"(?:watch|listen|read|scroll)", activity["label"], re.I):   # (see ate_while)
            continue
        sentence = max([m.end() for m in re.finditer(r"[;!?]|\.(?!\d)", text[:spot])] or [0])
        during = [a for a in reading["new_activities"] if a is not activity and sentence <= mentioned_at(a, text) < spot]
        if during:
            host = max(during, key=lambda a: mentioned_at(a, text))
            reading["new_activities"].remove(activity)
            host["what"] = [*host["what"], activity["label"]]
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"]:
        return
    first = re.search(r"[.;!?](\s|$)", text)
    end = first.start() if first else len(text)
    for activity in list(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        doing = re.match(r"([a-z]+ing)\b([^,.;!?]*)", text[spot:end], re.I)
        if spot >= end or not doing or not re.search(r",\s*$", text[:spot]) \
                or activity["start"] or activity["duration"] or activity["end"]:
            continue
        reading["new_activities"].remove(activity)
        # (the subject of its length is the activity asked about told again, not a thing done in it: "right after I
        # woke up, cooking and eating took like 40 minutes", asked about breakfast, live chat 50)
        if re.match(r"(?:\s+and\s+[a-z]+ing)?\s+(?:took|takes|lasted|was)\b", doing.group(2), re.I):
            continue
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = blank_update(focus)
            reading["updates"].append(update)
        update["what"].append(activity["label"])


def the_whole_time(state, reading, text):
    """'took me maybe 30 min cuz i was scrolling my phone the whole time', asked about breakfast: Qwen made the
    scrolling a new activity of the same 30 minutes, put after the breakfast (live chat 46). A doing said with "the
    whole time / the entire time" and no clock of its own went on during the activity asked about (or the one told
    before it in that sentence), so it is part of it, not an activity after it."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    for activity in list(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        sentence = max([m.end() for m in re.finditer(r"[;!?]|\.(?!\d)", text[:spot])] or [0])
        close = re.search(r"[;!?]|\.(?!\d)", text[spot:])
        clause = text[spot:spot + close.start()] if close else text[spot:]
        if spot >= len(text) or activity["start"] and exact_clock_said(activity["start"], text) \
                or not re.search(r"\b(?:the\s+(?:whole|entire)\s+(?:time|while)|all\s+the\s+time)\b", clause, re.I):
            continue
        during = [a for a in reading["new_activities"] if a is not activity and sentence <= mentioned_at(a, text) < spot]
        if during:
            host = max(during, key=lambda a: mentioned_at(a, text))
            host["what"] = [*host["what"], activity["label"]]
        elif goal.get("kind") == "fields" and focus in state["events"]:
            update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
            if update is None:
                update = blank_update(focus)
                reading["updates"].append(update)
            update["what"].append(activity["label"])
        else:
            continue
        reading["new_activities"].remove(activity)


PURPOSE_VERBS = {"look": "looking", "help": "helping", "visit": "visiting", "see": "seeing", "pick": "picking",
                 "drop": "dropping", "meet": "meeting", "watch": "watching", "babysit": "babysitting",
                 "check": "checking", "fix": "fixing", "collect": "collecting", "feed": "feeding", "clean": "cleaning",
                 "care": "caring", "celebrate": "celebrating", "attend": "attending", "play": "playing",
                 "study": "studying", "train": "training", "vote": "voting", "donate": "donating"}
TRIP_PURPOSE = re.compile(r"\b(?:took|drove|biked|cycled|walked|went|rode|flew|came|headed|ran|hopped)\b[^.;!?]{0,60}?"
                          r"\bto\s+(" + "|".join(PURPOSE_VERBS) + r")\s+([^,.;!?]{2,40}?)(?=\s*(?:[,.;!?]|$|\band\b|"
                          r"\bthen\b|\bbecause\b|\bsince\b|\bas\b))", re.I)


def trip_purpose(reading, text):
    """'then took the bus to my daughter's at 8 to look after my grandson Finn': Qwen gave the bus and not the
    babysitting, the main part of the day (live chat 23). What a trip was made to do ("to look after", "to help", "to
    visit", "to pick up") is an activity of its own right after the trip, when the reading has none there."""
    news = reading["new_activities"]
    for match in TRIP_PURPOSE.finditer(text):
        trip = next((a for a in news if a["type"] == "travel" and mentioned_at(a, text) <= match.start(1)), None)
        if trip is None or any(match.start() <= mentioned_at(a, text) <= match.end() + 5 and a is not trip
                               for a in news):
            continue
        rest = match.group(2).strip()
        label = f"{PURPOSE_VERBS[match.group(1).lower()]} {rest}"
        people = [m.group(0) for m in re.finditer(r"\b(?:my|our|his|her)\s+[a-z]+(?:\s+(?-i:[A-Z][a-z]+))?"
                                                  r"|\b(?-i:[A-Z][a-z]+)\b", rest, re.I)
                  if not re.fullmatch(r"(?:my|our|his|her)\s+(?:car|bike|place|house|flat|home|stuff|things)", m.group(0),
                                      re.I)]
        news.insert(news.index(trip) + 1, {
            "label": label, "refer_as": label, "type": "family" if re.search(
                r"\b(grand\w+|son|daughter|mum|mom|dad|mother|father|kids?|children|sister|brother|aunt|uncle|"
                r"nephew|niece)\b", rest, re.I) else "social",
            "importance": "major", "description": f"to {match.group(1).lower()} {rest}",
            "start": None, "end": None, "duration": None, "time_words": None, "approximate": False,
            "where": list(trip["where"]), "what": [], "with_what": [],
            "with_whom": [{"mention": p, "person": p} for p in people], "alone": False})


MEAL_FOR = re.compile(r"\b(?:had|ate|grabbed|got|made)\s+(?:just\s+|only\s+)?(?:a|an|some)?\s*([a-z]+(?:\s+[a-z]+)?)"
                      r"\s+for\s+(breakfast|brunch|lunch|dinner|supper)\b", re.I)


def meal_for(state, reading, text):
    """'had a sandwich for dinner and watched a football match on tv till 10': Qwen read no meal, and gave 'sandwich
    for dinner' to the drive home before it (live chat 23). "had X for <meal>" is that meal, eating X, when the reading
    has no meal and the day no such meal yet."""
    for match in MEAL_FOR.finditer(text):
        meal, food = match.group(2).lower(), match.group(1).lower()
        if any(a["type"] == "meal" or re.search(rf"\b{meal}\b", a["label"], re.I) for a in reading["new_activities"]) \
                or any(re.search(rf"\b{meal}\b", e["event_label"], re.I) for e in state["events"].values()):
            continue
        for item in reading["new_activities"] + reading["updates"]:
            item["what"] = [t for t in item["what"] if food not in t.lower() and meal not in t.lower()]
        later = [i for i, a in enumerate(reading["new_activities"]) if mentioned_at(a, text) > match.start()]
        reading["new_activities"].insert(min(later) if later else len(reading["new_activities"]), {
            "label": meal, "refer_as": f"your {meal}", "type": "meal", "importance": "major",
            "description": match.group(0), "start": None, "end": None, "duration": None, "time_words": None,
            "approximate": False, "where": [], "what": [food], "with_what": [], "with_whom": [], "alone": False})


BREAKFAST_FOODS = r"eggs?|toast|pancakes?|oatmeal|porridge|cereal|omelet(?:te)?|bagels?|waffles?|yogh?urt|muesli|granola"
MADE_FOOD = re.compile(rf"\b(?:made|cooked|fixed|had)\s+(?:some\s+|myself\s+|me\s+|a\s+)?((?:[a-z]+\s+)?(?:{BREAKFAST_FOODS})"
                       rf"(?:\s*(?:,|and|&|\+)\s*(?:some\s+|a\s+)?[a-z]+)*)", re.I)


def made_breakfast(state, reading, text):
    """'late lol, like 11. had a gig last nite so i slept in. made eggs and coffee, ate on the balcony': Qwen read only
    the waking, and its listing a 'sleep' at the back garden (live chat 46). Breakfast food made or had, told while
    the day has only its waking and no meal, is the breakfast; "ate on/at/in the X" is its place."""
    if any(a["type"] == "meal" for a in reading["new_activities"]) \
            or any(e["event_type"] == "meal" for e in state["events"].values()) \
            or not any(WAKE.search(e["event_label"]) for e in state["events"].values()) \
            and not any(WAKE.search(a["label"]) for a in reading["new_activities"]):
        return
    match = MADE_FOOD.search(text)
    if not match:
        return
    foods = [f.strip() for f in re.split(r"\s*(?:,|\band\b|&|\+)\s*", match.group(1)) if f.strip()]
    foods = [re.sub(r"^(?:some|a)\s+", "", f) for f in foods if f.lower() not in STOPWORDS and not re.match(
        r"(?:ate|then|went|i)\b", f, re.I)]
    place = re.search(r"\b(?:ate|eaten|had\s+it)\s+(?:it\s+)?(?:on|at|in|out\s+on)\s+(?:the|my|our)\s+([a-z]+)", text[match.start():], re.I)
    for activity in list(reading["new_activities"]):
        # (what Qwen made of those foods: a 'making coffee' or a 'cooking eggs' is part of it)
        if not activity.get("start") and any(f.split()[-1].lower() in activity["label"].lower() for f in foods):
            reading["new_activities"].remove(activity)
    later = [i for i, a in enumerate(reading["new_activities"]) if mentioned_at(a, text) > match.start()]
    reading["new_activities"].insert(min(later) if later else len(reading["new_activities"]), {
        "label": "breakfast", "refer_as": "your breakfast", "type": "meal", "importance": "major",
        "description": match.group(0), "start": None, "end": None, "duration": None, "time_words": None,
        "approximate": False, "where": [place.group(1).lower()] if place else [], "what": foods, "with_what": [],
        "with_whom": [], "alone": False, "spot": (match.start(), text)})


EAT_AT = re.compile(r"\b(?:we|i)\s+(?:eat|ate|have|had)\s+(?:(?:the\s+|our\s+)?(?:dinner|lunch|breakfast|supper)\s+)?"
                    r"(?:at|around|about)\s+(?:about\s+|around\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b"
                    r"(?!\s*(?:min|minutes?|hours?))", re.I)


def eat_at(state, reading, text):
    """'at six I cook dinner for the family. We eat at 7, with Luis and my son Mateo': Qwen gave the meal 18:00, which
    was dropped, so it went untimed as a snack, and the cooking kept Mateo (live chat 49). "we/I eat at <clock>" is the
    one new meal's start when it has none said; the people named after it in that sentence are the meal's, not of the
    other activities told before it."""
    matches = list(EAT_AT.finditer(text))
    meals = [a for a in reading["new_activities"] if a["type"] == "meal"
             and not (a["start"] and exact_clock_said(a["start"], text))]
    if len(matches) != 1 or len(meals) != 1 or int(matches[0].group(1)) >= 24:
        return
    match, meal = matches[0], meals[0]
    timed = [interval(e)[0] for e in state["events"].values() if interval(e)]
    timed += [to_minutes(a["start"]) for a in reading["new_activities"] if a["start"] and a is not meal]
    start = clock_in_context(int(match.group(1)), int(match.group(2) or 0), match.group(3),
                             max(timed) if timed else None) % (24 * 60)
    if any(a is not meal and a["start"] == to_clock(start) for a in reading["new_activities"]):
        return
    meal.update(start=to_clock(start), end=None, duration=None, time_words=match.group(0))
    stop = re.search(r"[.;!?](?:\s|$)", text[match.end():])
    after = text[match.end():match.end() + stop.start() if stop else None]
    for person in meal["with_whom"]:
        name = person_name(person) if isinstance(person, dict) else str(person)
        last = name.split()[-1] if name else ""
        if last and re.search(rf"\b{re.escape(last)}\b", after) \
                and len(re.findall(rf"\b{re.escape(last)}\b", text)) == 1:
            for other in reading["new_activities"]:
                if other is not meal and mentioned_at(other, text) < match.start():
                    other["with_whom"] = [p for p in other["with_whom"] if not re.search(
                        rf"\b{re.escape(last)}\b", person_name(p) if isinstance(p, dict) else str(p))]


def answer_of_focus(state, reading, text):
    """'In our kitchen, alone, Joy came home just before we ate', asked where the cooking was and who was there:
    Qwen gave Joy to the cooking (live chat 50). With 'alone' said, a person said to come (home) just before or
    after it was not there."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] \
            or not {"where", "with_whom"} & set(goal.get("fields", [])):
        return
    if not re.search(r"\b(?:alone|on my own|by myself)\b", text, re.I):
        return
    for update in reading["updates"]:
        if update["event_id"] != focus:
            continue
        later = [p for p in update["with_whom"] if re.search(
            rf"\b{re.escape(person_name(p).split()[-1] if person_name(p) else '-')}\s+(?:came|got|arrived|joined|"
            # (not one who came in during it: "he came home while I was cooking so we ate together", live chat 13)
            # (nor "alone at first, Jan came in around 7 and helped a bit": only one who came just before or after it)
            r"showed\s+up)\b(?![^.;!?]*\bwhile\b)(?=[^.;!?]*\b(?:before|after)\b)", text, re.I)]
        if later:
            update["with_whom"] = [p for p in update["with_whom"] if p not in later]
            update["alone"] = not update["with_whom"]


def borrowed_place(state, reading, text):
    """'First I clean the operating rooms with my colleague Fatima, then at 10 we have a break of fifteen minutes':
    Qwen gave the break the operating rooms too (live chat 49). A place said once, inside an earlier new activity's
    own clause and not in this one's, is that earlier activity's, not this one's."""
    activities = reading["new_activities"]
    spots = [mentioned_at(a, text) for a in activities]
    for i, activity in enumerate(activities):
        if spots[i] >= len(text):
            continue
        clause = re.split(r"[.;!?]|,\s*(?:then|and then)\b|\bthen\b", text[spots[i]:], maxsplit=1)[0]
        for place in list(activity["where"]):
            said = [m.start() for m in re.finditer(rf"\b{re.escape(place)}\b", text, re.I)]
            # (with a clause break between: not the board meeting of "cycled to the allotment club for the board
            # meeting", live chat 45)
            if len(said) != 1 or re.search(rf"\b{re.escape(place)}\b", clause, re.I) \
                    or not re.search(r"[.;!?]|\bthen\b", text[said[0]:spots[i]], re.I):
                continue
            if any(j != i and spots[j] < spots[i] and spots[j] <= said[0] < spots[i]
                   and any(place.lower() == p.lower() for p in other["where"])
                   for j, other in enumerate(activities)):
                activity["where"].remove(place)


def what_of_focus(state, reading, text):
    """'ugh like 45 min, had a filling', asked about the dentist appointment: Qwen gave the filling to the
    appointment's things and also as a new activity, which got a length of its own (live chat 21). A new activity
    told without a clock whose name is only a thing of the activity asked about is that thing, not an activity."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"]:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    things = {root(w) for t in state["events"][focus]["what"] + (update["what"] if update else [])
              for w in words(t) if w not in STOPWORDS}
    for activity in list(reading["new_activities"]):
        content = {root(w) for w in words(activity["label"]) if w not in STOPWORDS and w not in LIGHT_VERBS}
        # (not one told as what came next: "after that we did a crossword", live chat 27; Qwen's thing of the focus
        # goes then)
        spot = mentioned_at(activity, text)
        # (nor one told "between the walk and lunch I did laundry", asked how long lunch was, live chat 41)
        if spot < len(text) and re.search(r"\b(after that|afterwards|after|then|later)\b[^.;!?]{0,15}$|"
                                          r"\bbetween\b[^.;!?]{0,40}$", text[:spot], re.I):
            if update:
                update["what"] = [t for t in update["what"] if not {root(w) for w in words(t)} & content]
            continue
        if content and content <= things and not (activity["start"] and clock_said(activity["start"], text)) \
                and not activity.get("precedes"):
            reading["new_activities"].remove(activity)
            # (its company said with it goes to the focus: "first I clean the operating rooms with my colleague
            # Fatima", asked how long work was, live chat 49)
            clause = re.split(r"[.;!?,]|\bthen\b", text[spot:], maxsplit=1)[0] if spot < len(text) else ""
            if update and activity["with_whom"] and not update["with_whom"] and re.search(r"\bwith\b", clause, re.I):
                update["with_whom"] = [p for p in activity["with_whom"] if isinstance(p, dict) and re.search(
                    rf"\b{re.escape(p.get('person') or '')}\b", clause, re.I)]
                if update["with_whom"]:
                    update["alone"] = False


def focus_length_said(state, reading, text):
    """'kitchen, yeah with her, quick 10 min break from her calls', asked where the coffee was: Qwen gave 20 minutes,
    which was dropped as unsaid, and the 10 said was lost (live chat 31). In an answer about the activity asked
    about, with nothing new told, the one length said is its length."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"]:
        return
    # (with new activities told after its first sentence: "so we had ten minutes together. Then he left and I read the
    # paper", asked who was at breakfast, live chat 33)
    head = text
    if reading["new_activities"]:
        stop = re.search(r"[.;!?](?:\s|$)", text)
        head = text[:stop.start()] if stop else ""
        if not head or any(mentioned_at(a, text) < len(head) for a in reading["new_activities"]):
            return
    # (a length worked out, not said: the coffee "before the gym" filled the 20 minutes up to it)
    # (said in its own sentence: "... coffee and a banana before the gym. oh and the uber ride was like 20 min")
    event = state["events"][focus]
    own = []
    for told in event.get("human_turn", []):
        spot = mentioned_at({"label": event["event_label"], "description": event.get("description", "")},
                            told["utterance"])
        if spot < len(told["utterance"]):
            stop = re.search(r"[.;!?](?:\s|$)", told["utterance"][spot:])
            own.append(told["utterance"][spot:spot + stop.start() if stop else None])
        else:
            own.append(told["utterance"])
    if event.get("how_long") is not None and duration_said(
            {"duration": event["how_long"], "start": None, "end": None}, " ".join(own)):
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None or any(u is not update for u in reading["updates"]) or (
            update.get("duration") and duration_said({**update, "start": None, "end": None}, text)):
        return
    lengths = re.findall(r"\b(?:\d+|five|ten|fifteen|twenty|thirty|forty|forty-five|two|three)\s*"
                         r"(?:min|mins|minutes|hours?|hrs?)\b|\bhalf an hour\b|\ban hour\b", head, re.I)
    # (not when another known activity is named: "nobody I knew really. lunch was maybe an hour and a half", asked
    # about the exam, live chat 24)
    others = any(mentioned_at({"label": e["event_label"], "description": ""}, head) < len(head)
                 for ref, e in state["events"].items() if ref != focus)
    if len(lengths) == 1 and not others \
            and not re.search(r"\b(later|ago|after|before|earlier|away|drive|walk|ride)\b", head, re.I):
        update["duration"] = minutes_in(lengths[0])


def answer_to_focus(state, reading, text):
    """Asked "What time did the run start?", "At 18:30" was given by Qwen to the train home before it (live chat
    3 December). An update of another activity that the message does not name, while the activity asked about
    gets nothing, is the answer about the activity asked about."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] or reading["new_activities"] \
            or any(u["event_id"] == focus for u in reading["updates"]):
        return
    for update in reading["updates"]:
        other = state["events"].get(update["event_id"])
        if not other:
            continue
        named = any(re.search(rf"\b{re.escape(w[:4])}", text, re.I) for w in words(other["event_label"])
                    if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 2)
        if not named:
            update["event_id"] = focus
            break


WHILE_KNOWN = re.compile(r"\bwhile\s+(?:I\s+was\s+|we\s+were\s+|I\s+|we\s+)?([a-z]+(?:\s+(?!not\b|after\b|before\b)[a-z]+)?)",
                         re.I)


def while_known(state, reading, text):
    """'No, I watched the news while I was eating, not after', asked how long the news after breakfast lasted: the
    news stayed after breakfast (live chat 50). In an answer about the activity asked about, "while <a known
    activity>" puts it at that one's start."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"]:
        return
    match = WHILE_KNOWN.search(text)
    if not match:
        return
    doing = match.group(1)
    order = chronological(state)
    hosts = [r for r in order[:order.index(focus)] if interval(state["events"][r]) and (
        names_event(doing, state["events"][r]) or (state["events"][r]["event_type"] == "meal" and re.match(
            r"(?:eating|having\s+(?:breakfast|lunch|dinner|it|them))\b", doing, re.I)))]
    if not hosts:
        return
    start = to_clock(interval(state["events"][hosts[-1]])[0])
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    update.update(start=start, end=None, correction=True, approximate=True, time_words=match.group(0))
    if update["duration"] and not duration_said(update, text):
        update["duration"] = None
    # (and is where and with whom that one was, unless said otherwise)
    host = state["events"][hosts[-1]]
    if not update["where"] and not state["events"][focus]["where"]:
        update["where"] = list(host["where"])
    if not update["with_whom"] and not update["alone"]:
        update["with_whom"] = list(host["with_whom"])
        update["alone"] = host["status"].get("with_whom") == "explicit_none"


def blank_update(ref):
    return {"event_id": ref, "correction": False, "start": None, "end": None, "duration": None, "time_words": None,
            "approximate": False, "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False}


def opening_answer(state, reading, text):
    """Asked when the loading started and how long it took: "around 4:45, took about 20 minutes. oh wait, actually I
    got up at 4:20, not 4:30, I had a quick shower first" -- Qwen gave the loading 4:20 and the shower the 20 minutes
    (live chat 11). A clock that opens the answer, and a length in that first sentence, are the activity asked
    about; other activities of the message lose them."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    # (a length that opens the answer about how long: "15 minutes, I ate it on the steps outside. after the library
    # ..." -- Qwen gave the 15 minutes to a 'sandwich' that was then taken as the one asked about, live chat 13)
    opens_length = re.match(r"\W*(?:about\s+|around\s+|like\s+|maybe\s+|roughly\s+)?(?:\d+|an?|half an?)\s*"
                            r"(?:minutes?|mins?|hours?|hrs?)\b", text, re.I)
    if goal.get("kind") == "fields" and focus in state["events"] and "how_long" in goal.get("fields", []) \
            and opens_length and minutes_in(opens_length.group(0)):
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = blank_update(focus)
            reading["updates"].append(update)
        if not (update["duration"] or update["end"]):
            update.update(duration=minutes_in(opens_length.group(0)), time_words=opens_length.group(0).strip())
    # (or a guessed start put right: "nah more like 2, i had a quick shower first", asked how long the loading took
    # after "I guess it began around 13:30", live chat 46: Qwen gave the 14:00 to the shower)
    corrects = re.match(r"\W*(?:no|nah|nope|not\s+really)\W+(?:it\s+was\s+|i\s+think\s+)?(?:more\s+like|closer\s+to|"
                        r"actually|rather)\s+(?=(?:at\s+|around\s+|about\s+)?\d)", text, re.I)
    if goal.get("kind") != "fields" or focus not in state["events"] \
            or "start" not in goal.get("fields", []) and not (corrects and state["events"][focus]["approximate"]):
        return
    opening = re.match(r"\W*(?:at\s+|around\s+|about\s+|like\s+|maybe\s+|by\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b"
                       r"(?!\s*(?:minutes?|mins?|hours?|hrs?)\b)", text[corrects.end():] if corrects else text, re.I)
    if not opening or int(opening.group(1)) >= 24 or int(opening.group(2) or 0) >= 60:
        return
    first = re.split(r"[.;!?]\s", text, maxsplit=1)[0]
    clock = to_clock(clock_in_context(int(opening.group(1)), int(opening.group(2) or 0), opening.group(3),
                                      about_when(state, focus)) % (24 * 60))
    length = minutes_in(first[opening.end() + (corrects.end() if corrects else 0):]) \
        if "how_long" in goal.get("fields", []) else None
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    if update["start"] != clock:
        update.update(start=clock, time_words=update["time_words"] or first)
    if length and not update["end"]:
        update["duration"] = length
    for item in reading["new_activities"] + reading["updates"]:
        if item is update:
            continue
        if item.get("start") == clock:
            item["start"] = None
        # (a new activity only when told after that first sentence)
        if length and item.get("duration") == length \
                and ("label" not in item or mentioned_at(item, text) >= len(first)):
            item["duration"] = None


def asked_clock(state, reading, text):
    """Asked what time an activity was, "Coffee was at 5 pm and it took 45 minutes": Qwen gave the coffee 15:00, which
    the message does not say, so the time was dropped and the coffee left without one (Martín's spoken test, 8
    December). The one clock time of the answer is the asked activity's start."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] or "start" not in (goal.get("fields") or []):
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None or not update["start"] or clock_said(update["start"], text) or reading["new_activities"]:
        return
    clocks = list(re.finditer(r"\b(?:at|around|about|by)\s+(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?\s?m\.?|p\.?\s?m\.?)?",
                              text, re.I))
    if len(clocks) != 1 or int(clocks[0].group(1)) > 23 or int(clocks[0].group(2) or 0) > 59:
        return
    match = clocks[0]
    meridiem = re.sub(r"[^ap]", "", (match.group(3) or "").lower()) or None
    minutes = clock_in_context(int(match.group(1)), int(match.group(2) or 0),
                               {"a": "am", "p": "pm"}.get(meridiem), about_when(state, focus))
    update.update(start=to_clock(minutes % (24 * 60)), time_words=match.group(0))


PARTS_OF_DAY = [(r"\b(?:in\s+the\s+)?morning\b", 4 * 60, 12 * 60), (r"\b(?:in\s+the\s+)?afternoon\b", 12 * 60, 18 * 60),
                (r"\b(?:in\s+the\s+)?evening\b|\btonight\b", 17 * 60, 24 * 60), (r"\bat\s+night\b", 20 * 60, 28 * 60)]


def which_of_named(state, named, said):
    """Of several known activities with the name said, the one at the clock or in the part of the day said right after
    it ("no breakfast at 9:20", "no breakfast in the evening"); all of them when nothing tells them apart."""
    clock = re.search(r"\b(?:at|around|about)\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?", said, re.I)
    starts = {r: to_minutes(state["events"][r]["start"]) for r in named}
    if clock and int(clock.group(1)) < 24:
        hour, minute = int(clock.group(1)), int(clock.group(2) or 0)
        pm = (clock.group(3) or "").lower().startswith("p")
        times = [(hour % 12 + 12) * 60 + minute] if pm else [hour * 60 + minute] + ([(hour + 12) * 60 + minute]
                                                                                  if hour < 12 else [])
        off = {r: min(abs(starts[r] - t) for t in times) for r in named if starts[r] is not None}
        close = [r for r in off if off[r] <= 30]
        if close:
            # "no breakfast at 9:20" with one at 09:30 and one at 21:20: the one right at the clock
            return [r for r in close if off[r] == min(off[c] for c in close)]
    for pattern, begin, end in PARTS_OF_DAY:
        if re.search(pattern, said, re.I):
            inside = [r for r in named if starts[r] is not None
                      and (begin <= starts[r] < end or begin <= starts[r] + 24 * 60 < end)]
            if inside:
                return inside
    return named


def not_person(state, text, turn):
    """"And the video call was with my own mother Elena and the kids, not Mehmet's mother": Elena was added to the call,
    and Mehmet's mother stayed (live test as Sofia, 9 December). A person said with 'not' in a sentence about one known
    activity is taken off that activity."""
    for sentence in re.findall(r"[^.;!?]+", text):
        for match in re.finditer(r"\bnot\s+((?:(?:my|his|her|our|their|the)\s+)?[a-z][\w']*(?:\s+[a-z]+)?)", sentence,
                                 re.I):
            said = {w for w in re.findall(r"[a-z]+", match.group(1).lower())
                    if w not in STOPWORDS and w not in ("s", "own") and len(w) > 2}
            rest = sentence[:match.start()] + sentence[match.end():]
            events = [r for r, e in state["events"].items() if names_event(rest, e)
                      and any(said <= set(re.findall(r"[a-z]+", str(p.get("mention") if isinstance(p, dict) else p).lower()))
                              or said <= set(re.findall(r"[a-z]+", person_name(p).lower())) for p in e["with_whom"])]
            if not said or len(events) != 1:
                continue
            event = state["events"][events[0]]
            kept = []
            for p in event["with_whom"]:
                name = person_name(p)
                if said <= set(re.findall(r"[a-z]+", name.lower())):
                    # (one said with others: 'Mehmet's mother and the kids' keeps 'the kids')
                    left = re.sub(rf"^.*?{re.escape(match.group(1).split()[-1])}\W*(?:and\s+)?", "", name, flags=re.I).strip()
                    if left and left.lower() != name.lower() and not any(left.lower() == person_name(q).lower()
                                                                         for q in event["with_whom"]):
                        kept.append(left)
                    continue
                kept.append(p)
            if kept != event["with_whom"]:
                record(state, events[0], "with_whom", kept, turn, correction=True)


def denied_activity(state, reading, text, turn):
    """Asked about the midday 'studying' (made of "We had an app in the coach", speech for 'a nap on the couch'),
    the answer "Did not study." kept it in the day (Martín's spoken test, 8 December). An answer that only says the
    asked activity was not done takes it out of the day."""
    goal = state["agenda"].get("goal") or {}
    ref = goal.get("event_id")
    # ("There was no visit from Gerda, she is my wife": a known activity said not to have been, anywhere in the
    # message, live test as Henk, 8 December)
    # (each one said: "There was no breakfast at 10:50, that was a coffee break. And there was no gym at 6:15, ...",
    # live test as Emma, 9 December: only the first was taken out)
    denials = list(re.finditer(r"\bthere\s+(?:was|were)\s*(?:no|n'?t\s+(?:a|an|any))\s+([a-z]+(?:\s+[a-z]+)?)", text,
                               re.I))
    for no_such in denials[:-1]:
        named = [r for r, e in state["events"].items() if names_event(no_such.group(1), e)]
        if len(named) > 1:
            said = text[no_such.start(1):]
            named = which_of_named(state, named, said[:re.search(r"[.;!?](?:\s|$)|$", said).end()])
        if len(named) == 1:
            deny_one(state, reading, text, turn, no_such, named[0])
    no_such = denials[-1] if denials else None
    named = [r for r, e in state["events"].items() if no_such and names_event(no_such.group(1), e)]
    # (with two of that name, the one of the time said: "There was no breakfast in the evening, that was the dessert"
    # with breakfast known at 07:30 and at 21:20, live test as Sofia, 9 December; or "no breakfast at 9:20")
    if len(named) > 1:
        # (from the name on: "no breakfast at 9:20" is read as the name "breakfast at")
        said = text[no_such.start(1):]
        named = which_of_named(state, named, said[:re.search(r"[.;!?](?:\s|$)|$", said).end()])
    if len(named) == 1:
        deny_one(state, reading, text, turn, no_such, named[0])
        return
    else:
        if ref not in state["events"] or reading["new_activities"]:
            return
        denial = re.fullmatch(r"\W*(?:no\W+)?(?:i\s+|we\s+)?(?:did\s*n[o']?t|didn'?t|never|have\s*n'?t|haven'?t)\s+"
                              r"(?:really\s+|even\s+|actually\s+)?(\w+)(?:\s+(?:at\s+all|then|that))?\W*", text, re.I)
        if not denial:
            return
        said = denial.group(1).lower()
        label = [w for w in words(state["events"][ref]["event_label"]) if w not in STOPWORDS and w not in LIGHT_VERBS]
        stem = lambda w: re.sub(r"(?:ying|ing|ied|ed|ies|y|e|s)$", "", w)  # noqa: E731
        if not label or not (stem(said) == stem(label[0]) or (len(said) > 3 and label[0].startswith(said[:4]))):
            return
    remove_event(state, reading, ref, turn)


def deny_one(state, reading, text, turn, no_such, ref):
    """"There was no X": the known X is taken out, and what was told for it is no new activity. When the sentence says
    what it was instead, and that is no known activity ("There was no breakfast at 10:50, that was a coffee break", live
    test as Emma, 9 December: the breakfast was taken out and the coffee break lost), X is named so."""
    end = re.search(r"[.;!?](?:\s|$)|$", text[no_such.end():]).start() + no_such.end()
    rest = text[no_such.end():end]
    instead = re.search(r"\b(?:that|it)\s+was\s+(?:just\s+|only\s+|really\s+)?(?:a|an|the|my|our)\s+"
                        r"([a-z]+(?:\s+(?!of\b|at\b|with\b|in\b|and\b|for\b|on\b)[a-z]+)?)", rest, re.I)
    others = [e for r, e in state["events"].items() if r != ref]
    reading["new_activities"] = [a for a in reading["new_activities"]
                                 if not names_event(no_such.group(1), {"event_label": a["label"]})]
    # (a known one said by its own word: "that was the dessert of the dinner"; not 'coffee' for a breakfast)
    if instead and not any(set(words(rest)) & {w for w in words(e["event_label"]) if w not in STOPWORDS
                                               and w not in LIGHT_VERBS and len(w) > 2} for e in others):
        name = instead.group(1).lower()
        event = state["events"][ref]
        state["changes"].append({"event_id": ref, "field": "event_label", "old": event["event_label"], "new": name,
                                 "kind": "correction", "turn_id": turn})
        event["event_label"], event["refer_as"] = name, f"the {name}"
        # (and the new one Qwen made of it, at its time)
        reading["new_activities"] = [a for a in reading["new_activities"]
                                     if not names_event(name, {"event_label": a["label"]})]
        return
    remove_event(state, reading, ref, turn)


def remove_event(state, reading, ref, turn):
    gone = state["events"].pop(ref)
    for event in state["events"].values():
        if event.get("after") == ref:
            event["after"] = gone.get("after")
        if event.get("start_inferred") == ref:
            event["start_inferred"] = None
    agenda = state["agenda"]
    agenda["queue"] = [r for r in agenda["queue"] if r != ref]
    if agenda.get("focus") == ref:
        agenda["focus"] = gone.get("after")
    reading["updates"] = [u for u in reading["updates"] if u["event_id"] != ref]
    for person in state["people"].values():
        person["mentions"] = [m for m in person.get("mentions", []) if m.get("event_id") != ref]
    state["changes"].append({"event_id": ref, "field": "removed", "old": gone["event_label"], "new": None,
                             "kind": "removed", "turn_id": turn})


def trip_length_after(state, reading, text):
    """"After the gym, I went back home" and then, asked what came next, "It takes me 15 minutes.": the length of that
    ride was lost (Martín's spoken test, 8 December). A bare length right after a trip without one is its length."""
    goal = state["agenda"].get("goal") or {}
    ref = goal.get("event_id")
    # (also asked when it was: the length is what was said)
    if goal.get("kind") not in ("continue", "fields") or ref not in state["events"] \
            or state["events"][ref]["event_type"] != "travel" or state["events"][ref]["how_long"]:
        return
    match = re.fullmatch(r"\W*(?:(?:it|that|the ride|the trip)\s+)?(?:takes?|took|was|is|lasted)?\s*(?:me|us)?\s*"
                         r"(?:about|around|like|maybe|roughly)?\s*(?:(\d{1,3})\s*(?:minutes?|mins?)|(half an hour)|"
                         r"(an hour|one hour))\W*", text, re.I)
    if not match:
        return
    minutes = int(match.group(1)) if match.group(1) else 30 if match.group(2) else 60
    if not 0 < minutes <= 3 * 60:
        return
    label = state["events"][ref]["event_label"]
    reading["new_activities"] = [a for a in reading["new_activities"] if not (
        a["type"] == "travel" or same_activity(a["label"], label))]
    update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
    if update is None:
        update = blank_update(ref)
        reading["updates"].append(update)
    update.update(start=None, end=None, duration=minutes, time_words=match.group(0).strip())


def bare_until(state, reading, text):
    """"till 7:30 pm." alone, asked about the YouTube (where it was), was lost: no update at all (Martín's spoken
    test, 8 December). A bare 'until <clock>' is the end of the activity asked about."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = re.fullmatch(r"\W*(?:(?:it was|i was|that was|it went)\s+(?:on\s+)?)?(?:till|until|til|up to)\s+(?:about\s+|around\s+)?"
                         r"(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?\s?m\.?|p\.?\s?m\.?)?\W*", text, re.I)
    if not match or goal.get("kind") != "fields" or focus not in state["events"] or reading["new_activities"] \
            or int(match.group(1)) > 23 or int(match.group(2) or 0) > 59:
        return
    meridiem = re.sub(r"[^ap]", "", (match.group(3) or "").lower()) or None
    minutes = clock_in_context(int(match.group(1)), int(match.group(2) or 0), {"a": "am", "p": "pm"}.get(meridiem),
                               about_when(state, focus))
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    if not update["end"]:
        update.update(end=to_clock(minutes % (24 * 60)), time_words=match.group(0).strip())


def clock_correction(state, reading, text):
    """"actually I got up at 4:20, not 4:30" (live chat 11: lost; 4:20 went to the loading of the van). The known
    activity whose start was the second clock now starts at the first one; nothing else gets that clock."""
    for match in re.finditer(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\s*,?\s*(?:and\s+)?not\s+(?:at\s+)?"
                             r"(\d{1,2})(?:[:.](\d{2}))?\b", text, re.I):
        new = int(match.group(1)) * 60 + int(match.group(2) or 0)
        old = int(match.group(4)) * 60 + int(match.group(5) or 0)
        if new >= 24 * 60 or old >= 24 * 60:
            continue
        # (an end: "the nap was until 5:30 not 5", live chat 11: a second nap was made and the end stayed)
        until = re.search(r"\b(until|till|til|to)\s+(?:about\s+|around\s+)?$", text[:match.start()], re.I)
        if until:
            ends = [r for r, e in state["events"].items() if interval(e) and e["how_long"]
                    and interval(e)[1] % (12 * 60) == old % (12 * 60)]
            if len(ends) == 1:
                ref = ends[0]
                clock = to_clock((interval(state["events"][ref])[1] + (new % 720 - old % 720)) % (24 * 60))
                update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
                if update is None:
                    update = blank_update(ref)
                    reading["updates"].append(update)
                update.update(end=clock, duration=None, correction=True, time_words=match.group(0))
                first = next((root(w) for w in words(state["events"][ref]["event_label"]) if w not in STOPWORDS), "")
                for activity in list(reading["new_activities"]):
                    mine = next((root(w) for w in words(activity["label"]) if w not in STOPWORDS), "")
                    if mine and first and (mine.startswith(first) or first.startswith(mine)):
                        reading["new_activities"].remove(activity)
            continue
        known = [r for r, e in state["events"].items() if e["start"] is not None
                 and to_minutes(e["start"]) % (12 * 60) == old % (12 * 60) and not e.get("start_inferred")]
        if len(known) != 1:
            continue
        ref = known[0]
        clock = to_clock((to_minutes(state["events"][ref]["start"]) + (new % 720 - old % 720)) % (24 * 60))
        update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
        if update is None:
            update = blank_update(ref)
            reading["updates"].append(update)
        update.update(start=clock, correction=True, time_words=match.group(0))
        # (its end stays where the next activity starts: the drop-off "at 7:45, not 7:30" before work from 8 ends at
        # 8, live chat 19: it became 7:45-8:15 over the work)
        event, span = state["events"][ref], interval(state["events"][ref])
        shift = to_minutes(clock) - span[0] if span else 0
        if span and event["how_long"] and 0 < shift < event["how_long"] and not update.get("duration") \
                and not update.get("end") and any(interval(e) and interval(e)[0] == span[1]
                                                  for r, e in state["events"].items() if r != ref):
            update.update(duration=event["how_long"] - shift, _kept_end=True)
        for item in reading["new_activities"] + reading["updates"]:
            if item is not update and item.get("start") == clock:
                item["start"] = None
        # (the corrected activity named again is not a new one: "the school drop-off was actually at 7:45, not 7:30"
        # also gave a new 'drop-off' at 19:45, live chat 19)
        sentence = text.rfind(".", 0, match.start()) + 1
        for activity in list(reading["new_activities"]):
            start = to_minutes(activity.get("start"))
            if same_activity(activity["label"], state["events"][ref]["event_label"]) \
                    and (start is None or start % 720 == new % 720) and mentioned_at(activity, text) >= sentence:
                reading["new_activities"].remove(activity)


GOING_TO = re.compile(r"(going|walking|biking|cycling|driving|heading|getting|riding)\s+(to|back|home)\b", re.I)


def focus_retold(state, reading, text):
    """Asked when the beers started, "pretty much right after, like 11:15, at the bar next to campus": besides the
    update of the beers, Qwen added 'drinking at the bar' as a new activity (live chat 6, 4 December). In an answer
    about the activity in focus, a new activity whose doing is not said (only its place) is that activity."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"]:
        return
    # (also when Qwen gave the focus nothing: "alone, just me and the patients" became 'working with patients',
    # live chat 10)
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = {"event_id": focus, "correction": False, "start": None, "end": None, "duration": None,
                  "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                  "with_whom": [], "alone": False, "_unused": True}
    for activity in list(reading["new_activities"]):
        if activity.get("made_for"):
            continue    # (making the meal asked about is its own activity, see meal_made_and_eaten)
        # (a bare way of going, asked about a trip, is that trip: "right after the coffee, it's a 5 minute walk", asked
        # about going to the library, gave a 'walking' at 16:00, live chat 13)
        if (state["events"][focus]["event_type"] == "travel" or GOING_TO.match(state["events"][focus]["event_label"])) \
                and re.fullmatch(
                r"(walk|walking|bike ride|biking|cycling|ride|riding|drive|driving|commute|commuting|"
                # ("then I took the bus home, so around 7:35", asked when the way home was, live chat 50)
                r"(?:taking|took|catching|caught|riding)\s+(?:the\s+|a\s+)?(?:bus|tram|train|metro|subway|taxi|cab|uber))",
                activity["label"].strip(), re.I) and mentioned_at(activity, text) < len(text):
            reading["new_activities"].remove(activity)
            if not (update["duration"] or update["end"]) and activity["duration"] and duration_said(activity, text):
                update.update(duration=activity["duration"], time_words=activity["time_words"])
            if not update["start"] and activity["start"] and exact_clock_said(activity["start"], text):
                update.update(start=activity["start"], time_words=activity["time_words"] or update["time_words"],
                              approximate=activity["approximate"])
            vehicle = re.search(r"\b(bus|tram|train|metro|subway|taxi|cab|uber)\b", activity["label"], re.I)
            if vehicle and vehicle.group(1).lower() not in (t.lower() for t in update["with_what"]):
                update["with_what"] = [*update["with_what"], vehicle.group(1).lower()]
            # (what is told after it follows the trip: "At home I showered and had a cup of tea")
            spot = mentioned_at(activity, text)
            later = sorted((a for a in reading["new_activities"] if mentioned_at(a, text) > spot
                            and mentioned_at(a, text) < len(text)), key=lambda a: mentioned_at(a, text))
            if later and not later[0]["start"] and not later[0].get("follows"):
                later[0]["follows"] = focus
            continue
        # (not what is told after another new activity: "...after the concert we walked to a bar called De Kroeg" gave
        # 'visiting a bar' that went into the warm-up asked about, live chat 16)
        if any(mentioned_at(other, text) < mentioned_at(activity, text) < len(text)
               for other in reading["new_activities"] if other is not activity):
            continue
        # (nor one with its own clock said, past the focus: "When I came home at 11:25 Jeroen called ... on the phone
        # with him", asked about the gardening until 11:05, live test as Henk, 8 December)
        span = interval(state["events"][focus])
        # (only at a time no known activity holds: "The film was ... from 19:30" is the known film, live chat 47)
        # (and with others than the focus's, more than one: "called my mom" after the nap stays as before, chat 42)
        others = {person_name(p).lower() for p in activity["with_whom"]} - {
            person_name(p).lower() for p in state["events"][focus]["with_whom"]}
        if activity["start"] and exact_clock_said(activity["start"], text) and span and len(others) > 1 \
                and not span[0] - 30 <= to_minutes(activity["start"]) < span[1] + 15 \
                and not any(interval(e) and interval(e)[0] - 15 <= to_minutes(activity["start"]) < interval(e)[1]
                            for e in state["events"].values()):
            continue
        place = {w[:4] for p in activity["where"] for w in words(p)}
        doing = [w for w in words(activity["label"]) if w not in STOPWORDS and w not in LIGHT_VERBS
                 and len(w) > 2 and w[:4] not in place]
        # (a name led by its verb is judged by that verb: 'working with patients' from "just me and the patients")
        # (not a part of the day: 'morning rounds' is not a doing called "morning", live chat 10)
        if doing and doing[0].endswith("ing") and doing[0] == words(activity["label"])[0] \
                and doing[0] not in {p[0] for p in PARTS}:
            doing = doing[:1]
        stem = lambda w: w[:-3] if w.endswith("ing") and len(w) > 5 else w[:4]  # noqa: E731 ('biking'/'biked')
        # (a chore said with 'did/do the': "after that I did the dishes" for 'washing dishes', live chat 13)
        chore = any(re.search(rf"\b(did|do|doing|done)\s+(the|some|my|our)\s+{re.escape(w[:5])}", text, re.I)
                    for w in words(activity["label"]) if len(w) > 3 and w not in STOPWORDS)
        # (a trip asked about holds no doing at its end: 'shopping' for "I buy vegetables and chicken", asked who
        # came along going to the supermarket, live chat 49)
        if (state["events"][focus]["event_type"] == "travel" or GOING_TO.match(state["events"][focus]["event_label"])) \
                and activity["type"] not in ("travel", "commute"):
            continue
        # (a 'y' told as 'i': 'tidying' / "tidied the kitchen", live chat 14)
        if doing and not chore and not any(re.search(rf"\b{re.escape(stem(w)[:4])}", text, re.I)
                                           or (stem(w).endswith("y") and re.search(
                                               rf"\b{re.escape(stem(w)[:-1])}i", text, re.I)) for w in doing) \
                and not any(re.search(rf"\b{re.escape(PAST_FORMS.get(w, w))}\b", text, re.I) for w in doing):
            reading["new_activities"].remove(activity)
            # (what names another known activity is that one's: 'being at the campus cafe' with Mia, "Mia only came
            # after for coffee", is the known coffee, not the lecture asked about, live chat 13)
            # (only a thing said in this message: Qwen's 'pasta' of a dinner told as "we ate in front of the tv" gave
            # Ruben to the cooking pasta, which had been told alone, live chat 21)
            # (also a word of its name: 'watching an episode' for "the episode was like an hour", the known watching
            # of "watched an episode of a kdrama", asked about breakfast, live chat 35)
            # (only with its length in that word's clause, "the episode was like an hour": not "the show started right
            # after", live chat 7)
            cuts = [0] + [m.end() for m in CLAUSE_CUT.finditer(text)] + [len(text)]
            clause_of = lambda m: text[max(c for c in cuts if c <= m.start()):min(c for c in cuts if c > m.start())]  # noqa
            named = [w for w in words(activity["label"]) if w not in doing and w not in STOPWORDS
                     and w not in LIGHT_VERBS and len(w) > 3
                     and any((activity["duration"] and re.search(
                         r"\b(?:\d+|an?|one|two|three|half|ten|fifteen|twenty|thirty|forty|fifty)\s*(?:an?\s+)?"
                         r"(?:min|mins|minutes?|hours?|hrs?)\b", clause_of(m), re.I))
                             # (or its end: "the match went till 8:15" for the known watching football, live
                             # chat 42)
                             or UNTIL.search(clause_of(m))
                             for m in re.finditer(rf"\b{re.escape(w)}\b", text, re.I))]
            other = [ref for ref, e in state["events"].items() if ref != focus
                     and (any(names_event(t, e) and re.search(rf"\b{re.escape(t)}\b", text, re.I)
                              for t in activity["what"])
                          or any(names_event(w, e) or re.search(rf"\b{re.escape(w)}\b", e.get("description", ""), re.I)
                                 for w in named))]
            if len(other) == 1:
                into = next((u for u in reading["updates"] if u["event_id"] == other[0]), None)
                if into is None:
                    into = blank_update(other[0])
                    reading["updates"].append(into)
                into["with_whom"] += [p for p in activity["with_whom"] if person_name(p).lower() not in
                                      {person_name(q).lower() for q in into["with_whom"]}]
                into["where"] += [p for p in activity["where"] if p not in into["where"]]
                into["alone"] = into["alone"] and not into["with_whom"]
                # (and its length: "the cat 5" as a 'caring for pet' of 5 minutes for the known feeding the cat, live
                # chat 23)
                # (said in its own clause: "30 min, then the movie on the couch till 10", asked about dinner, live
                # chat 41: the dinner's 30 minutes went to the movie, and its end was lost)
                at = mentioned_at(activity, text)
                own = clause_of(re.compile(r"[\s\S]").match(text, at)) if at < len(text) else ""
                if activity["duration"] and not (into["duration"] or into["end"]) \
                        and not state["events"][other[0]]["how_long"] and duration_said(activity, text) \
                        and (minutes_in(own) or re.search(r"\d", UNTIL.sub(" ", own)) or at >= len(text)):
                    into["duration"] = activity["duration"]
                until = UNTIL.search(own)
                if until and int(until.group(1)) < 24 and not (into["duration"] or into["end"]) \
                        and not state["events"][other[0]]["how_long"]:
                    focus_span = interval(state["events"][focus])
                    around = focus_span[1] if focus_span else None
                    into["end"] = to_clock(clock_in_context(int(until.group(1)), int(until.group(2) or 0),
                                                            until.group(3), around) % (24 * 60))
                    into["time_words"] = until.group(0)
                update["with_whom"] = [p for p in update["with_whom"] if person_name(p).lower() not in
                                       {person_name(q).lower() for q in activity["with_whom"]}]
                continue
            # (its times said are the focus's: "in the living room with Carmen, from 8 until about 9" was read as
            # 'sitting in the living room' 20:00-21:00, live chat 8)
            # (a whole span "from H until H" said before any other activity of the answer: not "shopping" at 9:30
            # when the paper was read "until about 9:30")
            span = re.search(r"\bfrom\s+\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?\s+(?:until|till|til|to)\s+\d",
                             text, re.I)
            if span and all(activity[k] and clock_said(activity[k], text) for k in ("start", "end")) and not any(
                    update[k] and clock_said(update[k], text) for k in ("start", "end")) and all(
                    span.start() < mentioned_at(other, text) for other in reading["new_activities"]):
                update.update(start=activity["start"], end=activity["end"], duration=activity["duration"],
                              time_words=activity["time_words"])
            # (its length said, when the focus got none said: "news was just half an hour" for the tv asked about,
            # live chat 27)
            elif activity["duration"] and duration_said(activity, text) \
                    and not (update["duration"] and duration_said({**update, "start": None, "end": None}, text)) \
                    and not (update["end"] and clock_said(update["end"], text)):
                update.update(duration=activity["duration"], end=None, time_words=activity["time_words"])
            # (its place only when the answer is a single sentence: 'shopping at the market' told later in the
            # message is not where the dog was walked, live chat 8)
            if not re.search(r"[.;!?]\s", text.strip()):
                bare = lambda p: re.sub(r"^(the|a|an|my|our)\s+", "", p.strip().lower())  # noqa: E731
                # (and said before the other activities of the answer: 'little church' of "..., then the ceremony at
                # 11:30 in a little church" is not where the getting-ready shots were, live chat 29)
                upto = min([mentioned_at(a, text) for a in reading["new_activities"]] + [len(text)])
                update["where"] += [p for p in activity["where"] if bare(p) not in {bare(q) for q in update["where"]}
                                    and bare(p) and bare(p) in text[:upto].lower()]
    # "20 minutes, Noah and I ate on a bench outside. then ...", asked how long lunch was: the eating of the first
    # sentence is the lunch (live chat 9: it was saved into the breakfast, with Noah and the place)
    first_end = re.search(r"[.;!?]\s", text)
    if state["events"][focus]["event_type"] == "meal" and first_end:
        for activity in list(reading["new_activities"]):
            spot = mentioned_at(activity, text)
            if (activity["type"] == "meal" or re.fullmatch(r"(eating|ate|having \w+)", activity["label"], re.I)) \
                    and spot < first_end.start() and not (activity["start"] and clock_said(activity["start"], text)) \
                    and not activity.get("made_for"):
                reading["new_activities"].remove(activity)
                update["with_whom"] += [p for p in activity["with_whom"] if person_name(p).lower() not in
                                        {person_name(q).lower() for q in update["with_whom"]}]
                # (only a place said in that sentence: not "backstage" of "dinner was 30 min. after that we just hung
                # out backstage", live chat 46)
                update["where"] += [p for p in activity["where"] if p not in update["where"]
                                    and re.sub(r"^(?:the|my|our)\s+", "", p.lower()) in text[:first_end.start()].lower()]
    if update.pop("_unused", False) and any(update[k] for k in ("start", "end", "duration", "where", "with_whom")):
        reading["updates"].append(update)


def bare_answer(state, reading, text):
    """'9:10' in answer to "What time did the shower start?": Qwen returned nothing and the time was lost (live test
    3 December). A message that is only a time and/or a duration answers the question about the activity in focus."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] or reading["new_activities"] \
            or any(u["event_id"] == focus for u in reading["updates"]):
        return
    if re.search(r"[a-z]{3,}", re.sub(r"\b(at|around|about|from|for|until|to|and|it|was|started|took|lasted|ish|"
                                      r"minutes?|mins?|hours?|hrs?|half|an?|quarter|past|am|pm|o'?clock)\b", "",
                                      text, flags=re.I), re.I):
        return                                     # more than a time: leave it to the reading
    clock = re.search(r"\b(\d{1,2})[:.](\d{2})\b|\b(?:at|around|about)\s+(\d{1,2})\b|^\s*(\d{1,2})\s*$", text, re.I)
    duration = minutes_in(text) if "how_long" in goal.get("fields", []) else None
    start = None
    if clock:
        hour = int(next(g for g in (clock.group(1), clock.group(3), clock.group(4)) if g))
        start = f"{hour:02d}:{int(clock.group(2) or 0):02d}" if hour < 24 else None
    if start or duration:
        reading["updates"].append({"event_id": focus, "correction": False, "start": start, "end": None,
                                   "duration": duration, "time_words": text.strip(), "approximate": bool(
                                       re.search(r"\b(around|about|ish)\b", text, re.I)),
                                   "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False})


def bare_place(state, reading, text):
    """'living room, also alone' to "where was that, and was anyone with you?": Qwen returned nothing (live chat
    12). A short message that starts with a few plain words before a comma answers where, and 'alone' who."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    asked = set(goal.get("fields", []))
    if goal.get("kind") != "fields" or focus not in state["events"] or reading["new_activities"] \
            or any(u["event_id"] == focus for u in reading["updates"]) or len(words(text)) > 8 \
            or not asked & {"where", "with_whom"}:
        return
    update = blank_update(focus)
    # (also "along the river, alone with my music", live chat 30)
    head = re.match(r"\s*(?:in\s+|at\s+|on\s+|along\s+|by\s+|near\s+|around\s+|through\s+)?(?:the\s+|my\s+|our\s+)?"
                    r"([a-z]+(?:\s+[a-z]+)?)\s*(?:[,.;]|$)", text, re.I)
    if "where" in asked and head and not ALONE.search(head.group(1)) and not re.search(
            r"\b(no|yes|yeah|nope|alone|nobody|just|i|we|it|was|with|not|don'?t|know)\b", head.group(1), re.I):
        update["where"] = [head.group(1).lower()]
    # ('alone with my music' is alone: a thing, not a person, after 'with')
    if "with_whom" in asked and ALONE.search(text) and not re.search(
            r"\bwith\b(?!\s+(?:my\s+|some\s+|the\s+)?(?:music|podcasts?|headphones|thoughts|books?|phone|dog|cat|"
            r"audiobook|playlist|coffee|tea)\b)", text, re.I):
        update["alone"] = True
    # (a person of the day: "Living room. Annie too, she fell asleep.", live chat 36: Annie was lost)
    if "with_whom" in asked and not update["alone"]:
        known = {person_name(p) for e in state["events"].values() for p in e["with_whom"]}
        for name in sorted(known):
            short = re.sub(r"^(?:my|our)\s+(?:\w+\s+)?(?=[A-Z])", "", name)
            if short and short[0].isupper() and re.search(
                    rf"\bwith\s+(?:my\s+\w+\s+)?{re.escape(short)}\b|\b{re.escape(short)}\s+(?:too|also|as well)\b",
                    text) and not any(p["mention"] == short for p in update["with_whom"]):
                update["with_whom"].append({"mention": short, "person": name})
    if update["where"] or update["alone"] or update["with_whom"]:
        reading["updates"].append(update)
        if reading["intent"] in ("small_talk", "dont_know", "nothing"):
            reading["intent"] = "answer"


UNTIL_NEXT = re.compile(r"\b(?:until|till|til)\s+(?:(?:I|we)\s+(?:went|got)\s+on(?:\s+stage)?|it\s+(?:started|began)|"
                        r"(?:I|we)\s+(?:had\s+to\s+)?(?:start(?:ed)?|beg[au]n)|(?:the\s+)?(?:show|game|match)\s+"
                        r"(?:started|began))\b", re.I)


def until_next_known(state, reading, text):
    """'then just sat quietly and tried not to panic until we went on stage', the concert known at 20:00 (live chat
    40: left open). Told until what comes next ("until it started", "until we went on"), a new activity without an
    end ends where the next known activity starts."""
    for match in UNTIL_NEXT.finditer(text):
        told = [a for a in reading["new_activities"] if mentioned_at(a, text) < match.start()
                and not re.search(r"[.;!?]\s", text[mentioned_at(a, text):match.start()])]
        if not told:
            continue
        activity = max(told, key=lambda a: mentioned_at(a, text))
        start = to_minutes(activity["start"])
        if activity["end"] or activity["duration"] or start is None:
            continue
        later = sorted(interval(e)[0] for e in state["events"].values() if interval(e) and interval(e)[0] > start)
        if later and later[0] - start <= 4 * 60:
            activity["end"] = to_clock(later[0])


def bare_hour_range(state, reading, text):
    """'had one meeting I couldn't skip, 8 to 9 on teams': the range after a comma is the activity told right before
    it (live chat 41: the 'logged on for work at 8' kept the 8:00 and the meeting lost both). Only a new activity
    without a start, in the same sentence."""
    for match in re.finditer(r",\s*(?:from\s+)?(\d{1,2})\s*(am|pm)?\s*(?:to|-|–|till|until)\s*(\d{1,2})\s*(am|pm)?\b"
                             r"(?!\s*(?:min|mins|minutes|hours?|people|times|kids|of)\b)(?![:.]\d)", text, re.I):
        sentence = max([m.end() for m in re.finditer(r"[.;!?]\s", text[:match.start()])] or [0])
        told = [a for a in reading["new_activities"] if sentence <= mentioned_at(a, text) < match.start()]
        if not told:
            continue
        activity = max(told, key=lambda a: mentioned_at(a, text))
        h1, p1, h2, p2 = int(match.group(1)), match.group(2), int(match.group(3)), match.group(4)
        if activity["start"] or not (1 <= h1 <= 23 and 1 <= h2 <= 23):
            continue
        spans = [interval(e) for e in state["events"].values() if interval(e)]
        around = max(s[1] for s in spans) if spans else None
        start = clock_in_context(h1, 0, p1 or p2, around)
        end = clock_in_context(h2, 0, p2, start)
        while end <= start:
            end += 12 * 60
        if end - start > 12 * 60:
            continue
        activity.update(start=to_clock(start % (24 * 60)), end=to_clock(end % (24 * 60)), duration=end - start,
                        time_words=match.group(0).strip(", "))
        for other in reading["new_activities"]:
            if other is not activity and other["end"] == activity["end"]:
                other.update(end=None, duration=None)


def own_kin(reading):
    """"Mehmet and I video-called my mum and the kids": the person was read as "Mehmet's mother and the kids" (live test
    as Sofia, 9 December). Someone said as 'my ...' is the speaker's own: a person read as someone else's ('X's mother')
    when the mention has no such name is the mention itself, without the 'my'."""
    for item in reading["new_activities"] + reading["updates"]:
        for person in item.get("with_whom") or []:
            if not isinstance(person, dict):
                continue
            mention, read = person.get("mention") or "", person.get("person") or ""
            owner = re.match(r"\s*((?-i:[A-Z][\w-]*))'s\b", read)
            if re.match(r"\s*(?:my|our)\s", mention, re.I) and owner \
                    and not re.search(rf"\b{re.escape(owner.group(1))}\b", mention):
                person["person"] = re.sub(r"^\s*(?:my|our)\s+(?:own\s+)?", "", mention, flags=re.I)


def clock_before_verb(state, reading, text):
    """"Right after, at 1:50, I video-called my parents": Qwen gave the call no time, and it was put right after the
    contract signing (live test as Emma, 9 December). A clock said just before "I/we + verb" of an activity without a
    start is its start."""
    last = latest_event(state)
    span = interval(state["events"][last]) if last else None
    for activity in reading["new_activities"]:
        spot = mentioned_at(activity, text)
        # (or one Qwen gave a time nobody said: "After the gym, at 6:15, I cooked" read as 16:45, Emma, 9 December)
        if (activity.get("start") and clock_said(activity["start"], text)) or spot >= len(text):
            continue
        # (only a clock that opens its clause: not "picked up Kuba at 16:30, we cycled home", live chat 47)
        said = re.search(r"(?:^|[.;!?,]\s*)(?:and\s+|then\s+|so\s+)?(?:at|around|about)\s+(\d{1,2})(?:[:.](\d{2}))?\s*"
                         r"(am|pm|a\.m\.|p\.m\.)?\s*,?\s*(?:I|we)\s+$", text[max(0, spot - 40):spot], re.I)
        if not said or int(said.group(1)) > 23:
            continue
        minutes = clock_in_context(int(said.group(1)), int(said.group(2) or 0),
                                   (said.group(3) or "").replace(".", "") or None, span[1] if span else None)
        activity.update(start=to_clock(minutes % (24 * 60)), time_words=said.group(0).strip(" ,"))
        if activity.get("duration"):
            activity["end"] = to_clock((minutes + activity["duration"]) % (24 * 60))


def only_after_it(state, reading, text):
    """"After the gym, at 6:15, I cooked the dinner": Qwen made a second 'going to the gym' at 18:15, the spinning class
    at 17:00 known (live test as Emma, 9 December). An activity named only in "after the X", when the day already has
    activities, is what came before: no new activity. (Not "After dinner I did the dishes" with the dinner told in
    that message as "we ate", nor "after reading a bit", live chats 47 and 6.)"""
    if not state["events"]:
        return
    for activity in list(reading["new_activities"]):
        stems = [w[:4] for w in words(activity["label"]) if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 2]
        spots = [m for s in stems for m in re.finditer(rf"\b{re.escape(s)}\w*", text, re.I)]
        if spots and len(reading["new_activities"]) > 1 and all(
                re.search(r"\bafter\s+(?:the|my|our)\s+$", text[:m.start()], re.I) for m in spots):
            reading["new_activities"].remove(activity)


def alarm_is_waking(reading, text):
    """"My phone alarm woke me at 7:30": Qwen made a 'phone alarm' activity, saved instead of the waking up (live test
    as Emma, 9 December). An alarm that woke the person is their waking up, at its clock, without a length."""
    if not re.search(r"\b(?:woke|wake|waking|up)\b", text, re.I):
        return
    for activity in reading["new_activities"]:
        if re.fullmatch(r"(?:(?:my|the|phone|alarm|clock)\s+)*alarm(?:\s+clock)?(?:\s+(?:going off|rang|ringing))?",
                        activity["label"].strip(), re.I) \
                and not any(WAKE.search(a["label"]) for a in reading["new_activities"]):
            activity.update(label="waking up", refer_as="waking up", type="personal_care", importance="minor",
                            duration=None, end=None,
                            with_what=(activity.get("with_what") or []) + ["phone alarm"] if "phone" in
                            activity["label"].lower() else activity.get("with_what") or [])


def name_and_i(reading, text):
    """"Mehmet and I video-called my mum and the kids": Qwen gave the call only the ones called, not Mehmet (live test
    as Sofia, 9 December). Someone named with 'and I' as who did it is with the person in the activity told right after
    it in that sentence."""
    for match in re.finditer(r"\b((?-i:[A-Z][a-z]+))\s+and\s+I\s+", text):
        if match.group(1) in ("Then", "So", "And", "But", "After", "Before", "Yes", "No"):
            continue
        end = re.search(r"[.;!?](?:\s|$)|$", text[match.end():]).start() + match.end()
        told = [a for a in reading["new_activities"] if match.start() <= mentioned_at(a, text) <= min(end, match.end() + 30)
                and not a["alone"]]
        if not told:
            continue
        activity = min(told, key=lambda a: mentioned_at(a, text))
        if not any(re.search(rf"\b{match.group(1)}\b", f"{p.get('mention', '')} {p.get('person', '')}")
                   for p in activity["with_whom"] if isinstance(p, dict)):
            activity["with_whom"].append({"mention": match.group(1), "person": match.group(1)})


def me_and_pronoun(state, reading, text):
    """'nursery, just me and her', asked who was there when changing the baby: Qwen read 'alone' (live chat 41). "me
    and her/him" is the one known person the activity's name gives ('baby'), or else the one person of the activity
    before it."""
    goal = state["agenda"].get("goal") or {}
    focus = state["events"].get(goal.get("event_id") or "")
    if goal.get("kind") != "fields" or not focus or "with_whom" not in goal.get("fields", []):
        return
    # (or a name: "Just me and Bobbie, Gerda stays in bed a bit longer", asked who came on the walk, was read as
    # Gerda's 'staying in bed' and the walk was asked again, live test as Henk, 8 December)
    name = re.search(r"\b(?:just\s+|only\s+)?me\s+and\s+(?:my\s+|our\s+|the\s+)?(?:dog\s+|cat\s+)?((?-i:[A-Z][a-z]+))\b",
                     text, re.I)
    if name and name.group(1) not in ("I",):
        named = [name.group(1)]
        # (what others did meanwhile is no activity of the person's)
        for activity in list(reading["new_activities"]):
            spot = mentioned_at(activity, text)
            sentence = re.split(r"[.;!?,]\s", text[:spot])[-1] + re.split(r"[.;!?,](?:\s|$)", text[spot:])[0]
            # (only one told of someone else by name: "Gerda stays in bed", not "then watered the tomatoes", chat 8)
            subject = re.match(r"\W*(?:and\s+|but\s+)?((?-i:[A-Z][a-z]+))\s+(?:\w+s|was|were|stayed|slept|went)\b", sentence)
            if not (activity["start"] or activity["duration"]) and subject and subject.group(1) != named[0] \
                    and not re.search(r"\b(?:I|we)\b", sentence):
                reading["new_activities"].remove(activity)
    elif not re.search(r"\b(?:just\s+)?me\s+and\s+(?:her|him)\b", text, re.I):
        return
    else:
        named = [p for p in state["people"] if re.search(rf"\b{re.escape(p)}\b", focus["event_label"], re.I)]
        before = state["events"].get(focus.get("after") or "")
        if not named and before and len(before["with_whom"]) == 1:
            named = list(before["with_whom"])
    if len(named) != 1:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == goal["event_id"]), None)
    if update is None:
        update = blank_update(goal["event_id"])
        reading["updates"].append(update)
    # (also over Qwen's person 'me and Bobbie', live test as Henk, 8 December)
    if not update["with_whom"] or all(re.match(r"\W*(?:just\s+|only\s+)?me\s+and\b", person_name(p), re.I)
                                      for p in update["with_whom"]):
        update["with_whom"], update["alone"] = [{"mention": named[0], "person": named[0]}], False


def same_place_as(state, reading, text):
    """'same hall as the rehearsal', asked where the concert was: the place is the rehearsal's (live chat 40: Qwen's
    'Concertgebouw' was dropped as unsaid). Only for the activity asked about, with a known activity named."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = re.search(r"\bsame\s+(?:hall|place|room|spot|venue|location|building|studio|office|cafe|café|bar|"
                      r"restaurant|gym|court|field|stage)\s+as\s+(?:the\s+|my\s+|our\s+|for\s+the\s+)?([a-z]+)", text, re.I)
    if goal.get("kind") != "fields" or focus not in state["events"] or not match:
        return
    named = [r for r in chronological(state) if r != focus and state["events"][r]["where"]
             and names_event(match.group(1), state["events"][r])]
    if not named:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    if not update["where"]:
        update["where"] = list(state["events"][named[-1]]["where"])


def joined_to_eat(state, reading, text):
    """'cooked alone, Pablo just joined to eat', asked who was there for the cooking: Qwen gave Pablo to the cooking
    (live chat 39). Someone who only joined to eat is not company of an activity that is no meal."""
    goal = state["agenda"].get("goal") or {}
    focus = state["events"].get(goal.get("event_id") or "")
    if goal.get("kind") != "fields" or not focus or focus["event_type"] == "meal" and not COOKING.search(
            focus["event_label"]):
        return
    for update in reading["updates"]:
        if update["event_id"] != goal["event_id"]:
            continue
        gone = [p for p in update["with_whom"] if person_name(p) and re.search(
            rf"\b{re.escape(person_name(p))}\s+(?:just\s+|only\s+)?(?:joined|came|showed\s+up|sat\s+down)\b"
            r"[^,.;!?]*\b(?:to\s+eat|for\s+(?:the\s+)?(?:dinner|lunch|breakfast|meal|food|eating))\b", text, re.I)]
        if gone:
            update["with_whom"] = [p for p in update["with_whom"] if p not in gone]
            if not update["with_whom"] and re.search(r"\balone\b|\bby\s+myself\b|\bon\s+my\s+own\b", text, re.I):
                update["alone"] = True


def same_for(state, reading, text):
    """'in bed, alone. same for the nap', asked where the lazing around was: the nap was asked next (live chat 39). The
    place and company told for the activity asked about go to the known one named after "same for/with", where it
    has none yet."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    told = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    match = re.search(r"\bsame\s+(?:for|with|goes\s+for)\s+(?:the\s+|my\s+|our\s+)?([a-z]+)", text, re.I)
    if goal.get("kind") != "fields" or not told or not match:
        return
    named = [r for r in chronological(state) if r != focus and names_event(match.group(1), state["events"][r])]
    if len(named) != 1:
        return
    event = state["events"][named[0]]
    update = next((u for u in reading["updates"] if u["event_id"] == named[0]), None)
    if update is None:
        update = blank_update(named[0])
        reading["updates"].append(update)
    if not event["where"] and not update["where"]:
        update["where"] = list(told["where"])
    if not event["with_whom"] and not event.get("alone") and not update["with_whom"]:
        update["with_whom"], update["alone"] = list(told["with_whom"]), told["alone"]


def place_head_answer(state, reading, text):
    """'library, with the whole english department. after that I drove home ...', asked where the department meeting
    was and who was there: Qwen made a new 'library session' (live chat 38). A bare place opening the answer to
    "where" is the place of the activity asked about; a new activity named after it, with no time, is no activity."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    # (three words too: "home office upstairs, alone.", live chat 41)
    head = re.match(r"\s*(?:in\s+|at\s+)?(?:the\s+|my\s+|our\s+)?([a-z]+(?:\s+[a-z]+){0,2})\s*(?=[,.;]|\s+with\b)", text,
                    re.I)
    if goal.get("kind") != "fields" or "where" not in goal.get("fields", []) or focus not in state["events"] or not head \
            or re.search(r"\b(?:i|we|was|were|no|yes|yeah|nope|alone|just|with|it|ed|ing)\b|(?:ed|ing)$", head.group(1), re.I):
        return
    place = head.group(1).lower()
    fake = [a for a in reading["new_activities"]
            if not (a["start"] and clock_said(a["start"], text)) and not (a["end"] and clock_said(a["end"], text))
            and mentioned_at(a, text) <= head.end() and words(place)[0] in words(a["label"])
            # (an activity said there is one: "lunch with my colleagues ..." is the lunch, live chat 15)
            # (a room is no activity though: 'home office' for "home office upstairs, alone.", live chat 41)
            and (a["label"].strip().lower() != place or re.search(
                r"\b(office|room|kitchen|study|garage|garden|desk|upstairs|downstairs|basement|attic|bedroom|lounge)\b",
                place)) and not MEAL_WORD.search(place)]
    if not fake:
        return
    for activity in fake:
        reading["new_activities"].remove(activity)
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    update["where"] = [place]
    company = re.match(r"\s*,?\s*with\s+((?:the\s+|my\s+|our\s+)?[^,.;!?]+?)\s*(?=[,.;!?]|$)", text[head.end():], re.I)
    if company and not update["with_whom"]:
        update["with_whom"] = [{"mention": company.group(1), "person": company.group(1)}]
        update["alone"] = False


GROUP_SAID = re.compile(r"\b(?:me\s+and|with)\s+(?:like\s+|about\s+|around\s+|maybe\s+)?(?:\d+|a\s+bunch\s+of|some|a\s+few|"
                        r"lots\s+of|many|all\s+(?:the|my)|my|the|twenty|thirty)?\s*((?:[a-z]+\s+)?(?:teenagers|students|"
                        r"pupils|kids|children|people|patients|customers|clients|colleagues|teammates|guests|tourists))\b",
                        re.I)


def group_company(state, reading, text):
    """'just me and like 28 teenagers lol', asked who was at the classes: Qwen gave nobody (live chat 38). A group
    said in the answer about company is the company of the activity asked about."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    said = GROUP_SAID.search(text)
    if goal.get("kind") != "fields" or "with_whom" not in goal.get("fields", []) or focus not in state["events"] \
            or not said or reading["new_activities"]:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    # ("just me and ..." is no 'alone')
    if update["with_whom"] or (update["alone"] and ALONE.search(text)):
        return
    update["alone"] = False
    group = re.sub(r"^(?:like|about|around|maybe)\s+", "", said.group(1).lower())
    group = re.sub(r"^\d+\s+", "", group)
    update["with_whom"] = [{"mention": f"the {group}", "person": f"the {group}"}]


GROUP_WITH = re.compile(r"\bwith\s+(the|my|our)\s+(?:whole\s+|entire\s+|full\s+)?(orchestra|band|choir|team|"
                        r"family|department|crew|staff|squad|cast|class)\b", re.I)


def group_with(reading, text):
    """'the dress rehearsal ... it lasted 3 hours with the whole orchestra and our conductor Mr. Hendriks': Qwen
    kept only the conductor (live chat 40). A group said with 'with the (whole)' in the sentence of a new activity
    told there is its company too."""
    cuts = [0] + [m.end() for m in re.finditer(r"(?<!\b[Mm]r)(?<!\b[Dd]r)(?<!\b[Mm]rs)(?<!\b[Mm]s)[.;!?](?=\s|$)",
                                               text)] + [len(text) + 1]
    told = sorted(reading["new_activities"], key=lambda a: mentioned_at(a, text))
    for i, activity in enumerate(told):
        spot = mentioned_at(activity, text)
        if spot >= len(text) or activity["alone"]:
            continue
        end = min([c for c in cuts if c > spot] + [mentioned_at(b, text) for b in told[i + 1:]
                                                   if mentioned_at(b, text) > spot])
        said = GROUP_WITH.search(text, spot, end)
        if said and not any(said.group(2).lower() in (person_name(p) or "").lower() for p in activity["with_whom"]):
            group = f"{said.group(1).lower()} {said.group(2).lower()}"
            activity["with_whom"] = [{"mention": group, "person": group}, *activity["with_whom"]]


def ready_for_known(state, reading, text):
    """'just doomscrolled and prepped for the interview', the interview known at 14:00: both were put after it (live
    chat 30). What is done to get ready for a known activity ("prepped / got ready / studied for the X") comes before
    it, with what is told with it in the same sentence."""
    for match in re.finditer(r"\b(?:prep\w*|prepar\w*|ready|practi[cs]\w*|study\w*|studied|warm\w*\s+up)\s+for\s+"
                             r"(?:the\s+|my\s+|our\s+|that\s+)?(\w+)", text, re.I):
        # (the activity told right there: the prepping, not the doomscrolling before it)
        told = [a for a in reading["new_activities"] if mentioned_at(a, text) <= match.start() + 1
                and not re.search(r"[.;!?]\s", text[mentioned_at(a, text):match.start()])]
        if not told:
            continue
        activity = max(told, key=lambda a: mentioned_at(a, text))
        spot = mentioned_at(activity, text)
        known = [r for r, e in state["events"].items() if e["start"] and names_event(match.group(1), e)]
        if len(known) != 1:
            continue
        sentence_start = max([m.end() for m in re.finditer(r"[.;!?]\s", text[:spot])] or [0])
        together = [a for a in reading["new_activities"] if sentence_start <= mentioned_at(a, text) <= spot]
        together.sort(key=lambda a: mentioned_at(a, text))
        if state["events"][known[0]]["after"] in state["events"]:
            together[0]["follows"] = state["events"][known[0]]["after"]
        activity["precedes"] = known[0]
        return


def stay_for_doing(reading, text):
    """'then at the restaurant from 14h for prep': Qwen gave a 'work' at the restaurant from 14:00 and a 'prep' at
    the restaurant (live chat 31). Being somewhere for a doing told with it is that doing: it takes the stay's times
    and place. Not a trip ("drove to my parents' for lunch" stays a drive and a lunch)."""
    for stay in list(reading["new_activities"]):
        match = re.search(r"\bfor\s+(?:the\s+|my\s+|some\s+)?(\w+)", stay.get("description") or "", re.I)
        if not match or stay["type"] == "travel" or MOVEMENT.search(stay.get("description") or ""):
            continue
        doing = next((a for a in reading["new_activities"] if a is not stay and any(
            w[:4] == match.group(1).lower()[:4] for w in words(a["label"]) if len(w) > 2)), None)
        if doing is None or doing["start"] and stay["start"] and doing["start"] != stay["start"]:
            continue
        for key in ("start", "end", "duration", "time_words"):
            doing[key] = stay[key] or doing[key]
        doing["where"] = list(dict.fromkeys(stay["where"] + doing["where"]))
        doing["with_whom"] = doing["with_whom"] or stay["with_whom"]
        doing["description"] = stay["description"]
        doing["stayed_for"] = True       # (its 'for' is not a reason to go: see own_clocks)
        reading["new_activities"].remove(stay)


def where_it_was(state, reading, text):
    """'in the barn where the party was, with everyone', asked where the first dance was: Qwen made a new 'party' and
    the dance got nothing (live chat 29). An activity named only in "where the X was" tells which place; asked about
    an activity, its place and company are that activity's."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"]:
        return
    for activity in list(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        if spot >= len(text) or not re.search(r"\bwhere\s+(?:the|a|an|our|my)?\s*$", text[:spot], re.I) \
                or not re.match(r"\w+\s+(?:was|were|is|happened|took place)\b", text[spot:], re.I):
            continue
        reading["new_activities"].remove(activity)
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = blank_update(focus)
            reading["updates"].append(update)
        update["where"] += [p for p in activity["where"] if p not in update["where"]]
        update["with_whom"] += [p for p in activity["with_whom"] if p not in update["with_whom"]]
        if reading["intent"] in ("small_talk", "dont_know", "nothing", "story"):
            reading["intent"] = "answer"


def update_until_said(state, reading, text):
    """'prep till 17:00, staff meal 17:00 - 17:30 with the whole brigade, service 18:00 to 23:00': Qwen gave prep the
    end 17:30 and 'service 18:00 to 23:00, crazy busy' as what was done (live chat 31). A known activity named at
    the start of a clause and followed by "till/until CLOCK" ends at that clock; what a later new activity's own
    words say is not what was done in the known one."""
    for update in reading["updates"]:
        event = state["events"].get(update.get("event_id"))
        if not event:
            continue
        head = next((w for w in words(event["event_label"].replace("_", " ")) if w not in STOPWORDS), None)
        if not head or len(head) < 3:
            continue
        said = re.search(rf"(?:^|[,.;!]\s*|\band\s+)(?:the\s+|my\s+|our\s+)?{re.escape(head[:4])}\w*\s+"
                         r"(?:went\s+|lasted\s+|was\s+)?(?:till|until|til)\s+(\d{1,2})(?:[:.](\d\d))?\b"
                         r"(?!\s*(?:min|hours?|h\b))", text, re.I)
        if said:
            clock = to_clock(int(said.group(1)) * 60 + int(said.group(2) or 0))
            start = to_minutes(update.get("start") or event.get("start"))
            if start is not None and to_minutes(clock) < start and int(said.group(1)) < 12:
                clock = to_clock(to_minutes(clock) + 12 * 60)   # "till 5" after a 14:00 start
            if start is None or to_minutes(clock) > start:
                update["end"] = clock
                if start is not None:
                    update["duration"] = to_minutes(clock) - start
        others = [a for a in reading["new_activities"] if a.get("label")]
        update["what"] = [w for w in update.get("what", [])
                          if not (re.search(r"\d", w)   # (with its clocks; 'what' naming it alone is the doing, chat 21)
                                  and any(re.match(rf"{re.escape(a['label'])}\b", w, re.I) for a in others))]


def the_ride_is_focus(state, reading, text):
    """'no alone, Dani lives the other way. the ride was like 20 min', asked about the Uber home: Qwen made a new
    'riding' of 20 minutes (live chat 31). "the ride/trip/drive/journey was/took ..." asked about a trip is that
    trip, when the new one has no clock of its own."""
    # (also "the uber ride was like 20 min" told later about the known 'taking an Uber', live chat 31)
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    said = re.search(r"\bthe\s+(?:([a-z]+)\s+)?(ride|trip|drive|journey|commute|flight|way\s+(?:home|back|there))\s+"
                     r"(?:was|took|lasted|is)\b", text, re.I)
    if not said:
        return
    if said.group(1) and said.group(1).lower() not in STOPWORDS:
        named = [k for k, e in state["events"].items()
                 if said.group(1).lower() in words(e["event_label"].lower()) and e.get("event_type") == "travel"]
        if len(named) != 1:
            return
        focus = named[0]
    elif goal.get("kind") != "fields" or focus not in state["events"] \
            or state["events"][focus].get("event_type") != "travel":
        return
    for activity in list(reading["new_activities"]):
        if activity.get("start") or activity.get("end") or not (
                activity.get("type") == "travel" or TRAVEL_LABEL.search(activity["label"])
                or re.search(rf"\b{re.escape(said.group(2)[:4])}", activity["label"], re.I)
                or (said.group(1) and re.search(rf"\b{re.escape(said.group(1))}\b", activity["label"], re.I))):
            continue
        reading["new_activities"].remove(activity)
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = blank_update(focus)
            reading["updates"].append(update)
        if activity.get("duration") and not update.get("duration"):
            update["duration"] = activity["duration"]
        if reading["intent"] in ("small_talk", "dont_know", "nothing", "story"):
            reading["intent"] = "answer"


KNOWN_PLACE = re.compile(r"(?:^|[,.;!]\s*|\band\s+|\bbut\s+)(?:the|my|our)\s+([a-z]+(?:\s+[a-z]+)?)\s+(?:was|were)\s+"
                         r"(?:from|at|in)\s+(?:the\s+|my\s+|our\s+)?(home|[a-z]+(?:\s+[a-z]+)?)(?=\s*[,.;!?]|$)", re.I)


UMBRELLA = re.compile(r"\b(getting ready|got ready|get ready|chores|housework|errands)\b", re.I)


MADE_PART = re.compile(r"(?:making|make|made|cooking|cook|cooked|preparing|prepare|prepared)\b", re.I)
EATEN_PART = re.compile(r"(?:eating|eat|ate|having|had)\b", re.I)


def meal_made_and_eaten(state, reading, text):
    """Asked how long dinner took after "we made pasta": "To make the pasta, it took 15 minutes. And then to eat it, 30
    minutes" (Martín's spoken test, 8 December): Qwen gave 'making pasta' and 'eating pasta' at an invented 15:00, the
    making went into the dinner (20:00-20:15) and the eating was lost. The eating is the meal's length; the making
    is its own activity, right before the meal (placed by meal_made_before, once the clocks are checked)."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] \
            or state["events"][focus]["event_type"] != "meal" or "how_long" not in (goal.get("fields") or []):
        return
    # (both lengths said, the eating without a clock: not "cooking was 40 minutes, we ate at 7:10", answering about
    # the lunch, live chat 17)
    eaten = [a for a in reading["new_activities"] if EATEN_PART.match(a["label"].strip()) and a["duration"]
             and duration_said(a, text) and not (a["start"] and clock_said(a["start"], text))]
    made = [a for a in reading["new_activities"] if MADE_PART.match(a["label"].strip()) and a["duration"]
            and duration_said(a, text)]
    if len(eaten) != 1 or len(made) != 1:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = {"event_id": focus, "correction": False, "start": None, "end": None, "duration": None,
                  "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                  "with_whom": [], "alone": False}
        reading["updates"].append(update)
    reading["new_activities"].remove(eaten[0])
    update.update(start=None, end=None, duration=eaten[0]["duration"], time_words=eaten[0]["time_words"])
    # (set aside until meal_made_before: the steps for answers about the focus would take it into the meal)
    reading["new_activities"].remove(made[0])
    made[0].update(start=None, end=None, made_for=focus)
    reading["_made"] = made[0]


GET_THERE = re.compile(r"\b(?:takes?|took|taking)\b[^.?!]{0,30}?\b(\d{1,3})(?:\s+\d{1,3})?\s*(?:minutes?|mins?)\s+"
                       r"to\s+(?:get|go|come|ride|bike|cycle|walk|drive)\s+(?:there|here)\b", re.I)


def length_to_get_there(state, reading, text):
    """"We arrived at 9:50. It takes us 30 minutes to get there", asked what time they got to the gym: Qwen gave the
    30 minutes to the gym (9:50-10:20) and there was no ride (Martín's spoken test, 8 December). The time to get
    there is the way there, which ends when the activity starts (placed by way_there_placed)."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = GET_THERE.search(text)
    if not match or goal.get("kind") != "fields" or focus not in state["events"] \
            or state["events"][focus]["event_type"] == "travel" or reading["new_activities"]:
        return
    minutes = int(match.group(1))
    if not 0 < minutes <= 3 * 60:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update and update["duration"] == minutes:
        update.update(duration=None, end=None if update["end"] and not END_EVIDENCE.search(text) else update["end"])
    label = state["events"][focus]["event_label"]
    reading["_way_there"] = {"label": f"going to the {label}", "refer_as": f"going to the {label}", "type": "travel",
                             "importance": "minor", "description": f"got to the {label}", "start": None, "end": None,
                             "duration": minutes, "time_words": match.group(0), "approximate": True,
                             "where": [label], "what": [], "with_what": [], "with_whom": [], "alone": False,
                             "leads_to": focus, "follows": state["events"][focus].get("after")}


def way_there_placed(state, reading):
    """The way there (see length_to_get_there) ends when the activity it leads to starts."""
    trip = reading.pop("_way_there", None)
    if not trip:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == trip["leads_to"]), None)
    begin = to_minutes((update or {}).get("start") or state["events"][trip["leads_to"]]["start"])
    if begin is not None:
        trip.update(start=to_clock((begin - trip["duration"]) % (24 * 60)), end=to_clock(begin), handed_start=True)
        reading["new_activities"].append(trip)


def meal_made_before(state, reading):
    """The making of a meal told with its length (see meal_made_and_eaten) ends when the meal starts."""
    activity = reading.pop("_made", None)
    meal = state["events"].get(activity.get("made_for")) if activity else None
    begin = to_minutes(meal["start"]) if meal else None
    if begin is not None and activity["duration"]:
        reading["new_activities"].append(activity)
        activity["what"] = [w for w in activity["what"] if w.strip().lower() != activity["label"].strip().lower()]
        activity.update(start=to_clock((begin - activity["duration"]) % (24 * 60)), end=meal["start"],
                        approximate=True, handed_start=True)


def parts_of_focus(state, reading, text):
    """'Around 8:45, I packed my bag and changed.', asked when the getting ready was: Qwen made 'packing my bag' and
    'changing' new activities next to it (live chat 33). Asked about an activity that holds others (getting ready,
    chores, errands), what is told without a clock in the first sentence of the answer is what was done in it."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] \
            or not UMBRELLA.search(state["events"][focus]["event_label"]) \
            or "start" not in (goal.get("fields") or []):
        return
    stop = re.search(r"[.;!?](?:\s|$)", text)
    head = text[:stop.start()] if stop else text
    if not re.search(r"\b\d{1,2}(:\d\d)?\b", head):
        return
    parts = [a for a in reading["new_activities"] if mentioned_at(a, text) < len(head)
             and not (a.get("start") and clock_said(a["start"], head[mentioned_at(a, text):]))
             and a["type"] not in ("travel", "meal")]
    if re.search(r"\b(with|together)\b", head, re.I):
        return
    if not parts:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    for part in parts:
        reading["new_activities"].remove(part)
        update["what"] = list(dict.fromkeys(update["what"] + [part["label"]]))


def inside_focus_span(state, reading, text):
    """'The ceremony was at 11 but I had to be at the bride's house at 9 for the getting ready shots. Shoot ended
    around 10 at night', asked when the wedding shoot was and how long: Qwen gave the shoot 09:00-22:00 and made the
    shots and the ceremony activities of their own, put after the shoot (live chat 34). Asked when an activity was,
    the answer giving it a start and an end, what is told in it with a clock inside that span (not a trip or a meal)
    happened in it."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] \
            or not {"start", "how_long"} & set(goal.get("fields") or []):
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None or not update.get("start") or not update.get("end") \
            or not clock_said(update["start"], text) or not clock_said(update["end"], text):
        return
    start, end = to_minutes(update["start"]), to_minutes(update["end"])
    end += 24 * 60 if end <= start else 0
    for activity in list(reading["new_activities"]):
        at = to_minutes(activity.get("start"))
        if at is None or activity["type"] in ("travel", "meal") or not clock_said(activity["start"], text) \
                or mentioned_at(activity, text) >= len(text) or not start <= at < end:
            continue
        reading["new_activities"].remove(activity)
        update["what"] = list(dict.fromkeys(update["what"] + [f"{activity['label']} at {activity['start']}"]))


def known_place_said(state, reading, text):
    """'Just after I woke up, 15 minutes. The call was from home, I was back by then.', asked about the tea: the video
    call stayed 'at the supermarket' and Qwen made a new call at 08:15 (live chat 33). "The <known activity> was
    from/at/in <place>" is that activity's place."""
    goal = state["agenda"].get("goal") or {}
    for match in KNOWN_PLACE.finditer(text):
        named = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
        if len(named) != 1 or named[0] == goal.get("event_id") or match.group(2).lower() in STOPWORDS:
            continue
        event = state["events"][named[0]]
        if any(w.lower() == match.group(2).lower() for w in event["where"]):
            continue
        update = next((u for u in reading["updates"] if u["event_id"] == named[0]), None)
        if update is None:
            update = blank_update(named[0])
            reading["updates"].append(update)
        update["where"] = [match.group(2)]
        update["correction"] = bool(event["where"] and event["where"] != update["where"])
        reading["new_activities"] = [a for a in reading["new_activities"] if not (
            names_event(a["label"], event) and match.start() <= mentioned_at(a, text) <= match.end())]


def bare_company(state, reading, text):
    """'lol no mom just drops me off. my class ofc', asked "were you with mom again, or with someone else?": Qwen gave
    no company and the question came again (live chat 28). In a short answer about company, 'my class / my team /
    my friends...' is the company of the activity asked about."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] or "with_whom" not in goal.get("fields", []) \
            or len(words(text)) > 14 or any(u["event_id"] == focus and u["with_whom"] for u in reading["updates"]):
        return
    match = re.search(rf"(?<!\bno\s)\b(?:with\s+)?((?:my|our)\s+(?:\w+\s+)?(?:{PERSON_NOUNS}|class))\b", text, re.I)
    if not match or any(match.group(1).lower() in str(p).lower() for a in reading["new_activities"]
                        for p in a["with_whom"]):
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    person = match.group(1).lower()
    update["with_whom"] = [{"mention": person, "person": person}]
    update["alone"] = False
    if reading["intent"] in ("small_talk", "dont_know", "nothing"):
        reading["intent"] = "answer"


def named_by_when(state, reading, text):
    """'math test 2nd period', then "2nd period is like 9:05 to 9:55": Qwen made a new 'period' with the times (live
    chat 28). A new activity named only by when a known activity was ('in the second period', 'during the break')
    gives that activity its times."""
    for activity in list(reading["new_activities"]):
        if not (activity["start"] and clock_said(activity["start"], text)):
            continue
        content = [w for w in words(activity["label"]) if w not in STOPWORDS and len(w) > 2]
        holders = [ref for ref, e in state["events"].items() if content and all(
            re.search(rf"\b(?:in|during|at)\s+the\s+(?:\w+\s+)?{re.escape(w)}\b", e["description"], re.I)
            and w not in words(e["event_label"]) for w in content)]
        if len(holders) != 1:
            continue
        reading["new_activities"].remove(activity)
        update = next((u for u in reading["updates"] if u["event_id"] == holders[0]), None)
        if update is None:
            update = blank_update(holders[0])
            reading["updates"].append(update)
        update.update(start=activity["start"], end=activity["end"], duration=activity["duration"],
                      time_words=activity["time_words"])


HABIT = re.compile(r"\b(usually|always|normally|every\s+(?:day|morning|evening|week)|most\s+days)\b|"
                   r"\b(?:mom|mum|dad|he|she|(?-i:[A-Z][a-z]+))\s+(?:just\s+|only\s+)?(?!is\b|was\b|has\b)"
                   r"([a-z]{3,}s)\s+(?:me|us|him|her)\b", re.I)


def habit_dropped(reading, text):
    """'lol no mom just drops me off': Qwen made a new 'dropping off' of what is done every day (live chat 28). A
    new activity told only in a clause about a habit (usually, always, every day, or someone else's present tense
    "drops me off") and with no clock is not something done today."""
    cuts = [0] + [m.end() for m in CLAUSE_CUT.finditer(text)] + [len(text) + 1]
    for activity in list(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        if spot >= len(text):
            continue
        clause = text[max(c for c in cuts if c <= spot):min(c for c in cuts if c > spot)]
        if HABIT.search(clause) and not re.search(r"\d", clause) and not re.search(
                r"\b\w{3,}ed\b|\b(went|had|ate|did|took|got|made|met|came|left|saw|sat|spent)\b", clause, re.I):
            reading["new_activities"].remove(activity)


TOOK_LENGTH = re.compile(r"(?:^|[,.;!]\s*|\bthen\s+|\band\s+)((?!going\b|doing\b|nothing\b|something\b|everything\b|"
                         r"morning\b|evening\b|thing\b|being\b)[a-z]{3,}ing\s+(?:(?:the|my|a|an|our|some|all\s+the)\s+)?"
                         r"[a-z]+(?:\s+(?!took|lasted)[a-z]+)?)\s+(?:took|lasted)\s+(?:me\s+|us\s+)?"
                         r"(?:about\s+|like\s+|around\s+|maybe\s+|roughly\s+|almost\s+|over\s+)?"
                         r"(\d+\s*(?:min|mins|minutes|hours?|hrs?)\b|half an hour|an hour(?: and a half)?)", re.I)


def took_length_named(state, reading, text):
    """'at the depot by 6, loading the van took about 45 min, then on the road': Qwen read one 'drive parcels' for the
    whole day and the loading was lost (live chat 32). "<doing something> took <length>" names an activity of its
    own, when nothing in the reading or known already is it."""
    for match in TOOK_LENGTH.finditer(text):
        phrase = match.group(1).lower()
        if any(mentioned_at(a, text) in range(match.start(1), match.end(1) + 1) or same_label(a["label"], phrase)
               or contained_label(a["label"], phrase) for a in reading["new_activities"]) \
                or any(same_label(e["event_label"], phrase) or contained_label(e["event_label"], phrase)
                       for e in state["events"].values()):
            continue
        told_before = [a for a in reading["new_activities"] if mentioned_at(a, text) < match.start(1)]
        kind = "travel" if TRAVEL_LABEL.search(phrase) else "meal" if MEAL_NAMES.search(phrase) \
            else next((a["type"] for a in reversed(told_before) if a["type"] == "work"), "household")
        activity = {"label": phrase, "refer_as": phrase, "type": kind, "importance": "major",
                    "description": match.group(0).strip(" ,.;"), "start": None, "end": None,
                    "duration": minutes_in(match.group(2)), "time_words": match.group(0).strip(" ,.;"),
                    "approximate": True, "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False}
        reading["new_activities"].insert(len(told_before), activity)


ARRIVED_BY = re.compile(r"\b(?:(?:was|were|got|arrived)\s+)?(?:at|to|in)\s+(?:the\s+|my\s+|our\s+)?([a-z]+)\s+"
                        r"(?:by|at|around|about)\s+(?:about\s+|around\s+|like\s+)?(\d{1,2}(?:[:.]\d\d)?)\s*"
                        r"(?:am|pm)?\s*,\s*(?:and\s+|then\s+)?", re.I)


# "... and did tomorrow's prep until 1" (live chat 42)
DID_TOO = re.compile(r"(?:\band\s+|,\s*|\bthen\s+)(?:i\s+|we\s+)?did\s+((?:the\s+|my\s+|some\s+|a\s+bit\s+of\s+|our\s+|"
                     r"[a-z]+'s\s+)?([a-z]+))\b", re.I)


def did_too(state, reading, text):
    """'cleaned up the kitchen and did tomorrow's prep until 1': Qwen read one 'cleaning' until 1 and the prep was lost
    (live chat 42). "and did <something>" names an activity of its own when no activity read or known is called by
    that word. The until said after it is its end, not the end of the one before."""
    for match in DID_TOO.finditer(text):
        noun = match.group(2).lower()
        if noun in STOPWORDS or noun in GENERIC_WORDS or len(noun) < 3 or noun in ("it", "that", "this", "nothing"):
            continue
        if any(noun[:4] in {w[:4] for w in words(a["label"] + " " + " ".join(a.get("what") or []))}
               for a in reading["new_activities"]) \
                or any(noun[:4] in {w[:4] for w in words(e["event_label"])} for e in state["events"].values()):
            continue
        before = [a for a in reading["new_activities"] if mentioned_at(a, text) < match.start()]
        if not before:
            continue
        label = f"doing {match.group(1).lower()}"
        activity = {"label": label, "refer_as": label, "type": before[-1]["type"], "importance": "minor",
                    "description": match.group(0).strip(" ,"), "start": None, "end": None, "duration": None,
                    "time_words": None, "approximate": False, "where": list(before[-1]["where"]), "what": [],
                    "with_what": [], "with_whom": [], "alone": False, "told_as": match.group(1).lower()}
        until = UNTIL.search(text, match.end(), match.end() + 12)
        if until and int(until.group(1)) < 24 and before[-1]["end"] and clock_said(before[-1]["end"], until.group(0)):
            activity.update(end=before[-1]["end"], time_words=until.group(0))
            before[-1].update(end=None, duration=None if not before[-1]["start"] else before[-1]["duration"])
            if before[-1]["start"] and before[-1]["duration"] and not duration_said(before[-1], text):
                before[-1]["duration"] = None
        reading["new_activities"].insert(reading["new_activities"].index(before[-1]) + 1, activity)


def the_same_name(state, reading, text):
    """'Alone, also during the deep work. At the gym I trained with my friend Pawel': Qwen made a new 'deep work' at the
    gym with Pawel, and gave the known deep work its own description as a thing done (live chat 47). A new activity
    with no time, called just as a known one and said as "the <name>", is that one; a thing that is the activity's
    own name with more words is no thing of it."""
    for activity in list(reading["new_activities"]):
        label = activity["label"].strip().lower()
        if activity["start"] or activity["end"] or activity["duration"] or AGAIN.search(text):
            continue
        if any(e["event_label"].lower() == label for e in state["events"].values()) \
                and re.search(rf"\b(?:the|my|that)\s+{re.escape(label)}\b", text, re.I):
            reading["new_activities"].remove(activity)
    goal = state["agenda"].get("goal") or {}
    focus_update = next((u for u in reading["updates"] if u["event_id"] == goal.get("event_id")), None)
    for activity in list(reading["new_activities"]):
        label = activity["label"].strip().lower()
        # (a sentence of a known name and a length: "Dishes 20 minutes." for the known doing the dishes, live chat 47)
        bare = re.search(rf"(?:^|[.;!?]\s*)(?:the\s+)?{re.escape(label)}\s+(?:about\s+|maybe\s+|like\s+)?"
                         rf"(\d+\s*(?:minutes?|mins?|hours?)|half an hour|an hour)\b", text, re.I) \
            if re.fullmatch(r"[a-z]{5,}", label) else None
        known = [r for r, e in state["events"].items() if label in words(e["event_label"]) and not e["how_long"]]
        if bare and len(known) == 1 and minutes_in(bare.group(1)) \
                and not (activity["start"] and exact_clock_said(activity["start"], bare.group(0))):
            reading["new_activities"].remove(activity)
            update = next((u for u in reading["updates"] if u["event_id"] == known[0]), None)
            if update is None:
                update = blank_update(known[0])
                reading["updates"].append(update)
            update.update(duration=minutes_in(bare.group(1)), time_words=bare.group(0).strip(" .;"))
            continue
        # ("with Kuba too of course" for the dinner asked about made a 'spending time with Kuba', live chat 47)
        mate = re.match(r"(?:spending\s+time|being|hanging\s+out)\s+with\s+(.+)", label)
        if mate and focus_update and not re.search(r"\bspent\b|\bhung\s+out\b", text, re.I) and any(
                person_name(p).lower() == mate.group(1).strip() for p in focus_update["with_whom"]):
            reading["new_activities"].remove(activity)
    for update in reading["updates"]:
        event = state["events"].get(update["event_id"])
        if event:
            name = event["event_label"].lower()
            # (nor its own verb: 'showered' for the showering, live chat 47)
            verb = re.sub(r"ing$", "", words(name)[0]) if words(name) else ""
            update["what"] = [t for t in update["what"] if not t.lower().startswith(name + " ")
                              and not (len(verb) > 2 and re.fullmatch(rf"{re.escape(verb)}(?:ed|d|s)?", t.strip(), re.I))
                              # (nor a told doing: 'Kuba had a snack', 'answered emails' for the dinner, live chat 47)
                              and not re.search(r"\b(?:had|was|were|did|went|answered|made|took)\b", t, re.I)]


def rest_of_time(state, reading, text):
    """'Cooking and eating together about 20 minutes, the rest of the time was Slack', asked about breakfast, the
    Slack known until 7:30: Qwen made a new 'using Slack' and a new 'cooking and eating' of the same 20 minutes,
    both put after the standup (live chat 47). What "the rest of the time" was, named like a known activity, is that
    one; a new meal without a clock, with the length the answer gives the meal asked about, is that meal."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    for match in re.finditer(r"\bthe\s+rest\s+(?:of\s+(?:the\s+time|it)\s+)?(?:was|I\s+(?:was|did|spent))\b", text, re.I):
        close = re.search(r"[.;!?]", text[match.end():])
        end = match.end() + (close.start() if close else len(text) - match.end())
        for activity in list(reading["new_activities"]):
            if match.end() <= mentioned_at(activity, text) < end and not activity["start"] \
                    and any(names_event(activity["label"], e) for e in state["events"].values()):
                reading["new_activities"].remove(activity)
    if goal.get("kind") != "fields" or focus not in state["events"] or state["events"][focus]["event_type"] != "meal":
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    for activity in list(reading["new_activities"]):
        if activity["type"] == "meal" and not activity["start"] and update and update["duration"] \
                and activity["duration"] in (None, update["duration"]) \
                and re.search(r"\b(?:eat|eating|ate|cooking|cooked)\b", activity["label"], re.I) \
                and not AGAIN.search(text):
            reading["new_activities"].remove(activity)


PHRASAL_DONE = re.compile(r"\b(?:I|we)\s+(?:just\s+|then\s+|also\s+)?([a-z]{3,}ed)\s+(up|down|away)\b(?!\s+(?:to|at|with)\b)",
                          re.I)


def phrasal_done(state, reading, text):
    """'after the gig we packed up, took forever, like 45 min, then i drove home': Qwen and its listing read only the
    drive (live chat 46). "I/we <did> up/down/away" names an activity of its own when nothing read or known is called
    by that verb; a length said right after it ("took ..., like 45 min") is its own. Not 'showed up', 'ended up'."""
    for match in PHRASAL_DONE.finditer(text):
        verb = match.group(1).lower()
        if verb in ("showed", "turned", "ended", "freaked", "calmed", "cheered", "messed", "signed", "settled",
                    "woked", "dressed", "sped", "slowed", "followed", "looked", "backed"):
            continue
        stem = verb[:-3] + "y" if verb.endswith("ied") else verb[:-2]
        if any(stem[:4] == w[:4] for a in reading["new_activities"] for w in words(a["label"])) \
                or any(stem[:4] == w[:4] for e in state["events"].values() for w in words(e["event_label"])):
            continue
        label = f"{verb} {match.group(2).lower()}"     # (made 'packing up' by tidy_label)
        later = [a for a in reading["new_activities"] if mentioned_at(a, text) > match.start()]
        close = re.search(r"[.;!?]|\bthen\b", text[match.end():])
        length = minutes_in(text[match.end():match.end() + close.start()] if close else text[match.end():])
        # (only with its length: "we packed up and left the castle around 10:45" is the leaving's, chat 34)
        if not length:
            continue
        activity = {"label": label, "refer_as": label, "type": "household", "importance": "minor",
                    "description": match.group(0), "start": None, "end": None, "duration": length,
                    "time_words": text[match.end():match.end() + close.start()].strip(" ,") if length and close else None,
                    "approximate": bool(length), "where": [], "what": [], "with_what": [], "with_whom": [],
                    "alone": False, "told_as": verb, "spot": (match.start(1), text)}
        if length:
            for other in later:
                if other["duration"] == length and not other["start"]:
                    other["duration"] = None
        reading["new_activities"].insert(reading["new_activities"].index(later[0]) if later else
                                         len(reading["new_activities"]), activity)


SAT_WITH = re.compile(r"(?:\band\s+|,\s*|\bthen\s+)(?:i\s+|we\s+)?(?:sat|was\s+sitting|sat\s+down)\s+(?:(?:in|on|at|outside\s+in)\s+"
                      r"(?:the|my|our)\s+([a-z]+)\s*)?(?:with\s+(?:the|a|my|our)\s+([a-z]+))?", re.I)


def sat_with(state, reading, text):
    """'so I made coffee and sat in the conservatory with the newspaper until about half past seven': Qwen read one
    'making coffee' until 7:30 (live chat 45). Sitting somewhere, told after another doing, is an activity of its own
    (reading, when it was with the paper or a book); the until after it is its end."""
    for match in SAT_WITH.finditer(text):
        place, thing = (match.group(1) or "").lower(), (match.group(2) or "").lower()
        if not place and not thing:
            continue
        reads = thing in ("newspaper", "paper", "book", "magazine", "novel", "kindle")
        label = f"reading the {thing}" if reads else f"sitting in the {place}" if place else f"sitting with the {thing}"
        if any(re.match(r"(sit|sat|read|relax)", a["label"], re.I) for a in reading["new_activities"]):
            continue
        before = [a for a in reading["new_activities"] if mentioned_at(a, text) < match.start()
                  and not WAKE.search(a["label"])]
        if not before:
            continue
        activity = {"label": label, "refer_as": label, "type": "leisure", "importance": "minor",
                    "description": match.group(0).strip(" ,"), "start": None, "end": None, "duration": None,
                    "time_words": None, "approximate": False, "where": [place] if place else [], "what": [],
                    "with_what": [], "with_whom": [], "alone": False, "told_as": "sat",
                    "spot": (match.start() + len(re.match(r"(?:\s*and\s+|,\s*|\s*then\s+)?", match.group(0)).group(0)),
                             text)}
        until = UNTIL.search(text, match.end(), match.end() + 20)
        if until and before[-1]["end"] and clock_said(before[-1]["end"], until.group(0)):
            activity.update(end=before[-1]["end"], time_words=until.group(0))
            before[-1].update(end=None, duration=None)
        if place:
            before[-1]["where"] = [p for p in before[-1]["where"] if place not in p.lower()]
        reading["new_activities"].insert(reading["new_activities"].index(before[-1]) + 1, activity)


TRIP_FOR = re.compile(r"\b(?:went|cycled|biked|drove|walked|rode|took\s+the\s+\w+|headed|popped)\s+(?:over\s+|out\s+|down\s+)?"
                      r"to\s+(?:the\s+|my\s+|our\s+)?[a-z]+(?:\s+[a-z]+)?\s+for\s+(?:the|a|an|our|my)\s+"
                      r"((?!\d)[a-z]+(?:\s+(?!at\b|and\b|with\b|which\b|that\b|it\b|in\b|on\b)[a-z]+)?)\b", re.I)


def trip_for(state, reading, text):
    """'Then I cycled to the allotment club for the board meeting, it started at 3:30 and went on till 5': Qwen read
    only the cycling, and gave the meeting's times and people to an event id it does not have (live chat 45). What a
    trip was "for" is an activity of its own, right after the trip, when nothing read or known names it; an update
    of Qwen's for an event that does not exist is about it."""
    for match in TRIP_FOR.finditer(text):
        purpose = match.group(1).lower()
        key = [w for w in words(purpose) if len(w) > 3 and w not in STOPWORDS]
        if not key or NOT_PLACES.match(purpose):
            continue
        trips = [a for a in reading["new_activities"] if a["type"] == "travel"
                 and match.start() <= mentioned_at(a, text) < match.end()]
        if len(trips) != 1 or any(set(key) & set(words(a["label"])) for a in reading["new_activities"] if a is not trips[0]) \
                or any(set(key) & set(words(e["event_label"])) for e in state["events"].values()):
            continue
        trip = trips[0]
        activity = {"label": purpose, "refer_as": f"the {purpose}", "type": "social", "importance": "major",
                    "description": match.group(0), "start": None, "end": None, "duration": None, "time_words": None,
                    "approximate": False, "where": list(trip["where"]), "what": [], "with_what": [], "with_whom": [],
                    "alone": False, "told_as": "trip for", "spot": (match.start(1), text)}
        lost = [u for u in reading["updates"] if u["event_id"] not in state["events"]]
        if len(lost) == 1:
            reading["updates"].remove(lost[0])
            for k in ("start", "end", "duration", "time_words", "approximate", "with_whom", "alone"):
                activity[k] = lost[0][k]
            if trip.get("start") == activity["start"]:
                trip.update(start=None)
            if trip.get("end") == activity["end"]:
                trip.update(end=None)
        # (its end, said in the sentence: "it started at 3:30 and went on till 5")
        sentence_end = min([i for i in (text.find(".", match.end()), text.find(";", match.end())) if i >= 0]
                           or [len(text)])
        until = UNTIL.search(text, match.end(), sentence_end)
        if activity["start"] and not activity["end"] and until and to_minutes(activity["start"]) is not None:
            end = clock_in_context(int(until.group(1)), int(until.group(2) or 0), until.group(3),
                                   to_minutes(activity["start"]))
            if end > to_minutes(activity["start"]):
                activity.update(end=to_clock(end), duration=None)
        reading["new_activities"].insert(reading["new_activities"].index(trip) + 1, activity)


HELPERS = re.compile(r"\b((?:some|a\s+few|two|three|several|other|a\s+couple\s+of)\s+(?:people|bystanders|passers-?by|"
                     r"colleagues|nurses|neighbou?rs|friends|strangers)(?:\s+(?:passing\s+by|walking\s+by|nearby|there))?)"
                     r"\s+(?:also\s+|even\s+)?(?:helped|were\s+there|stopped|came\s+to\s+help|joined)", re.I)


def helpers_are_company(reading, text):
    """'... I gave him first aid from 3:45 to 4:20. Some people passing by helped too.': Qwen left the first aid
    without company and it was asked again (live test as Daan, 8 December). People who helped or were there are
    the company of the activity told before them, when it has none."""
    for match in HELPERS.finditer(text):
        told = [a for a in reading["new_activities"] if mentioned_at(a, text) < match.start()
                and not a["with_whom"]]
        if not told:
            continue
        activity = max(told, key=lambda a: mentioned_at(a, text))
        phrase = match.group(1)
        activity["with_whom"] = [{"mention": phrase, "person": phrase}]
        activity["alone"] = False


def helped_by(state, reading, text):
    """'lotte helped with both', asked who was there for the cleaning: Qwen gave Lotte to the cleaning and the prep,
    and also made a new 'helping' at the end of the day (live chat 42). Someone else helping is company, not an
    activity of the person's own: the new 'helping' goes when its helper is the one who 'helped' in the message and
    the person did not say they helped."""
    if re.search(r"\b(?:i|we)\s+(?:also\s+|just\s+)?(?:helped|help)\b", text, re.I):
        return
    for activity in list(reading["new_activities"]):
        if not re.match(r"(?:helping|helped|help)\b", activity["label"].strip(), re.I) or activity["start"]:
            continue
        helpers = {person_name(p).casefold() for p in activity["with_whom"]}
        said = [m.group(1).casefold() for m in re.finditer(r"\b([A-Za-zÀ-ÿ]+)\s+(?:also\s+|even\s+)?helped\b", text, re.I)]
        if helpers and any(h.split()[-1] in said for h in helpers if h.split()):
            reading["new_activities"].remove(activity)


STOPPED_AT = re.compile(r"\b(?:i\s+|we\s+)?(?:stopped|popped|dropped|swung)\s+(?:by|at|into|in at)\s+(?:the|a|my)\s+"
                        r"([a-z]+(?:\s+(?!on\b|and\b|then\b|for\b|to\b|at\b|by\b)[a-z]+)?)\s+on\s+(?:the|my|our)\s+way\b",
                        re.I)


def stop_on_the_way(state, reading, text):
    """'the ride home is only 25 min btw, i stopped at the pharmacy on the way': Qwen put the pharmacy as a place of
    the ride and the stop was lost (live chat 42). A stop "on the way" is an activity of its own, there, right
    after the trip it was told with (the latest trip read or known)."""
    for match in STOPPED_AT.finditer(text):
        place = match.group(1).lower()
        if NOT_PLACES.match(place) or any(place[:4] in {w[:4] for w in words(a["label"])}
                                          for a in reading["new_activities"]) \
                or any(place[:4] in {w[:4] for w in words(e["event_label"])} for e in state["events"].values()):
            continue
        for item in reading["new_activities"] + reading["updates"]:
            item["where"] = [p for p in item["where"] if place not in p.lower()]
        known_trips = [r for r in chronological(state) if state["events"][r]["event_type"] == "travel"]
        told_trip = [a for a in reading["new_activities"] if a["type"] == "travel" or TRIP_TO.match(a["label"])]
        named = [r for r in known_trips if any(u["event_id"] == r for u in reading["updates"])]
        stop = {"label": f"stopping at the {place}", "refer_as": f"the stop at the {place}", "type": "shopping",
                "importance": "minor", "description": match.group(0), "start": None, "end": None, "duration": None,
                "time_words": None, "approximate": False, "where": [place], "what": [], "with_what": [],
                "with_whom": [], "alone": False}
        if told_trip:
            reading["new_activities"].insert(reading["new_activities"].index(told_trip[-1]) + 1, stop)
        elif named or known_trips:
            stop["follows"] = (named or known_trips)[-1]
            reading["new_activities"].append(stop)


GOT_UP_AT = re.compile(r"\b(?:got|get|getting)\s+(?:up|out\s+of\s+bed|off\s+the\s+(?:sofa|couch))\s+(?:at|around|about|like)\s+"
                       r"(?:about\s+|around\s+|like\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b(?!\s*(?:min|hour))", re.I)


def got_up_at(state, reading, text):
    """'just scrolled my phone in bed for a bit, then got up around 5:30 and called my mom', asked about 16:00-18:00
    (live chat 42: the 5:30 was lost, Qwen gave 14:00-14:40). Once the day's waking is known, getting up later is
    not a new waking: its clock ends what was told before it and starts what is told right after it."""
    if not any(WAKE.search(e["event_label"]) and e["start"] for e in state["events"].values()):
        return
    # (not a message about the waking itself: "actually I got up at 4:20, not 4:30", live chat 11)
    if any(WAKE.search(a["label"]) for a in reading["new_activities"]) or any(
            WAKE.search((state["events"].get(u["event_id"]) or {}).get("event_label", "")) for u in reading["updates"]):
        return
    for match in GOT_UP_AT.finditer(text):
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if hour >= 24 or minute >= 60:
            continue
        told = sorted([a for a in reading["new_activities"] if mentioned_at(a, text) < len(text)
                       and not WAKE.search(a["label"])], key=lambda a: mentioned_at(a, text))
        before = [a for a in told if mentioned_at(a, text) < match.start()]
        after = [a for a in told if mentioned_at(a, text) >= match.end()]
        goal = state["agenda"].get("goal") or {}
        around = goal["window"][0] if goal.get("kind") == "gap" and goal.get("window") else \
            (interval(state["events"][latest_event(state)]) or [None, None])[1] if latest_event(state) else None
        clock = to_clock(clock_in_context(hour, minute, match.group(3), around) % (24 * 60))
        if not before:
            continue
        if before and not clock_said(before[-1]["end"], match.group(0)):
            before[-1].update(end=clock, time_words=match.group(0), handed_end=True)
            if before[-1]["start"] and not clock_said(before[-1]["start"], text):
                before[-1]["start"] = None
            if before[-1]["duration"] and not duration_said(before[-1], text):
                before[-1]["duration"] = None
        if after and not clock_said(after[0]["start"], match.group(0)):
            after[0].update(start=clock, time_words=match.group(0), handed_start=True)
            if after[0]["end"] and not clock_said(after[0]["end"], text):
                after[0]["end"] = None
            if after[0]["duration"] and not duration_said(after[0], text):
                after[0]["duration"] = None


BARE_BREAK = re.compile(r"(?:taking\s+|took\s+|having\s+)?(?:a\s+|the\s+|my\s+)?(?:mandatory\s+|short\s+|quick\s+|long\s+|"
                        r"rest\s+|required\s+|little\s+)?break", re.I)


def break_filled(reading, text):
    """'then the mandatory break, 45 min. I had breakfast at a truck stop': Qwen read a break and then a breakfast after
    it (live chat 43). A bare break, and right after it in the message an activity with no time of its own, is that
    activity: it takes the break's times and the break goes."""
    told = sorted([a for a in reading["new_activities"] if mentioned_at(a, text) < len(text)],
                  key=lambda a: mentioned_at(a, text))
    for i, activity in enumerate(told[:-1]):
        if not BARE_BREAK.fullmatch(activity["label"].strip()):
            continue
        nxt = told[i + 1]
        # (only a meal: a call made in the break is a part of it, "a quick break and called my daughter", chat 10)
        if nxt["type"] != "meal" and not MEAL_NAMES.search(nxt["label"]):
            continue
        if nxt["start"] or nxt["end"] or (nxt["duration"] and duration_said(nxt, text)) or BARE_BREAK.fullmatch(
                nxt["label"].strip()) or mentioned_at(nxt, text) - mentioned_at(activity, text) > 80:
            continue
        nxt.update(start=activity["start"], end=activity["end"], duration=activity["duration"],
                   time_words=activity["time_words"], approximate=activity["approximate"],
                   handed_start=activity.get("handed_start", False))
        nxt["where"] = nxt["where"] or activity["where"]
        reading["new_activities"].remove(activity)


WAITED = re.compile(r"\b(?:i\s+|we\s+)?waited\s+(?:(?:in|at|on)\s+(?:the|my|a|our)\s+([a-z]+)\s+)?(?:for\s+)?(?:like\s+|about\s+|"
                    r"around\s+|almost\s+|maybe\s+|over\s+)?(an hour(?: and a half)?|half an hour|\d+\s*(?:min\w*|hours?|hrs?))",
                    re.I)


def waited(state, reading, text):
    """'unloading at the warehouse took ages because the forklift guy was on lunch, so I waited in the cab like an
    hour and then unloading was 40 min': Qwen read one unloading of 100 minutes (live chat 43). Waiting said with its
    length is an activity of its own; when the activity it held up is named again after it with a length of its own,
    the waiting goes right before it and that length is its length."""
    for match in WAITED.finditer(text):
        if any(re.match(r"wait", a["label"], re.I) for a in reading["new_activities"]):
            continue
        minutes = minutes_in(match.group(2))
        if not minutes:
            continue
        wait = {"label": "waiting", "refer_as": "the waiting", "type": "special", "importance": "minor",
                "description": match.group(0), "start": None, "end": None, "duration": minutes,
                "time_words": match.group(0), "approximate": True, "where": [match.group(1).lower()] if match.group(1)
                and not NOT_PLACES.match(match.group(1)) else [], "what": [], "with_what": [], "with_whom": [],
                "alone": False, "spot": (match.start(), text)}
        later = text[match.end():]
        held = None
        for activity in reading["new_activities"]:
            stems = {w[:5] for w in words(activity["label"]) if len(w) > 4}
            again = next((m for m in re.finditer(r"\b(\w{5,})\w*\s+(?:was|took|lasted)\s+(?:only\s+|just\s+|about\s+|"
                                                 r"like\s+|maybe\s+|around\s+)?(\d+\s*(?:min\w*|hours?)|an hour|"
                                                 r"half an hour)", later, re.I)
                          if m.group(1).lower()[:5] in stems), None)
            if again and mentioned_at(activity, text) < match.start():
                held = (activity, minutes_in(again.group(2)))
                break
        if held:
            activity, own = held
            activity.update(duration=own, end=None if activity["start"] else activity["end"],
                            time_words=activity["time_words"])
            activity["spot"] = (match.end() + 1, text)
            activity["handed_where"] = bool(activity["where"])   # (its place told where it was first named)
            reading["new_activities"].insert(reading["new_activities"].index(activity), wait)
        else:
            spot = next((i for i, a in enumerate(reading["new_activities"]) if mentioned_at(a, text) > match.start()),
                        len(reading["new_activities"]))
            reading["new_activities"].insert(spot, wait)


def place_as_activity(reading):
    """'library till 15:30 working on the group assignment': Qwen read a 'library' 13:15-15:30 and the assignment
    work 13:30-15:30 at the library (live chat 44). A new activity named only by the place of another new activity of
    the message is that place: the other gets its times and company, and it goes."""
    for activity in list(reading["new_activities"]):
        label = re.sub(r"^(?:the|my|our|at the|at)\s+", "", activity["label"].strip().lower())
        # (not a place that is a doing too, 'gym', 'school', 'work', nor the place a trip goes to: chats 9, 28, 39)
        if len(label.split()) > 2 or re.fullmatch(r"gym|school|work|class|church|uni|university|office|practice|"
                                                  r"training|swimming pool|pool|mass|kindergarten|daycare", label):
            continue
        other = next((b for b in reading["new_activities"] if b is not activity and b["type"] != "travel"
                      and not TRIP_TO.match(b["label"]) and any(
            re.sub(r"^(?:the|my|our)\s+", "", p.strip().lower()) == label for p in b["where"])), None)
        if other is None:
            continue
        if not other["start"] or (activity["start"] and other["end"] == activity["end"]):
            other["start"] = activity["start"] or other["start"]
        other["end"] = other["end"] or activity["end"]
        if other["start"] and other["end"]:
            other["duration"] = None
        other["with_whom"] += [p for p in activity["with_whom"] if person_name(p).lower() not in
                               {person_name(q).lower() for q in other["with_whom"]}]
        other["alone"] = other["alone"] and not other["with_whom"]
        reading["new_activities"].remove(activity)


def trip_to_known_place(state, reading, text):
    """'the cafe is 10 min by bike from the library btw, I went straight there', the shift at the cafe known from
    16:00: the ride was put after the shift (live chat 44). A new trip without a clock, to the place of a known
    activity with a start that has no trip before it, goes right before that activity."""
    for activity in reading["new_activities"]:
        if activity["start"] or activity["end"] or activity.get("precedes") or activity.get("follows"):
            continue
        # (also told by its description: 'biking' "biking to the cafe", typed leisure)
        trip = TRIP_TO.match(activity["label"].strip()) or (
            TRIP_TO.match((activity.get("description") or "").strip()) if TRAVEL_LABEL.search(activity["label"]) else None)
        if not trip and activity["type"] != "travel":
            continue
        place = (trip.group(2) if trip else (activity["where"] or [""])[0]).lower()
        place = re.sub(r"^(?:the|my|our)\s+", "", place).strip()
        if not place or place in ("home", "back"):
            continue
        there = [r for r in chronological(state) if state["events"][r]["start"]
                 and state["events"][r]["event_type"] != "travel"
                 and any(re.sub(r"^(?:the|my|our)\s+", "", p.lower()).strip() == place
                         or place in words(state["events"][r]["event_label"]) for p in state["events"][r]["where"]
                         or [""])
                 and (state["events"].get(state["events"][r]["after"]) or {}).get("event_type") != "travel"]
        if len(there) == 1:
            activity["precedes"] = there[0]
            if state["events"][there[0]]["after"] in state["events"]:
                activity["follows"] = state["events"][there[0]]["after"]
            activity["where"] = [p for p in activity["where"] if p.lower() not in ("back garden",)]


def leading_company(state, reading, text):
    """'with my coworker Femke. the cafe is 10 min by bike from the library btw', asked who was there at the shift:
    Qwen gave Femke to the ride told after (live chat 44). Asked about the company of the activity in focus, an
    answer opening with a "with ..." sentence gives those people to that activity, not to what is told later."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or "with_whom" not in goal.get("fields", []) or focus not in state["events"]:
        return
    opening = re.match(r"\W*(?:yes,?\s+|yeah,?\s+)?with\s+([^.;!?]+)[.;!?]", text, re.I)
    if not opening:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    for activity in reading["new_activities"]:
        if mentioned_at(activity, text) < opening.end():
            continue
        moved = [p for p in activity["with_whom"] if person_name(p) and re.search(
            rf"\b{re.escape(person_name(p).split()[-1])}\b", opening.group(1), re.I)]
        if not moved:
            continue
        activity["with_whom"] = [p for p in activity["with_whom"] if p not in moved]
        if update is None:
            update = blank_update(focus)
            reading["updates"].append(update)
        update["with_whom"] += [p for p in moved if person_name(p).lower() not in
                                {person_name(q).lower() for q in update["with_whom"]}]
        update["alone"] = False


def arrived_by(reading, text):
    """'at the depot by 6, loading the van took about 45 min': the loading had no start and nothing to follow (live
    chat 32). Being somewhere by a clock, and right after it an activity without a clock of its own, is that activity
    starting then, there."""
    for match in ARRIVED_BY.finditer(text):
        if match.group(1).lower() in STOPWORDS or re.fullmatch(r"\d+", match.group(1)):
            continue
        hour, _, minute = match.group(2).replace(".", ":").partition(":")
        if int(hour) >= 24:
            continue
        nxt = [a for a in reading["new_activities"] if match.end() <= mentioned_at(a, text) <= match.end() + 3]
        if len(nxt) != 1 or nxt[0].get("start"):
            continue
        clock = to_clock(int(hour) * 60 + int(minute or 0))
        earlier = [to_minutes(a["start"]) for a in reading["new_activities"] if a.get("start")
                   and mentioned_at(a, text) < match.start()]
        if earlier and to_minutes(clock) < max(earlier) and int(hour) < 12:
            clock = to_clock(to_minutes(clock) + 12 * 60)
        nxt[0]["start"] = clock
        nxt[0]["handed_start"] = True
        if not nxt[0]["where"]:
            nxt[0]["where"] = [match.group(1).lower()]
            nxt[0]["handed_where"] = True


def job_told(reading, text):
    """'5:15, I drive parcels. at the depot by 6, loading the van took about 45 min, then on the road ... finished the
    route around 15:30': Qwen made 'drive parcels' 05:15-15:30, with the clock of the waking up (live chat 32). An
    activity told as what the person does for a living (present tense "I drive / I teach parcels", no clock in its
    clause) has no start of its own: it comes after what the message tells later, up to its end."""
    cuts = [0] + [m.end() for m in CLAUSE_CUT.finditer(text)] + [len(text) + 1]
    for activity in list(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        if spot >= len(text) or not activity.get("start"):
            continue
        begin = max(c for c in cuts if c <= spot)
        clause = text[begin:min(c for c in cuts if c > spot)]
        # (a verb with a hyphen is one word: "Mehmet and I video-called my mum" is past, live test as Sofia, 9 December:
        # the call lost its 21:30)
        said = re.match(r"\W*(?:and\s+|so\s+|but\s+)?(?:i|we)\s+(?:just\s+|basically\s+)?([a-z]+(?:-[a-z]+)*)\b", clause,
                        re.I)
        if not said or re.search(r"\d", clause):
            continue
        verb = said.group(1).lower()
        if verb.endswith("ed") or verb in set(PAST_FORMS.values()) | {"was", "were", "had", "got", "went", "did",
                                                                      "made", "took", "am", "have", "do", "get"} \
                or not words(activity["label"])[:1] or not words(activity["label"])[0].startswith(verb[:4]):
            continue
        if clock_said(activity["start"], clause) or not clock_said(activity["start"], text[:begin]):
            continue
        activity.update(start=None, duration=None)
        # (named as the doing, not the bare verb: 'drive parcels' -> 'delivering parcels' from its description, or
        # 'driving parcels'; the bare 'drive' read as a trip to it)
        thing = [w for w in words(activity["label"])[1:] if w not in STOPWORDS]
        told = re.fullmatch(r"([a-z]+ing)\s+(.+)", (activity.get("description") or "").strip().lower())
        if told and thing and set(thing) <= set(words(told.group(2))):
            activity["label"] = activity["refer_as"] = told.group(0)
        elif thing and not words(activity["label"])[0].endswith("ing"):
            stem = words(activity["label"])[0]
            stem = stem[:-1] if stem.endswith("e") and not stem.endswith("ee") else stem
            activity["label"] = activity["refer_as"] = f"{stem}ing {' '.join(words(activity['label'])[1:])}"
        # (its end, told as the end of the day's work: "finished the route / my shift / work around 15:30")
        finished = re.search(r"\b(?:finished|done\s+with|wrapped\s+up|ended|end(?:ed)?)\s+(?:the|my|our)?\s*[a-z]+\s+"
                             r"(?:at|around|by|about)\s+(?:about\s+|around\s+|like\s+)?(\d{1,2}(?:[:.]\d\d)?)", text, re.I)
        if activity.get("end") and finished and exact_clock_said(activity["end"], finished.group(0)):
            activity["handed_end"] = True
        later = [a for a in reading["new_activities"] if a is not activity and mentioned_at(a, text) > spot
                 and not a.get("start")]
        if later:
            reading["new_activities"].remove(activity)
            reading["new_activities"].insert(reading["new_activities"].index(later[-1]) + 1, activity)


def hint_yes(state, reading, text):
    """'in the living room, yes she was on her play mat', asked "where was that, and was the baby there too?": Qwen
    gave the place but not the baby (live chat 19). A 'yes' in the answer about the activity asked about, when the
    question named a person, is that person there."""
    goal = state["agenda"].get("goal") or {}
    focus, hint = goal.get("event_id"), goal.get("hint")
    if goal.get("kind") != "fields" or focus not in state["events"] or not hint or "with_whom" not in goal.get("fields", []):
        return
    head = re.match(r"[^.;!?]*", text).group(0)
    if not re.search(r"\b(yes|yeah|yep)\b", head, re.I) or re.search(r"\b(no|not|nope|alone)\b", head, re.I):
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    if not update["with_whom"] and not any(person_name(p).casefold() == hint.casefold()
                                           for p in state["events"][focus]["with_whom"]):
        update["with_whom"] = [{"mention": hint, "person": hint}]
        update["alone"] = False


def drop_unsaid(reading, text):
    """A new activity none of whose words (label or description) is in the message was not told: Qwen took it from
    the conversation ("It took 30 minutes, and then another 30 minutes to eat the lunch" gave a second 'relaxing',
    live test 3 December). Words are compared by their first 4 letters (relaxed / relaxing)."""
    # (time words do not count: "About an hour" gave 'resting' described as "rested for about an hour")
    time_words = {"about", "around", "hour", "hours", "minute", "minutes", "half", "quarter", "for", "until", "from",
                  "then", "after", "before", "later", "some", "while", "time", "long", "the", "and", "was"}
    said = {w[:4] for w in words(text) if len(w) > 2 and w not in time_words}
    # (what was not done is no activity: "I skipped breakfast and ran to catch the bus", live chat 13)
    reading["new_activities"] = [a for a in reading["new_activities"] if not re.match(
        r"(skipp(ed|ing)|skip|didn'?t (have|eat|get)|did not (have|eat|get)|no time for)\b",
        (a.get("description") or a["label"]).strip(), re.I)]
    # (nor the kind of day it was: "So today was concert day!" gave 'concert day' 07:45-11:30, live chat 40)
    reading["new_activities"] = [a for a in reading["new_activities"] if not (
        re.fullmatch(r"(?:a\s+|the\s+)?([a-z]+)\s+day", a["label"].strip(), re.I)
        and re.search(r"\b(?:today|it)\s+(?:was|is)\s+(?:a\s+|my\s+|the\s+)?(?:big\s+)?"
                      + re.escape(a["label"].strip().split()[-2]) + r"\s+day\b", text, re.I))]
    # (nor what was only meant: "was going to go to the gym but didn't", "didn't go to the gym", live chat 30)
    cuts = [0] + [m.end() for m in re.finditer(r"[.;!?](?=\s|$)", text)] + [len(text) + 1]
    for activity in list(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        if spot >= len(text):
            continue
        sentence = text[max(c for c in cuts if c <= spot):min(c for c in cuts if c > spot)]
        before = text[max(c for c in cuts if c <= spot):spot]
        meant = re.search(r"\b(?:was|were)\s+(?:going|gonna|supposed|meant|planning|hoping)\s+to\b|"
                          r"\b(?:wanted|planned|meant|tried)\s+to\b", before, re.I)
        undone = re.search(r"\bbut\s+(?:I\s+|we\s+)?(?:then\s+)?(?:didn'?t|did\s+not|never|couldn'?t|could\s+not|"
                           r"skipped|bailed|gave\s+up)\b", sentence[len(before):], re.I)
        never = re.search(r"\b(?:didn'?t|did\s+not|never|couldn'?t)\s+(?:\w+\s+){0,3}$", before, re.I) \
            and not re.search(r"\bbut\b", before[-40:], re.I)
        if (meant and undone) or never:
            reading["new_activities"].remove(activity)
    for activity in list(reading["new_activities"]):
        own = [w for w in words(activity["label"] + " " + activity.get("description", ""))
               if len(w) > 2 and w not in STOPWORDS and w not in LIGHT_VERBS and w not in time_words]
        # (a name not said, described as more than another activity told: 'resting', "went back to bed until noon",
        # next to 'going back to bed', "went back to bed", live chat 12; its times go to that one)
        named = [w for w in words(activity["label"]) if len(w) > 2 and w not in STOPWORDS and w not in LIGHT_VERBS]
        twin = next((a for a in reading["new_activities"] if a is not activity and words(a.get("description", ""))
                     and set(words(a["description"])) < set(words(activity.get("description", "")))
                     and (set(words(activity.get("description", ""))) - set(words(a["description"])))
                     <= {"until", "till", "til", "noon", "midnight", "from", "to", "at", "about", "around"}
                     | set(re.findall(r"\d+", activity.get("description", "")))
                     # ('meeting', "grabbed a coffee with Mia", next to 'grabbing a coffee' with Mia, live chat 13)
                     | {"with"} | {w for p in a.get("with_whom") or [] for w in words(str(p.get("mention", "")))}
                     and not WAKE.search(activity["label"])), None)
        said3 = {w[:3] for w in words(text) if len(w) > 2}
        if named and not any(w[:3] in said3 for w in named) and twin is not None:
            for key in ("start", "end", "duration"):
                twin[key] = twin[key] or activity[key]
            reading["new_activities"].remove(activity)
        # (not waking up: "At half past seven" answers "What time did you wake up?")
        # ('eating' told as "we ate at 7:10", live chat 17)
        # (a short name said whole counts: 'watching TV', "TV after", live chat 36)
        elif own and not any(w[:4] in said or PAST_FORMS.get(w, "-") in words(text) for w in own) \
                and not any(len(w) == 2 and w not in STOPWORDS and w not in LIGHT_VERBS and w in words(text)
                            for w in words(activity["label"])) \
                and not WAKE.search(activity["label"]):
            reading["new_activities"].remove(activity)
        # "I slept in, woke up around 9:30": sleeping in only says the waking up was late (live chat 5)
        elif re.match(r"(slept|sleep|sleeping|lie|lying|lay) in\b", activity["label"], re.I) and WAKE.search(text):
            reading["new_activities"].remove(activity)


def merge_retold(state, reading, text):
    """A correction or a retelling names activities that are already saved ("I just said that I first relaxed and
    then I prepared lunch", "No, I relaxed from 12:30 to 13:00 and then I started preparing lunch at 13:00").
    Live test 3 December: each one was saved a second time. In such a message a new activity like a known recent
    one IS that one: its times correct it. Not with 'again/another' (a second relaxing is new)."""
    if not (RETELL.search(text) or CORRECTION_CUE.search(text)) or AGAIN.search(text):
        return
    recent = [ref for ref in chronological(state)][-4:]
    for activity in list(reading["new_activities"]):
        # (a trip placed after a named activity is a new one: the ride home after the groceries, live chat 17)
        if activity.get("follows") and activity["type"] == "travel":
            continue
        known = [ref for ref in similar_events(state, activity["label"]) if ref in recent]
        if not known:
            continue
        start = to_minutes(activity.get("start"))
        ref = min(known, key=lambda r: abs(interval(state["events"][r])[0] - start)
                  if start is not None and interval(state["events"][r]) else 0) if start is not None else known[-1]
        reading["new_activities"].remove(activity)
        reading["updates"].append({"event_id": ref, **activity, "correction": bool(activity["start"] or activity["end"]
                                                                                   or activity["duration"])})


def move_before(state, first, second, turn):
    """Put `first` (with a duration) right before `second` (with a start): it ends when `second` starts. The story
    order follows, and a trip before `first` that ran into it is shortened."""
    a, b = state["events"][first], state["events"][second]
    span = interval(b)
    # Without a length it fills the time between the activity before `second` and `second` ("the chilling was before
    # the gym, right after I got home": 18:20-19:00, live chat 9)
    before = state["events"].get(b.get("after") or "")
    if span and not a["how_long"] and before is not None and before is not a and interval(before) \
            and (before["how_long"] or WAKE.search(before["event_label"])) \
            and 0 < span[0] - interval(before)[1] <= 4 * 60:   # (waking up is a moment: the shower after it)
        start = interval(before)[1]
        set_start(state, first, start % (24 * 60), turn, correction=True)
        record(state, first, "how_long", span[0] - start, turn, correction=True)
        a["start_inferred"], a["approximate"] = None, True
        for other in state["events"].values():
            if other is not b and other.get("after") == first:
                other["after"] = a.get("after")
        a["after"], b["after"] = b["after"], first
        return True
    if not span or not a["how_long"]:
        return False
    start = span[0] - a["how_long"]
    set_start(state, first, start, turn, correction=True)
    a["start_inferred"] = None
    a["approximate"] = True
    if b.get("after") != first:
        a["after"], b["after"] = (b.get("after") if b.get("after") != first else a.get("after")), first
    trip = state["events"].get(a["after"]) if a["after"] else None
    if trip and trip["event_type"] == "travel" and interval(trip) and interval(trip)[0] < start < interval(trip)[1]:
        record(state, a["after"], "how_long", start - interval(trip)[0], turn, correction=True)
    return True


ORDER_TOLD = re.compile(r"\b([a-z][a-z ]{2,40}?)\s+(?:was|came|happened|is)\s+(before|after)\s+(?:the\s+|my\s+)?"
                        r"([a-z][a-z ]{2,40}?)(?=\s*(?:[,.!?;]|\bnot\b|\band\b|$))", re.I)


def order_told(state, text, turn):
    """'Relaxing was before preparing lunch, not after' (live test 3 December: ignored, the relaxing stayed after
    the lunch and the agent went on from there)."""
    match = ORDER_TOLD.search(text)
    # "oh no wait, I walked the dog first, before breakfast" (live chat 8)
    first_before = re.search(r"\b(?:i\s+)?([a-z]+(?:\s+[a-z]+){0,3}?)\s+first\b[\s,]*(?:and\s+)?(?:then\s+)?before\s+"
                             r"(?:the\s+|my\s+|our\s+)?([a-z]+)", text, re.I)
    if not match and first_before:
        order = chronological(state)
        a = [r for r in order if names_event(first_before.group(1), state["events"][r])]
        b = [r for r in order if names_event(first_before.group(2), state["events"][r])]
        if a and b and a[-1] != b[-1]:
            return move_before(state, a[-1], b[-1], turn)
    if not match:
        return False
    first = similar_events(state, match.group(1))
    second = similar_events(state, match.group(3))
    if not first or not second or first[-1] == second[-1]:
        return False
    a, b = (first[-1], second[-1]) if match.group(2).lower() == "before" else (second[-1], first[-1])
    return move_before(state, a, b, turn)


def first_then(state, created, text, turn):
    """'I first relaxed in the sofa for about 30 minutes and then I started preparing lunch at 13:00': a new activity
    with a duration, told right before 'then' + a known activity with a said start, ends when that one starts (live
    test 3 December: the relaxing was put after the lunch, 13:30-14:00)."""
    if not re.search(r"\b(first|before)\b", text, re.I):
        return
    # "before class I walked to uni, about 15 minutes": the new activity goes right before the one named
    for match in re.finditer(r"\bbefore\s+(?:the\s+|my\s+)?([a-z]+(?:\s+[a-z]+)?)", text, re.I):
        known = [r for r in similar_events(state, match.group(1).split()[0]) if r not in created and interval(state["events"][r])]
        told = [r for r in created if state["events"][r]["how_long"]
                and (not state["events"][r]["start"] or state["events"][r].get("start_inferred"))]
        if known and len(told) == 1:
            move_before(state, told[0], known[-1], turn)
            return
    # "I had a quick shower first", asked about the loading of the van: before the activity asked about (live chat
    # 11: it was put after the stall set-up)
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id") if goal.get("kind") == "fields" else None
    for ref in created:
        event = state["events"][ref]
        place = mentioned_at({"label": event["event_label"], "description": event["description"]}, text)
        clause = re.split(r"[,.;!?]", text[place:], maxsplit=1)[0] if place < len(text) else ""
        if focus in state["events"] and focus != ref and interval(state["events"][focus]) \
                and not event["start"] and not event["how_long"] \
                and (re.search(r"\bfirst\b", clause, re.I) or re.search(r"\bfirst\W*$", text[max(0, place - 12):place],
                                                                        re.I)):
            move_before(state, ref, focus, turn)
            return
    for ref in created:
        event = state["events"][ref]
        # Only a duration was said for it (a said start stays)
        if not event["how_long"] or (event["start"] and not event.get("start_inferred")):
            continue
        place = mentioned_at({"label": event["event_label"], "description": event["description"]}, text)
        step = THEN.search(text[place:]) if place < len(text) else None
        if not step:
            continue
        later = text[place + step.end():]
        for other, e in state["events"].items():
            # The activity told after 'then', whose start was said
            if other == ref or not interval(e) or e.get("start_inferred"):
                continue
            named = [w for w in words(e["event_label"]) if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 3]
            if named and any(re.search(rf"\b{re.escape(w[:5])}", later, re.I) for w in named) and (
                    not interval(event) or interval(event)[0] >= interval(e)[0]):
                move_before(state, ref, other, turn)
                break


def retold(state, reading, previous, text=""):
    """The person tells again what they already told (bench r5: a terse nurse, asked about a gap, told her
    afternoon again: 'Lunch' -> 'Paperwork' -> 'Discharging a patient' ..., and each was saved a second time
    with a guessed time). A new activity without a time is the known one when it is a main meal that is
    already saved, or when the known one with that label is the one that came right after `previous`.
    Matching continues along the story; the first activity that is really new stops it."""
    for activity in list(reading["new_activities"]):
        if activity["start"] or another_time(state, activity, text):
            break
        match = None
        for ref, event in state["events"].items():
            if not same_activity(activity["label"], event["event_label"]):
                continue
            if MAIN_MEAL.match(activity["label"]) and MAIN_MEAL.match(event["event_label"]):
                # (not when told after a known activity that came after that meal: "the drive home was an hour, then
                # i ate some leftover pasta in the kitchen before bed", the dinner known at 16:45, live chat 46)
                spot = mentioned_at(activity, text) if text and "description" in activity else len(text)
                span = interval(event)
                if text and span and spot < len(text) and any(
                        interval(e) and interval(e)[0] >= span[0] + (event["how_long"] or 0) + 60
                        and names_event(text[:spot], e) for r, e in state["events"].items() if r != ref):
                    continue
                match = ref
            elif previous and (event.get("after") == previous or follows(state, previous, ref)):
                match = ref
        if not match:
            break
        reading["new_activities"].remove(activity)
        reading["updates"].append({"event_id": match, "correction": False, **activity})
        previous = match


def same_trip(state, reading, follows_one_of):
    """A trip told again in other words is the known trip (live test 3 December: 'cycling to university', still
    without a time, and then 'the bike ride took about 20 minutes' were saved as two activities). A new travel
    activity without a time is the known travel activity without a time that follows the same activity.
    Returns the known trips that were told again."""
    merged = []
    for activity in list(reading["new_activities"]):
        if activity["type"] != "travel":
            continue
        # The known trip without a time that follows the same activity. (Matching by name alone also merged
        # "biked home" into "biked to the gym", so it is not done.)
        # (not one timed in this same message, nor one by another way of going: "train 9.05 to 9.35 then walked to
        # the exam hall" merged the walk into the train, live chat 24)
        modes = lambda label: {mode for mode, stems in (("walk", ("walk",)), ("bike", ("bik", "cycl")),  # noqa
                                                        ("car", ("driv", "drove", "car\\b", "taxi")),
                                                        ("rail", ("train", "tram", "metro", "subway")),
                                                        ("bus", ("bus\\b",)), ("fly", ("fly", "flight", "flew")),
                                                        ("run", ("ran\\b", "run")))
                               if any(re.search(rf"\b{stem}", label, re.I) for stem in stems)}
        match = next((ref for ref, event in state["events"].items()
                      if event["event_type"] == "travel" and event["start"] is None
                      and event.get("after") in follows_one_of
                      and not any(u["event_id"] == ref and u["start"] for u in reading["updates"])
                      and not (modes(activity["label"]) and modes(event["event_label"])
                               and not modes(activity["label"]) & modes(event["event_label"]))), None)
        if match:
            reading["new_activities"].remove(activity)
            # The known label is kept ('cycling to university' says more than 'bike ride')
            reading["updates"].append({"event_id": match, "correction": False,
                                       **{k: v for k, v in activity.items() if k not in ("label", "refer_as")}})
            merged.append(match)
    return merged


def follows(state, first, second):
    """Does `second` start at most 30 minutes after `first` ends?"""
    a, b = interval(state["events"][first]), interval(state["events"][second])
    return bool(a and b) and 0 <= b[0] - a[1] <= 30


def changes_something(state, update):
    """Does this update add or change anything? Qwen sometimes 'updates' an activity with what is already known."""
    event = state["events"].get(update["event_id"])
    if not event:
        return False
    if update["start"] and update["start"] != event["start"] or \
            update["duration"] and update["duration"] != event["how_long"]:
        return True
    if update["alone"] and event["status"]["with_whom"] != "explicit_none":
        return True
    if any(person["mention"] not in event["with_whom"] for person in update["with_whom"]):
        return True
    return any(value not in event[field] for field in ("where", "what", "with_what") for value in update[field])


def activity_from_answer(state, reading, text):
    """Leolani asked what came next and the person answered with a short activity ('Driving home'),
    but the LLM found no new activity. Without this the agent asks the same question again and again
    (a simulated terse person got stuck in such a loop). The answer itself becomes the activity."""
    goal = state["agenda"].get("goal") or {}
    plain = text.strip().rstrip(".!")
    if goal.get("kind") not in ("continue", "part") or reading["new_activities"] or reading["updates"] \
            or reading["intent"] in ("nothing", "finish", "dont_know", "decline", "question", "move_on") \
            or not 1 <= len(plain.split()) <= 8 or re.search(r"\b(nothing|that'?s all|no more|not sure|"
                                                             r"don'?t (know|remember))\b", plain, re.I):
        return reading
    label = re.sub(r"^(then |and |after that,? |i |we )+", "", plain, flags=re.I)
    if not re.match(r"[a-z]+(ing|ed)\b|(had|went|took|ate|made|met|did|got|saw)\b", label, re.I):
        return reading  # not an activity ('Yes', 'With Ines', 'At home')
    reading["intent"] = "story"
    reading["new_activities"].append({
        "label": label[0].lower() + label[1:], "refer_as": label[0].lower() + label[1:],
        "type": "travel" if TRAVEL_LABEL.search(label) or HOME_TRIP.search(label) else "special",
        "importance": "major", "description": label, "start": None, "end": None, "duration": None,
        "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [], "with_whom": [],
        "alone": False})
    return reading


def suspicious_updates(state, reading, text):
    """Updates that change an already known time of an activity the person is not talking about.

    Example from a test: "I went back home, took a quick 5 minute shower and had dinner" was
    read as new times for 'resting' and 'lunch'. A real correction has a cue ("actually",
    "sorry, it was...") or is about the activity we just asked about.
    """
    goal = state["agenda"].get("goal") or {}
    # Only a question about the details of an activity makes it the one being talked about;
    # "What came next after the movie?" asks for a NEW activity.
    focus = goal.get("event_id") if goal.get("kind") == "fields" else None
    if CORRECTION_CUE.search(text) or RETELL.search(text):
        return []
    said = set(words(text))
    found = []
    for update in reading["updates"]:
        event = state["events"].get(update["event_id"])
        if not event or update["event_id"] == focus:
            continue
        if (update["start"] and event["start"] and update["start"] != event["start"]) or \
                (update["duration"] and event["how_long"] and update["duration"] != event["how_long"]):
            found.append(update)
        elif goal.get("kind") in ("continue", "part", "gap") and not any(
                w in said for w in words(event["event_label"] + " " + event["refer_as"])
                if w not in STOPWORDS and len(w) > 2) and (
                update["start"] or update["duration"] or
                (not reading["new_activities"] and (update["what"] or update["where"] or update["with_whom"]))):
            # Also: "Meeting his granddaughter" (asked what came next) saved as 'what' of the drive before it
            # Leolani asked what came next and the person told a new activity, but the LLM put its
            # times on an old one ('worked on assignments 16-19' saved as the times of 'going home')
            found.append(update)
    return found


# ============================================================ memory update
MEAL_RENAMED = re.compile(r"\b(?:the\s+|my\s+)?(\w+)\s+was\s+(?:(?:more\s+like|actually|really|just|only|kind\s+of|"
                          r"rather)\s+)+an?\s+(breakfast|brunch|lunch|dinner|supper|snack)\b", re.I)


def meal_renamed(state, text):
    """'the toast was more like a snack': the meal named by its food or name gets the name the person gives it
    (live chat 12: toast at 17:15 was kept as 'dinner')."""
    for match in MEAL_RENAMED.finditer(text):
        said, name = match.group(1).lower(), match.group(2).lower()
        for event in reversed(list(state["events"].values())):
            if event.get("event_type") != "meal" and not MEAL_NAMES.search(event["event_label"]):
                continue
            named = words(event["event_label"]) + [w for t in event.get("what") or [] for w in words(t)]
            if len(said) > 2 and any(w[:4] == said[:4] for w in named):
                event["event_label"], event["refer_as"] = name, f"your {name}"
                break


def normalize_times(text):
    """Clock and length forms written another way, as the rules and Qwen read them: "half 12" is 12:30 (English);
    "11h", "13h15", "17h-17h30" are clocks (European, live chat 31; "for 2h" stays a length); "half hr", "2 hrs"
    are lengths (live chat 28). Applied to the message before it is read."""
    # (typed signs: "~15 min" is about 15 minutes, an arrow is a comma: "right after → 10 min", live chat 44)
    text = re.sub(r"~\s*(?=\d)", "about ", text)
    text = re.sub(r"\s*(?:→|->|=>)\s*", ", ", text)
    # ("lunch at the mensa w/ Sami & Ilse" was one person 'Sami & Ilse', live chat 44)
    text = re.sub(r"(?<![\w/])w/\s*(?=\w)", "with ", text, flags=re.I)
    text = re.sub(r"\s+&\s+", " and ", text)
    # (texting style: "lunch w Dev n Ollie at 12", "brushed teeth got dressed n ate cereal", live chat 48)
    text = re.sub(r"\bw\s+(?=(?:my\s+|the\s+|his\s+|her\s+)?(?-i:[A-Z])|my\s|the\s)", "with ", text)
    text = re.sub(r"(?<=[A-Za-z,])\s+n\s+(?=[A-Za-z])", " and ", text)
    text = re.sub(r"\bhalf\s+(\d{1,2})\b(?![:.]\d)(?!\s*(?:hours?|hrs?|h\b|min))", r"\1:30", text, flags=re.I)
    text = re.sub(r"\b([01]?\d|2[0-3])h([0-5]\d)\b", r"\1:\2", text)
    # (an hour with 'h' that starts a range, or after a word for when: a clock)
    text = re.sub(r"\b([01]?\d|2[0-3])h\s*(-|–|to\b|till\b|until\b)\s*(?=\d)", r"\1:00 \2 ", text, flags=re.I)
    text = re.sub(r"\b(at|from|to|till|until|til|by|around|since|before|after|woke|-|–)(\s*)([01]?\d|2[0-3])h\b",
                  r"\1\2\3:00", text, flags=re.I)
    text = re.sub(r"\bhalf\s+(?:an?\s+)?(?:hr|hour)\b", "half an hour", text, flags=re.I)
    # ("for an hour and a quarter" was read as 90 minutes, live test as Henk, 8 December)
    text = re.sub(r"\b(an?|one|1)\s+hour\s+and\s+a\s+quarter\b", "75 minutes", text, flags=re.I)
    text = re.sub(r"\b(an?|one|1)\s+hour\s+and\s+three\s+quarters\b", "105 minutes", text, flags=re.I)
    text = re.sub(r"\b(an?|\d+)\s*hrs?\b", lambda m: m.group(1) + (" hour" if m.group(1).lower() in ("a", "an", "1")
                                                                   else " hours"), text, flags=re.I)
    # spoken clocks: "until about a quarter past three" is 3:15 (live chat 33), "half past seven" 7:30, "quarter to
    # nine" 8:45
    hour = r"(\d{1,2}|" + "|".join(HOUR_WORDS) + r")"
    number = lambda h: int(h) if h.isdigit() else HOUR_WORDS.index(h.lower()) or 12  # noqa: E731
    text = re.sub(rf"\b(?:a\s+)?quarter\s+past\s+{hour}\b(?![:.]\d)",
                  lambda m: f"{number(m.group(1))}:15" if number(m.group(1)) < 24 else m.group(0), text, flags=re.I)
    text = re.sub(rf"\bhalf\s+past\s+{hour}\b(?![:.]\d)",
                  lambda m: f"{number(m.group(1))}:30" if number(m.group(1)) < 24 else m.group(0), text, flags=re.I)
    text = re.sub(rf"\b(?:a\s+)?quarter\s+to\s+{hour}\b(?![:.]\d)",
                  lambda m: f"{(number(m.group(1)) - 1) or 12}:45" if 0 < number(m.group(1)) < 24 else m.group(0),
                  text, flags=re.I)
    # (and minutes in words: "ten past seven" 7:10, "ten to eleven" 10:50, "twenty-five past eleven" 11:25; Qwen
    # read "ten to eleven" as 10:25, live test as Henk, 8 December)
    past_to = {"five": 5, "ten": 10, "twenty": 20, "twenty-five": 25, "twenty five": 25}
    # (not a range, "from ten to eleven", nor an amount, "ten to twelve hours")
    text = re.sub(rf"(?<!from\s)(?<!between\s)\b(twenty[\s-]five|five|ten|twenty)\s+(?:minutes\s+)?(past|to)\s+{hour}\b"
                  r"(?![:.]\d)(?!\s*(?:hours?|hrs?|minutes?|mins?|days?|people|of\b))",
                  lambda m: (f"{number(m.group(3))}:{past_to[m.group(1).lower()]:02d}" if m.group(2).lower() == "past"
                             else f"{(number(m.group(3)) - 1) or 12}:{60 - past_to[m.group(1).lower()]:02d}")
                  if 0 < number(m.group(3)) < 24 else m.group(0), text, flags=re.I)
    # spoken hours in words: "a nap till half two" is 2:30, "lunch at twelve" at 12 (live chat 36), only where the
    # hour ends the time ("at one point", "until two of them" stay words)
    ends = r"(?=\s*(?:[.,;!?]|$|am\b|pm\b|o'?clock|and\b(?!\s+a\s+half)|then\b|or\b|with\b|for\b|in\s+the\b|-|–|to\b|till\b|until\b))"
    text = re.sub(rf"\bhalf\s+({'|'.join(HOUR_WORDS)})\b{ends}",
                  lambda m: f"{number(m.group(1))}:30", text, flags=re.I)
    # Speech recognition (Whisper) writes clocks other ways (live test 7 December, ASR-style chats):
    # "8 a.m. to 4 p.m." -- the dots read as sentence ends; "at 840", "until 1030" for 8:40 and 10:30;
    # "nine fifteen", "ten thirty", "seven forty five", "eight oh five" for 9:15, 10:30, 7:45, 8:05
    text = re.sub(r"\b([ap])\.\s?m\.(?=\s+(?-i:[A-Z])|\s*$)", lambda m: m.group(1).lower() + "m.", text, flags=re.I)
    text = re.sub(r"\b([ap])\.\s?m\.", lambda m: m.group(1).lower() + "m", text, flags=re.I)
    not_amount = r"(?!\s*(?:km|kilomet|met(?:er|re)|miles?|euros?|dollars?|%|percent|steps?|people|calories|kg|pages?|words?)\b)"
    text = re.sub(r"\b(at|from|till|until|til|by|around|about|to|since|before|after)(\s+)([1-9]|1\d|2[0-3])([0-5]\d)\b"
                  + not_amount, r"\1\2\3:\4", text, flags=re.I)
    text = re.sub(r"\b([1-9]|1[0-2])([0-5]\d)\s*(am|pm)\b", r"\1:\2 \3", text, flags=re.I)
    tens = {"ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
    ones = {"five": 5}
    minutes = (r"(oh\s+(?:one|two|three|four|five|six|seven|eight|nine)|(?:twenty|thirty|forty|fifty)(?:[\s-]five)?"
               r"|ten|fifteen)")

    def spoken(match):
        said = match.group(2).lower().replace("-", " ").split()
        if said[0] == "oh":
            minute = (HOUR_WORDS.index(said[1]) if said[1] in HOUR_WORDS else 0)
        else:
            minute = tens[said[0]] + (ones.get(said[1], 0) if len(said) > 1 else 0)
        return f"{number(match.group(1))}:{minute:02d}"
    text = re.sub(rf"\b({'|'.join(HOUR_WORDS)})\s+{minutes}\b{ends}(?!\s*(?:minutes?|mins?|hours?)\b)", spoken, text,
                  flags=re.I)
    text = re.sub(rf"\b(at|from|till|until|til|by|around|about)\s+({'|'.join(HOUR_WORDS)})\b{ends}",
                  lambda m: f"{m.group(1)} {number(m.group(2))}", text, flags=re.I)
    return text


def focus_half_day(state, reading, text):
    """'My shift ended at 7:30, then I took the bus home, so around 7:35', asked when the way home (that ended at 8 in
    the morning) started: Qwen read 19:30 and 19:35, as the story had reached the afternoon (live chat 50). Asked
    when a known morning activity started, a clock said without am/pm that falls in the hours before its end is that
    morning's."""
    goal = state["agenda"].get("goal") or {}
    focus = state["events"].get(goal.get("event_id") or "")
    if goal.get("kind") != "fields" or "start" not in goal.get("fields", []) or not focus \
            or re.search(r"\b(?:pm|p\.m\.|evening|tonight|afternoon)\b", text, re.I):
        return
    end = to_minutes(focus.get("end_known")) if focus.get("end_known") else (
        interval(focus)[1] if interval(focus) else None)
    if end is None or end >= 12 * 60:
        return
    # (not before what came before it: "packed up at 2 and were home by 3", asked when the drive to the market at
    # 5:35 started, are the afternoon, live chat 11)
    before = state["events"].get(focus.get("after") or "")
    floor = interval(before)[1] if before and interval(before) else 0
    for item in reading["new_activities"] + reading["updates"]:
        for key in ("start", "end"):
            clock = to_minutes(item.get(key)) if item.get(key) else None
            if clock is None or clock < 12 * 60 or not 0 <= end - (clock - 12 * 60) <= 120 \
                    or clock - 12 * 60 < floor:
                continue
            hour = (clock - 12 * 60) // 60
            if re.search(rf"\b{hour}(?:[:.]\d{{2}})?\b(?!\s*(?:min|hours?|pm))", text, re.I):
                item[key] = to_clock(clock - 12 * 60)
                item["morning_of_focus"] = True     # (kept by the afternoon fix of apply_reading)


def apply_reading(state, reading, turn, text):
    """Validate the interpretation and write it into the memory. Returns the ids of new events."""
    # "we played FIFA until like 10": a hedge between the word and the hour hid the end (live chat 6). The hours
    # are read from the message without it ('about/around' are read where it matters).
    text = re.sub(r"\b(until|till|til|at|from|by|to|around|about)\s+(?:like|roughly|approximately|maybe|probably|"
                  r"something like|more or less)\s+(?=\d)", r"\1 ", text, flags=re.I)
    # ("around half 12" is 12:30: Qwen gave 12:00, live chat 30; Qwen's hour without the half is put right)
    for match in re.finditer(r"\bhalf\s+(\d{1,2})\b(?![:.]\d)(?!\s*(?:hours?|hrs?|h\b|min))", text, re.I):
        hour = int(match.group(1))
        if 1 <= hour <= 12:
            for item in reading["new_activities"] + reading["updates"]:
                for key in ("start", "end"):
                    if item.get(key) and to_minutes(item[key]) is not None \
                            and to_minutes(item[key]) % 720 == hour % 12 * 60:
                        item[key] = to_clock(to_minutes(item[key]) + 30)
    text = normalize_times(text)
    # One name told twice, the second "again" ('taught classes', "... until 10:15 ... then two more classes till
    # 12:30", live chat 38): the second is where its 'again' is said, not at the first one's words
    for activity in reading["new_activities"]:
        again = AGAIN.search(activity.get("description") or "")
        if again and again.group(0).lower() in text.lower() and sum(
                a["label"].strip().lower() == activity["label"].strip().lower() for a in reading["new_activities"]) > 1:
            activity["spot"] = (text.lower().find(again.group(0).lower()), text)
    goal = state["agenda"].get("goal") or {}
    focus_half_day(state, reading, text)
    if reading["name"] and not state["name"]:
        state["name"] = reading["name"].strip().split()[0].capitalize()
    if not state["name"] and goal.get("kind") == "greet":
        # Backup when the LLM missed it: "Hi, I am Ines", "My name is Martin", or just "Ines"
        match = re.search(r"\b(?:i am|i'm|im|my name is|my name's|call me|this is|it's)\s+([A-Za-zÀ-ÿ]+)", text, re.I) \
            or re.fullmatch(r"\s*([A-Za-zÀ-ÿ]+)[.!]?\s*", text) \
            or re.fullmatch(r"\W*(?:hi|hello|hey|hiya|good (?:morning|afternoon|evening))\W+([A-Za-zÀ-ÿ]+)[.!]?\s*", text, re.I) \
            or re.fullmatch(r"\W*(?:(?:hi|hello|hey)\W+)?([A-Za-zÀ-ÿ]+)\s+here[.!]?\s*", text, re.I)
        # ("good morning, Pedro", "Tom here": live chats 6 and 8)
        if match and match.group(1).lower() not in NOT_NAMES:
            state["name"] = match.group(1).capitalize()
    # (the name told later, after the greeting was answered with the day: "kenji btw. splashed water on my face",
    # live chat 42). Only said as a name: "my name is X", "call me X", or "X btw" opening the message.
    if not state["name"]:
        match = re.search(r"\b(?:my name is|my name's|name's|call me)\s+([A-Za-zÀ-ÿ]+)", text, re.I) \
            or re.match(r"\W*(?:(?:oh|and|also)\W+)?(?:i'?m\s+)?([A-Za-zÀ-ÿ]+)\s*,?\s+(?:btw|by the way)\b", text, re.I)
        if match and match.group(1).lower() not in NOT_NAMES and match.group(1).lower() not in STOPWORDS:
            state["name"] = match.group(1).capitalize()
    if state["phase"] == "greeting":
        state["phase"] = "day"
    # "I already told you" is not "that's all" (live test 3 December: Qwen read it as the end and Leolani finished)
    if reading["intent"] == "finish" and re.search(r"\b(already (said|told)|i (just )?(said|told)|told you)\b",
                                                   text, re.I) and not re.search(
            r"\b(that'?s (all|it)|nothing (else|more)|done|finish|bye|goodbye|no more)\b", text, re.I):
        reading["intent"] = "nothing"
    # "no, that's all" once bedtime is told is the end, not an answer (live chat 4, night 3 December)
    if reading["intent"] != "finish" and not reading["new_activities"] and re.search(
            r"\b(that'?s (all|it|everything)|nothing (else|more)|the end)\b", text, re.I) and any(
            re.search(r"\b(sleep\w*|asleep|bed)\b", e["event_label"]) for e in state["events"].values()):
        reading["intent"] = "finish"
    # "... and I went to bed at 11. That's it." / "... slept at 10:30. That's all, bye.": the day told up to bed and
    # closed in its last sentence is the end too (speech test, 7 December: Leolani kept asking about the meeting)
    if reading["intent"] != "finish" and re.search(
            r"(?:^|[.!?]\s+)(?:(?:ok(?:ay)?|so|yeah|and)\W+)?(?:that'?s (?:all|it|everything|my day)|the end|bye|goodbye)"
            r"(?:\W+(?:bye|goodbye|thanks|thank you))*\W*$", text, re.I) and any(
            re.search(r"\b(sleep\w*|asleep|bed)\b", label) for label in
            [e["event_label"] for e in state["events"].values()] + [a["label"] for a in reading["new_activities"]]):
        reading["intent"] = "finish"
    meal_renamed(state, text)
    # "taxi to the airport at 5:30, ... the flight to Amsterdam left at 7:40 ..., then I took the train to Utrecht":
    # Qwen named all three 'travel', with the real names as refer_as, and they were taken for one (live chat 18).
    # A bare kind of activity takes its name from how Qwen refers to it.
    for activity in reading["new_activities"]:
        bare = activity["label"].strip().lower().replace(" ", "_") in EVENT_TYPES
        refer = re.sub(r"^(the|a|an|my)\s+", "", (activity.get("refer_as") or "").strip(), flags=re.I)
        if not bare or not refer or refer.lower().replace(" ", "_") in EVENT_TYPES:
            continue
        # (not a copy of one told with its name: 'travel' "the taxi" next to 'taking a taxi', live chat 16)
        mine = {w[:4] for w in words(refer) if len(w) > 2 and w not in STOPWORDS}
        if any(other is not activity and mine & {w[:4] for w in words(other["label"]) if len(w) > 2}
               for other in reading["new_activities"]):
            continue
        ride = re.match(r"(taxi|cab|uber|train|bus|tram|metro|subway|ferry|boat)\b(.*)", refer, re.I)
        flight = re.match(r"(?:flight|plane)\b(.*)", refer, re.I)
        label = (f"taking {'a' if ride.group(1).lower() in ('taxi', 'cab', 'uber') else 'the'} {refer}" if ride
                 else f"flying{flight.group(1)}" if flight else refer)
        activity.update(label=label.strip(), refer_as=activity["refer_as"])
        vehicle = (ride or flight)
        if vehicle:
            activity["where"] = [p for p in activity["where"] if not re.match(
                r"(the\s+)?(taxi|cab|uber|train|bus|tram|metro|subway|ferry|boat|flight|plane)\b", p, re.I)]
    drop_unsaid(reading, text)
    others_doing_dropped(reading, text)
    slept_in_dropped(reading, text)
    until_elsewhere_dropped(reading, text)
    others_clock_dropped(reading, text)
    appointment_split(reading, text)
    umbrella_split(reading, text)
    doing_in_what(reading, text)
    stay_for_doing(reading, text)
    # 'travel' as a name ("took a taxi to the concert hall with my cello", next to 'taking a taxi', live chat 16): a
    # bare kind of activity is no name; with another new activity of that kind told, it is that one
    for activity in list(reading["new_activities"]):
        if activity["label"].strip().lower().replace(" ", "_") in EVENT_TYPES and any(
                other is not activity and other["type"] == activity["type"]
                and other["label"].strip().lower().replace(" ", "_") not in EVENT_TYPES
                for other in reading["new_activities"]):
            reading["new_activities"].remove(activity)
    # "right after I got up, 15 minutes", asked about the shower: waking up is known, 'getting up' is not a new
    # activity (live chat 9). Only a second waking said as such ("woke up again at 3") is.
    if any(WAKE.search(e["event_label"]) for e in state["events"].values()) \
            and not re.search(r"\b(again|second time|back up)\b", text, re.I):
        reading["new_activities"] = [a for a in reading["new_activities"] if not re.fullmatch(
            r"(waking|getting|woke|got)\s+up", a["label"].strip(), re.I)]
    # "10 minutes, then I ate. the lecture was statistics, until 2, with my friend Noah.", asked how long the cooking
    # took: Noah is company of the lecture, not of the cooking (live chat 9). For the activity asked about, a person
    # named only after the first sentence of the answer is not its company, unless company was asked.
    asked = state["agenda"].get("goal") or {}
    # (not the dot of a title: "with the other nurses and Dr. Okafor. busy night", live chat 39: Okafor lost)
    first_end = re.search(r"(?<!\b[Dd]r)(?<!\b[Mm]r)(?<!\b[Mm]rs)(?<!\b[Mm]s)(?<!\b[Ss]t)(?<!\b[Pp]rof)[.;!?]\s", text)
    # (nor after the first new activity told: "until 6:30, then I drove home, ... we ate together with the kids",
    # asked how long the evening handover took, gave it the home and the family, live chat 10)
    cut = min([first_end.start()] if first_end else [len(text)])
    cut = min([cut] + [mentioned_at(a, text) for a in reading["new_activities"]])
    if asked.get("kind") == "fields" and cut < len(text):
        for update in reading["updates"]:
            if update["event_id"] == asked.get("event_id"):
                # (also the sentences after it that tell of nothing else: "2 hours, macroeconomics. sat with Femke and
                # Yara like always. after that we got bubble tea", live chat 35: the lecture lost them)
                company_end = first_end.start() if first_end else len(text)
                for later in re.finditer(r"[^.;!?]+[.;!?]?", text[first_end.end():] if first_end else ""):
                    start, end = first_end.end() + later.start(), first_end.end() + later.end()
                    # (a known one named in passing does not end it when the sentence tells of company: "My husband
                    # Luis was eating with me, he works nights", asked how long lunch was, live chat 49)
                    company = re.search(r"\bwith\s+(?:me|us)\b|\btogether\b|\bjoined\s+(?:me|us)\b", later.group(0),
                                        re.I)
                    if any(start <= mentioned_at(a, text) < end for a in reading["new_activities"]) or not company and any(
                            names_event(w, e) for r, e in state["events"].items() if r != update["event_id"]
                            for w in words(later.group(0)) if len(w) > 3 and w not in STOPWORDS
                            and w not in LIGHT_VERBS) or re.search(r"\b(after|then|before|later)\b", later.group(0), re.I):
                        break
                    company_end = end
                if "with_whom" not in asked.get("fields", []) and first_end:
                    update["with_whom"] = [p for p in update["with_whom"] if re.search(
                        rf"\b{re.escape(person_name(p).split()[-1] if person_name(p) else '-')}\b",
                        text[:company_end], re.I)]
                # "yes, Jonas. and at 9 my girlfriend Lea came by ...", asked who was at the stall set-up: Jonas is
                # the answer, Lea belongs to the later time (live chat 11: the set-up got Lea and lost Jonas)
                if "with_whom" in asked.get("fields", []) and first_end \
                        and re.search(r"\b(?:at|around|by)\s+\d", text[first_end.start():], re.I):
                    head = text[:first_end.start()]
                    update["with_whom"] = [p for p in update["with_whom"] if re.search(
                        rf"\b{re.escape(person_name(p).split()[-1] if person_name(p) else '-')}\b", head, re.I)]
                    known = {person_name(p) for e in state["events"].values() for p in e["with_whom"]}
                    for name in re.findall(r"\b(?-i:[A-Z][a-z]+)\b", head):
                        if name in known and not any(person_name(p) == name for p in update["with_whom"]):
                            update["with_whom"].append({"mention": name, "person": name})
                # ... and a person of that first sentence is not company of what is told after it, unless named
                # there ("yes at the stall with Jonas. at home I napped ..., watched a film": Jonas was given to the
                # film, live chat 11)
                if "with_whom" in asked.get("fields", []) and first_end:
                    head, rest = text[:first_end.start()], text[first_end.start():]
                    # (unless the rest goes on about that person: "my roommate Jan was at work until 7. he came home
                    # while I was cooking so we ate together", live chat 13)
                    goes_on = re.match(r"\W*(he|she|they)\b", rest, re.I) and re.search(r"\b(we|together|us)\b", rest, re.I)
                    for activity in reading["new_activities"]:
                        # (a group without a name by its mention: 'two others', 'the whole kitchen team', live chat 25)
                        key = lambda p: (person_name(p) if person_name(p) and person_name(p).lower() not in  # noqa
                                         ("null", "none", "?", "unknown") else str(p.get("mention", "") if
                                                                                    isinstance(p, dict) else "")
                                         ).split()[-1:] or ["-"]
                        # (nor one told with 'we ... together' in its own sentence: "with Sem, he's my stand
                        # partner. after the rehearsal we had a light dinner together", live chat 40)
                        spot = mentioned_at(activity, text)
                        own = re.split(r"[.;!?](?=\s|$)", text[spot:], maxsplit=1)[0]
                        own = text[max(text.rfind(". ", 0, spot), 0):spot] + own
                        together = re.search(r"\bwe\b", own, re.I) and re.search(r"\btogether\b", own, re.I)
                        if spot > first_end.start() and not goes_on and not together:
                            activity["with_whom"] = [p for p in activity["with_whom"] if not (
                                re.search(rf"\b{re.escape(key(p)[0])}\b", head, re.I)
                                and not re.search(rf"\b{re.escape(key(p)[0])}\b", rest, re.I))]
                # (a short phrase of a place right after it goes with it: "alone in the van all day. mostly
                # Amersfoort north. had a quick break ...", live chat 32)
                where_cut = cut
                then = re.match(r"\s*((?:mostly|mainly|all\s+over|around|in|at|near)\s+[^.;!?]{2,30}?)\s*(?:[.;!?]|$)",
                                text[first_end.end():] if first_end else "", re.I)
                if then and len(then.group(1).split()) <= 4 and first_end.start() == cut \
                        and not re.search(r"\b(i|we|had|was|went|did)\b", then.group(1), re.I):
                    where_cut = first_end.end() + then.end()
                if "where" not in asked.get("fields", []):
                    # (also a place said of parts of it: "The ceremony and reception were at a castle near
                    # Utrecht", the wedding shoot holding both, live chat 34)
                    parts = {w for t in update["what"] + state["events"][update["event_id"]]["what"]
                             for w in words(t)} - STOPWORDS
                    of_parts = " ".join(m.group(0) for m in re.finditer(
                        r"(?:^|(?<=[.;!?]\s))the\s+([a-z ]+?)\s+(?:was|were)\s+(?:at|in)\s+[^.;!?]+", text, re.I)
                        if set(words(m.group(1))) - STOPWORDS - {"and"} <= parts and set(words(m.group(1))) - STOPWORDS)
                    update["where"] = [p for p in update["where"] if set(words(p)) - STOPWORDS
                                       and (set(words(p)) - STOPWORDS) & set(words(text[:where_cut] + " " + of_parts))]
    twin_activities(reading)
    meal_named(state, reading, text)
    others_doing(state, reading, text)
    company_of_others(reading, text)
    known_alone(state, reading, text)
    alone_there(state, reading, text)
    answer_to_focus(state, reading, text)
    focus_length_said(state, reading, text)
    opening_answer(state, reading, text)
    asked_clock(state, reading, text)
    bare_until(state, reading, text)
    trip_length_after(state, reading, text)
    length_to_get_there(state, reading, text)
    denied_activity(state, reading, text, turn)
    clock_correction(state, reading, text)
    where_it_was(state, reading, text)
    update_until_said(state, reading, text)
    the_ride_is_focus(state, reading, text)
    known_place_said(state, reading, text)
    meal_made_and_eaten(state, reading, text)
    parts_of_focus(state, reading, text)
    inside_focus_span(state, reading, text)
    ready_for_known(state, reading, text)
    focus_retold(state, reading, text)
    bare_answer(state, reading, text)
    habit_dropped(reading, text)
    took_length_named(state, reading, text)
    did_too(state, reading, text)
    phrasal_done(state, reading, text)
    rest_of_time(state, reading, text)
    the_same_name(state, reading, text)
    waited(state, reading, text)
    sat_with(state, reading, text)
    trip_for(state, reading, text)
    helped_by(state, reading, text)
    helpers_are_company(reading, text)
    stop_on_the_way(state, reading, text)
    job_told(reading, text)
    arrived_by(reading, text)
    named_by_when(state, reading, text)
    bare_place(state, reading, text)
    group_company(state, reading, text)
    group_with(reading, text)
    place_head_answer(state, reading, text)
    same_for(state, reading, text)
    joined_to_eat(state, reading, text)
    bare_company(state, reading, text)
    drop_references(state, reading, text)
    leaving_is_trip(state, reading)
    others_times(reading, text)
    lights_off(state, reading)
    content_answer(state, reading)
    stay_not_trip(state, reading, text)
    copied_update(state, reading, text)
    other_trip_moved(state, reading)
    hour_of_known(state, reading, text)
    leading_length(state, reading, text)
    named_subject(state, reading, text)
    leading_company(state, reading, text)
    place_as_activity(reading)
    keep_what_was_said(state, reading, text)
    borrowed_place(state, reading, text)
    eat_at(state, reading, text)
    answer_of_focus(state, reading, text)
    got_up_at(state, reading, text)   # (after: its end is said by getting up)
    trip_to_known_place(state, reading, text)
    same_place_as(state, reading, text)   # (after: the place is not said)
    own_kin(reading)
    name_and_i(reading, text)
    alarm_is_waking(reading, text)
    only_after_it(state, reading, text)
    me_and_pronoun(state, reading, text)
    bare_hour_range(state, reading, text)
    elsewhere(state, reading, text)
    no_company(state, reading, text)
    snoozed_until(reading, text)
    known_ended_at(state, reading, text)
    known_until_left(state, reading, text)
    known_end_named(state, reading, text)
    hint_yes(state, reading, text)
    sat_with_me(state, reading, text)
    known_started_at(state, reading, text)
    relative_start(state, reading, text)
    known_was(state, reading, text)
    same_time(state, reading, text)
    focus_place(state, reading, text)
    same_people(state, reading, text)
    length_correction(state, reading, text)
    what_once(reading, text)
    bought_there(reading, text)
    order_then_meal(reading, text)
    pronoun_company(state, reading, text)
    # ("Anne had made soup, we ate together at 7:30": Qwen read only the meal, and Anne was lost, live chat 15)
    made = re.search(r"\b((?-i:[A-Z][a-z]+))\s+(?:had\s+)?(?:made|cooked|prepared)\b[^.;!?]{0,40}?\bwe\s+(?:all\s+)?"
                     r"(?:ate|had)\b", text)
    if made and made.group(1) not in ("I", "We", "Then", "After", "So"):
        meal = next((a for a in reading["new_activities"] if a["type"] == "meal"
                     and mentioned_at(a, text) >= made.end(1)), None)
        if meal is not None and not meal.get("made_by"):
            meal["made_by"] = made.group(1)
    # (who made the meal ate with the person: "Carmen cooked the fish for lunch", see others_doing)
    for meal in reading["new_activities"]:
        if meal.get("made_by") and not any(person_name(p) == meal["made_by"] for p in meal["with_whom"]):
            meal["with_whom"].append({"mention": meal["made_by"], "person": meal["made_by"]})
    add_named_meals(state, reading, text)
    break_for_food(reading, text)
    had_drink(reading, text)
    ate_while(reading, text)
    add_trip(state, reading, text)
    bare_vehicle(state, reading, text)
    starts_at(state, reading, text)
    ended_at(state, reading, text)
    before_bed(reading, text)
    yesterday_start(state, reading, text)
    start_again(state, reading, text)
    trip_purpose(reading, text)
    meal_for(state, reading, text)
    made_breakfast(state, reading, text)
    while_doing(state, reading, text)
    the_whole_time(state, reading, text)
    what_of_focus(state, reading, text)
    trip_there(state, reading, text)
    places_from_text(reading, text)
    arrival_ends_trip(state, reading, text)
    length_told_before(reading, text)
    sleep_span(reading, text)
    own_clocks(reading, text)
    clock_before_verb(state, reading, text)   # (after: the clock of its own part)
    meal_made_before(state, reading)
    way_there_placed(state, reading)
    own_things(reading, text)
    before_that_new(reading, text)   # (after: its own clocks are gone)
    between_range(state, reading, text)
    break_filled(reading, text)   # (after: the times are the break's own)
    lights_off_at(state, reading, text)
    solo_clause(reading, text)
    alone_of_new(state, reading, text)
    updated_and_new(state, reading)
    gone_people(reading, text)
    company_from_text(state, reading, text)
    the_known(state, reading, text)
    while_known(state, reading, text)
    same_kind_known(state, reading, text)
    known_at(state, reading, text)
    meal_at(state, reading, text)
    until_known(state, reading, text)
    misplaced_duration(state, reading, text)
    new_trip(state, reading, text)
    left_at(state, reading, text)
    left_for(state, reading, text)
    screen_took(state, reading, text)
    known_took(state, reading, text)
    it_took_focus(state, reading, text)
    range_from_known_start(state, reading, text)
    focus_head(state, reading, text)
    last_trip_home(state, reading, text)
    then_known(state, reading, text)
    # (before the hours are read: "at 10:00" belongs to the class, not to the ride told before it)
    add_appointment(state, reading, text)
    known_ranges(state, reading, text)
    known_from(state, reading, text)
    known_until(state, reading, text)
    span_answer(state, reading, text)
    right_after_answer(state, reading, text)
    all_of_it(state, reading, text)   # (after: the start is known)
    each_length(state, reading, text)
    workout_of_focus(state, reading, text)
    named_right_after(state, reading, text)
    until_meal_at(state, reading, text)
    between_until_clock(state, reading, text)
    times_from_ranges(state, reading, text)
    from_clock(state, reading, text)
    then_after_until(reading, text)
    until_next_known(state, reading, text)
    slept_until(reading, text)
    until_told(reading)
    until_word_clock(reading, text)
    within_shift(reading, text)
    what_is_activity(reading, text)
    trip_within(reading, text)
    end_answer(state, reading, text)
    # "I worked on some assignments for around 2 hours": Qwen left the duration out and Leolani asked "how long?"
    # (live test 3 December). One new activity, no other time in the message: the duration said is its own.
    # Also with several activities: "I took the train to work, it took 40 minutes, and I worked from 9 to 13" -> the
    # 40 minutes said after the train, before the work, are the train's (live chat 3 December)
    # ('for lunch' after a trip is why they went: the trip's duration is not the lunch's, see own_clocks)
    told = sorted([a for a in reading["new_activities"] if not a.get("purpose")], key=lambda a: mentioned_at(a, text))
    if True:  # (each duration only from the activity's own part of the message)
        for i, activity in enumerate(told):
            begin = mentioned_at(activity, text)
            end = mentioned_at(told[i + 1], text) if i + 1 < len(told) else len(text)
            if i + 1 < len(told) and begin < end:
                # up to the last comma/and/then before the next activity ("home, took a quick 5 minutes shower":
                # the 5 minutes are the shower's)
                cuts = [m.start() for m in re.finditer(r",|\band\b|\bthen\b", text[begin:end], re.I)]
                end = begin + cuts[-1] if cuts else end
            part = text[begin:end] if begin < len(text) else ""
            # (up to a range of clock times, which is another activity's: "walked to uni, about 15 minutes. Class
            # was from 9:30 to 11:30")
            hours = RANGE.search(part)
            part = part[:hours.start()] if hours else part
            # (nor a length already given to a known activity: "the documentary was about an hour and a half" after
            # "we ate together", live chat 13)
            for update in reading["updates"]:
                if update["duration"] and update["time_words"] and update["time_words"] in part:
                    part = part.replace(update["time_words"], "")
            said = minutes_in(part) if part else None
            if said and not activity["duration"] and not activity["end"] \
                    and duration_said({"duration": said, "time_words": None, "start": None, "end": None}, part):
                activity["duration"] = said
    # A vehicle is not a place ('at train'): it is what they used
    for activity in reading["new_activities"]:
        vehicles = [p for p in activity["where"] if re.fullmatch(r"(the\s+)?(train|bus|tram|metro|car|bike|bicycle|"
                                                                r"taxi|subway|scooter|boat|ferry|plane|"
                                                                # (nor an app: 'standup at zoom', live chat 7)
                                                                r"zoom|teams|microsoft teams|skype|google meet|meet|"
                                                                r"facetime|whatsapp|discord|slack)", p, re.I)]
        if vehicles:
            activity["where"] = [p for p in activity["where"] if p not in vehicles]
            activity["with_what"] = list(dict.fromkeys(activity["with_what"] + vehicles))
    # The vehicle of a trip is named in it: 'taking the bus to university', 'cycling to university' (the example
    # days keep it in with_what for every trip, 'bicycle', 'e-bike'; Leolani saved none, 8 December)
    for activity in reading["new_activities"]:
        if activity["type"] != "travel" or activity["with_what"]:
            continue
        told = activity["label"] + " " + (activity.get("description") or "")
        vehicle = next((name for pattern, name in TRIP_VEHICLES if re.search(pattern, told, re.I)), None)
        if vehicle:
            activity["with_what"] = [vehicle]
    # (not a sleep of the early morning: back to sleep until 8 after a night call-out, live chat 20)
    if not any(re.search(r"\b(bed|sleep)", e["event_label"]) and not (
            interval(e) and 3 * 60 <= interval(e)[0] < 12 * 60 and not END_OF_DAY.search(e["event_label"]))
               for e in state["events"].values()):
        add_bedtime(reading, text, state)
    bed_for_a_while(reading, text)
    add_trip_home(reading, text, state)
    last = latest_event(state)
    span = interval(state["events"][last]) if last else None
    # (the latest without a time yet: the latest time known, not none -- 'eating' after the untimed documentary was
    # named 'breakfast', live chat 13)
    if not span:
        spans = [interval(e) for e in state["events"].values() if interval(e)]
        span = max(spans, key=lambda s: s[1]) if spans else None
    # (the story moves on within the message: the meal "ate while watching a documentary" after guitar until 17:40
    # was named 'lunch' from the sandwich at 13:15, live chat 13)
    reached = span[1] if span else None
    # (answering about a window, the story is in that window: "grabbed a pastel de nata at the gate", asked about
    # 05:55-07:40, was named 'lunch' from the train at 11:55, live chat 18)
    if goal.get("kind") == "gap" and goal.get("window"):
        span = (goal["window"][0], goal["window"][0])
        reached = goal["window"][0]
    for activity in reading["new_activities"]:
        if len(reading["new_activities"]) == 1:
            fuller_label(activity, text)
        activity.setdefault("told_as", activity["label"])   # (where it is in the message: 'staying', not 'visiting')
        if activity["type"] not in ("meal", "travel"):
            object_label(activity, text)
        # (a bare eating is the meal the message names "for": "made pasta for dinner around 6, ate it while watching
        # football" was named 'snack' from the nap until 16:00, live chat 42; one meal named so, none read by name)
        meals_for = {m.group(1).lower() for m in re.finditer(r"\bfor\s+(breakfast|brunch|lunch|dinner|supper)\b", text,
                                                              re.I)}
        if activity["type"] == "meal" and not MEAL_NAMES.search(activity["label"]) and len(meals_for) == 1 \
                and re.fullmatch(r"(?:eating|ate|ate it|having it|eating it|had it)", activity["label"].strip(), re.I) \
                and not any(MEAL_NAMES.search(a["label"]) and meals_for & set(words(a["label"]))
                            for a in reading["new_activities"]):
            activity["label"] = activity["refer_as"] = meals_for.pop()
        activity["label"], activity["refer_as"] = tidy_label(
            activity, reached if activity.pop("story_meal", False) else span[1] if span else None)
        own = [to_minutes(activity[k]) for k in ("start", "end") if to_minutes(activity[k]) is not None]
        if own and activity["duration"] and to_minutes(activity["start"]) is not None:
            own.append(to_minutes(activity["start"]) + activity["duration"])
        if own and (reached is None or max(own) > reached):
            reached = max(own)
        elif not own and activity["duration"] and reached is not None:
            reached += activity["duration"]
        # 'train' twice in one day ('train (at home)'): name where it went, "train to work" / "train home"
        # (also a bare 'driving' for "we drove to my parents' house", live chat 5)
        if re.fullmatch(r"(the\s+)?(train|bus|tram|metro|car|bike|taxi|subway)( ride)?|(driving|cycling|biking|riding)"
                        r"( back)?", activity["label"], re.I):
            activity["label"] = re.sub(r"\s+back$", "", activity["label"], flags=re.I)
            around_it = activity["description"] + " " + text[mentioned_at(activity, text):mentioned_at(activity, text) + 40]
            # ('drove back, got home at 5' is home, even when the description says 'from my parents')
            goal_place = re.search(r"\b(back\s+)?home\b", around_it, re.I) or \
                re.search(r"\bto\s+(?:the\s+|my\s+)?([a-z]+)", around_it, re.I)
            if goal_place:
                where = "home" if "home" in goal_place.group(0).lower() else "to " + goal_place.group(1).lower()
                activity["label"] = activity["refer_as"] = f"{activity['label']} {where}"
        # 'biking' (biked home) typed as leisure made the ride an important activity, and the
        # agent asked about it until lunch got saved inside it. Getting somewhere is travel.
        if activity["type"] != "travel" and TRAVEL_LABEL.search(activity["label"]) and \
                re.search(r"\b(home|to|back)\b", activity["label"] + " " + activity["description"], re.I) and \
                not ANIMALS.search(activity["label"] + " " + activity["description"]):
            activity["type"] = "travel"
        # coming home is travel: 'coming home from shift' typed as work (live chat 33)
        if activity["type"] != "travel" and re.match(r"(?:coming|came|getting|got|going|went)\s+(?:back\s+)?home\b",
                                                     activity["label"], re.I):
            activity["type"] = "travel"
        # a taxi, bus or train taken is travel too: 'taking an Uber' home typed as leisure (live chat 31)
        if activity["type"] != "travel" and re.match(
                r"(?:(?:taking|took|getting|got|grabbing|catching|caught|riding|rode)\s+(?:an?\s+|the\s+)?)?"
                r"(uber|taxi|cab|lyft|bus|train|tram|metro|subway|ferry|night\s+bus)\b(?!\s+(?:station|stop))",
                activity["label"], re.I):
            activity["type"] = "travel"
        # Selling is work, not shopping somewhere else ("then I sold vegetables until 1" at the market stall, live
        # chat 11: typed shopping, it was never put right after setting up the stall)
        if activity["type"] == "shopping" and re.match(r"(sell|sold)", activity["label"], re.I):
            activity["type"] = "work"
        # Serving in the shop is work too: "shop opened at 7 and i was on the counter till 11" read as 'shopping'
        # (live chat 42). Only a bare 'shopping' when nothing bought is said and the person stood behind the counter.
        if re.fullmatch(r"(?:going\s+)?shopping", activity["label"].strip(), re.I) \
                and not re.search(r"\b(shopp\w+|shopped|bought|buy\w*|groceries|errands?)\b", text, re.I) \
                and re.search(r"\b(?:on|behind|at|working)\s+(?:the\s+)?(?:counter|till|register|checkout)\b", text, re.I):
            activity.update(label="working the counter", refer_as="working the counter", type="work",
                            where=[p for p in activity["where"] if not re.search(r"counter|till|register", p, re.I)]
                            or ["shop"])

    # A "new" activity with the same label as the activity we are asking about, or as the
    # last activity of the day, is the same activity. An earlier one is not: people shower
    # twice or eat more than once ("a quick shower after training" is a second shower).
    focus = goal.get("event_id")
    latest = latest_event(state)
    # In the order they were told: with a second reading added, 'lunch' came after the emails of 17:30 and was saved
    # at 17:30 (live chat 4, night 3 December). Not when the message reorders ('before', 'after'): see below.
    # (an opening "after shopping I had a late lunch ... and a nap" only says where the story goes on: Qwen's nap
    # first was saved before the lunch, live chat 22)
    reorders = re.sub(r"^\W*(?:right\s+|just\s+|straight\s+)?after\s+(?:that|this|the\s+\w+|my\s+\w+|our\s+\w+|\w+)\b",
                      "", text, flags=re.I)
    # ("first period starts 7:30" names a class, not an order, live chat 38)
    if not re.search(r"\b(before|after|earlier|first(?!\s+(?:period|class|lesson|hour|round|half|day)\b))\b", reorders,
                     re.I) and \
            all(mentioned_at(a, text) < len(text) for a in reading["new_activities"]):
        reading["new_activities"].sort(key=lambda a: mentioned_at(a, text))
    reason_then_trip(reading, text)
    kept = []
    for activity in reading["new_activities"]:
        # The same activity twice in one reading ("went to bed at 22:05 ... so I went to bed"), also in other words
        # ('training' and 'basketball training' at 20:00-21:30, live test 3 December): one activity, the fuller name
        # (not a trip named to another place: 'driving to stable', described "... and was back home by 5:15", live
        # chat 20)
        home_trip = lambda a: a["type"] == "travel" and re.search(r"\bhome\b", a["label"] + " " + a["description"], re.I) \
            and not re.search(r"\bto\s+(?!home\b)\w+", a["label"], re.I)  # noqa: E731
        # (an 'again' about something else does not count: "slept again until 8" kept 'woke up' and 'waking up' from
        # "my phone woke me at 4:10", live chat 20)
        spot = mentioned_at(activity, text)
        again_here = re.search(r"\b(again|second|another|twice)\b", text[spot:spot + 40] if spot < len(text) else text,
                               re.I) \
            or AGAIN.search(activity.get("description") or "")   # ("taught two more classes", live chat 38)
        twin = None if again_here else next(
            (other for other in kept
             if (same_activity(activity["label"], other["label"]) or contained_label(activity["label"], other["label"])
                 # 'biking home' and 'cycling home' in one message are one trip (live chat 3 December)
                 or (home_trip(activity) and home_trip(other))
                 # 'walking the dog' and 'took to the park' both from "took my dog Max to the park" (live chat 5)
                 or same_words_told(activity, other, text)
                 # 'crashed' and 'sleeping' from "crashed, slept on the couch"; 'had a phone call' and 'talking on
                 # the phone' from "my mum called ... we were on the phone" (live chat 24)
                 or same_kind_told(activity, other, text)
                 # 'bring kids to school' and 'cycling to school', both 07:45 (live chat 37)
                 or (activity["start"] and activity["start"] == other["start"] and "travel" in (
                     activity["type"], other["type"]) and to_place(activity["label"])
                     and to_place(activity["label"]) == to_place(other["label"])))
             and (activity["start"] == other["start"] or not (activity["start"] and other["start"]))
             # (the cooking is not the meal: 'cooking dinner' and 'dinner', live chat 37: the dinner was lost)
             and bool(COOKING.search(activity["label"])) == bool(COOKING.search(other["label"]))
             # (going to bed is not what was done in bed: "I was in bed by 10:30 reading", live chat 15)
             and bool(END_OF_DAY.search(activity["label"])) == bool(END_OF_DAY.search(other["label"]))), None)
        if twin is None:
            kept.append(activity)
            continue
        # the fuller name, but not a bare verb phrase ('taking to the park' for 'walking the dog')
        bare = re.compile(r"^(taking|having|doing|making|going|getting|took|had|did|made|went|got)\s+(to|the|a|an|my|"
                          r"it|them|him|her|some)\b", re.I)
        if (len(activity["label"]) > len(twin["label"]) and not bare.match(activity["label"])) or \
                (bare.match(twin["label"]) and not bare.match(activity["label"])):
            twin["label"], twin["refer_as"] = activity["label"], activity["refer_as"]
            twin["type"] = activity["type"]
        for key in ("start", "end", "duration", "time_words"):
            twin[key] = twin[key] or activity[key]
        # (a trip told twice is a trip, and goes where the trip goes: not 'back garden', live chat 37)
        if "travel" in (twin["type"], activity["type"]) and twin["type"] != activity["type"]:
            trip = twin if twin["type"] == "travel" else activity
            twin["type"], twin["where"] = "travel", list(trip["where"])
            activity = {**activity, "where": []}
        for key in ("where", "what", "with_what"):
            # (one thing with and without its article: 'Dvorak concerto' / 'the Dvorak concerto', live chat 16)
            bare = lambda t: re.sub(r"^(the|a|an|my|our|some)\s+", "", t.strip().lower())  # noqa: E731
            merged = {}
            for thing in twin[key] + activity[key]:
                merged.setdefault(bare(thing), thing)
            twin[key] = list(merged.values())
        # (by name: 'Pieter' and 'my colleague Pieter' are one person)
        twin["with_whom"] = twin["with_whom"] + [p for p in activity["with_whom"] if person_name(p).lower() not in
                                                 {person_name(q).lower() for q in twin["with_whom"]}]
        twin["alone"] = twin["alone"] or activity["alone"]
    reading["new_activities"] = kept
    # "went to bed at 23:30 after watching some videos": the videos come first, although told after (live chat
    # 3 December: they were put after bedtime). An activity named right after 'after' moves before the one told
    # just before that 'after'.
    for match in re.finditer(r"\bafter\s+(?:that\s+)?(?:the\s+|my\s+|some\s+)?(\w+)", text, re.I):
        # (not one that opens its sentence: "After dinner I did the dishes" is told in order, live chat 47)
        if re.search(r"(?:^|[.;!?]\s*)$", text[:match.start()]):
            continue
        stem = match.group(1).lower()[:5]
        news = reading["new_activities"]
        later = next((a for a in news if any(w[:5] == stem for w in words(a["label"] + " " + a["description"]))
                      and mentioned_at(a, text) >= match.start()), None)
        earlier = [a for a in news if mentioned_at(a, text) < match.start() and a is not later]
        # (not a known activity named only in its description: "after pickup the twins had swimming lessons" moved
        # the swimming before the emails told earlier, live chat 19)
        if later and not any(w[:5] == stem for w in words(later["label"])) and any(
                contained_label(match.group(1), e["event_label"]) for e in state["events"].values()):
            continue
        if later and earlier and news.index(later) > news.index(earlier[-1]):
            news.remove(later)
            news.insert(news.index(earlier[-1]), later)
    again = re.search(r"\b(again|second|another)\b", not_again(text), re.I)
    for activity in list(reading["new_activities"]):
        # (a trip placed after a named activity is a new one: the ride home after the groceries, live chat 17)
        # (nor one told as starting again: the new night shift of "tonight I start again at 8", live chat 50)
        if (activity.get("follows") and activity["type"] == "travel") or activity.get("again"):
            continue
        # (also by the name we called it: 'calving assistance' for the known 'assisting with calving', asked about as
        # "the calving assistance", live chat 20)
        same = [ref for ref, event in state["events"].items()
                if (ref == focus or (ref == latest and not again))
                and ((event["event_label"].casefold() == activity["label"].casefold()
                      and not another_time(state, activity, text))
                     or (ref == focus and event["event_label"].casefold() != activity["label"].casefold()
                         and re.sub(r"^(the|a|an|your|my)\s+", "", event.get("refer_as") or "",
                                    flags=re.I).casefold() == activity["label"].casefold()))]
        if not same and not again:
            same = [ref for ref in [duplicate_of(state, activity)] if ref]
        # "packing up took about 40 minutes and the drive home 20": the known packing up (14:00, no length) and the
        # known way home, not a second one of each (live chat 11)
        # (only a recent one, given its length now: a shower after training is a second shower)
        if not same and not again and not activity["start"] and activity["duration"]:
            same = [ref for ref in chronological(state)[-4:]
                    if state["events"][ref]["event_label"].casefold() == activity["label"].casefold()
                    and not state["events"][ref]["how_long"] and not state["events"][ref].get("end_known")][-1:]
        # "I called work around 10:15" for the known 'calling in sick' ("called in sick to work"): the same verb and
        # its other word in the known one's name or description (live chat 12: a 'calling work' at 22:15)
        content = [w for w in words(activity["label"]) if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 2]
        if not same and not again and len(content) >= 2:
            same = [ref for ref in chronological(state)[-6:]
                    if (not state["events"][ref]["start"] or state["events"][ref].get("start_inferred"))
                    # (not a trip with something told after it: "Then I biked home" at night is not the 'biking
                    # home' after the gym before lunch, live test 7 December)
                    and not (state["events"][ref]["event_type"] == "travel"
                             and any(e["after"] == ref and e["start"] and not e.get("start_inferred")
                                     and not e.get("approximate") for e in state["events"].values()))
                    and next((root(w) for w in words(state["events"][ref]["event_label"])
                              if w not in STOPWORDS and w not in LIGHT_VERBS), "") == root(content[0])
                    and all(root(w) in {root(x) for x in words(state["events"][ref]["event_label"] + " "
                                                               + state["events"][ref]["description"])}
                            for w in content[1:])][-1:]
            if same and activity["start"]:
                for update in reading["updates"]:
                    if update["event_id"] != same[0] and update["start"] == activity["start"]:
                        update["start"] = None
        if not same and not again and not activity["start"] and home_trip(activity):
            same = [ref for ref in chronological(state)[-3:] if state["events"][ref]["event_type"] == "travel"
                    and re.search(r"\bhome\b", state["events"][ref]["event_label"])][-1:]
        # Answering a question about a known activity, an activity without a time whose name is part of that
        # activity's name (or the other way round) is that activity: "I was alone while reading the newspaper and
        # doing the crossword" about "reading newspaper and doing crossword puzzle", "taking a walk" about "walk"
        # (bench r9, Henk: both were saved again and pushed the rest of the day later).
        if not same and not again and goal.get("kind") == "fields" and focus in state["events"] \
                and not (activity["start"] or activity["duration"]):
            light = {"taking", "take", "doing", "do", "having", "have", "going", "getting", "making", "the", "a"}
            mine = {w.rstrip("s") for w in words(activity["label"]) if w not in STOPWORDS and w not in light}
            theirs = {w.rstrip("s") for w in words(state["events"][focus]["event_label"])
                      if w not in STOPWORDS and w not in light}
            if mine and theirs and (mine <= theirs or theirs <= mine):
                same = [focus]
        # Asked what came in a window, an activity told is in that window, not a known one well outside it (Martín's
        # spoken test, 8 December: "I biked home, which took me 15 minutes", asked about 19:00-20:00 after the gym,
        # became the length of the ride home at 17:00, and 17:15-18:00 was asked next)
        if same and goal.get("kind") == "gap" and goal.get("window") and interval(state["events"][same[-1]]):
            known = interval(state["events"][same[-1]])
            if known[0] >= goal["window"][1] or known[0] + max(state["events"][same[-1]]["how_long"] or 0, 1) \
                    <= goal["window"][0] - 30:
                same = []
        if same:
            reading["new_activities"].remove(activity)
            reading["updates"].append({"event_id": same[-1], "correction": False, **activity})

    # A correction or a retelling names known activities again: they are those (live test 3 December)
    merge_retold(state, reading, text)

    # The activity the new ones follow: the one before the gap we asked about, the one we asked "what came
    # next after ...?" about (not necessarily the latest of the day: "after the dough" at 05:20 while the
    # 12:00 delivery was already known), otherwise the latest activity.
    filled_window = False
    if goal.get("kind") == "gap":
        # Asked about a window, people either fill it or go on with the story after it. When a time they give
        # falls inside the window, they are filling it: the new activities follow the activity BEFORE the window
        # (live test 3 December: "I relaxed at home until 9:30" was chained after the lecture that ends the
        # window and lasted from 12:00 to 21:30). Otherwise they follow the activity after the window.
        window = goal.get("window") or [0, 0]
        said = [to_minutes(a.get(key)) for a in reading["new_activities"] for key in ("start", "end")]
        inside = any(m is not None and window[0] <= m <= window[1] for m in said)
        # (also activities told without any time: they fill the window asked about, "nothing really, I lay on the
        # couch and scrolled on my phone" between lunch and the visit was chained after bedtime, live chat 12)
        inside = inside or (len(reading["new_activities"]) == 1 and all(m is None for m in said))
        # (several told without any time, when the window ends the day: "we brushed our teeth and chatted a bit",
        # asked about the hour before going to bed; the first starts the window, live chat 14)
        # (and before any timed activity: "washed up, fed the cat and read a bit", asked about 06:50-08:00 before the
        # bus, was chained after the pancakes of the afternoon, live chat 23)
        if not inside and reading["new_activities"] and all(m is None for m in said) and window[0] \
                and (END_OF_DAY.search((state["events"].get(goal.get("after")) or {}).get("event_label", "")) or (
                    len(reading["new_activities"]) >= 2 and not any(
                        a["type"] == "travel" or TRAVEL_LABEL.search(a["label"]) or a["duration"]
                        for a in reading["new_activities"]))) \
                and not re.search(r"\b(after|later|afterwards|then\s+(?:in\s+the\s+)?(?:evening|afternoon))\b", text,
                                  re.I):
            inside = True
            first_told = min(reading["new_activities"], key=lambda a: mentioned_at(a, text))
            first_told.update(start=to_clock(window[0] % (24 * 60)), approximate=True)
        # (or what is told before "after the <activity after the window>": "I took a shower and made some toast. and
        # after the nap I just read in bed", asked about 17:00-18:00 before the nap, live chat 12)
        later_on = next((m for m in re.finditer(r"\bafter\s+(?:the\s+|my\s+)?(\w+)", text, re.I)
                         if goal.get("after") in state["events"]
                         and names_event(m.group(1), state["events"][goal["after"]])), None)
        # (also "at the airport I went through security", the window ending with the taxi to the airport: packing and
        # checking out fill the window, security comes after the taxi, live chat 18)
        if later_on is None and goal.get("after") in state["events"] \
                and state["events"][goal["after"]]["event_type"] == "travel":
            goes = re.search(r"\bto\s+(?:the\s+)?([a-z]+)\s*$", state["events"][goal["after"]]["event_label"], re.I)
            later_on = re.search(rf"\b(?:at|in)\s+the\s+{re.escape(goes.group(1))}\b", text, re.I) if goes else None
        if later_on and any(mentioned_at(a, text) < later_on.start() for a in reading["new_activities"]):
            inside = True
            # (only the first told there: the snack after security follows the security, live chat 18)
            after_it = sorted([a for a in reading["new_activities"] if mentioned_at(a, text) > later_on.start()],
                              key=lambda a: mentioned_at(a, text))
            if after_it and not after_it[0].get("follows"):
                after_it[0]["follows"] = goal["after"]
            # (what fills the window first, in the order told; then what follows the activity after it)
            reading["new_activities"].sort(key=lambda a: (bool(a.get("follows"))
                                                          or mentioned_at(a, text) > later_on.start(),
                                                          mentioned_at(a, text)))
            # (told without times, the first of them starts the window, as for "between X and Y" above)
            fillers = [a for a in reading["new_activities"] if not a.get("follows")
                       and mentioned_at(a, text) < later_on.start()]
            if window[0] and all(not (a["start"] or a["end"] or a["duration"]) for a in fillers):
                fillers[0].update(start=to_clock(window[0] % (24 * 60)), approximate=True)
        filled_window = inside
        # ... or when they name the activity after the window as where the story goes ("had a coffee and then
        # walked to the gym", asked about the time before the gym)
        after_event = state["events"].get(goal.get("after")) or {}
        named = [w for w in words(after_event.get("event_label", "")) if w not in STOPWORDS and len(w) > 2]
        reaches = any(re.search(rf"\b(to|until|before)\s+(the\s+|my\s+)?{re.escape(w)}", text, re.I) for w in named)
        # (or its place: "tea and then drove to the depot", asked about the time before loading the van at the depot,
        # live chat 32)
        goes_there = [m for p in after_event.get("where", []) for w in words(p) if w not in STOPWORDS and len(w) > 2
                      for m in [re.search(rf"\b(?:drove|walked|biked|cycled|rode|went|got|came|headed|took\s+\w+)\s+"
                                          rf"(?:back\s+)?to\s+(?:the\s+|my\s+)?{re.escape(w)}\b", text, re.I)] if m]
        if goes_there and not reaches and not inside:
            reaches = True
            # (the trip there comes right before it, the first told starts the window)
            trip = [a for a in reading["new_activities"] if a["type"] == "travel"
                    and goes_there[0].start() <= mentioned_at(a, text) <= goes_there[0].end()]
            if len(trip) == 1 and not trip[0].get("start") and not trip[0].get("end"):
                trip[0]["precedes"] = goal["after"]
            told = sorted(reading["new_activities"], key=lambda a: mentioned_at(a, text))
            if window[0] and told and not any(a["start"] or a["end"] for a in told) and told[0] not in trip:
                told[0].update(start=to_clock(window[0] % (24 * 60)), approximate=True)
        # ... or when the story starts from the activity before the window ("after the nap I had a coffee", asked
        # about 16:00-17:00 after the nap: the coffee was put after the table setting at 13:30, live chat 8)
        since = re.match(r"\W*(?:so\s+|well\s+|then\s+)?(?:right\s+|just\s+)?after\s+((?:the|my|our|a)\s+)?(\w+)",
                         text, re.I)
        if since and goal.get("before") in state["events"] and names_event(since.group(2),
                                                                          state["events"][goal["before"]]):
            reaches = True
        previous = goal.get("before") if inside or reaches else goal.get("after")
        # Going on with the story after the window means after what is already chained to that activity: after the
        # dinner that followed the cooking (live test 3 December: the series was put at 20:20, over the dinner)
        seen = {previous}
        while not (inside or reaches):
            nxt = next((ref for ref, e in state["events"].items() if e.get("after") == previous and ref not in seen), None)
            if not nxt:
                break
            seen.add(nxt)
            previous = nxt
    elif goal.get("kind") == "continue" and goal.get("event_id") in state["events"]:
        previous = goal["event_id"]
    else:
        previous = latest_event(state)
        # (told by its part of the day, with one open gap there: "fixed the shed door, took most of the afternoon",
        # asked about the evening reading, goes in the gap after the walk, not after bedtime, live chat 27)
        # (only a jump away from the activity asked about: not "we went to the playground in the morning" about the
        # day of babysitting that holds it, live chat 23)
        part_said = re.search(r"\b(morning|afternoon|evening)\b", text, re.I)
        asked = state["events"].get(goal.get("event_id")) if goal.get("kind") == "fields" else None
        hours = next((s, e) for name, s, e in PARTS if part_said and name == part_said.group(1).lower()) \
            if part_said else None
        if asked is None or not interval(asked) or (hours and interval(asked)[0] < hours[1] * 60
                                                    and interval(asked)[0] + (asked["how_long"] or 0) > hours[0] * 60):
            part_said = None
        if part_said and not any(a["start"] and clock_said(a["start"], text) for a in reading["new_activities"]):
            hours = next((s, e) for name, s, e in PARTS if name == part_said.group(1).lower())
            there = [before for window, before, _ in open_gaps(state)
                     if before and window[0] < hours[1] * 60 and window[1] > hours[0] * 60]
            if len(there) == 1:
                previous = there[0]
        # Asked about the kebab, "I ate it walking home, got home around 1:45": the walk ends between the kebab and
        # the nap, so it follows the kebab, not the dinner at the end of the day (live chat 6, 4 December)
        focus = goal.get("event_id") if goal.get("kind") == "fields" else None
        if focus in state["events"] and interval(state["events"][focus]):
            order = chronological(state)
            later = [interval(state["events"][r])[0] for r in order[order.index(focus) + 1:]
                     if interval(state["events"][r])]
            # (only trips told by their arrival: what has its own start is placed by it)
            said = [to_minutes(a.get("end")) for a in reading["new_activities"] if not a.get("start")]                 if all(not a.get("start") and a["type"] == "travel" for a in reading["new_activities"]) else []
            if said and all(m is None or interval(state["events"][focus])[0] <= m <= (later[0] if later else 24 * 60)
                            for m in said) and any(m is not None for m in said):
                previous = focus
    # Asked about the news, "from 8 until about 9, then I did the crossword in bed": what comes after 'then' follows
    # the news, not the bedtime at the end of the day (live chat 8)
    then_focus = None
    if goal.get("kind") == "fields" and goal.get("event_id") in state["events"] and reading["new_activities"]:
        first = min(mentioned_at(a, text) for a in reading["new_activities"])
        # (the last 'then' before it: "right after the alarm, I drank it ..., maybe 15 minutes, then I got dressed",
        # asked about the coffee, live chat 10)
        steps = [m for m in THEN.finditer(text) if m.start() < first]
        step = steps[-1] if steps else None
        ended = any(u["event_id"] == goal["event_id"] and (u["end"] or u["duration"]) for u in reading["updates"])
        # (or an answer that starts with its length: "20 minutes, Noah and I ate on a bench outside. then we walked
        # to the library", asked how long lunch was, live chat 9)
        if step and step.start() < first <= len(text) and ended \
                and (re.search(r"\b(until|till|to)\s+(?:about\s+|around\s+)?\d", text[:step.start()], re.I)
                     or ((re.match(r"\W*(?:about\s+|around\s+|like\s+|maybe\s+|just\s+)?(?:\d+|an?|half an?)\s*"
                                   r"(?:minutes?|mins?|hours?)\b", text, re.I)
                          # (or its length said right before 'then': "..., maybe 15 minutes, then I got dressed")
                          or re.search(r"\b(?:\d+|an?|half an?)\s*(?:minutes?|mins?|hours?)\W*(?:and\s+)?$",
                                       text[:step.start()], re.I))
                         # (not when a known activity comes first: "like 20 minutes. Then the report until 13:30,
                         # lunch ..." goes on from the report, live chat 4; and only for what is told in the sentence
                         # of 'then': "10 minutes, then I ate. the lecture ... after that a burrito", live chat 9)
                         and not re.search(r"[.;!?]\s", text[step.start():max(
                             min(mentioned_at(a, text), len(text)) for a in reading["new_activities"])])
                         and not any(re.search(rf"\b{re.escape(w[:4])}", text[step.end():first], re.I)
                                     for u in reading["updates"] if u["event_id"] != goal["event_id"]
                                     and u["event_id"] in state["events"]
                                     for w in words(state["events"][u["event_id"]]["event_label"])
                                     if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 3))):
            previous = goal["event_id"]
            then_focus = goal["event_id"]
        # (asked only where or with whom, about an activity already timed: "In the kitchen, alone. Then I did laundry
        # and some ironing until about 3:15", asked about the tea, live chat 33)
        elif step and step.start() < first <= len(text) and interval(state["events"][goal["event_id"]]) \
                and set(goal.get("fields", [])) <= {"where", "with_whom"} and text[:step.start()].strip(" ,.") \
                and any(u["event_id"] == goal["event_id"] and (u["where"] or u["with_whom"] or u["alone"])
                        for u in reading["updates"]) \
                and not re.search(r"[.;!?]\s", text[step.start():first]) \
                and not any(mentioned_at({"label": e["event_label"], "description": ""}, text[:first]) < first
                            for ref, e in state["events"].items() if ref != goal["event_id"]):
            previous = goal["event_id"]
            then_focus = goal["event_id"]
    # "after the quiz we just read in bed", asked about the film: the story goes on from the known activity named
    # first (also by what it was: 'watching' a quiz show), not from bedtime at the end of the day (live chat 14)
    opening = re.match(r"\W*(?:so\s+|well\s+|and\s+|then\s+)?(?:right\s+|just\s+)?after\s+(?:the|my|our)\s+(\w+)",
                       text, re.I)
    if opening and goal.get("kind") != "gap":
        named = [r for r in chronological(state)
                 if names_event(opening.group(1), state["events"][r])
                 or opening.group(1).lower()[:4] in {w[:4] for t in state["events"][r]["what"] for w in words(t)}]
        if named:
            previous = named[-1]
    # "between getting home and the nap I just scrolled on my phone": after the first activity named (live chat 6)
    # The activity told for that window fills it, and its places are those told from 'between' on
    between = between_known(state, text)
    if between:
        previous = between[0]
        timeless = [a for a in reading["new_activities"] if not (a["start"] or a["end"] or a["duration"])]
        for activity in timeless:
            heard = {w[:4] for w in words(text[between[2]:])}
            activity["where"] = [p for p in activity["where"]
                                 if any(w[:4] in heard for w in words(p) if w not in STOPWORDS and len(w) > 2)]
        before, after = interval(state["events"][between[0]]), interval(state["events"][between[1]])
        if len(timeless) == 1 and len(reading["new_activities"]) == 1 and before and after                 and state["events"][between[0]]["how_long"] and before[1] < after[0]:
            timeless[0].update(start=to_clock(before[1] % (24 * 60)), end=to_clock(after[0] % (24 * 60)),
                               duration=after[0] - before[1], approximate=True)
        # (several: the first starts the window, "between 11 and lunch I had a quick break and called my daughter",
        # live chat 10)
        elif len(timeless) > 1 and len(timeless) == len(reading["new_activities"]) and before \
                and state["events"][between[0]]["how_long"]:
            first_told = min(timeless, key=lambda a: mentioned_at(a, text))
            first_told.update(start=to_clock(before[1] % (24 * 60)), approximate=True)
    if not re.search(r"\b(again|second|another|twice)\b", text, re.I):
        retold(state, reading, previous, text)
    trips = same_trip(state, reading, {previous, goal.get("before")} - {None})
    # "I went home and from 6 to 7 I was relaxing", asked about 16:30-18:00: "I biked home, 20 minutes, and then I
    # showered". The ride is the known trip in that window, so the shower follows the ride and comes before the
    # relaxing (live test 3 December: the shower was put after the relaxing and given the whole window).
    in_window = goal.get("kind") == "gap" and next(
        (ref for ref in trips if state["events"][ref].get("after") == goal.get("before")), None)
    if in_window:
        previous = in_window

    # "At 8 I cooked pasta" after relaxing until 19:00 is 20:00 (live test 3 December: saved at 08:00). A new
    # activity's hour without am/pm that falls well before where the story is, is the afternoon/evening one.
    # (also a 'what came next' asked about a window: "to pick up Anouk at 8:15", asked what came between waking up at
    # 06:30 and the shoot at 09:00, was put at 20:15, after the shoot's end, live chat 34)
    reached = goal["window"][0] if goal.get("kind") in ("gap", "continue") and goal.get("window") else (
        interval(state["events"][previous])[1] if previous in state["events"] and interval(state["events"][previous])
        and state["events"][previous]["how_long"] else None)
    if reached is None:
        # The latest time known in the day (the cooking at 20:00 without a duration, before "bed at 11")
        known = [interval(e)[1] if e["how_long"] else interval(e)[0] for e in state["events"].values() if interval(e)]
        reached = max(known) if known else None
    # (the story is where the message says it is: "After breakfast I cycled to the hospital at 6:30", breakfast at
    # 06:10 and the first aid of the afternoon known, was put at 18:30, live test 8 December)
    # (at the start of any sentence: "Half an hour. After breakfast I read the newspaper, from 8:30", live test as
    # Henk, 8 December: put at 20:30, after the dinner of a photo)
    after_named = re.search(r"(?:^|[.;!?]\s+)\W*(?:and\s+|then\s+|so\s+)?after\s+(?:the\s+|my\s+|our\s+)?([a-z]+)",
                            text, re.I)
    named = [interval(e) for e in state["events"].values()
             if after_named and interval(e) and names_event(after_named.group(1), e)]
    if named:
        reached = max(span[1] for span in named)
    # (or just before the one it came before: "I showered at 6:30, before dinner", dinner at 19:00, was saved at
    # 06:30, live test as Daan, 8 December)
    before_named = re.search(r"\bbefore\s+(?:the\s+|my\s+|our\s+)?([a-z]+)", text, re.I)
    ahead_of = [interval(e) for e in state["events"].values()
                if before_named and not named and interval(e) and names_event(before_named.group(1), e)]
    if ahead_of:
        reached = min(span[0] for span in ahead_of)
    # A time that falls on an activity already in the day is told again, not in the evening (bench r9: Emma's
    # "I attended my lecture from 9:00 to 10:45", retold, became a second lecture at 21:00-22:45)
    # (only when that activity shares a word with it: "bed at 11" during a long study day is still 23:00)
    def retold_time(activity):
        m = to_minutes(activity.get("start"))
        mine = {w.rstrip("s") for w in words(activity["label"]) if w not in STOPWORDS and len(w) > 2}
        return m is not None and any(
            interval(e) and interval(e)[0] <= m < max(interval(e)[1], interval(e)[0] + 1)
            and mine & {w.rstrip("s") for w in words(e["event_label"]) if w not in STOPWORDS and len(w) > 2}
            for e in state["events"].values())
    # (nor a time during a known activity, after the one asked about: "yes, Jonas. and at 9 my girlfriend Lea came
    # by", asked about the stall set-up 5:35-7:00 while selling went on until 13:00, live chat 11: put at 21:00)
    focus_span = interval(state["events"][goal["event_id"]]) if goal.get("kind") == "fields" \
        and goal.get("event_id") in state["events"] else None

    def during_known(activity):
        m = to_minutes(activity.get("start"))
        return m is not None and focus_span is not None and m >= focus_span[0] \
            and not END_OF_DAY.search(activity["label"]) and any(
                interval(e) and e["how_long"] and interval(e)[0] <= m < interval(e)[1] for e in state["events"].values())

    # (nor a time told "then" right after the activity asked about: "lol a second. but then I showered and got
    # dressed till about 7:45", asked about the handing over at 7:10 with a meeting at 8 known, live chat 41: 19:45)
    def right_after_focus(minutes):
        return focus_span is not None and 0 <= minutes - focus_span[0] <= 2 * 60 \
            and re.search(r"\bthen\b", text, re.I) is not None
    # (nor a time this same message gives to a known activity: the walk that starts when the train of "train 9.05 to
    # 9.35" ends, live chat 24: put at 21:35)
    told_now = {u[key] for u in reading["updates"] for key in ("start", "end") if u.get(key)}
    # (nor an end that is the start of a known activity: "dozed on the couch till the call", the call at 08:00, live
    # chat 26: 20:00)
    known_starts = {e["start"] for m in re.finditer(r"\b(?:until|till|til)\s+(?:the|my|our)\s+([a-z]+)", text, re.I)
                    for e in state["events"].values() if e["start"] and names_event(m.group(1), e)}
    until_named = bool(known_starts)
    # (also "around 2am": the break "at 3" in that night is 03:00, live chat 39)
    # (nor in the answer to when the day began: the photos told the lunch and the first aid of the afternoon, then
    # "Very early, at 5:45" for waking up was put at 17:45, live test 8 December)
    if reached is not None and not re.search(r"(?:\b|(?<=\d))(a\.?m\.?|morning)\b", text, re.I) \
            and goal.get("kind") != "wake":
        for activity in reading["new_activities"]:
            if retold_time(activity) or during_known(activity) or activity.get("start") in told_now \
                    or activity.get("morning_of_focus"):
                continue
            # (bed at 1 to 4 is the night, not the afternoon: "was in bed by 1", live chat 25: 13:00)
            # (also 'sleeping' for "was asleep by 1" after drinks till midnight, live chat 40: 13:00)
            if (END_OF_DAY.search(activity["label"]) or re.match(r"(?:sleep\w*|asleep|falling asleep)$",
                                                                  activity["label"].strip(), re.I)) \
                    and (to_minutes(activity.get("start")) or 0) < 5 * 60:
                continue
            for key in ("start", "end"):
                minutes = to_minutes(activity.get(key))
                # (not hour 0: "until 00:00" is midnight)
                # (past midnight is the same clock: "in bed by 1" after a service until 23:00, live chat 25: 13:00)
                # (nor an hour said with am: "my shift is 8pm to 8am", live chat 39: 20:00-20:00)
                # (nor the end of an evening one after midnight: "gig started at 8 and we played till half 1", live
                # chat 46: 13:30)
                if minutes is not None and 60 <= minutes < 12 * 60 \
                        and not re.search(rf"\b0?{minutes // 60}(?:[:.]{minutes % 60:02d})?\s*a\.?m\b", text, re.I) \
                        and not (key == "end" and activity.get(key) in known_starts and until_named) \
                        and not right_after_focus(minutes) \
                        and not (key == "end" and minutes < 6 * 60 and (to_minutes(activity.get("start")) or 0) >= 18 * 60) \
                        and clock_in_context(minutes // 60, minutes % 60, None, reached % (24 * 60)) % (24 * 60) != minutes:
                    activity[key] = to_clock(minutes + 12 * 60)
    # The other way round in a night shift: "shaped the loaves" and "a coffee break at 5:30" after dough until 3:45
    # were given 15:45 and 17:30 by Qwen (live chat 17). An afternoon hour said without pm, while the story is in
    # the early morning and that hour comes next, is the morning one.
    if reached is not None and reached % (24 * 60) < 9 * 60 \
            and not re.search(r"\b(p\.?m\.?|afternoon|evening|tonight)\b", text, re.I):
        now = reached % (24 * 60)
        for activity in reading["new_activities"]:
            for key in ("start", "end"):
                minutes = to_minutes(activity.get(key))
                if minutes is None or not 13 * 60 <= minutes < 24 * 60:
                    continue
                hour, minute = minutes // 60 - 12, minutes % 60
                said = re.search(rf"\b0?{hour}(?:[:.]{minute:02d})\b" if minute else rf"\b0?{hour}\b(?![:.]\d)", text)
                if said and now - 60 <= minutes - 12 * 60 <= now + 8 * 60:
                    activity[key] = to_clock(minutes - 12 * 60)
    add_meal_after_cooking(reading, text, state)     # after the clock fix: the meal is named by its time
    # Asked about a window, "... fixed the bike until our daughter arrived": until the end of the window, when the
    # activity after it is what came then (live chat 8: the daughter dropped Emma off at 5 for the playground)
    if goal.get("kind") == "gap" and goal.get("window"):
        for activity in reading["new_activities"]:
            spot = mentioned_at(activity, text)
            arrival = re.compile(r"\b(?:until|till|til)\s+(?:\w+\s+){1,3}?(?:arrived|came|showed up|got (?:here|there|home)"
                                 r"|picked (?:me|us) up|dropped)", re.I).search(text, spot) if spot < len(text) else None
            if arrival and not (activity["end"] or activity["duration"]) and not any(
                    spot < mentioned_at(a, text) < arrival.start() for a in reading["new_activities"]):
                activity["end"] = to_clock(goal["window"][1] % (24 * 60))

    # "then the coffee, 5 minutes, and I walked to the station", with 'taking the train' at 7:15 known: the walk to the
    # station comes before the train, not after it (live chat 15)
    for activity in reading["new_activities"]:
        if activity.get("follows") or activity["start"] or not re.search(
                r"\bto (?:the\s+)?(station|bus stop|stop|tram stop|platform|airport)\b", activity["label"], re.I):
            continue
        rides = [r for r in chronological(state) if state["events"][r]["start"] and re.search(
            r"\b(train|bus|tram|metro|subway|flight|plane)\b", state["events"][r]["event_label"] + " "
            + " ".join(state["events"][r]["what"]), re.I)]
        if rides and state["events"][rides[-1]]["after"] in state["events"]:
            activity["follows"] = state["events"][rides[-1]]["after"]
    # "just me and Tomas, then we ate some sandwiches ... until the concert, and after the concert we walked to a bar"
    # (asked about the warm-up, with the drinks known as the last event): the sandwiches came after the warm-up and the
    # walk after the concert, not both after the drinks (live chat 16)
    for i, activity in enumerate(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        if activity.get("follows") or spot >= len(text):
            continue
        clause = text[max([0] + [m.end() for m in CLAUSE_CUT.finditer(text[:spot])]):spot]
        after = re.search(r"\bafter\s+(?:the\s+|my\s+|our\s+)?([a-z]+(?:\s+[a-z]+)?)\s*,?\s*(?:we|i)\b[^,.;!?]*$",
                          clause, re.I)
        if after:
            named = [r for r in chronological(state) if names_event(after.group(1), state["events"][r])]
            # (several: the latest with that name or at that place -- "after the GP we went to the pharmacy" after
            # calling the GP, driving to the GP and the appointment at the GP, live chat 26)
            if len(named) != 1:
                place = after.group(1).split()[0].lower()
                named = [r for r in chronological(state) if names_event(after.group(1), state["events"][r])
                         or place in words(state["events"][r]["event_label"])
                         or any(place in words(p) for p in state["events"][r]["where"])][-1:]
            # (only the first told there: 'visiting a bar' of the same clause comes after the walk)
            if len(named) == 1 and not any(a.get("follows") == named[0] for a in reading["new_activities"][:i]):
                activity["follows"] = named[0]
                continue
        # ("at the airport I went through security", with the taxi to the airport known: after the taxi, live chat 18)
        there = re.search(r"\bat\s+the\s+([a-z]+)\s*,?\s*(?:i|we)\s+[^,.;!?]*$", text[:spot], re.I)
        if there and not activity["start"]:
            trips = [r for r in chronological(state) if state["events"][r]["event_type"] == "travel"
                     and re.search(rf"\bto\s+(?:the\s+)?{re.escape(there.group(1))}\b", state["events"][r]["event_label"],
                                   re.I)]
            if len(trips) == 1:
                activity["follows"] = trips[0]
                continue
        # ("dinner was only 40 minutes, after that we watched the news", asked about the cooking: after the dinner,
        # live chat 17)
        that = re.search(r"\b(?:after\s+that|afterwards|after\s+this)\s*,?\s*(?:we|i)\s+$", text[:spot], re.I)
        if i == 0 and that:
            named = sorted((mentioned_at({"label": e["event_label"], "description": ""}, text[:that.start()]), r)
                           for r, e in state["events"].items())
            named = [r for p, r in named if p < that.start()]
            if named:
                activity["follows"] = named[-1]
                continue
        # ("when I got home I took a long shower": after the known way home, live chat 20)
        if i == 0 and not activity["start"] and known_way_home(state) and re.search(
                r"\b(?:when|after|once|as\s+soon\s+as)\s+(?:I|we)\s+(?:got|came|arrived)\s+(?:back\s+)?home\s*,?\s*"
                r"(?:i|we)\s+[^,.;!?]*$", text[:spot], re.I):
            activity["follows"] = known_way_home(state)
            continue
        # ("oh and dinner wasn't that long, 45 minutes, then we watched TV", asked about the records: after the
        # dinner named in that sentence, live chat 20)
        then = re.search(r"\bthen\s+(?:we|i)\s+$", text[:spot], re.I)
        if i == 0 and then and not activity["start"]:
            sentence = max(text.rfind(".", 0, then.start()), text.rfind(";", 0, then.start())) + 1
            clause = text[sentence:then.start()]
            # (or by a word of how it was told: "then the episode was like an hour, then i biked to campus", the
            # known watching told as "watched an episode of a kdrama", live chat 35)
            named = [r for r in chronological(state) if r != goal.get("event_id")
                     and any(names_event(w, state["events"][r])
                             or (len(w) > 4 and w not in ("hours", "minutes", "about", "maybe")
                                 and re.search(rf"\b{re.escape(w)}\b", state["events"][r].get("description", ""), re.I))
                             for w in words(clause) if len(w) > 3 and w not in STOPWORDS and w not in LIGHT_VERBS)]
            if len(named) == 1:
                activity["follows"] = named[0]
                continue
        # (also after the way there told first, and "then just lazed around ... till the nap", live chat 39)
        if all(a.get("precedes") == goal.get("event_id") for a in reading["new_activities"][:i]) \
                and goal.get("kind") == "fields" and goal.get("event_id") in state["events"] \
                and re.search(r"\w[^.;!?]*,\s*(?:and\s+)?then\s+(?:(?:we|i)\s+)?(?:just\s+)?$", text[:spot], re.I) \
                and goal["event_id"] != latest_event(state) and to_minutes(activity["end"]) is not None \
                and any(interval(state["events"][r]) and interval(state["events"][r])[0] == to_minutes(activity["end"])
                        for r, e in state["events"].items() if e.get("after") == goal["event_id"]) \
                and not any(names_event(w, e) for r, e in state["events"].items() if r != goal["event_id"]
                            for w in words(text[:spot]) if len(w) > 3 and w not in STOPWORDS):
            activity["follows"] = goal["event_id"]
    done_first(state, reading, text)
    before_known(state, reading, text)
    between_named(state, reading, text)
    we_company(state, reading, text)
    created = []
    for activity in reading["new_activities"]:
        # (told "after the rounds": it follows the rounds, see drop_references)
        if activity.get("follows") in state["events"]:
            previous = activity["follows"]
        # (one put before a known one that had nothing before it follows nothing: the shift that "ended at 7:30",
        # before the way home that opened the day, was put after it, live chat 50)
        elif activity.get("precedes") in state["events"] and not state["events"][activity["precedes"]].get("after"):
            previous = None
        ref = new_event(state, activity, turn, text)
        # (told "before the story": the story now follows it, see before_known)
        if activity.get("precedes") in state["events"]:
            state["events"][activity["precedes"]]["after"] = ref
        # (its own start before the one it would follow: "at 9 my girlfriend Lea came by", told after the way home at
        # 14:40, follows what was going on at 9, not the way home, and is not 'at home', live chat 11)
        said = to_minutes(activity["start"])
        later_known = said is not None and any(interval(e) and interval(e)[0] > said for r, e in state["events"].items()
                                               if r != ref)
        # (but one told right before it in this message without a time keeps the order told: "quick shower, then I
        # drove to Amersfoort to pick up Anouk at 8:15", the pick-up was put right after waking up, live chat 34)
        if later_known and previous in state["events"] and (
                (not interval(state["events"][previous]) and previous not in created)
                or (interval(state["events"][previous]) and interval(state["events"][previous])[0] > said)):
            earlier = [r for r in chronological(state) if r != ref and interval(state["events"][r])
                       and interval(state["events"][r])[0] <= said]
            previous = earlier[-1] if earlier else previous
        state["events"][ref]["after"] = previous
        apply_details(state, ref, activity, turn, correction=False)
        if activity["description"]:
            state["events"][ref]["description"] = activity["description"]
        # "After lunch we watched a movie": no time given, so it started when lunch ended.
        # Only for important activities; short ones (a shower, a ride home) often have
        # transition time before them, so their time is asked or worked out from their neighbours.
        event = state["events"][ref]
        before = state["events"].get(previous) if previous else None
        # The first activity told after "What did you do after dinner?" is what came right after dinner
        if goal.get("kind") == "continue" and goal.get("event_id") == previous and not created:
            event["answer_to_next"] = True
        # Not when the person says they moved ("then we went to the gym"): there is a trip in between.
        chain = event["importance"] == "major" and not moved_to(event)
        # (A single activity named in answer to a gap question is placed in that window instead, below.)
        gap_answer = goal.get("kind") == "gap" and len(reading["new_activities"]) == 1
        if event["start"] is None and chain and before and not gap_answer and chainable(event, before):
            # Not after waking up: there is usually some time between waking and the first activity
            span = interval(before)
            # (an end told for it in this same answer counts: "the news from 8 until about 9, then the crossword"
            # follows at 21:00, not at the bedtime the news was filled up to, live chat 8)
            told_end = next((to_minutes(u["end"]) for u in reading["updates"]
                             if u["event_id"] == previous and to_minutes(u.get("end")) is not None), None)
            if told_end is not None:
                set_start(state, ref, told_end, turn)
                event["approximate"] = True
                event["start_inferred"] = previous
                event["time_words"] = f"right after {before['refer_as']}"
            elif span and before["how_long"]:
                set_start(state, ref, span[1], turn)
                event["approximate"] = True
                event["start_inferred"] = previous
                event["time_words"] = f"right after {before['refer_as']}"
        created.append(ref)
        previous = ref
    # "maybe 15 minutes, then I got dressed", asked about the coffee: what was known to follow the coffee (the drive
    # at 5:45) now follows the dressing (live chat 10: both followed the coffee and the dressing had no window)
    # A window filled: the activity after it follows the last one told for it ("I lay on the couch and scrolled" between
    # lunch and the visit: the visit follows the scrolling, live chat 12)
    if filled_window and created and goal.get("after") in state["events"] and goal.get("before") \
            and state["events"][goal["after"]].get("after") == goal["before"]:
        chain, nxt = [], goal["before"]
        while True:
            step = next((r for r in created if state["events"][r]["after"] == nxt and r not in chain), None)
            if step is None:
                break
            chain.append(step)
            nxt = step
        if chain:
            state["events"][goal["after"]]["after"] = chain[-1]
    if then_focus and created and not between:
        # (the focus's own times may come with this answer's update, applied later)
        focus_start = to_minutes(state["events"][then_focus]["start"])
        for r, e in state["events"].items():
            if r not in created and e.get("after") == then_focus and e.get("start_inferred") != then_focus \
                    and interval(e) and (focus_start is None or interval(e)[0] > focus_start):
                e["after"] = created[-1]
    # "got home from the gym at 8:15, showered for 10 minutes": the way home follows the gym, and what followed the
    # gym comes after it (live chat 9: it was put after the cooking, and the shower at the gym)
    for ref in created:
        trip = state["events"][ref]
        source = re.search(r"\bhome\s+from\s+(?:the\s+|my\s+|our\s+)?(\w+)", trip["description"], re.I)
        origin = [r for r in chronological(state) if r not in created and source
                  and names_event(source.group(1), state["events"][r])] if trip["event_type"] == "travel" else []
        if origin:
            for r, e in state["events"].items():
                if r != ref and e.get("after") == origin[-1]:
                    e["after"] = ref
                    if e.get("start_inferred") == origin[-1]:
                        e.update(start=None, start_inferred=None, approximate=False, time_words=None)
                        e["where"] = [p for p in e["where"] if not names_event(p, state["events"][origin[-1]])]
                    # (nor at the gym it came home from: Qwen gave the shower 'gym' and 'home')
                    for u in reading["updates"]:
                        if u["event_id"] == r:
                            u["where"] = [p for p in u["where"] if not names_event(p, state["events"][origin[-1]])]
            nxt = next((r for r, e in state["events"].items() if e.get("after") == ref and r in created), None)
            if nxt and nxt != ref:
                state["events"][nxt]["after"] = trip["after"]
            trip["after"] = origin[-1]
            span = interval(state["events"][origin[-1]])
            if span and state["events"][origin[-1]]["how_long"] and trip["start"] is None:
                trip["start"], trip["approximate"] = to_clock(span[1] % (24 * 60)), True
    # "then we walked to the library, studied until 6": the studying in the library was known and followed lunch;
    # the walk to the library comes between them (live chat 9: the walk was put after the studying, 18:00-19:00)
    for ref in created:
        trip = state["events"][ref]
        goes = {w[:4] for p in trip["where"] for w in words(p) if w not in STOPWORDS}
        there = next((r for r, e in state["events"].items() if r not in created and r != ref
                      and e.get("after") == trip.get("after") and trip.get("after")
                      and goes & {w[:4] for p in e["where"] for w in words(p) if w not in STOPWORDS}), None) \
            if trip["event_type"] == "travel" and goes else None
        if there:
            known = state["events"][there]
            # (what was told after the trip goes on from the known activity: "..., studied until 6, I biked home")
            for other in created:
                if other != ref and state["events"][other].get("after") == ref:
                    state["events"][other]["after"] = there
                    if state["events"][other].get("start_inferred") == ref:
                        state["events"][other].update(start=None, start_inferred=None, approximate=False,
                                                      time_words=None)
            known["after"] = ref
            if known.get("start_inferred") == trip["after"] and trip["start"] is None:
                trip["start"], trip["approximate"] = known["start"], True
                known["start"], known["start_inferred"] = None, None
                if known.get("end_known"):
                    known["how_long"] = None
    after_window = state["events"].get(goal.get("after")) if in_window else None
    if after_window and created and after_window.get("after") == in_window:
        after_window["after"] = created[-1]

    # "Nothing special, I just checked my phone", asked what they did between the shower and the relaxing: that is
    # about the free time in the window, not a detail of the activities around it (live test 3 December: "checked
    # my phone" was saved as what the relaxing was about). Kept as a note of the free time instead.
    idle_answer = goal.get("kind") == "gap" and not created and (reading["intent"] == "nothing" or re.search(
        r"\b(nothing|not much|no(thing)? special)\b", text, re.I))
    if idle_answer:
        around = {goal.get("before"), goal.get("after")}
        for update in [u for u in reading["updates"] if u["event_id"] in around and not
                       (u["start"] or u["end"] or u["duration"] or u["correction"])]:
            reading["updates"].remove(update)
        note = re.sub(r"^\W*(nothing( special| much)?|not much)\W*", "", text, flags=re.I).strip(" .!")
        if note:
            state.setdefault("idle_notes", {})[f"{goal['window'][0]}-{goal['window'][1]}"] = note
    # (a start without am/pm for an activity that has none is read where that activity is in the day: "left the castle
    # around 10:45" for the drive home after a shoot until 22:00 is 22:45, live chat 34: 10:45)
    if not re.search(r"\b(a\.?m\.?|morning)\b", text, re.I):
        for update in reading["updates"]:
            ref = update["event_id"]
            minutes = to_minutes(update.get("start"))
            # (not one worked out from a known activity: "Right after breakfast, 7", live chat 37: 19:00)
            if ref in state["events"] and not state["events"][ref]["start"] and minutes is not None \
                    and not re.match(r"(?:right|just|straight|directly)\s+after\b", update.get("time_words") or "", re.I) \
                    and 60 <= minutes < 12 * 60 and about_when(state, ref) is not None:
                moved = clock_in_context(minutes // 60, minutes % 60, None, about_when(state, ref)) % (24 * 60)
                end = to_minutes(update.get("end"))
                if moved != minutes and end is None:
                    update["start"] = to_clock(moved)
                # (with the end its length gives: "around 7:40, it takes 15 minutes" for the ride to the training at
                # 20:00, photo test 7 December)
                elif moved != minutes and state["events"][ref]["event_type"] == "travel" \
                        and minutes < end <= minutes + 3 * 60 and end + moved - minutes < 24 * 60:
                    update["start"], update["end"] = to_clock(moved), to_clock(end + moved - minutes)
    for update in reading["updates"]:
        if update["event_id"] in state["events"]:
            apply_details(state, update["event_id"], update, turn, update["correction"])

    # The details we asked for and did not get are not asked again (no nagging).
    # Exception: the person started telling something new, so we come back to them later.
    if goal.get("kind") == "fields" and goal.get("event_id") in state["events"] and not created \
            and reading["intent"] not in ("question", "move_on"):
        status = {"decline": "declined"}.get(reading["intent"], "unknown_after_asking")
        event = state["events"][goal["event_id"]]
        for field in goal["fields"]:
            if event["status"].get(field, "not_asked") == "not_asked":
                event["status"][field] = status

    # Time windows: an activity named in answer to "what did you do between A and B" fills that window
    if goal.get("window"):
        window = goal["window"]
        untimed = [ref for ref in created if state["events"][ref]["start"] is None] \
            if goal["kind"] == "gap" else []
        # (not a meal whose time the window does not hold: "I had lunch at the canteen with Tom", asked about
        # 9:20-11:00 after breakfast, was saved at 9:20; its time is asked instead)
        if len(created) == 1 and untimed and not meal_fits(state["events"][untimed[0]], window):
            untimed = []
        # (also with a known trip in the window, for one that ends when the trip starts: "I read the news until 10:30,
        # then I biked to uni" (the ride at 10:30 known) was put after the ride, until 22:30)
        trip = state["events"].get(in_window) if in_window else None
        before_trip = bool(trip and len(created) == 1 and untimed and trip["start"] and to_minutes(
            state["events"][untimed[0]].get("end_known")) is not None and window[0] < to_minutes(
            state["events"][untimed[0]]["end_known"]) <= to_minutes(trip["start"]))
        if before_trip:
            state["events"][untimed[0]]["after"] = goal.get("before")
            trip["after"] = untimed[0]
        if len(created) == 1 and untimed and (not in_window or before_trip):
            ref = untimed[0]
            set_start(state, ref, window[0], turn)
            if state["events"][ref]["how_long"] is None:
                # "I relaxed until 9:30" fills the window only up to 9:30 (live test 3 December: 70 minutes
                # instead of 40, overlapping the bike ride)
                end = to_minutes(state["events"][ref].get("end_known"))
                end = end if end is not None and window[0] < end <= window[1] else window[1]
                record(state, ref, "how_long", end - window[0], turn)
            state["events"][ref]["approximate"] = True
            state["events"][ref]["time_words"] = f"between {to_clock(window[0])} and {to_clock(window[1])}"
        elif created:
            # Several activities, or explicit times: the person is telling the story, not just
            # answering the window question. The timeline is recomputed from what they said,
            # and the window is not asked again (they chose to continue).
            if goal["kind"] == "gap":
                state["skipped_gaps"].append(window)
        elif reading["intent"] == "nothing" or re.search(
                r"\b(nothing|not much|no(thing)? special|relax(ed|ing)?|rest(ed|ing)?|chill(ed|ing)?)\b", text, re.I):
            # "I relaxed at home until 9:30, then cycled": the free time ends where an activity in
            # the window starts
            starts = [interval(e)[0] for e in state["events"].values()
                      if e["start"] and window[0] < interval(e)[0] < window[1]]
            idle = [window[0], min(starts)] if starts else window
            state["idle"].append(idle)
            if idle != window:
                state["skipped_gaps"].append(window)
        elif reading["intent"] != "question":
            state["skipped_gaps"].append(window)

    # Someone was mentioned but the LLM could not tell who: ask once
    if state["agenda"].get("unclear_person") and goal.get("kind") == "clarify_person":
        state["agenda"].pop("unclear_person")

    # The wake-up question: a bare time answers it, also when more of the morning follows
    # ("At 9. Then I relaxed in bed from 9:30 to 9:45": the relaxing was saved and waking up was lost)
    # Also in the greeting turn: "Hi, I'm Martin. I woke up at 9." (live test 3 December: only the name was kept)
    # (an alarm with its clock is the waking too: "im a baker so my day starts stupid early, alarm at 3:15", live
    # chat 42, read as small talk)
    woke = WAKE.search(text) or re.search(r"\balarm\b[^.,;!?\d]{0,20}?\b(?:at|for|around|about)\s+(?=\d)", text, re.I)
    if (goal.get("kind") == "wake" or (goal.get("kind") == "greet" and woke)) \
            and not any(WAKE.search(state["events"][r]["event_label"]) for r in created) \
            and not any(state["events"][r]["start"] for r in state["events"]
                        if WAKE.search(state["events"][r]["event_label"])):
        clock = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", text[woke.start():] if woke else text, re.I)
        # (or said before it in its sentence: "At 6:50, our son Luca climbed into our bed and woke me and Mehmet up",
        # live test as Sofia, 9 December: asked again)
        if woke and not clock:
            sentence = re.split(r"[.;!?](?:\s|$)", text[:woke.start()])[-1]
            clock = re.search(r"\b(?:at|around|about)\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b"
                              r"(?!\s*(?:min|minutes?|hours?|hrs?)\b)", sentence, re.I)
        said = f"{int(clock.group(1)):02d}:{int(clock.group(2) or 0):02d}" if clock and int(clock.group(1)) < 24 else None
        if said and any(state["events"][r]["start"] == said for r in created):
            clock = None                      # that time belongs to the activity told, not to waking up
        if clock and int(clock.group(1)) < 24:
            hour = int(clock.group(1)) + (12 if (clock.group(3) or "").lower() == "pm" and int(clock.group(1)) < 12 else 0)
            activity = {"label": "waking up", "refer_as": "waking up", "type": "personal_care",
                        "importance": "minor", "description": "woke up"}
            ref = new_event(state, activity, turn, text)
            record(state, ref, "start", f"{hour:02d}:{int(clock.group(2) or 0):02d}", turn)
            # (what was told after it follows it: "got up at 4:30, loaded the van ..., drove to the square at 5:15",
            # live chat 11: the loading had nothing before it and came last)
            woke_at = to_minutes(state["events"][ref]["start"])
            for r in created:
                start = to_minutes(state["events"][r]["start"])
                if state["events"][r]["after"] is None and (start is None or start >= woke_at):
                    state["events"][r]["after"] = ref
            created.append(ref)
    # (a waking up made from the message but left without its time, the answer opening with it: "about 6:30, I had a
    # wedding to shoot today so I got up early", the 6:30 was lost, live chat 34)
    # (also after a word or two: "late lol, like 11. had a gig last nite so i slept in", live chat 46)
    opening = re.match(r"\W*(?:at\s+|about\s+|around\s+|roughly\s+|~\s*)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b",
                       text, re.I) \
        or re.match(r"\W*(?:[a-z]+\W+){1,3}?(?:at|about|around|roughly|like|~)\s*(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?"
                    r"\b(?!\s*(?:min|minutes?|hours?|hrs?|h\b))", text, re.I)
    bare = [r for r in created if WAKE.search(state["events"][r]["event_label"]) and not state["events"][r]["start"]]
    if goal.get("kind") == "wake" and opening and len(bare) == 1 and int(opening.group(1)) < 24:
        hour = int(opening.group(1)) + (12 if (opening.group(3) or "").lower() == "pm" and int(opening.group(1)) < 12
                                        else 0)
        record(state, bare[0], "start", f"{hour:02d}:{int(opening.group(2) or 0):02d}", turn)

    # Each step can unlock the other: "breakfast until 10:15 and then studied until 1" -> breakfast starts after the
    # relaxing (settle), its end gives 30 minutes (close), so studying starts at 10:15 (settle) and lasts until 13:00
    # (close). Live test 3 December: one pass left studying without a start and Leolani asked for it.
    # "Relaxing was before preparing lunch", "I first relaxed for 30 minutes and then ... lunch at 13:00"
    same_thing(state, text, turn)
    drink_with_meal(state, turn)
    created[:] = [ref for ref in created if ref in state["events"]]
    order_told(state, text, turn)
    follow_moved_end(state, turn)
    first_then(state, created, text, turn)
    for _ in range(3):
        before = json.dumps(state["events"], sort_keys=True, default=str)
        settle_transitions(state, turn)
        close_known_ends(state, turn)
        back_from_next(state, turn)
        fill_between(state, turn)
        if json.dumps(state["events"], sort_keys=True, default=str) == before:
            break
    # (a trip told with 'until' at its place is a stay there, see below)
    for ref in created:
        trip = state["events"][ref]
        if trip["event_type"] == "travel" and trip["where"] and not re.search(r"\bhome\b", trip["where"][0], re.I) \
                and re.search(rf"\b{re.escape(trip['where'][0])}\b(?:[^.;!?]|\.(?=\d))*?\b(?:until|till|til)\b",
                              text, re.I):
            trip["stay"] = True
    # The place of an activity right after a trip to somewhere is that place ('biking to Uni' -> class at Uni)
    for ref, event in state["events"].items():
        before = state["events"].get(event["after"]) if event["after"] else None
        # (not when they went somewhere for it: "went grocery shopping" after getting home is not at home)
        # (and only after a trip TO somewhere: "a short walk around the block" put the call and the emails after it
        # 'at canteen', live chat 4, night 3 December)
        if not event["where"] and event["event_type"] != "travel" and before and before["event_type"] == "travel" \
                and not moved_to(event) and goes_somewhere(before):
            home = re.search(r"\bhome\b", before["event_label"] + " " + " ".join(before["where"]), re.I)
            # (a stay there until a time is no way there: "We go to the park with bikes until 17.00. After I cook
            # dinner" is not cooking at the park, live chat 37)
            if before.get("stay"):
                continue
            if home or before["where"]:
                record(state, ref, "where", ["home"] if home else list(before["where"]), turn)
    # one person said twice, by two readings joined: 'my sister in Bergen' and 'my sister' (live chat 33)
    for event in state["events"].values():
        names = [person_name(p).strip().lower() for p in event["with_whom"]]
        if len(names) > 1:
            event["with_whom"] = [p for i, p in enumerate(event["with_whom"]) if not any(
                j != i and names[i] and names[i] != other and re.search(rf"(?:^|\s){re.escape(names[i])}(?:\s|$)", other)
                for j, other in enumerate(names))]
    # two told after the same one, the later one's start worked out from it, now both start then: the one told first
    # comes first ("after my run I showered and cooked", the shower later given 15 minutes straight after the run,
    # live chat 50: the cooking stayed at 16:15)
    for ref, event in state["events"].items():
        span = interval(event)
        if not span or not event["how_long"] or not event.get("after"):
            continue
        for other_ref, other in state["events"].items():
            if other_ref != ref and other.get("after") == event["after"] \
                    and other.get("start_inferred") == event["after"] and interval(other) \
                    and interval(other)[0] == span[0] and event["human_turn"] and other["human_turn"] \
                    and event["human_turn"][0]["turn_id"] == other["human_turn"][0]["turn_id"] \
                    and event_number(ref) < event_number(other_ref):
                other["after"] = ref
                set_start(state, other_ref, span[1] % (24 * 60), turn)
                other["start_inferred"], other["approximate"] = ref, True
    # "..., not Mehmet's mother": that person off the activity talked about
    not_person(state, text, turn)
    queue = state["agenda"]["queue"]
    queue.extend(ref for ref in created if ref not in queue)
    return created


def event_named(state, word):
    """The one event a single word names ('shower' -> the shower), or None when it names none or several."""
    word = word.lower()
    if len(word) < 4:
        return None
    found = [r for r, e in state["events"].items()
             if word in words(e["event_label"] + " " + (e.get("refer_as") or ""))]
    return found[0] if len(found) == 1 else None


def told_before(state, a, b):
    """True when event a is known to come before event b: b follows a through 'after', or a starts earlier."""
    events, seen, ref = state["events"], set(), b
    while ref in events and ref not in seen:
        seen.add(ref)
        ref = events[ref].get("after")
        if ref == a:
            return True
    starts = [to_minutes(events[r].get("start")) for r in (a, b)]
    return None not in starts and starts[0] < starts[1]


def event_number(ref):
    """'event12' -> 12: the order events were told in."""
    number = re.search(r"\d+", ref)
    return int(number.group(0)) if number else 0


SAME_PLACE_THING = re.compile(r"\b(?:the\s+|my\s+|our\s+)?([a-z]+(?:\s+[a-z]+)?)\s+(?:was|were)\s+(?:at|in)\s+(?:the\s+)?"
                              r"([A-Za-z][\w']*(?:\s+[A-Za-z][\w']*){0,3}?)\s*,?\s*(?:that'?s|it'?s|that is|it is|"
                              r"so)\s+(?:all\s+)?the\s+same(?:\s+thing|\s+one|\s+place)?\b", re.I)
SAME_PART = re.compile(r"\b(?:the\s+|my\s+)?([a-z]+(?:\s+[a-z]+)?)\s+(?:was|were|is|are)\s+(?:just\s+|all\s+)?(?:a\s+)?"
                       r"part\s+of\s+(?:the\s+|my\s+|that\s+)?([a-z][a-z\- ]{1,30}?)\s*(?=[,.;!?]|$)", re.I)
SAME_TWO = re.compile(r"\b(?:the\s+|my\s+)?([a-z]+(?:\s+[a-z]+)?)\s+and\s+(?:the\s+|my\s+)?([a-z]+(?:\s+[a-z]+)?)\s+"
                      r"(?:are|were|is|was)\s+(?:the\s+same|one\s+and\s+the\s+same)(?:\s+thing|\s+one)?\b", re.I)


def same_thing(state, text, turn):
    """'the drinks were at De Kroeg, that's the same thing' (live chat 16): the drinks told first and the bar visit told
    later were saved as two activities, and nothing could join them. Two saved activities said to be the same are one:
    the one named is kept, with the place, company and times of the other, which is taken out."""
    pairs = []
    for match in SAME_PLACE_THING.finditer(text):
        named = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
        place = re.sub(r"^(the|a)\s+", "", match.group(2).strip().lower())
        there = [r for r in chronological(state) if r not in named and any(
            place == re.sub(r"^(the|a)\s+", "", p.lower()) for p in state["events"][r]["where"])]
        if len(named) == 1 and len(there) == 1:
            pairs.append((named[0], there[0]))
    for match in SAME_TWO.finditer(text):
        first = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
        second = [r for r in chronological(state) if names_event(match.group(2), state["events"][r])]
        if len(first) == 1 and len(second) == 1 and first != second:
            pairs.append((first[0], second[0]))
    # ("the emails were part of the work log-in, same thing", live chat 26: what is part of another is in it)
    parts = []
    for match in SAME_PART.finditer(text):
        first = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
        # (the one most of whose words are named: 'work log-in' is 'logging into work', not 'working')
        said = [w for w in words(match.group(2)) if len(w) > 2 and w not in STOPWORDS]
        score = {r: sum(any(v.startswith(w) for v in words(state["events"][r]["event_label"])) for w in said)
                 for r in chronological(state) if r not in first}
        best = max(score.values(), default=0)
        second = [r for r, s in score.items() if s == best and best > 0]
        if len(first) == 1 and len(second) == 1:
            pairs.append((second[0], first[0]))
            parts.append(first[0])
    for keep, gone in pairs:
        if keep not in state["events"] or gone not in state["events"]:
            continue
        join_events(state, keep, gone, turn, part=gone in parts)


TASK_NOT_PLACE = re.compile(r"\b(?:project|assignment|homework|essay|report|thesis|exam|presentation|task)s?\b", re.I)
ROOM = re.compile(r"\b(?:room|hall|building|office|lab|library|class\s*room|centre|center|house|caf\w*)\b", re.I)
DRINK_MADE = re.compile(r"^(?:making|made|having|drinking|brewing|getting)\s+(?:a\s+|some\s+|my\s+)?(coffee|tea)$", re.I)


def drink_with_meal(state, turn):
    """'I made coffee and had breakfast': the coffee is part of the breakfast, not an activity of its own (Martín's
    spoken test, 8 December: 'making coffee (time unknown)' next to the breakfast at 8:15)."""
    for ref, event in list(state["events"].items()):
        drink = DRINK_MADE.match(event["event_label"])
        meal = [r for r, e in state["events"].items() if e.get("after") == ref and e["event_type"] == "meal"
                and e["human_turn"] and event["human_turn"]
                and e["human_turn"][0]["turn_id"] == event["human_turn"][0]["turn_id"]]
        if drink and event["start"] is None and not event["how_long"] and len(meal) == 1:
            join_events(state, meal[0], ref, turn)
            state["events"][meal[0]]["what"] = list(dict.fromkeys(state["events"][meal[0]]["what"]
                                                                  + [drink.group(1).lower()]))


def join_events(state, keep, gone, turn, part=False):
    """Two saved activities that are one: `keep` stays, with the place, company and times of `gone`, which is taken
    out (its references move to `keep`). With `part`, `gone` was a part of `keep` and is named in its 'what'."""
    kept, other = state["events"][keep], state["events"].pop(gone)
    if part:
        kept["what"] = list(dict.fromkeys(kept["what"] + [other["event_label"]]))
    kept["where"] = list(dict.fromkeys(other["where"] + [p for p in kept["where"] if p not in other["where"]]))
    kept["with_whom"] = list(dict.fromkeys(kept["with_whom"] + other["with_whom"]))
    # (a bare 'her'/'him' next to a named person is that person)
    if any(p.lower() not in ("her", "him", "she", "he") for p in kept["with_whom"]):
        kept["with_whom"] = [p for p in kept["with_whom"] if p.lower() not in ("her", "him", "she", "he")]
    kept["what"] = list(dict.fromkeys(kept["what"] + other["what"]))
    for key in ("where", "with_whom"):
        if kept[key]:
            kept["status"][key] = "known"
    if kept["start"] is None and other["start"] is not None:
        kept.update(start=other["start"], approximate=other["approximate"], time_words=other["time_words"],
                    start_inferred=other.get("start_inferred"))
        kept["status"]["start"] = "known"
    if kept.get("end_known") is None and other.get("end_known") is not None:
        kept["end_known"] = other["end_known"]
    if kept["how_long"] is None and other["how_long"] is not None:
        kept["how_long"] = other["how_long"]
    if other.get("after") and other["after"] != keep:
        # (the one placed in the story keeps its place: the bar visit came after the walk there)
        for event in state["events"].values():
            if event is not kept and event.get("after") == keep:
                event["after"] = kept.get("after")
        kept["after"] = other["after"]
    for event in state["events"].values():
        if event.get("after") == gone:
            event["after"] = keep if event is not kept else other.get("after")
        if event.get("start_inferred") == gone:
            event["start_inferred"] = keep
    kept["human_turn"] = kept.get("human_turn", []) + other.get("human_turn", [])
    for person in state["people"].values():
        for mention in person.get("mentions", []):
            if mention.get("event_id") == gone:
                mention["event_id"] = keep
    for change in state["changes"]:
        if change.get("event_id") == gone:
            change["event_id"] = keep
    agenda = state["agenda"]
    agenda["queue"] = [r for r in agenda["queue"] if r != gone]
    if agenda.get("focus") == gone:
        agenda["focus"] = keep
    if (agenda.get("goal") or {}).get("event_id") == gone:
        agenda["goal"] = None
    state["changes"].append({"event_id": keep, "field": "merged", "old": gone, "new": keep, "kind": "merge",
                             "turn_id": turn})


HOME_TRIP = re.compile(r"\b(went|go|got|came|come|cycled|biked|walked|drove|rode|headed|ran|"
                       # ("took a taxi home", live chat 40)
                       r"took\s+(?:a|an|the)\s+(?:taxi|cab|uber|bus|train|tram|metro|night\s+bus)|"
                       # ("I am back home at 5", live chat 49)
                       r"(?:am|was|were|i'm|we're)(?=\s+back\s+home\b|\s+home\s+(?:at|by|around|about)\s+\d))"
                       r"\s+(back\s+)?home\b",
                       re.I)


WAKE_SAID = re.compile(r"\b(?:woke|wake|waking|awake|alarm|got\s+up|get\s+up|getting\s+up|up\s+(?:at|around|about|by|"
                       r"early|late|before|after|since))\b", re.I)


def mentioned_at(activity, text):
    """Where in the message the activity is mentioned (first word of its label or description)."""
    lowered = text.lower()
    # (a place found for it in this very message: the second of one name, see apply_reading)
    if activity.get("spot") and activity["spot"][1] == text:
        return activity["spot"][0]
    # (waking up is told in many ways: "up at 6:15 as always" gave the 6:15 to the porridge told after it, live chat 23)
    if WAKE.search(activity.get("label") or ""):
        # (the one said with its clock: "baby woke us up like 4 times. officially up at 6:30", live chat 41)
        told = list(WAKE_SAID.finditer(text))
        timed = [m for m in told if re.match(r"[^.;!?\d]{0,12}\d{1,2}(?:[:.]\d\d)?\s*(?:am|pm)?\b(?!\s*(?:times|x)\b)",
                                             text[m.end():], re.I)]
        said = (timed or told or [None])[0]
        if said:
            return said.start()
    # (a meal named only as when something else was, "After dinner I did the dishes", is told where it was eaten: "we
    # ate the three of us at 18:00", live chat 47: the 18:00 was taken from the dinner)
    if activity.get("type") == "meal" and MAIN_MEAL.match(activity.get("label") or ""):
        named = [m for m in re.finditer(rf"\b{re.escape(activity['label'].strip().lower())}\b", lowered)]
        ate = re.search(r"\b(?:ate|eaten|we\s+eat|i\s+eat)\b", lowered)
        if named and ate and ate.start() < named[0].start() and all(
                re.search(r"\b(?:after|before|since|till|until|during)\s+(?:the\s+|my\s+|our\s+)?$", lowered[:m.start()])
                for m in named):
            return ate.start()
    # A label of several words said as it is is told there: "I biked to the basketball court, and I had basketball
    # training from 20:00 to 21:30" placed 'basketball training' at the 'basketball' of the court, gave it 19:30 and
    # kept it apart from Qwen's 'training' at 20:00 (live test 7 December: the training saved twice)
    for source in (activity.get("told_as"), activity["label"]):
        phrase = " ".join(words(source or ""))
        if len(phrase.split()) >= 2:
            said = told_match(phrase, lowered)
            if said:
                return said.start()
    # The label first: a description word ('at the office') may come from another part of the message, and in
    # "I got to the office at 8:45, had a team meeting ..., had a coffee with Pieter" every activity was placed at
    # 'office' (live chat 4, night 3 December). Label words also match by their stem ('answering' -> 'answered').
    # (not the company in the description: the known coffee "with my colleague Pieter" was placed at 'Pieter' of
    # "lunch with Pieter and Sara", and lunch lost Pieter, live chat 4)
    for is_label, source in ((True, activity.get("told_as") or activity["label"]), (True, activity["label"]),
                             (False, re.split(r"\bwith\b", activity["description"], flags=re.I)[0])):
        found = [(w, m.start()) for w in words(source) if len(w) > 2 and w not in STOPWORDS and w not in GENERIC_WORDS
                 # ('napping' / 'napped', 'studying' / 'studied': -ing words by their first 4 letters, live chat 6)
                 # ('breakfast' whole: not the 'break' of "a break for coffee", live chat 16)
                 for form in [(w[:4] if w.endswith("ing") else w[:5]) if is_label and len(w) >= 6
                              and w != "breakfast" else w]
                 + ([PAST_FORMS[w]] if w in PAST_FORMS else [])
                 # ('biking' told as 'biked', not at the 'baker' of "night shift baker here", live chat 17)
                 + ([w[:-3] + "e"] if is_label and w.endswith("ing") and len(w) >= 6
                    and w[-4] not in "aeiou" and w[-5] in "aeiou" and w[-4] != w[-5] else [])
                 # ('napping' told as "a nap of 45 min", live chat 22)
                 + ([undouble(w[:-3])] if is_label and w.endswith("ing") and len(w) >= 6
                    and undouble(w[:-3]) != w[:-3] else [])
                 for m in [told_match(form, lowered)] if m]
        # (the verb of the label when it is there: 'putting the kids to bed' is at 'put them to bed', not at the
        # 'kids' of "gave the kids a bath" told before it, live chat 5)
        head = words(source)[0] if is_label and words(source) else ""
        # (also a past verb: 'drove to a farm' is at "drove", not at the 'farmer' told before it, live chat 20)
        # (not a light one: 'had a chat', chat 14)
        past = head in PAST_FORMS.values() and head not in ("had", "made", "took", "got", "went", "put", "left", "did",
                                                            "gave", "saw", "met", "spent", "sat", "cook", "breakfast")
        # (also a regular past: 'changed baby' is at "changed her", not at the 'baby' of "baby woke us up", live
        # chat 41)
        past = past or (bool(re.fullmatch(r"[a-z]{3,}ed", head)) and head not in ("bed", "shed", "need", "used"))
        if (head.endswith("ing") or past) and any(w == head for w, _ in found):
            return min(p for w, p in found if w == head)
        if found:
            return min(p for _, p in found)
    return len(text)


def told_match(form, lowered):
    """The first place a word is told, not one where it only says when something else was: "Backed up all the cards
    before bed, took like half an hour, so bed around 12:30" tells the bed at its second 'bed' (live chat 34: the half
    hour went to the bed)."""
    # (a short word whole: 'bed' is not the 'bedtime' of "bath and bedtime routine ... then bed", live chat 41)
    found = list(re.finditer(r"\b" + re.escape(form) + (r"(?:s|es|d|ed|[a-z]ed|ing|[a-z]ing|er|[a-z]er)?\b"
                                                        if len(form) <= 3 else ""), lowered))
    told = [m for m in found if not re.search(r"\b(?:before|after|until|till)\s+$", lowered[:m.start()])]
    return (told or found or [None])[0]


# (nor a form of 'to be': the dentist "was at the dentist" was placed at "lunch was at 1" and took Sanne and Bas from
# the lunch, live chat 21)
GENERIC_WORDS = {"having", "doing", "going", "getting", "taking", "making", "some", "with", "for", "the", "time",
                 "was", "were", "are", "been", "being",
                 # (time words more often than a label's: 'lazed around' was placed at "got home around 3", live
                 # chat 39)
                 "around", "about"}
# 'waking up' is told as 'woke up' (live chat 5: 9:30 went to the walk told after it)
PAST_FORMS = {"waking": "woke", "hanging": "hung", "eating": "ate", "running": "ran", "swimming": "swam", "driving": "drove",
              "riding": "rode", "writing": "wrote", "sleeping": "slept", "buying": "bought", "bringing": "brought",
              "spending": "spent", "feeding": "fed", "seeing": "saw", "meeting": "met", "sitting": "sat",
              "taking": "took", "making": "made", "going": "went", "getting": "got", "teaching": "taught",
              "catching": "caught", "leaving": "left", "breakfast": "breakfast", "staying": "stayed",
              "playing": "played", "helping": "helped", "cleaning": "cleaned", "shopping": "shopped",
              "putting": "put", "giving": "gave", "cooking": "cook", "having": "had", "calling": "called",
              # (live chat 11: "I sold vegetables" was not 'selling vegetables')
              "selling": "sold", "telling": "told", "paying": "paid", "sending": "sent", "building": "built",
              "drinking": "drank", "singing": "sang", "flying": "flew", "standing": "stood", "holding": "held",
              "keeping": "kept", "wearing": "wore", "winning": "won", "losing": "lost", "throwing": "threw",
              "fighting": "fought", "thinking": "thought", "hearing": "heard", "feeling": "felt",
              "beginning": "began", "forgetting": "forgot", "hiding": "hid", "shaking": "shook",
              "lying": "lay", "sweeping": "swept", "hanging": "hung", "digging": "dug", "setting": "set",
              "shooting": "shot", "teaching": "taught", "selling": "sold", "telling": "told", "fighting": "fought"}


# (also "lay on the bed until I started cooking", live chat 20)
UNTIL_EVENT = re.compile(r"\b(?:until|till|til|up to|right up to)\s+(?:(?:I|we)\s+(?:started|began|went\s+to|"
                         # ("I read until I had to leave for the bus", live chat 23)
                         r"(?:had\s+to\s+)?(?:leave|left|go|went|head|headed)\s+(?:out\s+)?for|had|did)\s+"
                         # ("from 20.30 until I sleep", live chat 37)
                         r"|(?:I|we)\s+(?=sleep|slept|nap))?"
                         r"(?:the\s+|my\s+|our\s+|that\s+)?([a-z]+)", re.I)


def until_known(state, reading, text):
    """'until the coffee basically', asked how long the emails took (live chat 4, night 3 December): the end is
    the start of a known activity. Only for the activity asked about, and only when the message names no new
    activity before the 'until'."""
    # A new activity too: "then I just sat by the window with some tea until the nap" ends where the known nap
    # starts (live chat 12: left open at 17:25 before the 18:00 nap)
    # (where its own words are told, when Qwen's description is a piece of the message: 'office work' is "worked on
    # the website redesign till lunch", not the "went to the office," before it, live chat 21)
    def told_at(a):
        own = text.lower().find((a.get("description") or "").strip().lower()) if len(a.get("description") or "") > 8             else -1
        return own if own >= 0 else mentioned_at(a, text)
    # ("right after breakfast, until I went to bed": the known bedtime, not a second one Qwen made, live chat 33)
    bedtime = any(END_OF_DAY.search(e["event_label"]) and e["start"] for e in state["events"].values())
    for match in UNTIL_EVENT.finditer(text):
        # (any known activity it ends at, told again only as that end: 'took a nap' for "lazed around on my phone
        # till the nap", the nap known at 16:00, live chat 39)
        known = [e for e in state["events"].values() if e["start"] and len(match.group(1)) > 2
                 and names_event(match.group(1), e)]
        if known:
            reading["new_activities"] = [a for a in reading["new_activities"] if not (
                (any(same_activity(a["label"], e["event_label"]) for e in known)
                 or root(match.group(1)) in {root(w) for w in words(a["label"])})
                and match.start() <= mentioned_at(a, text) <= match.end()
                and not (a.get("start") and clock_said(a["start"], text)))]
        if bedtime and END_OF_DAY.search(match.group(0)):
            reading["new_activities"] = [a for a in reading["new_activities"] if not (
                END_OF_DAY.search(a["label"]) and match.start() <= mentioned_at(a, text) <= match.end()
                and not (a.get("start") and clock_said(a["start"], text)))]
    goal = state["agenda"].get("goal") or {}
    for match in UNTIL_EVENT.finditer(text):
        told = [a for a in reading["new_activities"] if 0 <= match.start() - told_at(a) <= 60
                and not CLAUSE_CUT.search(text[told_at(a):match.start()].replace(" and ", " "))]
        # (or a known one told again there without a time: "and then I read until I had to leave for the bus", the
        # reading known from the answer before, live chat 23)
        if not told and not reading["new_activities"]:
            clause = re.split(r"[,.;!?]|\bthen\b|\band\b", text[:match.start()])[-1]
            named = [r for r in chronological(state) if not state["events"][r]["how_long"]
                     and not state["events"][r].get("end_known") and any(
                         names_event(w, state["events"][r]) for w in words(clause) if len(w) > 2
                         and w not in STOPWORDS and w not in LIGHT_VERBS and w not in ("i", "we"))]
            # (nothing named before it in an answer about an activity: that one, "right after breakfast, until I
            # went to bed", asked when the reading of the paper was, live chat 33)
            focus = goal.get("event_id")
            if not named and not clause.strip() and goal.get("kind") == "fields" and focus in state["events"] \
                    and not state["events"][focus]["how_long"] and not state["events"][focus].get("end_known"):
                named = [focus]
            target = next((e for e in state["events"].values() if e["start"] and len(match.group(1)) > 2
                           and names_event(match.group(1), e)), None)
            if len(named) == 1 and target and not any(u["event_id"] == named[0] and (u["end"] or u["duration"])
                                                      for u in reading["updates"]):
                update = next((u for u in reading["updates"] if u["event_id"] == named[0]), None)
                if update is None:
                    update = blank_update(named[0])
                    reading["updates"].append(update)
                update.update(end=target["start"], time_words=match.group(0))
                # (told again here, after 'then': it goes on right after what came before it, see chainable)
                now = state["turns"][-1] if state["turns"] else None
                if now and now.get("speaker") != "agent" and all(
                        t["turn_id"] != now["turn_id"] for t in state["events"][named[0]]["human_turn"]):
                    state["events"][named[0]]["human_turn"].append({"turn_id": now["turn_id"],
                                                                    "utterance": now["utterance"]})
            continue
        if not told:
            continue
        activity = max(told, key=told_at)
        target = next((e for e in state["events"].values() if e["start"] and len(match.group(1)) > 2
                       and names_event(match.group(1), e)), None)
        # (or one told later in the same message with its clock: "worked on the website redesign till lunch. lunch
        # was at 1 with Sanne", live chat 21)
        # (or "until I left": the trip known to start then, "then I shot the party until I left" before the drive home
        # at 22:00, live chat 29)
        if re.match(r"\S+\s+(?:I|we)\s+(?:left|had\s+to\s+leave|headed\s+(?:out|off|home|back))\b(?!\s+for)",
                    text[match.start():], re.I):
            trips = sorted((e for e in state["events"].values() if e["event_type"] == "travel" and e["start"]
                            and (not activity["start"] or to_minutes(e["start"]) > to_minutes(activity["start"]))),
                           key=lambda e: to_minutes(e["start"]))
            # (only a leaving after everything else known: not the morning drive when the way home is not told yet)
            latest = max([to_minutes(e["start"]) for e in state["events"].values()
                          if e["start"] and e["event_type"] != "travel"] or [0])
            target = trips[-1] if trips and to_minutes(trips[-1]["start"]) > latest else target
        target = target or next(({"start": b["start"]} for b in reading["new_activities"]
                                 if b is not activity and b["start"] and len(match.group(1)) > 2
                                 and mentioned_at(b, text) <= match.start() + 1 + len(match.group(0))
                                 and root(match.group(1)) in {root(w) for w in words(b["label"])}), None)
        if target and not (activity["end"] or activity["duration"]) and \
                (not activity["start"] or to_minutes(activity["start"]) < to_minutes(target["start"])):
            activity["end"], activity["time_words"] = target["start"], activity["time_words"] or match.group(0)
    focus = (state["agenda"].get("goal") or {}).get("event_id")
    event = state["events"].get(focus)
    if event is None or event["how_long"] or event.get("end_known"):
        return
    for match in UNTIL_EVENT.finditer(text):
        stem = match.group(1).lower()[:5]
        if len(stem) < 4 or any(mentioned_at(a, text) < match.start() for a in reading["new_activities"]):
            continue
        target = next((e for ref, e in state["events"].items() if ref != focus and e["start"]
                       # ('call' and 'calling': by the first 4 letters)
                       and any(w[:4] == stem[:4] for w in words(e["event_label"] + " " + e["refer_as"])
                               if len(w) > 3)), None)
        if target is None:
            continue
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = {"event_id": focus, "correction": False, "start": None, "end": None, "duration": None,
                      "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                      "with_whom": [], "alone": False}
            reading["updates"].append(update)
        if not (update["end"] or update["duration"]):
            update["end"], update["time_words"] = target["start"], match.group(0)
            if reading["intent"] in ("small_talk", "dont_know", "nothing"):
                reading["intent"] = "answer"
        return


def misplaced_duration(state, reading, text):
    """'about 45 minutes' answered to a question about the cooking (19:30) meant the dinner at 20:00 (live chat 4,
    night 3 December): the cooking ran into the dinner. A duration that makes the activity run well into the next
    one, whose time was said and whose length is not known yet, is the next one's."""
    focus = (state["agenda"].get("goal") or {}).get("event_id")
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None or not update["duration"] or update["start"] or update["end"] or reading["new_activities"]:
        return
    span = interval(state["events"][focus])
    order = chronological(state)
    following = order[order.index(focus) + 1] if focus in order and order.index(focus) + 1 < len(order) else None
    if not span or following is None:
        return
    nxt = state["events"][following]
    nxt_span = interval(nxt)
    if not nxt_span or nxt["how_long"] or nxt.get("start_inferred") or nxt.get("end_known"):
        return
    # (not a part of it that starts with it: the walk to the bakery in the lunch break, live chat 7)
    if nxt_span[0] <= span[0]:
        return
    if span[0] + update["duration"] > nxt_span[0] + 10:
        reading["updates"].append({"event_id": following, "correction": False, "start": None, "end": None,
                                   "duration": update["duration"], "time_words": update["time_words"],
                                   "approximate": update["approximate"], "where": [], "what": [], "with_what": [],
                                   "with_whom": [], "alone": False})
        update["duration"], update["time_words"] = None, None


def same_words_told(first, second, text):
    """Two activities of one reading named in the same few words of one clause are one activity told once."""
    p, q = sorted((mentioned_at(first, text), mentioned_at(second, text)))
    if q >= len(text) or q - p > 25 or CLAUSE_CUT.search(text[p:q]):
        return False
    # (two activities in order: "went to bed around 11:30 after reading a bit", live chat 6)
    # (nor "wrote reports until the evening handover", live chat 10)
    if re.search(r"\b(after|before|while|until|till)\b", text[p:q], re.I):
        return False
    # (nor a place and what was done there: "went to the library where I wrote my essay", live chat 13)
    if re.search(r"\bwhere\s+(I|we|he|she|they)\b", text[p:q], re.I):
        return False
    # (nor two doings told each by its own verb, without a comma: "brushed teeth got dressed n ate cereal", live
    # chat 48)
    verb = r"(?:[a-z]{3,}ed|got|went|had|made|took|ate|did|ran|swam|drove|rode|wrote|read|put|sat)\b"
    if re.match(verb, text[p:], re.I) and re.match(verb, text[q:], re.I) \
            and text[p:].split()[0].lower() != text[q:].split()[0].lower():
        return False
    # (nor the cooking and the eating: "while I was cooking so we ate together", live chat 13)
    if bool(COOKING.search(first["label"])) != bool(COOKING.search(second["label"])) \
            or re.search(r"\bso\s+(I|we)\b", text[p:q], re.I):
        return False
    # (not a meal and something else: "pizza at the cinema"; not a ride and the class it was for: "biked to Uni
    # because I had class at 10" -- the same type, or one of them named by a bare verb: 'took to the park')
    if (first["type"] == "meal") != (second["type"] == "meal"):
        return False
    bare = re.compile(r"^(took|take|taking|had|have|having|did|do|doing|made|make|making|went|go|going|got|get|"
                      r"getting)\s+(to|the|a|an|my|it|them|him|her|some)\b", re.I)
    return first["type"] == second["type"] or bool(bare.match(first["label"]) or bare.match(second["label"]))


KINDS = (re.compile(r"\b(nap\w*|doz\w*|crash\w*|slept|sleep(?!over)\w*|kip)\b", re.I),
         # (a call, not anything on the phone: 'scrolling on phone' is no call)
         re.compile(r"\b(call\w*|facetim\w*|video ?chat\w*|skyp\w*|phon(?:ed|ing)|(?:talk|chat|spok|speak)\w*\s+"
                    r"(?:on|over)\s+the\s+phone)\b", re.I))


def same_kind_told(first, second, text):
    """Two activities of one reading of the same kind -- a nap, a call -- with no 'then', 'after' or 'again' between
    where they are told, and not with other people, are one activity told twice (bedtime is not a nap)."""
    if END_OF_DAY.search(first["label"]) or END_OF_DAY.search(second["label"]):
        return False
    if not any(kind.search(first["label"]) and kind.search(second["label"]) for kind in KINDS):
        return False
    # (by the last word: 'mum' is 'my mum')
    names = lambda a: {words(person_name(p))[-1] for p in a["with_whom"] if words(person_name(p))}  # noqa: E731
    if names(first) and names(second) and not names(first) & names(second):
        return False
    p, q = sorted((mentioned_at(first, text), mentioned_at(second, text)))
    if q >= len(text):
        return True
    return not re.search(r"\b(then|after\w*|later|again|before|second|another)\b|[.;!?]", text[p:q], re.I)


ARRIVAL = re.compile(r"^(arriv\w*|get+ing to|got to|reach\w*)\b", re.I)
# (also "I was home at 7", live chat 15)
ARRIVED_AT = re.compile(r"\b(?:got|get|came|arrived?|reached|(?:were|was|am|are|is|i'm|we're)(?=\s+(?:back\s+)?home\s+(?:by|at|around|about))"
                        # ("my daughter drove me home, we were back by 6", live chat 23)
                        r"|(?:were|was)(?=\s+back\s+(?:by|at|around|about)))\s+(?:there|home|back|in)\b"
                        # ("got home like 6.15", live chat 21)
                        # (also without a word before the clock: "got home 5:20", live chat 48)
                        r"(?:[^,.;]{0,20}?\b(?:at|around|about|by|like)\s+|\s+(?=\d{1,2}[:.]\d{2}))"
                        r"(?:about\s+|around\s+|like\s+)?(\d{1,2})(?:[:.](\d{2}))?\b", re.I)


# ("drove home. home around 16:30.": the arrival told without a verb, live chat 32)
BARE_HOME = re.compile(r"(?:^|(?<=[.;!]\s))(?:back\s+)?home\s+(?:at|around|about|by|like)\s+(?:about\s+|around\s+|like\s+)?"
                       r"(\d{1,2})(?:[:.](\d{2}))?\b", re.I)
# (also 'there' after a trip told in a list: "biked to the bakery, there by 3:45", live chat 42)
BARE_THERE = re.compile(r"(?<=[.;!,]\s)there\s+(?:by|around|about|at)\s+(?:about\s+|around\s+|like\s+)?"
                        r"(\d{1,2})(?:[:.](\d{2}))?\b(?!\s*(?:min|hour|h\b))", re.I)


def arrival_ends_trip(state, reading, text):
    """'I got to the office at 8:45, had a team meeting ...' after 'drove to work at 8:15': Qwen made 'arrive at the
    office' an activity (twice, once without a time), and the drive stayed open (live chat 4, night 3 December).
    Getting somewhere is the end of the trip before it, not an activity of its own."""
    news = reading["new_activities"]
    # ("got back to my place around midnight": read as 12 at night, the same length so the places in the text stay,
    # live chat 34: the way home stayed open)
    told = re.sub(r"\b((?:at|around|about|by)\s+)midnight\b", r"\g<1>12:00   ", text, flags=re.I)
    # "I drove home, got there around 18:00, went to the gym ...": the arrival time is the end of the drive told
    # before it (live chat 4, night 3 December)
    for match in list(ARRIVED_AT.finditer(told)) + list(BARE_HOME.finditer(told)) + list(BARE_THERE.finditer(told)):
        # (or the way home told by the arrival itself: "packed up at 2 and were home by 3", live chat 11)
        # (also 'coming home from shift' typed as work, live chat 33)
        trips = [a for a in news if (a["type"] == "travel" or TRAVEL_LABEL.search(a["label"])
                                     or re.match(r"(?:coming|came|getting|got|going|went)\s+(?:back\s+)?home\b",
                                                 a["label"], re.I))
                 and (mentioned_at(a, text) < match.start()
                      or (re.search(r"\bhome\b", a["label"]) and re.search(r"\bhome\b", match.group(0))
                          and mentioned_at(a, text) < match.end()))]
        # (back home after something done there is the way back, not the trip there: "drove to a stable to check a
        # lame horse, about 40 minutes there, and was back home by 5:15", live chat 20)
        if trips and re.search(r"\bhome\b", match.group(0), re.I) and not re.search(r"\bhome\b", trips[-1]["label"]) \
                and not any(re.search(r"\bhome\b", a["label"]) for a in news if a["type"] == "travel" or
                            TRAVEL_LABEL.search(a["label"])) \
                and re.search(r"\bthere\b", text[mentioned_at(trips[-1], text):match.start()], re.I) \
                and any(a["type"] != "travel" and mentioned_at(trips[-1], text) < mentioned_at(a, text) < match.start()
                        for a in news):
            verb = trips[-1]["label"].split()[0] if trips[-1]["label"].split()[0].endswith("ing") else "going"
            trip = {"label": f"{verb} home", "refer_as": "the way home", "type": "travel", "importance": "minor",
                    # (told where the arrival is: not at the "drove" of the trip there)
                    "told_as": " ".join(w for w in words(match.group(0)) if not w.isdigit()),
                    "description": match.group(0).lower(), "start": None, "end": None, "duration": None,
                    "time_words": match.group(0), "approximate": bool(re.search(r"\b(around|about|by)\b",
                                                                                 match.group(0))),
                    "where": ["home"], "what": [], "with_what": [], "with_whom": [], "alone": False}
            news.append(trip)
            trips = [trip]
        # "I ate it walking home, got home around 1:45": the walk home is a trip of its own, which ends then
        # (live chat 6, 4 December: Qwen left it out and Leolani asked where the kebab was eaten)
        way = re.search(r"\b(walk|driv|drove|cycl|bik|rode|rid)\w*\s+(?:back\s+)?home\b", text[:match.start()], re.I)
        # "got home from the gym at 8:15": the way home from there, not a second gym (live chat 9)
        source = re.search(r"\bhome\s+from\s+(?:the\s+|my\s+|our\s+)?(\w+)", match.group(0), re.I)
        if source:
            for activity in list(news):
                if match.start() <= mentioned_at(activity, text) < match.end() and not AGAIN.search(text) and any(
                        same_activity(activity["label"], e["event_label"]) for e in state["events"].values()):
                    news.remove(activity)
        if not trips and source and not way:
            trip = {"label": "going home", "refer_as": "the way home", "type": "travel", "importance": "minor",
                    "description": match.group(0).lower(), "start": None, "end": None, "duration": None,
                    "time_words": match.group(0), "approximate": bool(re.search(r"\b(around|about)\b", match.group(0))),
                    "where": ["home"], "what": [], "with_what": [], "with_whom": [], "alone": False}
            news.insert(0, trip)
            trips = [trip]
        if not trips and way and re.search(r"\bhome\b", match.group(0), re.I):
            verb = {"drove": "driving", "rode": "riding", "rid": "riding", "driv": "driving", "cycl": "cycling",
                    "bik": "biking", "walk": "walking"}[way.group(1).lower()]
            trip = {"label": f"{verb} home", "refer_as": f"the way home", "type": "travel", "importance": "minor",
                    "description": way.group(0).lower(), "start": None, "end": None, "duration": None,
                    "time_words": match.group(0), "approximate": bool(re.search(r"\b(around|about)\b", match.group(0))),
                    "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False}
            news.append(trip)
            trips = [trip]
        # (Qwen sometimes gives the arrival as the trip's start: "we drove back, got home at 5" -> start 17:00)
        if trips and trips[-1]["start"] and not trips[-1]["end"] and clock_said(trips[-1]["start"], match.group(0)):
            trips[-1]["start"], trips[-1]["duration"] = None, None
        if trips and not (trips[-1]["end"] or trips[-1]["duration"]):
            hour, minute = int(match.group(1)), int(match.group(2) or 0)
            start = to_minutes(trips[-1]["start"])
            last = latest_event(state)
            around = start if start is not None else (interval(state["events"][last]) or [None, None])[1] if last else None
            if re.search(r"\bmidnight\b", text[match.start():match.end() + 3], re.I):
                trips[-1].update(end="00:00", handed_end=True)
            elif hour < 24 and minute < 60:
                trips[-1]["end"] = to_clock(clock_in_context(hour, minute, None, around) % (24 * 60))
    for activity in list(news):
        if not ARRIVAL.search(activity["label"]):
            continue
        index = news.index(activity)
        before = news[index - 1] if index > 0 else None
        known = state["events"].get(latest_event(state)) if index == 0 and latest_event(state) else None
        if before is not None and before["type"] == "travel":
            if activity["start"] and not (before["end"] or before["duration"]):
                before["end"] = activity["start"]
        elif known is not None and (known.get("event_type") == "travel" or TRAVEL_LABEL.search(known["event_label"])):
            ref = latest_event(state)
            if activity["start"] and not known.get("how_long") and not known.get("end_known") \
                    and not any(u["event_id"] == ref for u in reading["updates"]):
                reading["updates"].append({"event_id": ref, "correction": False, "start": None,
                                           "end": activity["start"], "duration": None,
                                           "time_words": activity["time_words"], "approximate": activity["approximate"],
                                           "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False})
        else:
            continue
        # its place is where the next activity happened
        following = news[index + 1] if index + 1 < len(news) else None
        if following is not None and not following["where"]:
            following["where"] = list(activity["where"])
        news.remove(activity)


def exact_clock_said(clock, part):
    """clock_said, but 12:00 is not said by '12:30' ('the report until 12:30' gave the report a start at 12:00,
    'lunch until 13:15' a start at 13:00; live chat 4, night 3 December)."""
    if not clock_said(clock, part):
        return False
    hour, minute = divmod(to_minutes(clock), 60)
    if minute:
        return True
    hours = f"(?:{hour}|{hour % 12 or 12}|0{hour % 12 or 12})"
    # (an hour written with its ':00' is said too: "staff meal 17:00 - 17:30", live chat 31)
    return not re.search(rf"\b{hours}[:.](?!00)\d\d", part) or bool(re.search(rf"\b{hours}\b(?![:.]\d)", part)) \
        or bool(re.search(rf"\b{hours}[:.]00\b", part))


def sleep_span(reading, text):
    """'... and went to bed around 8:15. Slept until 2 pm.' (a night worker): the sleep lost its start, told with the
    going to bed in the sentence before, and the waking up its 14:00, said as the end of the sleep (live chat 33).
    A sleep said to last "until X" begins when they went to bed, and they woke up at X."""
    said = re.search(r"\b(?:slept|sleep|sleeping)\s+(?:in\s+)?(?:until|till|til)\s+(?:about\s+|around\s+)?"
                     r"(\d{1,2}(?:[:.]\d\d)?\s*(?:am|pm)?)", text, re.I)
    if not said:
        return
    sleeps = [a for a in reading["new_activities"] if re.fullmatch(r"(sleeping|sleep|slept)", a["label"].strip(), re.I)
              and a.get("end") and exact_clock_said(a["end"], said.group(0))]
    if len(sleeps) != 1:
        return
    sleep = sleeps[0]
    sleep["handed_end"] = True
    bed = [a for a in reading["new_activities"] if END_OF_DAY.search(a["label"]) and a is not sleep
           and a.get("start") and a["start"] == sleep.get("start")]
    if bed:
        sleep["handed_start"] = True
    for waking in reading["new_activities"]:
        if WAKE.search(waking["label"]) and waking.get("start") == sleep["end"]:
            waking["handed_start"] = True


def length_told_before(reading, text):
    """'15 min there and back. Then my wife made dinner, we ate at 18:00': Qwen gave the dinner the 15 minutes of the
    pick-up asked about (live chat 32). A length said once, in an earlier sentence than the new activity and also
    given to an update, is the update's."""
    for activity in reading["new_activities"]:
        length = activity.get("duration")
        spot = mentioned_at(activity, text)
        if not length or spot >= len(text) or not any(u.get("duration") == length for u in reading["updates"]):
            continue
        found = [m for m in re.finditer(r"\b(\d+)\s*(?:min|mins|minutes)\b|\b(\d+)\s*(?:hours?|hrs?)\b", text, re.I)
                 if int(m.group(1) or 0) == length or int(m.group(2) or 0) * 60 == length]
        if len(found) == 1 and re.search(r"[.;!?]\s", text[found[0].end():spot]):
            activity["duration"] = None
            if activity.get("start") and activity.get("end") and \
                    to_minutes(activity["end"]) - to_minutes(activity["start"]) == length:
                activity["end"] = None


def own_things(reading, text):
    """'loaded the van w/ my amp and cables and drove to the venue': Qwen gave the amp and cables to the drive (live
    chat 46). A thing said once, after another new activity of the sentence and before this one, is that one's."""
    news = reading["new_activities"]
    for activity in news:
        spot = mentioned_at(activity, text)
        if spot >= len(text):
            continue
        sentence = max([m.end() for m in re.finditer(r"[;!?]|\.(?!\d)", text[:spot])] or [0])
        before = [a for a in news if a is not activity and sentence <= mentioned_at(a, text) < spot]
        if not before:
            continue
        host = max(before, key=lambda a: mentioned_at(a, text))
        for kind in ("what", "with_what"):
            for thing in list(activity[kind]):
                found = [m.start() for m in re.finditer(rf"\b{re.escape(thing)}\b", text, re.I)]
                # (in its clause: not "then I drove home, got there at 7, my husband had made soup so we ate", chat 10)
                if len(found) == 1 and mentioned_at(host, text) < found[0] < spot \
                        and not re.search(r"[,;:]|\b(?:so|then|because|cuz)\b", text[mentioned_at(host, text):found[0]], re.I):
                    activity[kind].remove(thing)
                    if thing not in host[kind]:
                        host[kind].append(thing)


def own_clocks(reading, text):
    """'had a team meeting until 10, then answered emails, had a coffee with Pieter around 11 and worked on the
    budget report until lunch': Qwen gave the emails 10:00-10:00 and the report 11:00-12:00 (live chat 4, night
    3 December). With several new activities, a clock time belongs only to the activity of its own part of the
    message; a start equal to the end is one time, the end when said after 'until'."""
    # "drove to my parents' house for lunch, it took about 40 minutes, we stayed there until 4": 'for lunch' is why
    # they went, not when lunch was; the times around it are the drive's and the visit's (live chat 5). Lunch
    # follows the drive.
    lowered = text.lower()
    for activity in reading["new_activities"]:
        stems = [w[:5] for w in words(activity["label"]) if len(w) > 3]
        spots = [m.start() for s in stems for m in re.finditer(rf"\b{re.escape(s)}", lowered)]
        # ("we went for drinks with the other musicians until 1 am" is the drinks themselves, live chat 16)
        # ("I took the baby for a walk in the stroller to the park for an hour" is the walk, live chat 19)
        doing = re.match(r"(walk|run|jog|swim|hike|ride|stroll|drink|beer|coffee)", stems[0] if stems else "")
        if spots and not doing and not activity.get("stayed_for") \
                and all(re.search(r"\bfor\s+(?:a\s+|the\s+|some\s+|an\s+)?$", lowered[:p])
                                       and not re.search(r"\b(?:went|go|goes|going|gone)\s+(?:out\s+)?for\s+"
                                                         r"(?:a\s+|the\s+|some\s+|an\s+)?$", lowered[:p]) for p in spots):
            activity.update(start=None, end=None, duration=None, time_words=None)
            activity["purpose"] = True
    told = sorted([a for a in reading["new_activities"] if mentioned_at(a, text) < len(text)
                   and not a.get("purpose")], key=lambda a: mentioned_at(a, text))
    if len(told) < 2:
        return
    # (two activities named at the same place, 'coffee break' and 'have coffee', share their part)
    spots = sorted({mentioned_at(a, text) for a in told})
    # (mentions a few words apart in one clause are one place: 'gave' and 'kids' of "gave the kids a bath around 7"
    # for Qwen's 'giving the kids a bath' and 'bathing the kids', live chat 5)
    joined = {}
    for spot in spots:
        group = next((g for g in sorted(set(joined.values())) if 0 <= spot - g <= 25
                      and not CLAUSE_CUT.search(text[g:spot])), spot)
        joined[spot] = group
    spots = sorted(set(joined.values()))
    position = lambda a: joined[mentioned_at(a, text)]  # noqa: E731
    if len(spots) < 2:
        return
    # (the first part starts with its own sentence: "about half an hour, Jake made pasta for both of us. after that we
    # played FIFA until 10" -- 'half' gave FIFA 22:30, live chat 6)
    bounds = [max([m.end() for m in re.finditer(r"[.;!?]\s", text[:spots[0]])] or [0])]
    for p, q in zip(spots, spots[1:]):
        cuts = [m.start() for m in CLAUSE_CUT.finditer(text[p:q])]
        # (a time leading its clause is the next activity's: "I biked home, which took me 15 minutes. And at 7.45, I
        # prepared dinner" gave 7.45 to the ride, simulated spoken test 8 December). Only a time opening a sentence:
        # "woke up late, like 10, took my temperature" is the waking up's (live chat 12)
        while len(cuts) > 1 and (re.search(r"(?:^|[.!?])\s*$", text[:p + cuts[-2]]) or text[p + cuts[-2]] in ".!?") \
                and re.fullmatch(
                r"[\s,;.!?]*(?:and|then|so)?\s*(?:at|around|about|by|like|at\s+around|at\s+about)?\s*"
                r"\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.|o'?clock)?\s*",
                text[p + cuts[-2]:p + cuts[-1]], re.I):
            cuts.pop()
        # (a clock right before the name is that activity's: "biked to uni for the 12:15 lecture", live chat 9)
        lead = re.search(r"\b(?:the|a|an|my|our|his|her)\s+\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.|o'?clock)?\s*$",
                         text[p:q], re.I)
        # (a sentence that opens with what came before is the next activity's: "Then it was lunch. After lunch, from
        # 12:50 to 1:50, I did paperwork" gave the range to the lunch, live test 8 December)
        # (or with a clock: "... for 40 minutes. Then at 7 Ruben and I had dinner" gave the 7 to the running,
        # live test as Daan, 8 December)
        after = list(re.finditer(r"[.;!?]\s+(?=(?:and\s+|then\s+|so\s+)?(?:after|once|when|(?:at|around|about|by)\s+\d)\b)",
                                 text[p:q], re.I))
        bounds.append(p + after[-1].start() + 1 if after else
                      p + cuts[-1] if cuts else p + lead.start() if lead else q)
    bounds.append(len(text))
    for activity in told:
        # (the reason of a trip has its times after the trip, see reason_then_trip)
        if reason_of_trip(activity, reading["new_activities"], text):
            continue
        i = spots.index(position(activity))
        part = text[bounds[i]:bounds[i + 1]]
        # (a trip starts when they left, said just before it: "and I left around 10. drove home", live chat 29)
        spot = mentioned_at(activity, text)
        left = [m for m in re.finditer(r"\b(?:I|we)\s+(?:left|headed\s+(?:out|off|home|back)|set\s+off)\b[^.;!?,]{0,25}",
                                       text[:spot], re.I)
                if not any(m.end() <= mentioned_at(o, text) < spot for o in told if o is not activity)]
        left_said = activity["type"] == "travel" and left and activity["start"] \
            and exact_clock_said(activity["start"], left[-1].group(0))
        for key in ("start", "end"):
            if key == "start" and (activity.get("handed_start") or left_said):
                continue      # (the time of what someone else did just before, see others_doing)
            if key == "end" and activity.get("handed_end"):
                continue      # (the end of the work told as "finished the route around 15:30", see job_told)
            if activity[key] and not exact_clock_said(activity[key], part):
                activity[key] = None
                if activity["duration"] and not duration_said({**activity, "start": None, "end": None}, part):
                    activity["duration"] = None
        if activity["duration"] and not duration_said(activity, part):
            activity["duration"] = None
        # Places too: Qwen gave 'home' to the grocery shopping and to everything after "got home at 5" (live chat
        # 5). An activity after getting home is placed at home by the program when it did not go elsewhere.
        # (the first activity's places from its own clause: "Marco got home at 6:30, we went grocery shopping" is not
        # shopping at home, live chat 7)
        if i == 0:
            spot = position(activity)
            part = text[max([bounds[0]] + [m.end() for m in CLAUSE_CUT.finditer(text[:spot])]):bounds[1]]
        heard = {w[:4] for w in words(part)}
        # ("we stayed there until 4": the place told before; "at the depot by 6, loading...": see arrived_by)
        if not re.search(r"\b(there|here)\b", part, re.I) and not activity.get("handed_where"):
            activity["where"] = [p for p in activity["where"]
                                 if any(w[:4] in heard for w in words(p) if w not in STOPWORDS and len(w) > 2)]
        # "studied for the next exam until dinner at 7": until another activity of the message (live chat 6)
        # (the part ends where the other activity is named: "studied for the next exam until | dinner at 7")
        until = re.search(r"\b(?:until|till|til)\s+(?:the\s+|my\s+|our\s+)?([a-z]+)",
                          text[bounds[i]:bounds[i + 1] + 20], re.I)
        if until and until.start() >= len(part):
            until = None
        # (the other activity's hour may only be read later, by times_from_ranges: resolved in until_told)
        if until and not activity["end"] and not activity["duration"]:
            reading.setdefault("_until_told", []).append((activity, until.group(1).lower()))
        if activity["start"] and activity["start"] == activity["end"]:
            if re.search(r"\b(until|till|til)\b", part, re.I):
                activity["start"] = None
            else:
                activity["end"] = None


BETWEEN_KNOWN = re.compile(r"\bbetween\s+(?:the\s+|my\s+)?([a-z][a-z ]{2,40}?|\d{1,2}(?:[:.]\d{2})?)\s+and\s+"
                           r"(?:the\s+|my\s+)?"
                           r"([a-z][a-z ]{2,30}?|\d{1,2}(?:[:.]\d{2})?)(?=\s*[,.;!?]|\s+(?:I|we)\b|$)", re.I)


def names_event(phrase, event):
    """The phrase names the event: 'getting home' the walk home, 'the nap' the napping."""
    mine = [w for w in words(phrase) if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 2]
    label = [w for w in words(event["event_label"]) if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 2]
    # ('the nap' is also a daytime 'sleeping': "after the nap I read in bed" for sleeping 18:00-19:00, live chat 12)
    sleep = {"nap", "napping", "sleep", "sleeping", "slept", "dozing", "snooze"}
    # ('the match' is the sport watched: "the match went till 8:15" for 'watching football', live chat 42)
    games = {"match", "game"}
    sports = {"football", "soccer", "basketball", "tennis", "hockey", "rugby", "baseball", "cricket", "volleyball",
              "handball", "darts", "snooker"}
    # (a meal by the one food it was: "sandwich took like 15" for the 'snack' of a sandwich, live chat 46)
    if event.get("event_type") == "meal" and len(event.get("what") or []) == 1 \
            and any(w in words(event["what"][0]) for w in mine if len(w) > 4):
        return True
    return any(a[:4] == b[:4] or (len(a) == 3 and b.startswith(a)) or (len(b) == 3 and a.startswith(b))
               or (a in sleep and b in sleep and not END_OF_DAY.search(event["event_label"]))
               or (a in games and (b in sports or b in games))
               for a in mine for b in label)


def between_known(state, text):
    """The known activity that 'between A and B' starts from, when both A and B are known activities."""
    match = BETWEEN_KNOWN.search(text)
    if not match:
        return None
    order = chronological(state)
    first = [r for r in order if names_event(match.group(1), state["events"][r])]
    # ("between 11 and lunch": the activity that ended at 11, live chat 10)
    clock = re.fullmatch(r"(\d{1,2})(?:[:.](\d{2}))?", match.group(1))
    if clock:
        said = (int(clock.group(1)) % 12) * 60 + int(clock.group(2) or 0)
        first = [r for r in order if interval(state["events"][r]) and state["events"][r]["how_long"]
                 and interval(state["events"][r])[1] % (12 * 60) == said
                 and state["events"][r]["event_type"] not in ("travel",)
                 and not re.search(r"\b(shift|work|working|day)\b", state["events"][r]["event_label"], re.I)]
    second = [r for r in order if names_event(match.group(2), state["events"][r])]
    # ("between the nap and 7": the activity that started at 7, live chat 14)
    clock = re.fullmatch(r"(\d{1,2})(?:[:.](\d{2}))?", match.group(2).strip())
    if clock:
        said = (int(clock.group(1)) % 12) * 60 + int(clock.group(2) or 0)
        second = [r for r in order if interval(state["events"][r])
                  and interval(state["events"][r])[0] % (12 * 60) == said][:1]
    # ("then a 10 minute shower, and between that and bed I read a bit": 'that' is what was told last before it,
    # live chat 13)
    if re.fullmatch(r"(that|this|then|it)", match.group(1).strip(), re.I) and second:
        first = order[max(0, order.index(second[-1]) - 1):order.index(second[-1])]
    if first and second and order.index(first[-1]) < order.index(second[-1]):
        return first[-1], second[-1], match.start()
    return None


def order_then_meal(reading, text):
    """'ordered soup around 1 and ate it': Qwen gave 'ordering soup' and 'eating soup', both typed meal, and both
    became 'lunch' (live chat 12). Ordering food that is eaten next is part of that meal: its time and food go there."""
    news = reading["new_activities"]
    for order in list(news):
        if not re.match(r"(ordering|ordered|order)\b", order["label"], re.I):
            continue
        meal = next((b for b in news if b is not order and (b["type"] == "meal" or re.match(
            r"(eating|ate|having)\b", b["label"], re.I)) and mentioned_at(b, text) >= mentioned_at(order, text)), None)
        if meal is None:
            continue
        if not meal["start"] and order["start"]:
            meal["start"], meal["handed_start"] = order["start"], True    # (kept by own_clocks)
        meal["time_words"] = meal["time_words"] or order["time_words"]
        food = re.sub(r"^(ordering|ordered|order)\s+(a\s+|some\s+)?", "", order["label"], flags=re.I).strip()
        if food and food.lower() not in (t.lower() for t in meal["what"]):
            meal["what"] = [*meal["what"], food]
        news.remove(order)


SAME_TIME = re.compile(r"\b(?:started|began|put on|watched|turned on)\s+(?:the\s+|a\s+|our\s+|my\s+)?(\w+)[^.,;!?]{0,20}?"
                       r"\b(?:at the same time|meanwhile|simultaneously)\b", re.I)


def same_time(state, reading, text):
    """'we ate on the couch and started the documentary at the same time', asked how long dinner was: the known
    documentary starts with the dinner, not after it (live chat 13)."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    span = interval(state["events"][focus]) if focus in state["events"] else None
    match = SAME_TIME.search(text)
    if not match or not span:
        return
    known = [r for r, e in state["events"].items() if r != focus and names_event(match.group(1), e)]
    if len(known) != 1 or any(u["event_id"] == known[0] and u["start"] for u in reading["updates"]):
        return
    update = next((u for u in reading["updates"] if u["event_id"] == known[0]), None)
    if update is None:
        update = blank_update(known[0])
        reading["updates"].append(update)
    update.update(start=to_clock(span[0] % (24 * 60)), time_words=match.group(0), approximate=True)


LENGTH_CORRECTION = re.compile(r"\b(?:the|my)\s+(\w+)(?:\s+\w+)?\s+(?:wasn'?t|was not|didn'?t take|did not take|didn'?t last)\b"
                               r"[^.;!?]*?\b(?:for|took|was|lasted|only|just)\s+(?:like\s+|about\s+|around\s+|maybe\s+)?"
                               r"(\d+\s*(?:minutes?|mins?|hours?)|half an hour|an hour(?: and a half)?)", re.I)


def length_correction(state, reading, text):
    """'the running wasn't 25 minutes, I just ran for like 5 minutes to the bus stop', at the end: Qwen read nothing and
    the day was closed (live chat 13). The known activity named gets the length said after the 'not'."""
    for match in LENGTH_CORRECTION.finditer(text):
        known = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
        minutes = minutes_in(match.group(2))
        if len(known) != 1 or not minutes:
            continue
        update = next((u for u in reading["updates"] if u["event_id"] == known[0]), None)
        if update is None:
            update = blank_update(known[0])
            reading["updates"].append(update)
        update.update(duration=minutes, end=None, correction=True, time_words=match.group(0))
        if reading["intent"] in ("finish", "nothing", "small_talk", "dont_know", "answer"):
            reading["intent"] = "answer"


def focus_place(state, reading, text):
    """'about an hour in bed, then I texted with my sister', asked how long the reading was: Qwen gave the reading the
    kitchen of the dishes before, and 'in bed' was lost (live chat 13). A place in the first clause of an answer about
    the activity in focus, before anything new is told, is its place."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] or state["events"][focus]["where"]:
        return
    # (after a bare yes or "same": "yep same, in bed with my laptop", live chat 35: 'bed' became an activity)
    filler = re.match(r"\W*(?:(?:yes|yeah|yep|yup|same|same here|ya|ok|okay)\W+)+(?=\w)", text, re.I)
    rest = text[filler.end():] if filler else text
    head = re.split(r"[.;!?]|,|\bthen\b|\band\s+(?:I|we)\b", rest, maxsplit=1)[0]
    offset = len(text) - len(rest)
    # (where a trip went: "to the restaurant, alone", asked about the ride, live chat 25)
    # (also a ride typed as leisure: 'biking' for "biked back around 5")
    trip = state["events"][focus]["event_type"] == "travel" or bool(re.match(
        r"(biking|cycling|driving|walking|riding|taking the (?:bus|train|tram|metro))\b", state["events"][focus]["event_label"],
        re.I))
    # (a possessive place whole: 'bride' for "at the bride's house", live chat 34)
    place = re.search(rf"\b(?:in|at|on{'|to' if trip else ''})\s+((?:the|my|our)\s+(?:[a-z]+(?:'s|s')\s+(?:house|place|"
                      r"home|flat|apartment)|[a-z]+(?:\s+(?:room|table|desk|area|hall))?)|bed|home|work|school)(?![\w'])",
                      head, re.I)
    if not place or NOT_PLACES.match(re.sub(r"^(the|my|our)\s+", "", place.group(1), flags=re.I)) or any(
            mentioned_at(a, text) < offset + place.start() for a in reading["new_activities"]):
        return
    # (nor a place that is a new activity's own name: "Then I went to bed at 23:30", asked about the ride home, gave
    # the ride 'bed', examples/full_day_script.py)
    if any(set(words(place.group(1))) - STOPWORDS < set(words(a["label"])) for a in reading["new_activities"]):
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    said = re.sub(r"^(the|my|our)\s+", "", place.group(1).lower())
    # (Qwen's longer name of that place is kept: 'main stage', not 'main', live chat 16; 'big exam hall', live chat 24)
    # (also a possessive: "the bride's parents' house", live chat 29)
    # (also one ending with it, said whole: "The coop in the back.", live chat 36: 'back')
    longer = [p for p in update["where"] if (re.match(rf"(?:the\s+|my\s+|our\s+)?{re.escape(said)}(?:'s|s')?"
                                                      rf"(?:\s+[a-z']+){{1,3}}$", p, re.I)
                                             or re.search(rf"\w+\s+(?:in|at|on)\s+(?:the\s+|my\s+|our\s+)?"
                                                          rf"{re.escape(said)}$", p, re.I))
              and re.search(re.escape(re.sub(r"^(the|my|our)\s+", "", p.lower())), head.lower())]
    update["where"] = longer[:1] or [said]
    # (a word of that place is no activity: 'dining' from "at the dining table", live chat 19)
    inside = set(words(place.group(1)))
    # (nor the going there of the trip asked about: 'going to the restaurant')
    reading["new_activities"] = [a for a in reading["new_activities"] if not (
        offset + place.start() <= mentioned_at(a, text) < offset + place.end()
        and (set(words(a["label"])) <= inside or (trip and re.match(r"(going|went|getting|heading)\s+to\b", a["label"],
                                                                     re.I)))
        and len(re.findall(rf"\b{re.escape(a['label'])}", text, re.I)) <= 1)]


SAME_PEOPLE = re.compile(r"\b(?:the\s+)?same\s+(?:people|crew|team|group|guys|folks|colleagues|ones|gang)\b", re.I)


def same_people(state, reading, text):
    """'same restaurant, same people plus the head chef Marco', asked who was at the dinner service (live chat 25:
    only Marco was saved). Asked about the company, "same people" is the company of the latest activity before it
    that had people; anyone named besides is added."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    # (a bare "same" opening the answer, asked about the company: "yep same, in bed with my laptop", the breakfast
    # before it alone, live chat 35 -- asked again)
    # (not "same hall as the rehearsal": a place, live chat 40)
    bare_same = re.match(r"\W*(?:(?:yes|yeah|yep|yup|ya)\W+)?same(?:\s+here)?\b(?!\s+(?:as|time|place|room))"
                         r"(?!\s+[a-z]+\s+as\b)", text, re.I)
    if goal.get("kind") == "fields" and focus in state["events"] and bare_same and not SAME_PEOPLE.search(text) \
            and "with_whom" in (goal.get("fields") or []) and state["events"][focus].get("after") in state["events"]:
        before = state["events"][state["events"][focus]["after"]]
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = blank_update(focus)
            reading["updates"].append(update)
        if not update["with_whom"] and not update["alone"]:
            if before["with_whom"]:
                update["with_whom"] = [{"mention": p, "person": p} for p in before["with_whom"]]
            elif before["status"].get("with_whom") == "explicit_none":
                update["alone"] = True
        return
    if goal.get("kind") != "fields" or focus not in state["events"] or not SAME_PEOPLE.search(text):
        return
    order = chronological(state)
    earlier = [r for r in order[:order.index(focus)] if state["events"][r]["with_whom"]] if focus in order else []
    if not earlier:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    have = {words(person_name(p))[-1] for p in update["with_whom"] if words(person_name(p))}
    update["with_whom"] = [{"mention": p, "person": p} for p in state["events"][earlier[-1]]["with_whom"]
                           if words(p) and words(p)[-1] not in have] + update["with_whom"]
    update["alone"] = False


def named_subject(state, reading, text):
    """Asked who was at the client meeting, "dinner was with Noor and her husband Sam at their place": Qwen gave Noor
    and Sam to the meeting (live chat 18). An answer that starts by naming another known activity is about that one:
    what Qwen read for the activity asked about goes to it."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = re.match(r"\W*(?:oh\s+|and\s+|also\s+)?(?:the\s+|my\s+|our\s+)?([a-z]+(?:\s+[a-z]+)?)\s+(?:was|were)\s+"
                     r"(?:with|at|in|alone|just)\b", text, re.I)
    if goal.get("kind") != "fields" or focus not in state["events"] or not match or reading["new_activities"]:
        return
    named = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
    if len(named) != 1 or named[0] == focus or names_event(match.group(1), state["events"][focus]):
        return
    for update in reading["updates"]:
        if update["event_id"] == focus and not any(u["event_id"] == named[0] for u in reading["updates"]):
            update.update(event_id=named[0], start=None, end=None, duration=None, time_words=None)


ENDED_AT = re.compile(r"\b(?:the\s+|my\s+|our\s+)?([a-z]+(?:\s+[a-z]+)?)\s+(?:actually\s+|only\s+)?(?:ended|finished|was over|"
                      r"wrapped up|ran until|went until|went on until|lasted until)\s+(?:at\s+|around\s+|about\s+|by\s+)?"
                      r"(?:about\s+|around\s+|like\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


def known_ended_at(state, reading, text):
    """'sorry, the meeting ended at 5:45, it ran over': Qwen read a new 'meeting' at 17:45, which then moved the known
    meeting 14:30-17:00 to 17:45-20:15 (live chat 18). A known activity said to have ended at a time ends then."""
    for match in ENDED_AT.finditer(text):
        named = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
        if len(named) != 1 or int(match.group(2)) >= 24 or int(match.group(3) or 0) >= 60:
            continue
        ref, event = named[0], state["events"][named[0]]
        span = interval(event)
        if not span:
            continue
        end = clock_in_context(int(match.group(2)), int(match.group(3) or 0), match.group(4), span[0])
        while end <= span[0]:
            end += 12 * 60
        if end - span[0] > 16 * 60:
            continue
        clock = to_clock(end)
        # (also given as its end, and by its root: 'consulting' until 10:45 for the known 'consults', live chat 20)
        reading["new_activities"] = [a for a in reading["new_activities"] if not (
            (names_event(a["label"], event) or root(words(a["label"])[0]) == root(words(event["event_label"])[0]))
            and any(to_minutes(a[k]) is not None and to_minutes(a[k]) % (12 * 60) == end % (12 * 60)
                    for k in ("start", "end")))]
        reading["updates"] = [u for u in reading["updates"] if u["event_id"] != ref]
        update = blank_update(ref)
        update.update(end=clock, time_words=match.group(0), correction=True)
        reading["updates"].append(update)


KNOWN_UNTIL_LEFT = re.compile(r"\b(?:the|my|our)\s+(\w+)\s+(?:was\s+|lasted\s+|went\s+on\s+)?(?:till|until|til)\s+"
                              r"(?:I|we)\s+(?:left|had\s+to\s+leave|headed\s+(?:out|off))\b(?!\s+(?:for|at)\b)", re.I)


def known_until_left(state, reading, text):
    """'the chilling was till i left obviously', the chilling known at ~14:20 and the drive at 15:00: nothing was read
    (live chat 46). A known activity said to last until they left ends when the first trip after it starts."""
    for match in KNOWN_UNTIL_LEFT.finditer(text):
        named = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
        if len(named) != 1 or not interval(state["events"][named[0]]) or state["events"][named[0]]["how_long"]:
            continue
        start = interval(state["events"][named[0]])[0]
        trips = sorted((interval(e)[0] for e in state["events"].values() if e["event_type"] == "travel"
                        and interval(e) and interval(e)[0] > start))
        if not trips:
            continue
        update = next((u for u in reading["updates"] if u["event_id"] == named[0]), None)
        if update is None:
            update = blank_update(named[0])
            reading["updates"].append(update)
        update.update(end=to_clock(trips[0]), duration=None, time_words=match.group(0))


def known_end_named(state, reading, text):
    """'then emails until I left for the pickup at 3', the emails known without a time: Qwen read a new 'emailing'
    ending at 15:00 (live chat 19). A new activity with only an end, named like a known one that has no end yet and
    starts (or comes) before that end, is that one ending."""
    if AGAIN.search(text):
        return
    for activity in list(reading["new_activities"]):
        end = to_minutes(activity.get("end"))
        if end is None or activity.get("start"):
            continue
        known = [r for r, e in state["events"].items()
                 if (same_label(activity["label"], e["event_label"]) or contained_label(activity["label"], e["event_label"]))
                 and not e["how_long"] and not e.get("end_known")
                 # (only one told without its own time: a known one with its start has other rules, chats 8 and 9)
                 and (not e["start"] or e.get("start_inferred"))
                 # (and named otherwise: the same name is the known one for the rules after, chat 8's newspaper)
                 and e["event_label"].casefold() != activity["label"].casefold()
                 and about_when(state, r) is not None and about_when(state, r) < end]
        if len(known) != 1:
            continue
        reading["new_activities"].remove(activity)
        update = next((u for u in reading["updates"] if u["event_id"] == known[0]), None)
        if update is None:
            update = blank_update(known[0])
            reading["updates"].append(update)
        update.update(end=activity["end"], time_words=update.get("time_words") or activity.get("time_words"))


def focus_head(state, reading, text):
    """Asked where the cooking was and who was there: "in our kitchen, alone, Ilse was walking the dog. dinner was only
    40 minutes, after that we watched the news" -- the cooking kept Ilse (the 'we' of the news) and the news got the
    kitchen (live chat 17). The first sentence of the answer is about the activity asked about: 'alone' there is its
    company, and its place is not the place of what is told after it."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    head = re.match(r"[^.;!?]*[.;!?]", text)
    if goal.get("kind") != "fields" or focus not in state["events"] or not head or head.end() >= len(text.rstrip()):
        return
    head_text = head.group(0)
    if any(mentioned_at(a, text) < head.end() for a in reading["new_activities"]):
        return
    if ALONE.search(head_text) and not re.search(r"\b(with|we|us|together|both)\b", head_text, re.I):
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = blank_update(focus)
            reading["updates"].append(update)
        update.update(with_whom=[], alone=True)
        # (that 'alone' is not the company of what is told after it: "alone. and when I got home I took a long
        # shower", asked who was with them for the records, live chat 20)
        if not ALONE.search(text[head.end():]) and len(words(head_text)) <= 2:
            # (not a known one told again: "no, alone. lunch took like 20 minutes", chat 12)
            for activity in reading["new_activities"]:
                if not any(names_event(w, e) for e in state["events"].values() for w in words(activity["label"])
                           if len(w) > 3 and w not in LIGHT_VERBS):
                    activity["alone"] = False
    rest = text[head.end():].lower()
    for activity in reading["new_activities"]:
        activity["where"] = [p for p in activity["where"] if re.sub(r"^(the|my|our)\s+", "", p.lower()) in rest
                             or re.sub(r"^(the|my|our)\s+", "", p.lower()) not in head_text.lower()]


def reason_then_trip(reading, text):
    """'a farmer had a cow with a difficult calving, so I drove out to his farm, 25 minutes, and we got the calf out by
    5:30': the calving is named first as the reason of the drive, but it came after it (live chat 20: the drive was
    put after the calving). An activity named before "so I drove/went/..." and timed after it comes after that trip."""
    news = reading["new_activities"]
    for activity in list(news):
        trip = reason_of_trip(activity, news, text)
        if trip and news.index(activity) < news.index(trip):
            news.remove(activity)
            news.insert(news.index(trip) + 1, activity)


def reason_of_trip(activity, news, text):
    """The trip this activity is the reason of ("a cow with a difficult calving, so I drove out to his farm, ... and
    we got the calf out by 5:30"): told before "so I <went>" in one sentence, with its times said after it."""
    if activity["type"] == "travel":
        return None
    for trip in [a for a in news if a["type"] == "travel" and a is not activity]:
        spot = mentioned_at(trip, text)
        if not re.search(r"\bso\s+(?:I|we)\s+(?:\w+\s+)?$", text[max(0, spot - 20):spot], re.I):
            continue
        sentence = max(text.rfind(".", 0, spot), text.rfind(";", 0, spot)) + 1
        end = min([i for i in (text.find(".", spot), text.find(";", spot)) if i >= 0] or [len(text)])
        timed = [activity[k] for k in ("start", "end") if activity.get(k)]
        if sentence <= mentioned_at(activity, text) < spot and timed \
                and all(exact_clock_said(c, text[spot:end]) for c in timed):
            return trip
    return None


def slept_until(reading, text):
    """'then I went home and slept again until 8': Qwen read a 'going to sleep' and a 'sleeping' until 8:00 from the
    same words (live chat 20). Sleeping until a time is the sleep itself, not going to bed: one activity."""
    if not re.search(r"\b(slept|sleep|sleeping|napped)\b[^.;!?]{0,25}\b(until|till|til)\b", text, re.I):
        return
    sleeps = [a for a in reading["new_activities"] if re.match(r"(sleep|slept|napp)", a["label"], re.I) and a.get("end")]
    for sleep in sleeps:
        for activity in list(reading["new_activities"]):
            if activity is not sleep and END_OF_DAY.search(activity["label"]) \
                    and mentioned_at(activity, text) <= mentioned_at(sleep, text) \
                    and not (activity.get("start") and exact_clock_said(activity["start"], text)):
                reading["new_activities"].remove(activity)


def known_was(state, reading, text):
    """'... consults went on until 10:45, and lunch was a sandwich, 20 minutes, alone', the lunch known: Qwen read
    nothing for the lunch, and 'alone' went to the coffee asked about (live chat 20). "<known activity> was ..." in a
    later clause gives that activity what is said there: its length, 'alone', and for a meal what was eaten."""
    goal = state["agenda"].get("goal") or {}
    for match in re.finditer(r"(?:^|[.;!?]\s*|,\s*(?:and\s+)?|\band\s+)(?:the\s+|my\s+|our\s+)?([a-z]+)\s+was\s+"
                             r"([^.;!?]*)", text, re.I):
        if match.start() == 0:
            continue                       # (the head of an answer is about the activity asked about)
        named = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])]
        if len(named) != 1 or named[0] == goal.get("event_id") \
                or any(match.start(1) <= mentioned_at(a, text) < match.end() for a in reading["new_activities"]):
            continue
        ref, rest = named[0], match.group(2)
        update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
        if update is None:
            update = blank_update(ref)
            reading["updates"].append(update)
        # (its clocks too: "the shower was right after handing her over, so 7:10 till 7:30", asked about logging on
        # for work, live chat 41: Qwen gave them to the logging on)
        told = BARE_RANGE.search(rest) or RANGE.search(rest)
        if told and not update["start"] and int(told.group(1)) < 24 and int(told.group(4)) < 24:
            h1, m1, p1, h2, m2, p2 = told.groups()
            # (in the time of a known activity named there: "right after handing her over", not where the shower
            # was put for now, after the meeting)
            near = [interval(e)[0] for r, e in state["events"].items() if r != ref and interval(e) and any(
                names_event(w, e) for w in words(rest) if len(w) > 3 and w not in STOPWORDS and w not in LIGHT_VERBS)]
            start = clock_in_context(int(h1), int(m1 or 0), p1 or p2, near[0] if len(near) == 1
                                     else about_when(state, ref))
            end = clock_in_context(int(h2), int(m2 or 0), p2, start)
            while end <= start:
                end += 12 * 60
            if end - start <= 12 * 60:
                update.update(start=to_clock(start % (24 * 60)), end=to_clock(end % (24 * 60)), duration=end - start,
                              time_words=told.group(0))
                for other in reading["updates"] + reading["new_activities"]:
                    if other is not update and to_minutes(other.get("start")) is not None \
                            and to_minutes(other["start"]) % (12 * 60) == start % (12 * 60):
                        other.update(start=None, end=None, duration=None, time_words=None)
        # (its company: "my team, online. the walk was with Priya too btw", asked about the meeting, live chat 41:
        # Priya went to the meeting)
        # (also two: "The film was with Kuba and Agnieszka, in the living room, from 19:30", live chat 47)
        company = re.match(r"\s*(?:also\s+)?with\s+((?-i:[A-Z][a-z]+)(?:\s*(?:,|\band\b)\s*(?-i:[A-Z][a-z]+))*|her|him)\b",
                           rest, re.I)
        # ("lunch was with her though", asked whether Priya was at the laundry: the one asked about)
        names = ([goal.get("hint")] if company and company.group(1).lower() in ("her", "him")
                 else re.split(r"\s*(?:,|\band\b)\s*", company.group(1)) if company else [])
        for name in [n for n in names if n]:
            if not any(person_name(p) == name for p in update["with_whom"]):
                update["with_whom"] = [*update["with_whom"], {"mention": name, "person": name}]
                update["alone"] = False
            if len(re.findall(rf"\b{re.escape(name)}\b", text)) <= 1:
                for other in reading["updates"] + reading["new_activities"]:
                    if other is not update:
                        other["with_whom"] = [p for p in other["with_whom"] if person_name(p) != name]
        # (and its place and start in that clause: "..., in the living room, from 19:30", live chat 47)
        room = re.search(r"\b(?:in|at)\s+(?:the|my|our)\s+([a-z]+(?:\s+room)?)\b", rest, re.I)
        if room and not NOT_PLACES.match(room.group(1)) and not update["where"]:
            update["where"] = [room.group(1).lower()]
        since = re.search(r"\b(?:from|since|starting\s+at)\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b(?!\s*(?:to|till|until|-))",
                          rest, re.I)
        if since and not update["start"] and int(since.group(1)) < 24:
            update.update(start=to_clock(clock_in_context(int(since.group(1)), int(since.group(2) or 0), since.group(3),
                                                          about_when(state, ref)) % (24 * 60)),
                          time_words=since.group(0), correction=bool(state["events"][ref]["start"]))
            # (its end known stays: "watched a film until 22:00")
            if state["events"][ref].get("end_known") and not update["end"]:
                update["end"] = state["events"][ref]["end_known"]
        # ("the documentary was about an hour and a half" is known_took's, chat 13)
        length = minutes_in(rest) if not LEADING_LENGTH.match(rest) else None
        if length and not update["duration"] and not update["end"]:
            update["duration"] = length
        if ALONE.search(rest) and not re.search(r"\bwith\b", rest, re.I):
            update.update(alone=True, with_whom=[])
            for other in reading["updates"]:
                if other is not update and other.get("alone") and not ALONE.search(text[:match.start()]):
                    other["alone"] = False
        food = re.match(r"(?:just\s+|only\s+)?(?:a|an|some)\s+([a-z]+(?:\s+[a-z]+)?)", rest, re.I)
        if food and state["events"][ref]["event_type"] == "meal" and not minutes_in(food.group(0)):
            update["what"] = list(dict.fromkeys([*update["what"], food.group(1).split(",")[0]]))
        if update == blank_update(ref):
            reading["updates"].remove(update)


def sat_with_me(state, reading, text):
    """'at the pool, Joost, the dad of their friend, sat with me', asked where the swimming lessons were watched and who
    was there: Qwen made a new 'sitting at the pool' with Joost (live chat 19). Asked who was there, a sitting or
    standing told in the first sentence of the answer is the activity asked about, and its people are its company."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") != "fields" or focus not in state["events"] or "with_whom" not in goal.get("fields", []):
        return
    head = re.match(r"[^.;!?]*", text).group(0)
    for activity in list(reading["new_activities"]):
        if not re.match(r"(sitting|sat|standing|stood|being)\b", activity["label"], re.I) \
                or mentioned_at(activity, text) >= len(head) or activity.get("start") and clock_said(activity["start"], head):
            continue
        reading["new_activities"].remove(activity)
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = blank_update(focus)
            reading["updates"].append(update)
        names = {person_name(p).casefold() for p in update["with_whom"]}
        update["with_whom"] += [p for p in activity["with_whom"] if person_name(p).casefold() not in names]
        update["where"] = update["where"] or activity["where"]
        update["alone"] = update["alone"] and not activity["with_whom"]


STARTED_AT = re.compile(r"\b(?:the|my|our)\s+([a-z]+(?:\s+[a-z]+)?)\s+(?:started|began)\s+(?:right\s+|just\s+)?"
                        r"(?:at|around|about)\s+(?:about\s+|around\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


def known_started_at(state, reading, text):
    """'and the pajamas started right at 7:30', the pajamas known without a time: Qwen read nothing for it (live chat
    19). A known activity said to start at a time, one told without its own start, starts then."""
    for match in STARTED_AT.finditer(text):
        named = [r for r in chronological(state) if names_event(match.group(1), state["events"][r])
                 and (not state["events"][r]["start"] or state["events"][r].get("start_inferred"))]
        if len(named) != 1 or int(match.group(2)) >= 24 or int(match.group(3) or 0) >= 60:
            continue
        near = about_when(state, state["events"][named[0]]["after"]) if state["events"][named[0]].get("after") \
            in state["events"] else None
        start = clock_in_context(int(match.group(2)), int(match.group(3) or 0), match.group(4), near)
        clock = to_clock(start % (24 * 60))
        for activity in list(reading["new_activities"]):
            if to_minutes(activity.get("start")) is not None and to_minutes(activity["start"]) % 720 == start % 720 \
                    and match.start() <= mentioned_at(activity, text) < match.end():
                reading["new_activities"].remove(activity)
        update = next((u for u in reading["updates"] if u["event_id"] == named[0]), None)
        if update is None:
            update = blank_update(named[0])
            reading["updates"].append(update)
        update.update(start=clock, time_words=match.group(0))


def range_from_known_start(state, reading, text):
    """'the oven was going by 4' saved the oven at 04:00; then "we baked from 4 till 7" was read as nothing (live chat
    17). A range no new activity took, that starts when exactly one known activity without an end starts, ends it."""
    for match in RANGE.finditer(text):
        if any(a.get("time_words") and match.group(0) in a["time_words"] or a["time_words"] and a["time_words"] in
               match.group(0) for a in reading["new_activities"] + reading["updates"]):
            continue
        h1, m1, p1, h2, m2, p2 = match.groups()
        if int(h1) >= 24 or int(h2) >= 24:
            continue
        begin = (int(h1) * 60 + int(m1 or 0)) % (12 * 60)
        known = [r for r, e in state["events"].items() if to_minutes(e["start"]) is not None
                 and to_minutes(e["start"]) % (12 * 60) == begin and not e["how_long"] and not e.get("end_known")
                 and not END_OF_DAY.search(e["event_label"]) and not WAKE.search(e["event_label"])]
        if len(known) != 1 or any(u["event_id"] == known[0] and (u["end"] or u["duration"]) for u in reading["updates"]):
            continue
        start = to_minutes(state["events"][known[0]]["start"])
        end = clock_in_context(int(h2), int(m2 or 0), p2, start)
        while end <= start:
            end += 12 * 60
        if end - start > 12 * 60:
            continue
        update = next((u for u in reading["updates"] if u["event_id"] == known[0]), None)
        if update is None:
            update = blank_update(known[0])
            reading["updates"].append(update)
        update.update(end=to_clock(end), time_words=match.group(0))


IT_TOOK = re.compile(r"\bit\s+(?:took|lasted|was)\s+((?:about|around|maybe|like|roughly|almost|nearly|only|just)?\s*"
                     r"(?:an?\s+|\d+\s*|half\s+an?\s+)[a-z0-9 ]*?(?:minutes?|mins?|hours?|hrs?))\b", re.I)


def it_took_focus(state, reading, text):
    """Asked where the sound check was and who was there: "on the main stage with the whole orchestra, it took about
    45 minutes, and the warm up was maybe 30 minutes": the 45 minutes were lost (live chat 16). 'it took N' before
    anything else is named is the length of the activity in focus."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    match = IT_TOOK.search(text)
    if not match or goal.get("kind") != "fields" or focus not in state["events"]:
        return
    event = state["events"][focus]
    if event.get("how_long") or event.get("end_known"):
        return
    if any(mentioned_at(a, text) < match.start() for a in reading["new_activities"]) or any(
            names_event(w, e) for r, e in state["events"].items() if r != focus
            for w in words(text[:match.start()]) if len(w) > 3 and w not in STOPWORDS):
        return
    minutes = minutes_in(match.group(1))
    if not minutes:
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    if not update["duration"] and not update["end"]:
        update.update(duration=minutes, time_words=update.get("time_words") or match.group(0),
                      approximate=update.get("approximate") or bool(re.match(r"(about|around|maybe|like|roughly|almost|"
                                                                               r"nearly)", match.group(1), re.I)))


def others_times(reading, text):
    """'my roommate Jan was at work until 7. he came home while I was cooking so we ate together': Qwen started the
    shared meal at 19:00 (live chat 13). A clock said only in a clause about someone else ('Jan was', 'he was') is
    that person's time, not the time of an activity of the person."""
    theirs = set()
    for clause in re.split(r"[,.;!?]|\bso\b|\bbut\b", text):
        # (only a person: 'he', 'my roommate Jan' -- not "Lunch was at 1")
        subject = re.match(r"\s*(?:and\s+)?(?:(?:my|our)\s+\w+\s+(?-i:[A-Z][a-z]+)|he|she|they)\s+(?:was|were|had|worked|"
                           r"stayed)\b", clause, re.I)
        if not subject:
            continue
        for found in re.finditer(r"\b(?:until|till|til|at|around|by|from)\s+(\d{1,2})(?:[:.](\d{2}))?", clause, re.I):
            theirs.add((int(found.group(1)) % 12, int(found.group(2) or 0)))
    if not theirs:
        return
    elsewhere = lambda h, m: sum(1 for f in re.finditer(rf"\b0?{h or 12}(?:[:.]{m:02d})?\b" if m else rf"\b0?{h or 12}\b(?![:.]\d)",
                                                        text)) > 1  # noqa: E731
    for item in reading["new_activities"] + reading["updates"]:
        for key in ("start", "end"):
            minutes = to_minutes(item[key])
            if minutes is None:
                continue
            hour, minute = (minutes // 60) % 12, minutes % 60
            if (hour, minute) in theirs and not elsewhere(hour, minute):
                item[key] = None
                if item["duration"] and not duration_said({**item, "start": None, "end": None}, text):
                    item["duration"] = None


def alone_there(state, reading, text):
    """'I was alone at the library the whole afternoon', asked about going to the library: the essay written there
    was also done alone (live chat 13: it was asked next). Alone at a place for a whole stretch is every known
    activity at that place without company."""
    match = re.search(r"\b(?:at|in)\s+(?:the\s+|my\s+)?([a-z]+)\b[^.;!?]{0,25}?\b(?:the\s+)?(?:whole|entire|all)\s+"
                      r"(?:afternoon|morning|evening|day|time|night)\b", text, re.I)
    if not match or not ALONE.search(text) or re.search(r"\b(with|we|us|together)\b", text, re.I):
        return
    place = match.group(1).lower()[:5]
    for ref, event in state["events"].items():
        if event["with_whom"] or event["status"].get("with_whom") == "explicit_none" or not any(
                w[:5] == place for p in event["where"] for w in words(p)):
            continue
        update = next((u for u in reading["updates"] if u["event_id"] == ref), None)
        if update is None:
            update = blank_update(ref)
            reading["updates"].append(update)
        if not update["with_whom"]:
            update["alone"] = True


def known_alone(state, reading, text):
    """'with Marco, he helped me with the admissions. the reports I did alone at the nurses station': Qwen gave the
    reports nothing (live chat 10, asked again who was there). A sentence that names one known activity and says
    alone tells it was done alone, and where, when it says "at/in the X"."""
    told = {a["label"].lower() for a in reading["new_activities"]}
    for sentence in re.split(r"(?<=[.;!?])\s+", text):
        if not ALONE.search(sentence):
            continue
        # (the activity named in the clause that says alone: "like 200 people, but nobody I knew, Mia only came after
        # for coffee" is not the coffee alone, live chat 13)
        alone_part = " ".join(c for c in re.split(r"[,;]", sentence) if ALONE.search(c))
        named = [ref for ref, e in state["events"].items() if e["event_label"].lower() not in told and any(
            re.search(rf"\b{re.escape(w[:5])}", alone_part, re.I) for w in words(e["event_label"])
            if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 3)]
        if len(named) != 1 or state["events"][named[0]]["event_type"] == "travel":
            continue
        update = next((u for u in reading["updates"] if u["event_id"] == named[0]), None)
        if update is None:
            update = {"event_id": named[0], "correction": False, "start": None, "end": None, "duration": None,
                      "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                      "with_whom": [], "alone": False}
            reading["updates"].append(update)
        # (Qwen gave the reports Marco, who was named in the sentence about the admissions: he goes to the known
        # activity named where he was named, live chat 10)
        sentences = re.split(r"(?<=[.;!?])\s+", text)
        elsewhere = [p for p in update["with_whom"] if not re.search(
            rf"\b{re.escape(person_name(p).split()[-1] if person_name(p) else '-')}\b", sentence, re.I)]
        for p in elsewhere:
            told = next((s for s in sentences if s != sentence and re.search(
                rf"\b{re.escape(person_name(p).split()[-1] if person_name(p) else '-')}\b", s, re.I)), "")
            other = [ref for ref, e in state["events"].items() if ref != named[0] and any(
                re.search(rf"\b{re.escape(w[:4])}", told, re.I) for w in words(e["event_label"])
                if w not in STOPWORDS and w not in LIGHT_VERBS and len(w) > 3)]
            if len(other) == 1:
                into = next((u for u in reading["updates"] if u["event_id"] == other[0]), None)
                if into is None:
                    into = {"event_id": other[0], "correction": False, "start": None, "end": None, "duration": None,
                            "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                            "with_whom": [], "alone": False}
                    reading["updates"].append(into)
                into["with_whom"].append(p)
            update["with_whom"].remove(p)
        if update["with_whom"]:
            continue
        update["alone"] = True
        place = re.search(r"\b(?:at|in)\s+the\s+([a-z][a-z ]*?)\s*(?=$|[,.;!?]|\s(?:with|alone|and|until|for)\b)",
                          sentence, re.I)
        if place and not update["where"]:
            update["where"] = [place.group(1)]


def pronoun_company(state, reading, text):
    """'half an hour, then I read him a story, put him to bed', asked about Lucas's bath: 'him' was saved as what was
    put to bed and the story had nobody (live chat 10). "<verb> him/her" in an activity's own part is the one person
    of the activity asked about."""
    goal = state["agenda"].get("goal") or {}
    focus = state["events"].get(goal.get("event_id") or "")
    people = [p for p in (focus or {}).get("with_whom", []) if person_name(p)[:1].isupper()]
    if len(people) != 1:
        return
    told = sorted(reading["new_activities"], key=lambda a: mentioned_at(a, text))
    for i, activity in enumerate(told):
        begin = mentioned_at(activity, text)
        end = mentioned_at(told[i + 1], text) if i + 1 < len(told) else len(text)
        if begin >= len(text):
            continue
        activity["what"] = [t for t in activity["what"] if t.strip().lower() not in ("him", "her", "them")]
        if re.search(r"\b(?:read|put|gave|give|took|take|brought|helped|fed|bathed|dressed|told|showed|picked|"
                     r"walked|drove|played with)\s+(him|her)\b", text[max(0, begin - 5):end], re.I) \
                and not any(person_name(p) == person_name(people[0]) for p in activity["with_whom"]):
            name = person_name(people[0])
            activity["with_whom"].append({"mention": name, "person": name})


def company_of_others(reading, text):
    """'called my daughter ... she had a fever so she stayed home with my husband': the husband was with the
    daughter, not on the call (live chat 10: saved as company of the call). A person said only after "with" in a
    clause whose subject is he/she/they is someone else's company."""
    for item in reading["new_activities"] + reading["updates"]:
        kept = []
        for p in item["with_whom"]:
            last = words(p["mention"] if isinstance(p, dict) else str(p))[-1:] or [""]
            spots = [m for m in re.finditer(rf"\b{re.escape(last[0])}\b", text, re.I)] if last[0] else []
            # (or only named as coming: "i watched youtube until kai got home", live chat 30)
            others = spots and all(re.search(r"\b(she|he|they)\s+(?:\w+\s+){1,6}with\s+(?:\w+\s+){0,2}$",
                                             re.split(r"[,.;!?]|\b(?:and|but|so)\s+(?=i\b|we\b)",
                                                      text[:m.start()], flags=re.I)[-1], re.I)
                                   or (re.search(r"\b(?:until|till|til|before|when)\s+(?:my\s+|our\s+)?(?:\w+\s+)?$",
                                                 text[max(0, m.start() - 25):m.start()], re.I)
                                       and re.match(r"\w+\s+(?:(?:got|came|arrived|was)\s+(?:back|home|here|in)|"
                                                    # ("slept till 8 when my wife woke me up", live chat 32)
                                                    r"woke\s+(?:me|us)|called(?:\s+me)?)\b",
                                                    text[m.start():], re.I))
                                   for m in spots)
            if not others:
                kept.append(p)
        item["with_whom"] = kept


ELSEWHERE = re.compile(r"\b((?-i:[A-Z][a-z]+))\s+(?:(?:was|were)\s+(?:(?:in|at|on)\s+(?:another|a\s+different|a\s+separate|"
                       r"other|his\s+own|her\s+own|their\s+own)\b|(?:busy|away|out|off|sick|elsewhere|home|at\s+home|"
                       r"working\s+from\s+home)\b|not\s+(?:there|around|in|with)\b)|(?:wasn'?t|wasn’t|weren'?t|"
                       r"didn'?t\s+come|couldn'?t\s+come)\b|had\s+(?:already\s+)?left\b|left\s+(?:early|already)\b)",
                       re.I)


def elsewhere(state, reading, text):
    """'at my desk, Bas was in another meeting', asked "was Bas there too?": Qwen gave Bas to the bug fixing (live
    chat 21). Someone told to be somewhere else, busy, away or gone is not company in that message, unless 'with'
    them or 'and I' is also said ("Bas wasn't there, so I had lunch with Sanne" keeps Sanne)."""
    # ("all day really, until my daughter came home at half past five. we went to the playground": she was not there
    # until then, live chat 23)
    for match in re.finditer(r"\b(?:until|till|til)\s+((?:my|our|his|her)\s+[a-z]+|(?-i:[A-Z][a-z]+))\s+(?:came|got|was)"
                             r"\s+(?:back\s+)?home\b", text, re.I):
        gone = match.group(1).lower()
        for item in reading["new_activities"] + reading["updates"]:
            item["with_whom"] = [p for p in item["with_whom"] if gone not in str(
                p.get("mention", "") if isinstance(p, dict) else p).lower()
                and gone not in person_name(p).lower()]
    # ("15 minutes, she had already left by then", asked how long dinner was after the daughter drove him home: then
    # "Were you with your daughter again?" was asked, live chat 23). A he/she who had left or was not there, while the
    # last companion is the one the next question would suggest, is that person: not company of the activity asked
    # about, and with nobody named with it, it was done alone.
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    gone = re.search(r"\b(?:she|he|they)\s+(?:had\s+|has\s+|'d\s+)?(?:already\s+|just\s+)?(?:left|gone(?:\s+home)?|"
                     r"went\s+home|wasn'?t\s+there|weren'?t\s+there|was\s+gone)\b", text, re.I)
    if gone and goal.get("kind") == "fields" and focus in state["events"]:
        hint = companion_hint(state, focus)
        last = words(person_name(hint) if isinstance(hint, dict) else str(hint or ""))[-1:]
        if last:
            update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
            if update is None:
                update = blank_update(focus)
                reading["updates"].append(update)
            update["with_whom"] = [p for p in update["with_whom"] if last[0] not in words(person_name(p))]
            if not update["with_whom"] and not re.search(r"\bwith\b", text, re.I):
                update["alone"] = True
    # ("Mo helps me sometimes but he was sick": named in a habit and then away, live chat 32)
    absent = [m for m in re.finditer(r"\b((?-i:[A-Z][a-z]+))\s+(?:\w+\s+){0,5}?(?:sometimes|usually|normally|often|"
                                     r"always)\b[^.;!?]{0,20}?\bbut\s+(?:he|she|they)\s+(?:was|were|is|are)\s+"
                                     r"(?:sick|ill|off|away|out|busy|not\s+(?:there|in|around))\b", text, re.I)]
    for match in absent + list(ELSEWHERE.finditer(text)):
        name = match.group(1)
        if name in ("I", "We", "Then", "And", "But", "So", "It") or re.search(
                rf"\bwith\s+(?:\w+\s+)?{name}\b|\b{name}\s+and\s+I\b|\b{name}\s+(?:was|were)\s+(?:there\s+)?"
                rf"(?:too|also)\b", text):
            continue
        for item in reading["new_activities"] + reading["updates"]:
            item["with_whom"] = [p for p in item["with_whom"]
                                 if name.lower() not in words(person_name(p) if isinstance(p, dict) else str(p))]
        # (that answers "was Bas there too?": the company is not asked again, also when the message goes on with
        # the way home)
        goal = state["agenda"].get("goal") or {}
        event = state["events"].get(goal.get("event_id"))
        if event and goal.get("kind") == "fields" and "with_whom" in goal.get("fields", []) \
                and name.lower() in words(goal.get("hint") or "") and event["status"]["with_whom"] == "not_asked":
            event["status"]["with_whom"] = "unknown_after_asking"


# (not dozing: "we both dozed on the couch till the call" is a nap, live chat 26)
SNOOZE = re.compile(r"^(snooz\w*|staying in bed|stayed in bed|lying in bed|lay in bed|lazing in bed)\b", re.I)


def snoozed_until(reading, text):
    """'alarm 8, snoozed till 8.20 oops': Qwen gave 'waking up' 08:20 and 'snoozing' 08:00-08:20, and the clocks went
    to neither (live chat 24). Snoozing or lying in bed until a time is the waking up at that time: one activity."""
    for snooze in [a for a in reading["new_activities"] if SNOOZE.match(a["label"].strip())]:
        until = re.search(r"\b(?:snooz\w*|doz\w*|stayed\s+in\s+bed|lay\s+in\s+bed|lazed\s+in\s+bed)\b[^.;!?]{0,20}?"
                          r"\b(?:until|till|til)\s+(?:about\s+|around\s+|like\s+)?(\d{1,2})(?:[:.](\d{2}))?", text, re.I)
        # (only with the time it lasted until: that is when they got up)
        if not until:
            continue
        clock = snooze["end"] if snooze["end"] and until and clock_said(snooze["end"], until.group(0)) else None
        if clock is None and until and int(until.group(1)) < 13:
            clock = f"{int(until.group(1)):02d}:{int(until.group(2) or 0):02d}"
        wake = next((a for a in reading["new_activities"] if WAKE.search(a["label"]) and a is not snooze), None)
        reading["new_activities"].remove(snooze)
        if wake is None:
            wake = {**snooze, "label": "waking up", "refer_as": "waking up", "type": "personal_care",
                    "importance": "minor", "end": None, "duration": None}
            reading["new_activities"].insert(0, wake)
        if clock:
            wake.update(start=clock, end=None, duration=None, time_words=until.group(0) if until else wake["time_words"])
            wake["what"] = [t for t in wake["what"] if not re.search(r"alarm", t, re.I)]


def no_company(state, reading, text):
    """'no, Ruben came home when it was almost ready', asked "was anyone with you?" about the cooking: Qwen gave Ruben
    to the cooking (live chat 21). An answer that opens with 'no' to a question about company says nobody was there;
    a person named in it came or went at another moment, unless 'with' them, 'X and I' or 'X too' is said."""
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    # (also with the food asked with it: "Was anyone with you? And what did you cook?")
    if goal.get("kind") != "fields" or focus not in state["events"] \
            or [f for f in goal.get("fields") or [] if f != "what"] != ["with_whom"] \
            or not re.match(r"\W*(?:no|nope|nah|not really)\b(?!\s+(?:idea|clue))", text, re.I) \
            or re.search(r"\bwith\b|\b(?:and\s+I|too|also|joined|came\s+along|as\s+well)\b", text, re.I):
        return
    update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
    if update is None:
        update = blank_update(focus)
        reading["updates"].append(update)
    update.update(with_whom=[], alone=True)


def others_doing(state, reading, text):
    """'about half an hour, Jake made pasta for both of us': what someone else did is not an activity of the
    person (live chat 6, 4 December: 'making pasta' with Jake was saved at 22:00). What they made goes to the meal.
    Live chat 8: "Carmen cooked the fish for lunch at 1:30" is Pedro's lunch at 13:30 with Carmen; "at 5 our daughter
    dropped off our granddaughter Emma, we took her to the playground" -- the playground starts at 5, and the
    daughter, who left, is not company there. Qwen's 'visiting granddaughter' (nobody said 'visit') is dropped."""
    # "my husband come home at 18.00 and we eat all 4": Qwen saved 'husband coming home' as an activity (live chat
    # 37). Someone else arriving is no activity of the person; its clock and that person go to what is told right
    # after it in the sentence, with 'we'.
    for activity in list(reading["new_activities"]):
        arrival = re.match(rf"(?:my\s+|our\s+)?({PERSON_NOUNS}|(?-i:[A-Z][a-z]+))\s+(?:coming|arriving|getting|returning)"
                           rf"\s+(?:back\s+)?(?:home|back)\b", activity["label"].strip(), re.I)
        said = arrival and re.search(rf"\b(?:my\s+|our\s+)?{re.escape(arrival.group(1))}\s+(?:come|came|comes|arrive|"
                                     rf"arrived|arrives|got|gets|get|returned)\s+(?:back\s+)?(?:home|back)\b", text, re.I)
        if not said:
            continue
        reading["new_activities"].remove(activity)
        rest = re.match(r"[^.;!?]*", text[said.end():]).group(0)
        after = next((a for a in sorted(reading["new_activities"], key=lambda a: mentioned_at(a, text))
                      if said.end() <= mentioned_at(a, text) <= said.end() + len(rest)), None)
        # (or named earlier and told there by its verb: 'dinner' "eat dinner" for "... and we eat all 4")
        after = after or next((a for a in reading["new_activities"] if (a.get("description") or "").split()
                               and re.search(rf"\b{re.escape(a['description'].split()[0])}\b", rest, re.I)), None)
        if after is not None and re.search(r"\bwe\b|\btogether\b|\ball\b", rest, re.I):
            who = said.group(0).split()[0] if said.group(0).lower().startswith(("my ", "our ")) else ""
            who = f"{who} {arrival.group(1)}".strip()
            if not any(arrival.group(1).lower() in person_name(p).lower() for p in after["with_whom"]):
                after["with_whom"] = [*after["with_whom"], {"mention": who, "person": who}]
            after["alone"] = False
            if not after["start"] and activity["start"]:
                after["start"], after["time_words"] = activity["start"], activity["time_words"] or said.group(0)
    # An activity named by a person and a doing that was not said ('visiting granddaughter')
    for activity in list(reading["new_activities"]):
        label = words(activity["label"])
        persons = {w for p in activity["with_whom"] for w in words(person_name(p))}
        doing = [w for w in label if w not in STOPWORDS and w not in LIGHT_VERBS and w not in persons
                 and not re.fullmatch(PERSON_NOUNS + r"|granddaughter|grandson|grandchildren|grandkids", w)]
        named = [w for w in label if w in persons or re.fullmatch(PERSON_NOUNS + r"|granddaughter|grandson|grandchildren|grandkids", w)]
        # (a visit is said "came by/over", "stopped by", "dropped in": "at 9 my girlfriend Lea came by with coffee
        # and stayed for an hour", live chat 11)
        visit = any(w.startswith("visit") for w in doing) and re.search(
            r"\b(came|come|comes|stopped|dropped|popped|swung)\s+(by|over|in|round|around)\b", text, re.I)
        if named and doing and not visit and not any(
                re.search(rf"\b{re.escape(w[:-3] if w.endswith('ing') and len(w) > 5 else w[:4])}", text, re.I)
                or re.search(rf"\b{re.escape(PAST_FORMS.get(w, w))}\b", text, re.I) for w in doing):
            reading["new_activities"].remove(activity)
    meals = [u for u in reading["updates"] if state["events"].get(u["event_id"], {}).get("event_type") == "meal"] + \
        [a for a in reading["new_activities"] if a["type"] == "meal"]
    for activity in list(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        # (a meal made by someone else is the meal told or asked about, when there is one)
        if spot >= len(text) or (activity["type"] == "meal" and not [m for m in meals if m is not activity]):
            continue
        subject = re.search(r"(?:^|[,.;!?]\s*|\band\s+|\bthen\s+|\b(?:at|around|by)\s+\d{1,2}(?:[:.]\d{2})?\s+)"
                            r"((?-i:[A-Z][a-z]+)|he|she|they|(?:my|our|his|her|their)\s+[a-z]+)\s+(?:\w+\s+)?$",
                            text[max(0, spot - 40):spot], re.I)
        # (a name only when it is a person of the day: not "Baked bread.")
        people = {person_name(p).lower() for e in state["events"].values() for p in e["with_whom"]} | \
            {person_name(p).lower() for a in reading["new_activities"] + reading["updates"] for p in a["with_whom"]}
        if subject and subject.group(1)[0].isupper() and not any(subject.group(1).lower() in words(p) for p in people):
            subject = None
        # (nor a name the person did it to: "From 7 I got Luca and Yara ready for school", live test as Sofia,
        # 9 December: dropped as Yara's doing)
        if subject and re.search(r"\b(?:I|we)\s+(?:\w+\s+)?[a-z]+\s+(?:(?-i:[A-Z][a-z]+)|(?:my|our)\s+[a-z]+)\s+and\s+$",
                                 text[max(0, spot - 60):max(0, spot - 40) + subject.start(1)], re.I):
            subject = None
        # (nor an article that is also in a person's name: "The ceremony was at 11" with 'the bride', live chat 34)
        if not subject or subject.group(1).lower() in ("i", "we", "then", "after", "before", "and", "so", "later",
                                                       "the", "a", "an", "this", "that") \
                or re.search(r"\b(and|with)\s+(I|me)\b", text[spot:spot + 40]):
            continue
        # (what woke the person: "my phone woke me at 4:10" is their waking up, live chat 20)
        if WAKE.search(activity["label"]) and re.match(r"\w+\s+(me|us)\b", text[spot:spot + 20], re.I):
            continue
        who = subject.group(1)
        # (a ride given to the person is the person's trip: "my daughter drove me home, we were back by 6", live chat
        # 23: the drive was dropped and its 18:00 went to the television)
        ride = re.match(r"(drove|drives|took|takes|brought|walked|biked|cycled|gave)\s+(me|us)\b(?:\s+a\s+(?:lift|ride))?"
                        r"(?:\s+(?:back\s+)?(home|to\s+(?:the\s+|my\s+|our\s+)?[a-z]+))?", text[spot:spot + 50], re.I)
        if ride:
            goes = (ride.group(3) or "").lower()
            goes = re.sub(r"^to\s+(?:the\s+|my\s+|our\s+)?", "", goes)
            verb = {"drove": "driving", "drives": "driving", "biked": "biking", "cycled": "cycling",
                    "walked": "walking"}.get(ride.group(1).lower(), "going")
            label = f"{verb} {'home' if goes == 'home' else 'to ' + goes}" if goes else f"{verb} with {who}"
            activity.update(label=label, refer_as=label, type="travel", importance="minor",
                            where=["home"] if goes == "home" else ([goes] if goes else activity["where"]))
            if not any(who.lower() in str(p).lower() for p in activity["with_whom"]):
                activity["with_whom"] = [*activity["with_whom"], {"mention": who, "person": who}]
            continue
        # (a call to the person is the person's call: "Then my grandson called, half an hour", live chat 36: dropped
        # as the grandson's doing and its length went to the tea)
        # (also "called on the landline", live test as Henk, 8 December)
        if re.match(r"(?:called|phoned|rang|facetimed|skyped|video[- ]?called)(?:\s+(?:me|us))?(?=\s*(?:[.,;!?:]|$|and\b"
                    r"|at\b|for\b|around\b|about\b|on\b|from\b|to\s+(?:say|tell)\b))", text[spot:spot + 40], re.I):
            # (only the call of the one who called: not the calls to Annie and Kees told right after it, whose 'call'
            # is found at the same word)
            caller = re.sub(r"^(?:my|our|his|her|their)\s+(?:\w+\s+)?", "", who, flags=re.I).lower()
            if activity["with_whom"] and not any(caller in person_name(p).lower() or caller in str(p.get("mention")
                                                 if isinstance(p, dict) else p).lower() for p in activity["with_whom"]):
                continue
            name =person_name(activity["with_whom"][0]) if activity["with_whom"] and person_name(
                activity["with_whom"][0]) not in ("?", "PERSON") else who
            label = f"call with {re.sub(r'^(my|our|his|her|their)\s+', '', name, flags=re.I)}"
            activity.update(label=label, refer_as=f"the {label}", type="communication",
                            with_whom=[{"mention": who, "person": name}], alone=False)
            continue
        # "at 3 my mom brought medicine and stayed until 5": someone who stayed was a visit, with them (live chat 12:
        # dropped as the mother's own doing)
        if re.search(r"\b(stayed|stays|hung out|sat with)\b", text[spot:spot + 60], re.I) \
                and not re.search(r"[.;!?]", text[spot:spot + 60].split("stay")[0]):
            name = person_name(activity["with_whom"][0]) if activity["with_whom"] else who
            activity.update(label=f"visit from {name}", refer_as=f"the visit from {name}", type="social",
                            importance="major")
            if not activity["with_whom"]:
                activity["with_whom"] = [{"mention": who, "person": who}]
            continue
        reading["new_activities"].remove(activity)
        # "Carmen cooked the fish for lunch at 1:30": the person's meal
        named_meal = re.search(r"\bfor\s+(breakfast|brunch|lunch|dinner|supper)\b", text[spot:spot + 40], re.I)
        if COOKING.search(activity["label"] + " " + activity["description"] + " " + text[spot - 15:spot + 10]) \
                and named_meal and not any(re.search(rf"\b{named_meal.group(1)}\b", a["label"], re.I)
                                           for a in reading["new_activities"]) \
                and not any(re.search(rf"\b{named_meal.group(1)}\b", e["event_label"], re.I)
                            for e in state["events"].values()):
            meal = {**activity, "label": named_meal.group(1).lower(), "refer_as": f"your {named_meal.group(1).lower()}",
                    "type": "meal", "importance": "major", "start": None, "end": None, "duration": None,
                    "with_whom": [], "where": list(activity["where"]), "what": list(activity["what"])}
            reading["new_activities"].append(meal)
            meals.insert(0, meal)
        meal = next((m for m in meals if m is not activity), None)
        if meal is not None and COOKING.search(activity["label"] + " " + activity["description"] + " "
                                               + text[max(0, spot - 15):spot + 10]):
            meal["what"] = list(dict.fromkeys([*meal["what"], *activity["what"]]))
            if who[0].isupper() and not any(person_name(p).lower() == who.lower() for p in meal["with_whom"]):
                meal["with_whom"] = [*meal["with_whom"], {"mention": who, "person": who}]
                meal["made_by"] = who     # (kept by keep_what_was_said: told with the meal)
        # its time goes to what the person did next ("at 5 our daughter dropped off Emma, we took her to the
        # playground")
        later = sorted([a for a in reading["new_activities"] if spot < mentioned_at(a, text) < len(text)],
                       key=lambda a: mentioned_at(a, text))
        if activity["start"] and later and later[0]["type"] != "meal" and clock_said(activity["start"], text)                 and not (later[0]["start"] and clock_said(later[0]["start"], text)):
            later[0]["start"], later[0]["handed_start"] = activity["start"], True
        # and someone who only did that is not company in the rest of the message (unless named there)
        if not who[0].isupper():
            for other in reading["new_activities"]:
                part = text[mentioned_at(other, text):mentioned_at(other, text) + 40] \
                    if mentioned_at(other, text) < len(text) else ""
                other["with_whom"] = [p for p in other["with_whom"]
                                      if not (set(words(who)) - {"my", "our", "his", "her", "their"}) <= set(words(person_name(p)))
                                      or re.search(re.escape(who), part, re.I)]


def gone_people(reading, text):
    """'after Emma left we watched the news' (live chat 8: the news was saved with Emma). Who left is not company
    of what is told after that."""
    for match in re.finditer(r"\b(?:after|once|when|since)\s+(?:my\s+|our\s+|the\s+)?(\w+)\s+(?:had\s+)?"
                             r"(?:left|went home|had gone|was gone|got picked up|was picked up)\b", text, re.I):
        name = match.group(1).lower()
        for activity in reading["new_activities"]:
            if mentioned_at(activity, text) > match.start():
                activity["with_whom"] = [p for p in activity["with_whom"] if name not in words(person_name(p))
                                         and name not in words(str(p.get("mention", "")) if isinstance(p, dict) else "")]


def updated_and_new(state, reading):
    """"Almost right! ... and we went to sleep together, Gerda and I", after the summary: Qwen gave the known
    'sleeping' Gerda and also made a new 'going to sleep' without any time, which was saved and asked about (live
    test as Henk, 8 December). A new activity without a time, named like a known activity this same message
    changes, is that one: its people and things go to the change."""
    for activity in list(reading["new_activities"]):
        if activity.get("start") or activity.get("end") or activity.get("duration"):
            continue
        # (only a correction: "Almost right! ...")
        same = [u for u in reading["updates"] if u["event_id"] in state["events"] and u.get("correction")
                and names_event(activity["label"], state["events"][u["event_id"]])]
        if len(same) != 1:
            continue
        reading["new_activities"].remove(activity)
        update = same[0]
        for key in ("with_whom", "with_what", "what", "where"):
            update[key] = (update.get(key) or []) + [x for x in activity.get(key) or [] if x not in (update.get(key) or [])]
        if update["with_whom"]:
            update["alone"] = False


def alone_of_new(state, reading, text):
    """"Half an hour. After breakfast I read the newspaper on my own", asked how long breakfast took (with Gerda):
    Qwen made breakfast alone (live test as Henk, 8 December). An 'on my own' said only in sentences that tell a new
    activity, and not the known one, is that new activity's, not the known one's."""
    sentences = [(m.start(), m.end()) for m in re.finditer(r"(?:[^.;!?]|\.(?=\d))+", text)]
    alone = [m.start() for m in ALONE.finditer(text)]
    if not alone:
        return
    for update in reading["updates"]:
        event = state["events"].get(update["event_id"])
        if not event or not update.get("alone") or update.get("with_whom") or not event.get("with_whom"):
            continue
        owners = []
        for spot in alone:
            begin, end = next(((b, e) for b, e in sentences if b <= spot < e), (0, len(text)))
            new = [a for a in reading["new_activities"] if begin <= mentioned_at(a, text) < end]
            # (the known one named there only as the time it came after: "After breakfast I read ...")
            said = re.sub(r"^\W*(?:and\s+|then\s+|so\s+)?after\s+(?:the\s+|my\s+|our\s+)?[a-z]+", "", text[begin:end],
                          flags=re.I)
            if not new or names_event(said, event):
                break
            owners.append(new[0])
        else:
            update["alone"] = False
            for activity in owners:
                if not activity["with_whom"]:
                    activity["alone"] = True


def solo_clause(reading, text):
    """'we played FIFA until 10 and I went to bed around 11:30 after reading a bit': Jake was given to the bed and to
    the reading (live chat 6). In a clause told with 'I', and no 'we' or name, the person was on their own there."""
    cuts = [0] + [m.end() for m in CLAUSE_CUT.finditer(text)] + [len(text) + 1]
    for activity in reading["new_activities"]:
        spot = mentioned_at(activity, text)
        if spot >= len(text) or not activity["with_whom"]:
            continue
        begin = max(c for c in cuts if c <= spot)
        end = min(c for c in cuts if c > spot)
        clause = text[begin:end]
        # ("then Carmen and I drove to the market": the 'and' joins the two of them, live chat 8)
        if re.search(r"(?-i:[A-Z][a-z]+)\s+and\s*$", text[:begin]):
            continue
        if not re.search(r"\bI\b", clause) or re.search(r"\b(we|us|together|both|with|him|her|them)\b", clause, re.I):
            continue
        # (nor one said in a sentence told with 'we': "my husband come home at 18.00 and we eat all 4", live chat 37,
        # 'eating dinner' found at "After I cook dinner")
        # (or "Jan and Wim were there too": 'there' is where the activity told before was, live chat 45)
        together = [s for s in re.findall(r"(?:[^.;!?]|\.(?=\d))+", text)
                    if re.search(r"\b(?:we|together)\b|\b(?:were|was)\s+(?:also\s+)?there\b"
                                 # (or "just me and the patient", live test as Daan, 8 December)
                                 r"|\bme\s+and\b|\band\s+me\b", s, re.I)]
        # (or a 'with ...' clause later in its sentence, before another activity: "At 2 I discharged a patient in room
        # 8, half an hour, with the patient and his wife", live test as Daan, 8 December)
        sentence_end = min([m.start() for m in re.finditer(r"[.;!?](?:\s|$)", text) if m.start() >= end] + [len(text)])
        others = [mentioned_at(a, text) for a in reading["new_activities"]
                  if a is not activity and spot < mentioned_at(a, text) < sentence_end]
        stop = min(others + [sentence_end])
        later = [text[c:stop] for c in cuts if end <= c < stop]
        # (also after the rest of its name: "I had coffee and | cake with my neighbour Willem", live test as Henk)
        together += [part for part in later if re.match(r"\W*(?:[a-z]+\s+){0,2}with\b", part, re.I)]
        activity["with_whom"] = [p for p in activity["with_whom"]
                                 if re.search(rf"\b{re.escape(person_name(p))}\b", clause, re.I)
                                 or any(re.search(rf"\b{re.escape(person_name(p))}\b", s, re.I) for s in together)]


PERSON_NOUNS = (r"team|colleagues?|coworkers?|co-workers?|friends?|family|kids|children|boyfriend|girlfriend|wife|"
                r"husband|partner|mom|mum|mother|dad|father|parents|sister|brother|roommates?|flatmates?|classmates?|"
                r"boss|clients?|manager|grandma|grandpa|grandmother|grandfather|son|daughter|baby|neighbou?rs?|cousins?|"
                r"aunt|uncle|students?|teacher|group")
WITH_PERSON = re.compile(rf"\bwith\s+((?:my|our|the|a|some|two|three)\s+(?:\w+\s+)?(?:{PERSON_NOUNS})\b(?:\s+(?-i:[A-Z][a-z]+))?"
                         rf"|(?-i:[A-Z][a-z]+)(?:\s+and\s+(?-i:[A-Z][a-z]+))?)", re.I)


def company_from_text(state, reading, text):
    """'had standup with my team at 9:30 on zoom': Qwen sometimes leaves the company out (live chat 7, one run of
    two). A person said with 'with' in the activity's own clause is its company; 'alone' answering the question
    about company is the activity in focus (Qwen gave 'alone' to nobody)."""
    cuts = [0] + [m.end() for m in CLAUSE_CUT.finditer(text)] + [len(text) + 1]
    # 'alone' said in another sentence is not this activity's ("alone, just me and the patients. between 11 and
    # lunch I had a quick break", live chat 10)
    sentences = [0] + [m.end() for m in re.finditer(r"[.;!?]\s", text)] + [len(text) + 1]
    for activity in reading["new_activities"]:
        spot = mentioned_at(activity, text)
        if activity["alone"] and spot < len(text):
            own = text[max(s for s in sentences if s <= spot):min(s for s in sentences if s > spot)]
            # (only when that sentence names someone: "... called my daughter"; "I just scrolled on my phone" after
            # "alone." stays alone, live chat 6)
            if not ALONE.search(own) and re.search(r"\b(my|our|his|her)\s+(?:\w+\s+)?(?:" + PERSON_NOUNS + r"|daughter|"
                                                    r"son|mom|mum|dad|wife|husband|friend|kids?)\b|\b(we|us|with)\b",
                                                    own, re.I):
                activity["alone"] = False
    for activity in reading["new_activities"]:
        spot = mentioned_at(activity, text)
        if activity["with_whom"] or activity["alone"] or spot >= len(text):
            continue
        clause = text[max(c for c in cuts if c <= spot):min(c for c in cuts if c > spot)]
        match = WITH_PERSON.search(clause)
        # (not the company of the activity referred to: "After the call with my sister I cooked dinner", live chat 33)
        if match and re.search(r"\b(?:after|before|since)\s+(?:the|my|our|that)\s+\w+(?:\s+\w+)?\s*$",
                               clause[:match.start()], re.I):
            match = None
        # (nor the company of the one played until it: "played fortnite with Ollie online till dinner", live chat 48)
        begin = max(c for c in cuts if c <= spot)
        if match and begin + match.start() < spot and re.search(r"\b(?:till|until|til|before)\b",
                                                                text[begin + match.end():spot], re.I):
            match = None
        if match and match.group(1).split()[0] not in ("I", "Then", "And", "So"):
            person = match.group(1).strip()
            # (two names are two people: "lunch with Dev and Ollie at 12", live chat 48)
            people = re.split(r"\s+and\s+", person) if re.fullmatch(r"(?-i:[A-Z][a-z]+)\s+and\s+(?-i:[A-Z][a-z]+)",
                                                                    person) else [person]
            activity["with_whom"] = [{"mention": p, "person": p} for p in people]
            # (and not of a known one Qwen gave them to, when they are said only there: the school, live chat 48)
            for update in reading["updates"]:
                if update["with_whom"] and all(len(re.findall(rf"\b{re.escape(p)}\b", text)) == 1 for p in people):
                    update["with_whom"] = [q for q in update["with_whom"] if person_name(q) not in people]
    goal = state["agenda"].get("goal") or {}
    focus = goal.get("event_id")
    if goal.get("kind") == "fields" and "with_whom" in goal.get("fields", []) and focus in state["events"] \
            and (ALONE.search(text.split(".")[0])
                 # ("no, everyone was asleep" to "was anyone with you?", live chat 10)
                 or re.match(r"\W*(no|nope|nah|nobody|no one|noone)\b(?!\s+(?:wait|sorry|actually))", text, re.I)) \
            and not re.search(r"\b(with|we|together|helped|joined|at first)\b", text.split(".")[0], re.I):
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = {"event_id": focus, "correction": False, "start": None, "end": None, "duration": None,
                      "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                      "with_whom": [], "alone": False}
            reading["updates"].append(update)
        update["alone"] = True
    # "on the couch with Ilse, Joost had gone home by then", asked where the news was and if Joost was there: Qwen
    # gave nothing (live chat 17). A person 'with' in the first clause of the answer, nothing new told, is company.
    first = re.split(r"[,.;!?]", text)[0]
    company = WITH_PERSON.search(first)
    if goal.get("kind") == "fields" and "with_whom" in goal.get("fields", []) and focus in state["events"] \
            and not reading["new_activities"] and company and company.group(1).split()[0] not in ("I", "Then", "And", "So") \
            and not ALONE.search(text) and not any(
                names_event(w, e) for r, e in state["events"].items() if r != focus
                for w in words(text) if len(w) > 3 and w not in STOPWORDS and w != "home"):
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        if update is None:
            update = blank_update(focus)
            reading["updates"].append(update)
        if not update["with_whom"]:
            person = company.group(1).strip()
            update["with_whom"] = [{"mention": person, "person": person}]
            update["alone"] = False
    # "on the terrace, just me", asked where setting the table was: Qwen gave nothing (live chat 8). The place said
    # at the start of the answer, with no other activity told, is the focus's place.
    if goal.get("kind") == "fields" and "where" in goal.get("fields", []) and focus in state["events"] \
            and not reading["new_activities"] and not state["events"][focus]["where"]:
        update = next((u for u in reading["updates"] if u["event_id"] == focus), None)
        match = re.match(r"\W*(?:(?:it was|we were|i was|that was|just)\s+)?(?=(?:in|at|on|inside)\s)", text, re.I)
        place = PLACE_SAID.search(text, match.end(), len(text.split(",")[0].split(".")[0])) if match else None
        if place and not NOT_PLACES.match(place.group(1)) and not (update and update["where"]):
            if update is None:
                update = {"event_id": focus, "correction": False, "start": None, "end": None, "duration": None,
                          "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
                          "with_whom": [], "alone": False}
                reading["updates"].append(update)
            update["where"] = [place.group(1).lower()]


def trip_within(reading, text):
    """'a lunch break at 1 where I walked to the bakery and ate a sandwich in the park': the walk is part of the
    lunch break and starts with it (live chat 7: it stayed without a time)."""
    for trip in reading["new_activities"]:
        if trip["type"] != "travel" or trip["start"] or mentioned_at(trip, text) >= len(text):
            continue
        spot = mentioned_at(trip, text)
        holder = max((a for a in reading["new_activities"] if a is not trip and a["start"]
                      and mentioned_at(a, text) < spot), key=lambda a: mentioned_at(a, text), default=None)
        if holder is not None and re.search(r"\b(where|when|during which|in which)\b",
                                            text[mentioned_at(holder, text):spot], re.I) \
                and not re.search(r"[,.;!?]", text[mentioned_at(holder, text):spot]):
            trip["start"] = holder["start"]


def what_is_activity(reading, text):
    """'then I admitted two new patients and wrote reports until the evening handover at 6': Qwen gave 'wrote
    reports' as what the admitting was (live chat 10). A 'what' told as its own doing after 'and/then' is an
    activity of its own, after the one it was given to."""
    ings = {past: ing for ing, past in PAST_FORMS.items()}
    # (what a known activity was is not the doings told as activities of their own: the shift's 'gave medication')
    for update in reading["updates"]:
        update["what"] = [t for t in update["what"] if not (
            re.match(r"([a-z]+)\s+\w+", t.strip(), re.I)
            and (t.split()[0].lower() in ings or t.split()[0].lower().endswith("ed"))
            and re.search(rf"\b(?:i|we|and|then)\s+{re.escape(t.split()[0])}\b", text, re.I))]
    for activity in list(reading["new_activities"]):
        spot = mentioned_at(activity, text)
        if spot >= len(text):
            continue
        for thing in list(activity["what"]):
            m = re.match(r"([a-z]+)\s+([a-z]+(?:\s+[a-z]+)?)$", thing.strip(), re.I)
            doing = ings.get(m.group(1).lower()) if m else None
            told = re.compile(rf"\b(?:and|then)\s+(?:i\s+|we\s+)?{re.escape(m.group(1))}\b[^,.;]*", re.I).search(
                text, spot) if doing else None
            # (in this activity's own part of the message, before the next activity told)
            following = [mentioned_at(a, text) for a in reading["new_activities"] if spot < mentioned_at(a, text) < len(text)]
            if not told or (following and told.start() > min(following)):
                continue
            activity["what"].remove(thing)
            # (its description no longer tells the other doing, or the two look like one activity told twice)
            activity["description"] = re.split(rf"\s*(?:,|\band\b|\bthen\b)\s*(?:i\s+|we\s+)?{re.escape(m.group(1))}\b",
                                               activity["description"], maxsplit=1, flags=re.I)[0]
            if any(a["label"] == f"{doing} {m.group(2).lower()}" for a in reading["new_activities"]):
                continue
            new = {"label": f"{doing} {m.group(2).lower()}", "refer_as": f"{doing} {m.group(2).lower()}",
                   "type": activity["type"], "importance": "major", "description": thing.strip(),
                   "start": None, "end": None, "duration": None, "time_words": None, "approximate": False,
                   "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False}
            # (until another activity of the message: its start)
            until = re.search(r"\b(?:until|till)\s+(?:the\s+|my\s+)?(\w+)", told.group(0), re.I)
            target = next((a for a in reading["new_activities"] if until and a["start"]
                           and any(w[:4] == until.group(1).lower()[:4] for w in words(a["label"]))), None)
            if target:
                new["end"] = target["start"]
                if activity["end"] == target["start"]:
                    activity["end"] = None
            reading["new_activities"].insert(reading["new_activities"].index(activity) + 1, new)


def leaving_is_trip(state, reading):
    """'actually I left at 5:45, not 5:40, the drive is about 25 minutes': Qwen made 'leaving' an activity with the
    5:45 it also gave to the drive, and the drive lost it (live chat 10). Leaving is the start of the trip."""
    for activity in list(reading["new_activities"]):
        if not re.fullmatch(r"(leaving|left|departing|heading out|setting off|going out)(\s+(home|the house|"
                            r"for \w+))?", activity["label"].strip(), re.I):
            continue
        # ("left the house at 8.45, coffee was like 5 min, train 9.05 to 9.35", the coffee at the station and the train
        # known without times: Qwen made 'leaving the house', saved at 20:45, live chat 24). The first activity known
        # without a time, before the timed ones that come later, starts then.
        untimed = [r for r in chronological(state) if not state["events"][r]["start"]
                   and not WAKE.search(state["events"][r]["event_label"])]
        if activity["start"] and untimed and not any(u["event_id"] == untimed[0] and u["start"]
                                                     and u["start"] != activity["start"] for u in reading["updates"]):
            reading["new_activities"].remove(activity)
            update = next((u for u in reading["updates"] if u["event_id"] == untimed[0]), None)
            if update is None:
                update = blank_update(untimed[0])
                reading["updates"].append(update)
            update.update(start=activity["start"], approximate=True, time_words=activity["time_words"])
            continue
        trips = [t for t in reading["new_activities"] if t is not activity and t["type"] == "travel"] + \
            [u for u in reading["updates"] if state["events"].get(u["event_id"], {}).get("event_type") == "travel"]
        if len(trips) != 1:
            continue
        reading["new_activities"].remove(activity)
        if activity["start"] and (not trips[0]["start"] or trips[0]["start"] == activity["start"]):
            trips[0]["start"] = activity["start"]


def within_shift(reading, text):
    """'my shift started at 6:30, the handover took 20 minutes and then I did the morning rounds until 9': the
    handover is the first part of the shift and starts with it (live chat 10: it stayed without a time)."""
    told = sorted([a for a in reading["new_activities"] if mentioned_at(a, text) < len(text)],
                  key=lambda a: mentioned_at(a, text))
    for holder, first in zip(told, told[1:]):
        if re.search(r"\b(shift|work|working|workday|school|office|day at)\b", holder["label"], re.I) \
                and holder["start"] and not (holder["end"] or holder["duration"]) \
                and not first["start"] and first["type"] != "travel" \
                and re.search(r"\b(started|starts|began|begins)\b", text[mentioned_at(holder, text):
                                                                         mentioned_at(first, text)], re.I):
            first["start"] = holder["start"]


def until_word_clock(reading, text):
    """'watched a movie until midnight': an end said as a word, in the activity's own clause (live chat 9: lost)."""
    cuts = [0] + [m.end() for m in CLAUSE_CUT.finditer(text)] + [len(text) + 1]
    for activity in reading["new_activities"]:
        spot = mentioned_at(activity, text)
        if spot >= len(text) or activity["end"] or activity["duration"]:
            continue
        clause = text[spot:min(c for c in cuts if c > spot + 1)]
        word = re.search(r"\b(?:until|till|til)\s+(?:about\s+|around\s+)?(midnight|noon|midday)\b", clause, re.I)
        if word:
            activity["end"] = "00:00" if word.group(1).lower() == "midnight" else "12:00"


def until_told(reading):
    """End an activity at the start of the other activity of the message named after 'until' (see own_clocks)."""
    for activity, word in reading.pop("_until_told", []):
        if activity["end"] or activity["duration"]:
            continue
        target = next((a for a in reading["new_activities"] if a is not activity and a["start"]
                       and any(w[:4] == word[:4] for w in words(a["label"]) if len(w) > 3)), None)
        if target is not None and (not activity["start"] or activity["start"] < target["start"]):
            activity["end"] = target["start"]


def someone_else(text, pos):
    """The words just before `pos` make another person the subject ('Marco got home', 'she drove')."""
    # (also 'my daughter': "until my daughter came home at half past five" is not the person's way home, live chat 23)
    subject = re.search(r"(?:^|[,.;!?]\s*|\band\s+|\bthen\s+|\bwhen\s+|\buntil\s+|\btill\s+|\bafter\s+|\bbefore\s+)"
                        r"((?-i:[A-Z][a-z]+)|he|she|they|(?:my|our|his|her)\s+(?!own\b)[a-z]+)\s+(?:\w+\s+)?$",
                        text[max(0, pos - 40):pos], re.I)
    return bool(subject) and subject.group(1) not in ("I", "Then", "After", "Before", "And", "So", "We", "Later", "When")


def others_doing_dropped(reading, text):
    """'made breakfast for the twins at 6:30 while my partner Eva showered': Qwen saved 'showering' (with Eva) as the
    person's own; and 'the baby woke us at 5:40' gave a 'baby woke' next to the waking up (live chat 19). What another
    person did, said with them as the subject, is not an activity of the person."""
    wakes = [a for a in reading["new_activities"] if WAKE.search(a["label"]) and not re.match(r"\w+\s+woke\b", a["label"])]
    for activity in list(reading["new_activities"]):
        if wakes and activity not in wakes and re.match(r"(?!i\b)[a-z]+\s+(woke|wakes|waking)\b", activity["label"], re.I):
            reading["new_activities"].remove(activity)
            continue
        # (not a meal someone else made: "Carmen cooked the fish for lunch" is their lunch too, live chat 8)
        if activity["type"] == "meal" or MEAL_WORD.search(activity["label"] + " " + activity.get("description", "")) \
                or COOKING.search(activity["label"]):
            continue
        verb = next((w for w in words(activity.get("told_as") or activity["label"])), "")
        forms = {verb, PAST_FORMS.get(verb, ""), verb[:-3] + "ed" if verb.endswith("ing") else "",
                 verb[:-3] + "d" if verb.endswith("ing") else ""} - {""}
        for match in re.finditer(r"\b(\w+)\b", text):
            if match.group(1).lower() not in forms:
                continue
            before = text[max(0, match.start() - 40):match.start()]
            subject = re.search(r"(?:^|[,.;!?]\s*|\band\s+|\bthen\s+|\bwhile\s+|\bwhen\s+|\bas\s+)"
                                r"((?:my|our|his|her)\s+\w+\s+(?-i:[A-Z][a-z]+)|(?-i:[A-Z][a-z]+)|he|she|they)\s+$",
                                before, re.I)
            # (nor a verb opening the sentence: "Started shooting the bride getting ready at 9", live chat 29)
            head = subject.group(1).split()[-1] if subject else ""
            # (nor an article: "The ceremony was at 11" dropped the ceremony, live chat 34)
            if subject and head not in ("I", "Then", "After", "Before", "And", "So", "We", "Later", "When", "While",
                                        "The", "A", "An", "This", "That", "My", "Our", "Their") \
                    and not re.fullmatch(r"\w+ed|began|got|kept|went|had|did|took|made|just|also|finally|still|"
                                         r"quickly|basically|literally|first", head.lower()) \
                    and head.lower() not in PAST_FORMS.values():
                reading["new_activities"].remove(activity)
                break


def until_elsewhere_dropped(reading, text):
    """'had no class til 13:00 so i slept in lol. made toast and coffee and watched an episode of a kdrama': Qwen
    started the kdrama at 13:00 (live chat 35). A clock said only as an 'until' in another sentence is not the start
    of an activity told in its own sentence."""
    sentences = [(m.start(), m.end()) for m in re.finditer(r"(?:[^.;!?]|\.(?=\d))+[.;!?]*", text)]
    for activity in reading["new_activities"]:
        # (waking up does start at an until: "Slept until 2 pm", live chat 33)
        if not activity.get("start") or activity.get("handed_start") or WAKE.search(activity["label"]):
            continue
        spot = mentioned_at(activity, text)
        own = next(((a, b) for a, b in sentences if a <= spot < b), None)
        if own is None or exact_clock_said(activity["start"], text[own[0]:own[1]]):
            continue
        # (what follows the until is right then: "... until 10:15. then a 20 min break", live chat 38)
        if re.match(r"\s*(?:and\s+)?then\b", text[own[0]:spot], re.I):
            continue
        heard = [m for m in re.finditer(r"\b(\d{1,2})(?:[:.](\d{2}))?\b", text)
                 if exact_clock_said(activity["start"], m.group(0))]
        if heard and all(re.search(r"\b(?:until|till|til)\s+(?:about\s+|around\s+)?$", text[max(0, m.start() - 15):m.start()],
                                   re.I) for m in heard):
            activity.update(start=None, end=None, duration=activity["duration"] if activity["duration"] and duration_said(
                {**activity, "start": None, "end": None}, text[own[0]:own[1]]) else None)


def others_clock_dropped(reading, text):
    """'Then bath for the kids and at 20.00 they go to bed': Qwen started the bath at 20:00 (live chat 37). A clock
    said only in a clause about someone else ('they', 'he', 'my husband'..., no 'I' or 'we') that does not name the
    activity is not its start."""
    cuts = [0] + [m.end() for m in re.finditer(r"[,;!?]|\.(?!\d)|\band\b|\bthen\b", text, re.I)] + [len(text) + 1]
    for activity in reading["new_activities"]:
        if not activity.get("start") or WAKE.search(activity["label"]):
            continue
        heard = [m for m in re.finditer(r"\b(\d{1,2})(?:[:.](\d{2}))?\b", text) if exact_clock_said(activity["start"], m.group(0))]
        if not heard:
            continue
        def others(m):
            clause = text[max(c for c in cuts if c <= m.start()):min(c for c in cuts if c > m.start())]
            # (the subject: at the start of the clause or right after the clock; not an arrival, whose time is what
            # follows: "my husband come home at 18.00 and we eat")
            return re.search(rf"(?:^\W*|\d\s+)(?:they|he|she|(?:my|our|the)\s+(?:{PERSON_NOUNS}))\s+\w+", clause.strip()
                             if not clause.strip().lower().startswith(("at ", "around ", "by ")) else
                             re.sub(r"^\w+\s+", "", clause.strip()), re.I) \
                and not re.search(r"\b(?:come|came|comes|arrive[sd]?|got\s+home|get\s+home|back)\b", clause, re.I) \
                and not re.search(r"\b(?:I|we|me|us)\b", clause) \
                and not any(w in words(clause) for p in activity["with_whom"] for w in words(person_name(p))
                            if w not in STOPWORDS and w not in ("my", "our")) \
                and not any(len(w) > 3 and w[:4] in {v[:4] for v in words(clause)} for w in words(activity["label"]))
        if all(others(m) for m in heard):
            activity.update(start=None, end=None if activity["duration"] else activity["end"], time_words=None)


def slept_in_dropped(reading, text):
    """'like 10ish? had no class til 13:00 so i slept in': Qwen made 'slept' 10:00-13:00 and Leolani asked "What time
    was the nap?" (live chat 35). Sleeping in is waking up late, not a sleep of its own."""
    if not re.search(r"\b(?:slept|sleep|sleeping)\s+in\b", text, re.I) \
            or re.search(r"\b(?:nap|napped|napping|dozed|fell asleep)\b", text, re.I) \
            or not any(WAKE.search(a["label"]) for a in reading["new_activities"]):
        return      # (alone it is the waking: "I slept in until 9:30", live chat 14)
    for activity in list(reading["new_activities"]):
        if re.fullmatch(r"(?:slept|sleep|sleeping)(?:\s+in)?", activity["label"].strip(), re.I):
            index = reading["new_activities"].index(activity)
            reading["new_activities"].remove(activity)
            # (what Qwen put in it is kept: "made toast and coffee" is the breakfast after it)
            food = [t for t in activity["what"] if BREAKFAST_FOOD.search(t)]
            if food and not any(a["type"] == "meal" for a in reading["new_activities"]):
                reading["new_activities"].insert(index, {
                    "label": "breakfast", "refer_as": "breakfast", "type": "meal", "importance": "major",
                    "description": food[0], "start": None, "end": None, "duration": None, "time_words": None,
                    "approximate": False, "where": [], "what": food, "with_what": [], "with_whom": [], "alone": False})


APPOINTMENT_AT = re.compile(r"\b(appointment|meeting|class|lesson|session|check-?up|consultation|interview)\b"
                            r"[^.;!?]*?\b(?:at|was at|for)\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


def appointment_split(reading, text):
    """'Drove to the doctor in town. Appointment at quarter past three, my knee. Twenty minutes or so.': Qwen made
    one 'driving to the doctor' 15:15-15:35 (live chat 36). The clock and length of an appointment told with a trip
    to it are the appointment's, an activity of its own right after the trip."""
    said = APPOINTMENT_AT.search(text)
    if not said or any(re.search(rf"\b{said.group(1)}", a["label"], re.I) for a in reading["new_activities"]):
        return
    for activity in reading["new_activities"]:
        trip = re.match(r"(?:driving|drove|drive|walking|walked|cycling|cycled|biking|riding|rode|going|went|taking"
                        r"|took)\b.*?\bto\s+(?:the\s+|my\s+)?([a-z]+)", activity["label"], re.I)
        if not trip or not activity.get("start") or not exact_clock_said(activity["start"], said.group(0)):
            continue
        place, kind = trip.group(1).lower(), said.group(1).lower()
        label = (f"{place}'s {kind}" if re.fullmatch(r"doctor|dentist|physio|vet|gp|optician|hairdresser|barber|"
                                                    r"lawyer|therapist|nurse|surgeon", place)
                 else f"{kind} at the {place}")
        # (a length said after the appointment is its own: "Appointment at 3:15. Twenty minutes or so.")
        length = activity["duration"] if activity["duration"] and duration_said(activity, text[said.start():]) else None
        reading["new_activities"].insert(reading["new_activities"].index(activity) + 1, {
            **activity, "label": label, "refer_as": f"the {label}", "description": said.group(0),
            "duration": length, "end": activity["end"] if length else None, "what": list(activity["what"]),
            "with_what": [], "handed_start": False})
        activity.update(start=None, end=None, duration=None, time_words=None, what=[])
        return


BREAKFAST_FOOD = re.compile(r"\b(toast|coffee|tea|eggs?|cereal|porridge|oatmeal|pancakes?|yogh?urt|croissants?|bread|"
                            r"muesli|granola|bagels?|fruit)\b", re.I)


def doing_in_what(reading, text):
    """'Got up at half 6, packed my gear, and drove to the venue': Qwen put 'packed my gear' in the drive's things and
    the packing was lost (live chat 29). A thing that is a doing in the past, said in the message and not the
    activity's own verb, is an activity of its own, in the order told."""
    irregular = {v: k for k, v in PAST_FORMS.items()}
    for activity in list(reading["new_activities"]):
        own = {w[:4] for w in words(activity["label"])}
        for thing in list(activity["what"]):
            match = re.fullmatch(r"\s*([a-z]+)\s+(.+?)\s*", thing, re.I)
            verb = match.group(1).lower() if match else ""
            # (not a thing of the activity itself: 'had dinner' of the dinner; nor a light verb: had, did, got)
            if not match or verb[:4] in own or not (verb in irregular or re.fullmatch(r"[a-z]{3,}ed", verb)) \
                    or verb in ("used", "needed", "wanted", "started", "finished", "tired", "bored", "had", "did",
                                "got", "was", "were", "went", "came", "ate", "drank", "took", "made") \
                    or {w[:4] for w in words(match.group(2)) if w not in STOPWORDS} & own \
                    or not re.search(rf"(?:^|[,;.!?]\s*|\band\s+|\bthen\s+|\bI\s+)(?:also\s+|just\s+)?"
                                     rf"{re.escape(thing.strip())}\b", text, re.I) \
                    or any(w[:4] == verb[:4] for a in reading["new_activities"] for w in words(a["label"])):
                continue
            # (its own clause: not "made scrambled eggs"; and the only one of its kind: 'passing out' next to resting)
            # (told before the activity, a step of its own: what is told after it may be done during it, "we rested
            # on the sofa and watched a movie")
            spot = text.lower().find(thing.strip().lower())
            if not spot < mentioned_at(activity, text) < len(text) or any(a is not activity and mentioned_at(a, text) < len(text) and abs(
                    mentioned_at(a, text) - text.lower().find(thing.strip().lower())) <= 3
                   for a in reading["new_activities"]):
                continue
            if verb in irregular:
                doing = irregular[verb]
            elif verb.endswith("ied"):
                doing = verb[:-3] + "ying"
            else:
                doing = verb[:-2] + "ing"        # (packed, planned, baked: packing, planning, baking)
            activity["what"].remove(thing)
            reading["new_activities"].insert(reading["new_activities"].index(activity), {
                "label": f"{doing} {match.group(2)}", "refer_as": f"{doing} {match.group(2)}", "type": "household",
                "importance": "minor", "description": thing.strip(), "start": None, "end": None, "duration": None,
                "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [], "with_whom": [],
                "alone": False})


def doing_of(verb):
    """The -ing form of a told verb, past or present: 'packed' -> 'packing', 'get' -> 'getting', 'shower' ->
    'showering', 'make' -> 'making', 'ate' -> 'eating'."""
    verb = verb.lower()
    irregular = {v: k for k, v in PAST_FORMS.items()}
    if verb in irregular:
        return irregular[verb]
    for doing in (verb + "ing", verb[:-1] + "ing", verb + verb[-1:] + "ing"):
        if doing in PAST_FORMS:
            return doing
    if verb.endswith("ied"):
        return verb[:-3] + "ying"
    if re.fullmatch(r"[a-z]{3,}ed", verb):
        return verb[:-2] + "ing"            # (packed, planned, baked: packing, planning, baking)
    if verb.endswith("e") and not verb.endswith("ee"):
        return verb[:-1] + "ing"
    if re.fullmatch(r"[^aeiou]*[aeiou][bdgmnpt]", verb):
        return verb + verb[-1] + "ing"
    return verb + "ing"


def umbrella_split(reading, text):
    """'I get the kids dressed and I shower quick, 10 minutes': Qwen made one 'getting ready' 10 minutes (live chat
    37). An umbrella name nobody said, for a sentence of two doings ('... and I ...'), is those two activities; a
    length said after the second is its own."""
    for activity in list(reading["new_activities"]):
        if not UMBRELLA.search(activity["label"]) or UMBRELLA.search(text):
            continue
        for sentence in re.finditer(r"[^.;!?]+", text):
            pair = re.search(r"^\s*(?:then\s+|and\s+)?(?:I|we)\s+(\w+)\s+([^,]*?)\s*,?\s+and\s+(?:then\s+)?(?:I|we)\s+"
                             r"(\w+)\b([^,]*)", sentence.group(0), re.I)
            if not pair or any(mentioned_at(a, text) in range(sentence.start(), sentence.end())
                               for a in reading["new_activities"] if a is not activity):
                continue
            tail = sentence.group(0)[pair.end():]
            length = minutes_in(tail) if re.match(r"\s*,?\s*(?:about\s+|like\s+|maybe\s+)?\w+\s+(?:minutes?|mins?|hours?)",
                                                  tail, re.I) else None
            index = reading["new_activities"].index(activity)
            reading["new_activities"].remove(activity)
            for n, (verb, rest) in enumerate(((pair.group(1), pair.group(2)), (pair.group(3), pair.group(4)))):
                rest = re.sub(r"\s*\b(?:quick|quickly|fast|real quick)\b\s*$", "", rest.strip(), flags=re.I)
                label = f"{doing_of(verb)} {rest}".strip()
                reading["new_activities"].insert(index + n, {
                    **activity, "label": label, "refer_as": label, "description": f"{verb} {rest}".strip(),
                    "start": activity["start"] if n == 0 else None, "end": None, "time_words": None,
                    "duration": length if n == 1 else None, "what": [], "with_what": []})
            break


def add_trip_home(reading, text, state=None):
    """'I went back home and had something to eat': going home is an activity of its own (a trip),
    so the meal does not start right when the walk ended. The LLM often leaves the trip out."""
    match = HOME_TRIP.search(text)
    # ("Marco got home at 6:30, we went grocery shopping": Marco's way home, not the person's; live chat 7)
    if match and someone_else(text, match.start()):
        return
    # ("when I got home I took a long shower", the drive home known: that is when, not a second trip, live chat 20)
    if match and state and known_way_home(state) and re.search(
            r"\b(?:when|after|once|as\s+soon\s+as)\s+(?:I|we)\s+(?:got|came|arrived|was)\s+(?:back\s+)?home\b", text, re.I):
        return
    activities = reading["new_activities"]
    # (a trip elsewhere, or a doing 'at home', is no way home: "I bring the kids to school by bike ... After I come
    # back home and start working at 8.30, I work from home", live chat 37; a trip told after it is)
    if not match or not activities or any(
            (a["type"] == "travel" and (re.search(r"\bhome\b", a["label"] + " " + a["description"] + " "
                                                  + " ".join(a["where"]), re.I)
                                        or mentioned_at(a, text) >= match.start()
                                        or not to_place(a["label"])))
            or re.search(r"\bhome\b", a["label"], re.I)
            or (re.search(r"\bhome\b", a["description"], re.I) and not re.search(r"\bat\s+home\b", a["description"], re.I)
                # (not the sleep Qwen told it with: "took a taxi home and was asleep by 1", live chat 40)
                and not re.match(r"(?:sleep\w*|asleep|falling asleep|going to bed)$", a["label"].strip(), re.I))
            for a in activities):
        return
    # (or told with it by Qwen: 'sleeping' described "took a taxi home and was asleep by 1", live chat 40)
    later = [i for i, a in enumerate(activities) if mentioned_at(a, text) > match.start()
             or (mentioned_at(a, text) == match.start() and to_minutes(a.get("start")) is not None)]
    if not later:
        return  # nothing after going home in this message: the next answer will tell
    trip = {"label": "going home", "refer_as": "the way home", "type": "travel", "importance": "minor",
            "description": match.group(0).lower(), "start": None, "end": None, "duration": None,
            "time_words": None, "approximate": False, "where": [], "what": [], "with_what": [],
            "with_whom": [], "alone": False}
    # ("got home around 3, showered quick", asked when the shower was: the way home comes before it and ends then,
    # live chat 39: put after the nap told later)
    goal = (state or {}).get("agenda", {}).get("goal") or {}
    focus = (state or {}).get("events", {}).get(goal.get("event_id") or "")
    said = re.match(r"\s*(?:at|around|about|by|like)\s+(?:about\s+|around\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b"
                    r"(?!\s*(?:min|hour))", text[match.end():], re.I)
    if focus and goal.get("kind") == "fields" and not focus["start"] and 0 <= mentioned_at(
            {"label": focus["event_label"], "description": ""}, text) - match.end() <= 30:
        trip.update(precedes=goal["event_id"])
        if focus.get("after") in state["events"]:
            trip["follows"] = focus["after"]
        if said and int(said.group(1)) < 24:
            before = interval(state["events"][focus["after"]]) if focus.get("after") in state["events"] else None
            end = clock_in_context(int(said.group(1)), int(said.group(2) or 0), said.group(3),
                                   before[1] if before else None) % (24 * 60)
            trip["end"] = to_clock(end)
    # (its arrival said, the time it ends: "then my dad picked me up, got home 5:20", asked about lunch, live chat 48:
    # it was put right after the lunch)
    # (a bare hour after 'at': "I am back home at 5", live chat 49)
    arrived = re.match(r"\s*(?:(?:at|around|about|by|like)\s+(?:about\s+|around\s+)?(\d{1,2})(?:[:.](\d{2}))?|"
                       r"(\d{1,2})[:.](\d{2}))\s*(am|pm)?\b(?!\s*(?:min|hour))", text[match.end():], re.I)
    hour = int(arrived.group(1) or arrived.group(3)) if arrived else 24
    if not trip["end"] and hour < 24:
        minute = int(arrived.group(2) or arrived.group(4) or 0)
        known = [interval(e)[1] for e in (state or {}).get("events", {}).values() if interval(e)]
        trip["end"] = to_clock(clock_in_context(hour, minute, arrived.group(5),
                                                max(known) if known else None) % (24 * 60))
        trip["time_words"] = match.group(0) + arrived.group(0)
        # (after the latest known activity that ended by then: the practice until 17:00, not the lunch asked about)
        ended = [(interval(e)[1], r) for r, e in state["events"].items() if interval(e) and e["how_long"]
                 and interval(e)[1] <= to_minutes(trip["end"])] if state else []
        # (not with a new one told before it, which it follows: "I buy vegetables and chicken, I am back home at 5")
        # (that one then follows the latest known ended by then: the shopping after going to the supermarket)
        if ended and not activities[:later[0]]:
            trip["follows"] = max(ended)[1]
        elif ended and not activities[0]["start"] and not activities[0].get("follows"):
            activities[0]["follows"] = max(ended)[1]
        # (the arrival is not the end of what was told before it: 'shopping' until 17:00 for "I buy vegetables and
        # chicken, I am back home at 5", live chat 49)
        if len(re.findall(rf"\b{hour}\b", text)) == 1:
            for activity in activities[:later[0]]:
                if activity["end"] == trip["end"] and not activity["start"]:
                    activity.update(end=None, duration=None)
    activities.insert(later[0], trip)


def last_trip_home(state, reading, text):
    """'the groceries were right after the vet, maybe 40 minutes, and then I biked home': with nothing new read, the
    ride home was lost (live chat 17). A trip home said last, after 'then', with nothing new in the message, is a new
    trip after the known activity the message is about (the first one it names)."""
    match = re.search(r"\bthen\s+(?:i\s+|we\s+)?(\w+)\s+(?:back\s+)?home\b[^.;!?]*$", text, re.I)
    if not match or reading["new_activities"] or someone_else(text, match.start()) \
            or not HOME_TRIP.search(match.group(0)):
        return
    head = text[:match.start()]
    named = sorted(((mentioned_at({"label": e["event_label"], "description": ""}, head), r)
                    for r, e in state["events"].items()), key=lambda x: x[0])
    named = [r for spot, r in named if spot < len(head)]
    if not named:
        return
    verb = match.group(1).lower()
    label = {"walked": "walking home", "biked": "biking home", "cycled": "cycling home", "drove": "driving home",
             "rode": "riding home", "ran": "running home"}.get(verb, "going home")
    reading["new_activities"].append({
        "label": label, "refer_as": "the way home", "type": "travel", "importance": "minor",
        "description": match.group(0).strip(), "start": None, "end": None, "duration": None, "time_words": None,
        "approximate": False, "where": ["home"], "what": [], "with_what": [], "with_whom": [], "alone": False,
        "follows": named[0]})


COUNT_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "fifteen": 15,
                "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45}


def minutes_in(text):
    """The first duration in a piece of text, in minutes: 'half an hour', 'an hour and a half', '45 minutes',
    '2 hours', 'twenty minutes'. None when there is none."""
    lowered = text.lower()
    fixed = re.search(r"half an hour|half hour|quarter of an hour|three quarters of an hour|"
                      r"an hour and a half|one and a half hours?", lowered)
    number = r"(\d+(?:[.,]5)?|" + "|".join(sorted(COUNT_WORDS, key=len, reverse=True)) + r")"
    counted = re.search(number + r"\s*(minutes?|mins?|hours?|hrs?|h)\b", lowered)
    if fixed and (not counted or fixed.start() <= counted.start()):
        return {"half an hour": 30, "half hour": 30, "quarter of an hour": 15, "three quarters of an hour": 45,
                "an hour and a half": 90}.get(fixed.group(0), 90)
    if counted:
        value = float(COUNT_WORDS.get(counted.group(1), None) or counted.group(1).replace(",", "."))
        return round(value * (60 if counted.group(2).startswith("h") else 1)) or None
    # (a moment: "lol a second. but then I showered", asked how long handing the baby over took, live chat 41;
    # not "a second coffee")
    if re.search(r"\b(?:a|one|few|a\s+few|two)\s+(?:sec(?:ond)?s?|moments?)\b(?=\s*(?:[.,!?;]|$|\s+(?:lol|haha|really|"
                 r"maybe|or|tops|max|literally|but)\b))|\bliterally\s+seconds\b", lowered):
        return 1
    return None


BEDTIME = re.compile(r"\b(went|go|going|got|get)\s+(to\s+bed|to\s+sleep|into\s+bed)\b"
                     # ("I was asleep by 10", live chat 11: lost)
                     # (the person's own: not "he fell asleep fast", live chat 10; and not "I fell asleep at around
                     # 5", which is a nap)
                     # ("I did the dishes, showered and was in bed by 11:30", live chat 13)
                     r"|\b(?:I|we|showered\s+and|and\s+then|and)\s+(?:was|were)\s+(?:already\s+)?(?:asleep|in\s+bed)\b"
                     # ("I fell asleep on her couch at like 10:30", live chat 18: only at night, see add_bedtime)
                     # ("ate with my boyfriend Daan at 7 and fell asleep on the couch around 9:30", live chat 20)
                     r"|\b(?:I|and)\s+fell\s+asleep\b",
                     re.I)
BY_CLOCK = re.compile(r"\bby\s+(?:about\s+|around\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?\b", re.I)


def bed_for_a_while(reading, text):
    """'got home like 5:40 and literally passed out on my bed for an hour': Qwen gave a 'resting' and also a 'going
    to bed' (live chat 28). Bed for a length said in its own clause is a rest, not the end of the day: the bedtime is
    dropped when another activity of the message is that rest, else it is called a rest."""
    cuts = [0] + [m.end() for m in CLAUSE_CUT.finditer(text)] + [len(text) + 1]
    clause_of = lambda pos: next(i for i in range(len(cuts) - 1) if cuts[i] <= pos < cuts[i + 1])  # noqa: E731
    for activity in list(reading["new_activities"]):
        if not END_OF_DAY.search(activity["label"]):
            continue
        spot = min(mentioned_at({"label": activity["description"], "description": ""}, text),
                   mentioned_at(activity, text))
        if spot >= len(text):
            continue
        clause = text[cuts[clause_of(spot)]:cuts[clause_of(spot) + 1]]
        if not re.search(r"\bfor\s+(?:like\s+|about\s+|maybe\s+)?(?:an?|half an?|\d+)\s*(?:hours?|h|min\w*)\b", clause,
                         re.I):
            continue
        twin = [a for a in reading["new_activities"] if a is not activity and mentioned_at(a, text) < len(text)
                and clause_of(mentioned_at(a, text)) == clause_of(spot)]
        if twin:
            reading["new_activities"].remove(activity)
        else:
            activity.update(label="resting", refer_as="the rest")


def add_bedtime(reading, text, state=None):
    """'I watched a series and went to bed at 11': Qwen saved one activity, the series at 23:00, and going to bed
    was lost (live test 3 December). Going to bed is an activity of its own, and the time in its clause is its."""
    match = BEDTIME.search(text)
    activities = reading["new_activities"]
    if not match:
        return
    # Qwen gave going to bed without its time and the time to the videos before it ("went to bed at 23:30 after
    # watching some videos", live chat 3 December): the time of the bed clause is still the bedtime
    told = next((a for a in activities if re.search(r"\b(bed|sleep)", a["label"])), None)
    if told and told["start"]:
        # (the bedtime is not also the start of what came before it: 'watching videos 23:30' next to bed 23:30)
        # (but the sleep itself starts then: "went to bed around 8:15. Slept until 2 pm", see sleep_span)
        for other in activities:
            if other is not told and other["start"] == told["start"] and not other.get("handed_start"):
                other["start"], other["end"], other["duration"] = None, None, None
        return
    clock = min([c for c in (AT.search(text, match.end()), BY_CLOCK.search(text, match.end())) if c],
                key=lambda c: c.start(), default=None)
    clock = clock if clock and not re.search(r"[,.;!?]|\band\b|\bthen\b", text[match.end():clock.start()], re.I) \
        else None
    # (not the known sleep told again: "I was asleep by 9", the sleep from 9 to 2 known, live chat 50: a bedtime 21:00)
    hour = re.search(r"\d{1,2}", clock.group(0)) if clock else None
    if hour and state and any(re.match(r"(?:sleep|slept|nap)", e["event_label"], re.I) and e["start"]
                              and to_minutes(e["start"]) // 60 % 12 == int(hour.group(0)) % 12
                              for e in state["events"].values()):
        return
    # ("showered and was in bed by midnight": Qwen gave 23:00, live chat 22)
    midnight = re.match(r"[^,.;!?]{0,15}?\b(?:by|at|around|about)\s+(?:about\s+|around\s+|like\s+)?midnight\b",
                        text[match.end():], re.I) if not clock else None
    if midnight:
        if told:
            told.update(start="00:00", time_words=midnight.group(0).strip())
            return
        activities.append({"label": "going to bed", "refer_as": "going to bed", "type": "personal_care",
                           "importance": "minor", "description": "went to bed", "start": "00:00", "end": None,
                           "duration": None, "time_words": midnight.group(0).strip(), "approximate": False,
                           "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False})
        return
    if re.search(r"fell\s+asleep", match.group(0), re.I) and not clock:
        return
    start = None
    if clock and int(clock.group(1)) < 24 and int(clock.group(2) or 0) < 60:
        hour = int(clock.group(1)) + (12 if (clock.group(3) or "").lower() == "pm" and int(clock.group(1)) < 12 else 0)
        # ("was in bed by 11:30" is the night: it was saved at 11:30 in the morning, live chat 13)
        if not clock.group(3) and 6 <= hour < 12:
            hour += 12
        start = f"{hour:02d}:{int(clock.group(2) or 0):02d}"
        if re.search(r"fell\s+asleep", match.group(0), re.I) and not (hour >= 20 or hour < 4):
            return                            # ("I fell asleep at around 5" is a nap)
        for other in activities:              # the series does not start at bedtime
            if other is not told and other["start"] in (start, to_clock((to_minutes(start) + 12 * 60) % (24 * 60))):
                other["start"], other["end"], other["duration"] = None, None, None
    if told:
        told["start"], told["time_words"] = start, clock.group(0) if clock else told["time_words"]
        return
    # ("I was in bed by 10:30 reading": the reading is in bed, from then on, live chat 15)
    if clock and start:
        in_bed = next((a for a in activities if clock.end() <= mentioned_at(a, text) <= clock.end() + 3
                       and not a["start"]), None)
        if in_bed is not None:
            in_bed.update(start=start, approximate=True, where=in_bed["where"] or ["bed"], follows_bed=True)
    # (where they fell asleep: "on the couch", live chat 20)
    spot = re.search(r"\b(?:on|in)\s+(?:the|my|our)\s+(couch|sofa|bed|chair|floor)\b",
                     text[match.end():clock.start()] if clock else "", re.I)
    activities.append({"label": "going to bed", "refer_as": "going to bed", "type": "personal_care",
                       "importance": "minor", "description": "went to bed", "start": start, "end": None,
                       "duration": None, "time_words": clock.group(0) if clock else None, "approximate": False,
                       "where": [spot.group(1).lower()] if spot else [], "what": [], "with_what": [], "with_whom": [],
                       "alone": False})


EATING = re.compile(r"\b(we|i|they|and|then)\s+(then\s+|all\s+|both\s+)?(ate|had (it|dinner|lunch|food|a meal))\b"
                    # (also without a subject: "20 min, ate it with Pablo before leaving", live chat 39)
                    r"|(?:^|[,;.]\s*)(?:just\s+)?(ate)\s+(?=it\b|together\b|with\b)",
                    re.I)  # ("made dinner and ate around 19:30", live chat 3 December)
# "and then another 30 minutes to eat the lunch" (live test 3 December)
EATING_TIME = re.compile(r"\b(minutes?|hours?|hour and a half)\s+(to\s+)?eat(ing)?\b|\bto eat (it|the|my|our|lunch|"
                         r"dinner|breakfast)\b", re.I)
COOKING = re.compile(r"\b(cook|prepar|mak(e|ing) (lunch|dinner|breakfast|food|a meal))", re.I)


def add_meal_after_cooking(reading, text, state=None):
    """'At 8 I cooked pasta and we ate together for half an hour': Qwen gave one activity, the cooking, with the
    meal's 30 minutes (live tests 3 December, twice). Eating what was cooked is a meal of its own."""
    match = EATING.search(text) or EATING_TIME.search(text)
    activities = reading["new_activities"]
    is_cooking = lambda a: COOKING.search(a["label"] + " " + a["description"])  # noqa: E731
    # (Qwen types the cooking itself as a meal, so only another meal counts)
    # (nor a meal Qwen typed otherwise: 'eating' "we ate at 7:10", live chat 17)
    if not match or any(a["type"] == "meal" and not is_cooking(a) for a in activities) or any(
            (MEAL_WORD.search(a["label"]) or re.match(r"eating\b", a["label"], re.I)) and not COOKING.search(a["label"])
            for a in activities):
        return
    cooked = [i for i, a in enumerate(activities) if is_cooking(a) and mentioned_at(a, text) < match.start()]
    # Answering about a known cooking: "It took 30 minutes, and then another 30 minutes to eat the lunch"
    focus = state["events"].get((state["agenda"].get("goal") or {}).get("event_id")) if state else None
    # (or a known cooking this message is about: "then Lisa and I cooked pasta, we ate around 9", asked about the
    # shower, live chat 9)
    if state and not (focus and COOKING.search(focus["event_label"] + " " + focus["description"])):
        focus = next((state["events"][u["event_id"]] for u in reading["updates"] if u["event_id"] in state["events"]
                      and COOKING.search(state["events"][u["event_id"]]["event_label"])), focus)
    known_cooking = not cooked and bool(focus) and bool(COOKING.search(focus["event_label"] + " " + focus["description"]))
    # (not when the meal after that cooking is known: "Joy came home just before we ate", the dinner at 6 known, live
    # chat 50)
    if known_cooking and any(e.get("after") == ref and e["event_type"] == "meal" and e is not focus
                             for ref, f in state["events"].items() if f is focus for e in state["events"].values()):
        return
    if known_cooking:
        activities.insert(0, {"label": focus["event_label"], "description": focus["description"],
                              "type": focus["event_type"], "start": focus["start"], "end": None, "duration": None,
                              "with_whom": [{"mention": p, "person": p} for p in focus["with_whom"]]})
        cooked = [0]
    if not cooked:
        return
    cooking = activities[cooked[-1]]
    if cooking["type"] == "meal":
        cooking["type"] = "household"
    start = to_minutes(cooking["start"])
    # With no time of its own, the time the story has reached names it: "slept in until 9:30, then Marta and I
    # made pancakes and ate them" is breakfast, not dinner (live chat 14)
    if start is None:
        earlier = [to_minutes(a["start"]) for a in activities if a is not cooking and a.get("start")
                   and mentioned_at(a, text) < mentioned_at(cooking, text)]
        if not earlier and state:
            earlier = [interval(e)[1] if e["how_long"] else interval(e)[0]
                       for e in state["events"].values() if interval(e)]
        start = max(earlier) if earlier else None
    # 'preparing lunch' -> lunch
    named = re.search(r"\b(breakfast|lunch|dinner)\b", cooking["label"] + " " + text[match.start():], re.I)
    label = named.group(1).lower() if named else (
        "dinner" if start is None or start >= 17 * 60 else "lunch" if start >= 11 * 60 else "breakfast")
    # Not when that meal is already saved (bench r9, Daan: "dinner 18:00-18:45" twice, the story told again)
    if state and any(e["event_label"] == label for e in state["events"].values()):
        if known_cooking:
            activities.pop(0)
        return
    meal = {"label": label, "refer_as": label, "type": "meal", "importance": "major",
            "description": f"ate {label}", "start": None, "end": None, "duration": None, "time_words": None,
            "approximate": False, "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False}
    # The duration said after "we ate" is the meal's, not the cooking's (Qwen gives it to the cooking, or drops it)
    # (from the clause of the meal: "..., and then another 30 minutes to eat the lunch" has the number before 'eat')
    clause = max(text.rfind(",", 0, match.start()), text.rfind(" then ", 0, match.start()), 0) \
        if match.re is EATING_TIME else match.start()
    said = minutes_in(text[clause:])
    if said:
        meal["duration"] = said
        if cooking["duration"] == said and not duration_said(cooking, text[:match.start()]):
            cooking["duration"], cooking["end"] = None, None
    # "made dinner and ate around 19:30": the time right after 'ate' is the meal's, not the cooking's (live chat
    # 3 December: the cooking got 19:30)
    clock = AT.search(text, match.start())
    if clock and not re.search(r"[,.;!?]|\band\b|\bthen\b", text[match.end():clock.start()], re.I) \
            and int(clock.group(1)) < 24:
        meal["start"] = f"{int(clock.group(1)):02d}:{int(clock.group(2) or 0):02d}"
        meal["approximate"] = bool(re.match(r"(around|about)", clock.group(0), re.I))
        if cooking.get("start") and to_minutes(cooking["start"]) % (12 * 60) == to_minutes(meal["start"]) % (12 * 60):
            cooking["start"], cooking["end"] = None, None
    if re.search(r"\bwe\b|\btogether\b", text[match.start():], re.I):
        meal["with_whom"] = copy.deepcopy(cooking["with_whom"])
    # ("ate it with Pablo", answering about the known cooking: Pablo is the meal's company, not the cooking's; live
    # chat 39)
    eaten_with = re.match(r"[^,.;!?]*?\bwith\s+([^,.;!?]+)", text[match.end():], re.I)
    if known_cooking and eaten_with:
        for update in reading["updates"]:
            if update["event_id"] != (state["agenda"].get("goal") or {}).get("event_id"):
                continue
            moved = [p for p in update["with_whom"] if person_name(p) and re.search(
                rf"\b{re.escape(person_name(p))}\b", eaten_with.group(1), re.I)]
            if moved:
                update["with_whom"] = [p for p in update["with_whom"] if p not in moved]
                meal["with_whom"] = [*meal["with_whom"], *moved]
    # "ate around 9" told after the gym at 19:00 is 21:00 (live chat 9: the dinner was saved at 09:00)
    if state and meal["start"] and not re.search(r"\b(a\.?m\.?|morning)\b", text, re.I):
        ends = [interval(e)[1] for e in state["events"].values() if interval(e)
                and not re.search(r"\b(sleep\w*|asleep|bed)\b", e["event_label"], re.I)]
        begin = to_minutes(meal["start"])
        if ends and begin < 12 * 60 and begin < max(ends) - 60:
            meal["start"] = to_clock(begin + 12 * 60)
    activities.insert(cooked[-1] + 1, meal)
    if known_cooking:
        activities.pop(0)               # the cooking itself is known: only the meal is new
        # (in its place in the story: after "got home from the gym" told before it, live chat 9)
        activities.remove(meal)
        # (right after that cooking when nothing else is told: not after the night shift told before, live chat 39)
        if not meal["start"] and len(activities) == 0:
            meal["follows"] = next((r for r, e in state["events"].items() if e is focus), None)
        later = [i for i, a in enumerate(activities) if match.start() < mentioned_at(a, text) < len(text)]
        activities.insert(min(later) if later else len(activities), meal)


MOVEMENT = re.compile(r"\b(went|go|goes|going|drove|drive|cycled|biked|rode|walked|headed|travel+ed|took the "
                      r"(bus|train|tram|metro))\b", re.I)


THEN = re.compile(r"\b(then|after(wards)?|right after|straight after|followed by|later)\b", re.I)


def chainable(event, before):
    """Start an activity right when the previous one ended? Only from a time the person gave, or when
    they said 'then'/'after'. Chaining guess on guess made a terse simulated person's lunch 11:27
    instead of 12:30; asking 'what time, and how long?' costs no extra turn."""
    said = " ".join(t["utterance"] for t in event["human_turn"][:1])
    # Not what is told after a whole span in the same message without 'then': "school from 8:15 to 3. math test 2nd
    # period ... lunch w Zoe and Mila" were inside the school day, not at 15:00 (live chat 28)
    if event["human_turn"] and before["human_turn"] \
            and event["human_turn"][0]["turn_id"] == before["human_turn"][0]["turn_id"]:
        there = mentioned_at({"label": event["event_label"], "description": ""}, said)
        # (in sentences of their own: a list with commas goes on in order, "a meeting from 1:30 to 3, a walk around
        # the block", live chat 15; the span may be of an activity told before the one it follows: the lunch after
        # the math test of that school day)
        spans = [m for m in re.finditer(r"\bfrom\s+\d[^.;!?]{0,12}?\s+(?:to|until|till|til)\s+\d", said, re.I)
                 if m.end() <= there]
        if spans and there < len(said) and not THEN.search(said[spans[-1].end():there]) \
                and re.search(r"[.;!?]\s", said[spans[-1].end():there]):
            return False
    # (or a later turn that tells it right after 'then': "showered for 10 minutes, then Lisa and I cooked pasta",
    # live chat 9)
    told_then = False
    for turn in event["human_turn"][1:]:
        spot = mentioned_at({"label": event["event_label"], "description": ""}, turn["utterance"])
        if spot < len(turn["utterance"]) and THEN.search(turn["utterance"][max(0, spot - 30):spot]):
            told_then = True
    # (or told as filling the time after it: "between lunch and the puppies I wrote up patient records", live chat 20)
    between = any(names_event(m.group(1), before) for m in
                  re.finditer(r"\bbetween\s+(?:the\s+|my\s+|our\s+)?(\w+)\s+and\b", said, re.I))
    return not before.get("start_inferred") or bool(THEN.search(said)) or told_then or between \
        or event.get("answer_to_next", False)


def goes_somewhere(trip):
    """'cycling to uni', 'driving home' go somewhere; 'a walk around the block' comes back to where it started."""
    return bool(re.search(r"\b(to|home|back|into)\b", trip["event_label"] + " " + trip["description"], re.I)) \
        and not re.search(r"\b(around|round) the\b", trip["event_label"] + " " + trip["description"], re.I)


def moved_to(event):
    """Did the person describe going somewhere for this activity ("went to the gym")?
    Then there was a trip before it, and it did not start right when the previous activity ended."""
    # (going back to where they were before, near by, is not a trip worth a gap: "I went back to work until 17:30"
    # after lunch near the office starts when lunch ended; live chat 3 December)
    told = event["description"] + " " + event["event_label"]
    # (shopping is always somewhere else: "got home at 5, I went grocery shopping with Leo" was saved 'at home')
    # (when it is shopping by its name: Qwen also types 'setting up the stall' of a market seller as shopping, live
    # chat 11)
    if re.search(r"\b(shop\w*|buy\w*|bought|grocer\w*|purchas\w*|supermarket|store|mall|market|errands?)\b",
                 event["event_label"] + " " + event["description"], re.I):
        return True
    # (so is picking someone up from somewhere: "picked up my daughter from football practice", live chat 32)
    if re.search(r"\b(?:pick\w*|fetch\w*|collect\w*|got)\s+(?:\w+\s+){0,3}?(?:up\s+)?from\b|\bpick\w*\s+up\b.*\bfrom\b",
                 event["event_label"] + " " + event["description"], re.I):
        return True
    # (an outing that is itself the going: "then walked the dog to the dike" starts where they were, live chat 27)
    if event["event_type"] != "travel" and re.match(r"(walk|stroll|hik|jog|run|cycl|bik)\w*\b",
                                                    event["event_label"], re.I):
        return False
    return bool(MOVEMENT.search(told)) and not re.search(r"\b(back to|return(ed|ing)? to)\b", told, re.I)


def close_known_ends(state, turn):
    """An end that was said ("studied at home until 1") gives the duration as soon as the start is known, also
    when the start was worked out from the activity before (live test 3 December: Leolani asked "How long did it
    last?" right after being told "until 1")."""
    for ref, event in state["events"].items():
        span = interval(event)
        if not span or event["how_long"] or not event.get("end_known"):
            continue
        end = to_minutes(event["end_known"])
        if end <= span[0] % (24 * 60) and span[0] % (24 * 60) < 13 * 60 and end + 12 * 60 > span[0] % (24 * 60):
            end += 12 * 60                    # "until 1" after a morning start is 13:00
        elif end <= span[0] % (24 * 60) and span[0] % (24 * 60) >= 18 * 60 and end <= 6 * 60:
            end += 24 * 60                    # "until midnight" / "until 1" after an evening start (live chat 9)
        length = end - span[0] % (24 * 60)
        if 0 < length <= 12 * 60:
            record(state, ref, "how_long", length, turn)
            if not event.get("time_words"):
                event["time_words"] = f"until {event['end_known']}"


def back_from_next(state, turn):
    """'charged batteries and cleaned lenses for maybe 45 minutes, quick shower', after waking up at 6:30, and then
    the shower "right after the gear, so like 7:15": the gear stayed without a time (live chat 34). An activity with
    its length and no start, between one known and the next told with its start, ends when that next one starts, when
    that puts its start right at the end of the one before it, or, after a moment like waking up, at most half an hour
    later. (Not ten minutes after a scrolling that had its length: "ate the pizza in like 20 min before mum called"
    was 18:30, told later, live chat 24.)"""
    for ref, event in state["events"].items():
        if event["start"] or not event["how_long"] or event.get("after") not in state["events"]:
            continue
        before = interval(state["events"][event["after"]])
        # (a trip known only by when it ended: "got back to my place around midnight", live chat 34)
        arrived = to_minutes(state["events"][event["after"]].get("end_known"))
        if not before and arrived is not None and state["events"][event["after"]]["event_type"] == "travel":
            before = (arrived, arrived)
        nxt = [e for e in state["events"].values() if e.get("after") == ref and interval(e)
               and e.get("start_inferred") != ref]
        if not before or len(nxt) != 1:
            continue
        start = interval(nxt[0])[0] - event["how_long"]
        moment = not state["events"][event["after"]]["how_long"] \
            and bool(WAKE.search(state["events"][event["after"]]["event_label"]))
        gap = (start - before[1]) % (24 * 60)
        if gap == 0 or (moment and gap <= 30):
            set_start(state, ref, start, turn)
            event["approximate"] = True


def fill_between(state, turn):
    """'around 12, it was quick. before that i just scrolled tiktok in bed', asked about the shower after the kdrama
    until 11:20: the scrolling stayed without a time (live chat 35). One activity told "before that", without start
    or length, alone between two with their times, at most an hour and a half apart, takes that time. (Only those: a
    gap filled before its length was asked kept 90 minutes over the 40 told later, chat 17.)"""
    for ref, event in state["events"].items():
        if not event.get("told_before") or event["start"] or event["how_long"] or event.get("after") not in state["events"] \
                or END_OF_DAY.search(event["event_label"]) or WAKE.search(event["event_label"]):
            continue
        before = interval(state["events"][event["after"]])
        nxt = [e for e in state["events"].values() if e.get("after") == ref]
        if not before or not state["events"][event["after"]]["how_long"] or len(nxt) != 1 or not interval(nxt[0]):
            continue
        gap = (interval(nxt[0])[0] - before[1]) % (24 * 60)
        if 0 < gap <= 90:
            set_start(state, ref, before[1], turn)
            record(state, ref, "how_long", gap, turn)
            event["approximate"] = True


def follow_moved_end(state, turn):
    """"the nap was until 5:30 not 5": the cooking worked out to start when the nap ended (17:00) starts at 17:30
    (live chat 11: it stayed at 17:00, over the nap). Its end stays when it ran into the activity after it."""
    for ref, event in state["events"].items():
        source = state["events"].get(event.get("start_inferred") or "")
        span, before = interval(event), interval(source) if source else None
        if not span or not before or not source["how_long"] or span[0] == before[1]:
            continue
        moved = before[1]
        into_next = any(e.get("after") == ref and interval(e) and interval(e)[0] == span[1]
                        for e in state["events"].values())
        set_start(state, ref, moved % (24 * 60), turn, correction=True)
        if event["how_long"] and into_next and span[1] > moved:
            record(state, ref, "how_long", span[1] - moved, turn, correction=True)


def then_named(event, utterance):
    """Is the activity named in this utterance right after a 'then' (within 30 characters)?"""
    spot = mentioned_at({"label": event["event_label"], "description": ""}, utterance)
    return spot < len(utterance) and bool(THEN.search(utterance[max(0, spot - 30):spot]))


def settle_transitions(state, turn):
    """Work out times that follow from the order of activities, without asking.

    0. An important activity mentioned right after another ("and then we ate") starts when that
       one ended, as soon as its end is known.

    1. A short activity (at most 30 min) with a duration but no start, followed by an activity
       with a known start, ends when that one starts: 'a quick 5 minute shower and then dinner
       at 22:10' puts the shower at 22:05.
    2. A trip between two activities with known times fills the time between them (if at most MAX_TRIP):
       training until 21:30, (ride home), shower at 22:05 -> the ride home was 21:30-22:05.
    3. A trip with a start but no duration (a walk to the canteen) lasts until the next activity
       starts, if that is at most MAX_TRIP later. Not for other activities: a shower at 13:00
       and lunch at 13:30 does not mean the shower took 30 minutes.
    """
    # "applied to jobs on my laptop till lunchtime", lunch timed two answers later (live chat 30): an activity told
    # 'until' another known activity ends when that one starts, once it is known; with its length, it starts then too.
    for ref, event in state["events"].items():
        if event["start"] or event.get("end_known") or not event["human_turn"]:
            continue
        said = event["human_turn"][0]["utterance"]
        spot = mentioned_at({"label": event["event_label"], "description": ""}, said)
        until = re.search(r"\b(?:until|till|til)\s+(?:the\s+|my\s+|our\s+)?([a-z]+)", said[spot:], re.I) \
            if spot < len(said) else None
        if not until or CLAUSE_CUT.search(said[spot:spot + until.start()].replace(" and ", " ")):
            continue
        target = [e for r, e in state["events"].items() if r != ref and e["start"] and names_event(until.group(1), e)]
        if len(target) == 1:
            event["end_known"] = target[0]["start"]
            if event["how_long"] and event["how_long"] < 12 * 60:
                set_start(state, ref, to_minutes(target[0]["start"]) - event["how_long"], turn)
                event["approximate"] = True
    for ref, event in state["events"].items():
        # 'I cooked at 6, and then we ate': once the cooking has a duration, dinner starts when it ended.
        # Same rule as when an activity is created (see apply_reading), applied when the end becomes known.
        before = state["events"].get(event["after"]) if event["after"] else None
        # Only when the person did not say they went somewhere: the gym after breakfast needs a trip first.
        # (not a cooking followed by a meal with a time: it is placed before the meal, "made dinner and ate around
        # 19:30" after getting home at 17:15, live chat 3 December)
        meal_after = COOKING.search(event["event_label"] + " " + event["description"]) and any(
            e["after"] == ref and e["event_type"] == "meal" and e["start"] for e in state["events"].values())
        # (also a minor one whose end was said: "then I took a nap until 18:30" after getting home at 17:20)
        # (and a trip told right after it with 'then' in the same message: "read the paper until about 9:30, then
        # Carmen and I drove to the market", live chat 8)
        told_then = event["event_type"] == "travel" and before is not None and any(
            t["turn_id"] == u["turn_id"] and THEN.search(t["utterance"])
            for t in event["human_turn"] for u in before["human_turn"])
        # (and any activity named right after 'then' in an answer about the one before it: "maybe 40 minutes, then
        # I gave Lucas his bath", asked how long dinner took, live chat 10)
        told_then = told_then or (before is not None and any(
            t["turn_id"] == u["turn_id"] and then_named(event, t["utterance"])
            for t in event["human_turn"][1:] for u in before["human_turn"]))
        # (or told in one message right after it with 'then', once that one has its time: "went for a run ..., took
        # me half an hour, then showered", the run timed by the next answer, live chat 25)
        # (not one gone to: "then went to the gym" has a trip first)
        told_then = told_then or (before is not None and event["human_turn"] and not moved_to(event) and any(
            t["turn_id"] == event["human_turn"][0]["turn_id"]
            # (the first thing after that 'then': not "then I read him a story, put him to bed", live chat 10)
            and re.search(r"\bthen\s+(?:I\s+|we\s+)?(?:just\s+)?$", t["utterance"][:mentioned_at(
                {"label": event["event_label"], "description": ""}, t["utterance"])], re.I) is not None
            and mentioned_at({"label": before["event_label"], "description": before["description"]}, t["utterance"])
            < mentioned_at({"label": event["event_label"], "description": ""}, t["utterance"])
            for t in before["human_turn"][:1]))
        # (also when asked, and the answer timed the trip to it: "left around 11, the ride is 10 minutes, shopping
        # maybe half an hour", live chat 14)
        trip_answer = before is not None and before["event_type"] == "travel" and goes_somewhere(before) \
            and any(t["turn_id"] == turn for t in before["human_turn"]) \
            and any(t["turn_id"] == turn for t in event["human_turn"])
        # (or told as filling the time from it: "between the walk and 5:30 I did code reviews", once the walk has its
        # length, live chat 15)
        first_said = event["human_turn"][0]["utterance"] if event["human_turn"] else ""
        between_it = before is not None and any(
            names_event(m.group(1), before) for m in re.finditer(r"\bbetween\s+(?:the\s+|my\s+)?(\w+)", first_said, re.I))
        if event["start"] is None and (event["importance"] == "major" or event.get("end_known") or told_then) \
                and (event["status"]["start"] == "not_asked" or trip_answer or between_it) \
                and before and interval(before) and before["how_long"] \
                and (not moved_to(event) or told_then
                     or (before["event_type"] == "travel" and goes_somewhere(before))) \
                and (chainable(event, before) or told_then) and not meal_after \
                and meal_fits(event, (interval(before)[1], interval(before)[1])) \
                and not (event["importance"] != "major" and before.get("trip_guess")):
            set_start(state, ref, interval(before)[1], turn)
            event["approximate"] = True
            event["start_inferred"] = event["after"]
            event["time_words"] = f"right after {before['refer_as']}"
        # (a minor one with its own length right after a timed one is placed there when it fits before what comes
        # next: it is not asked, see placed_by_neighbours; "a late lunch at home and a nap of maybe 45 min, then I
        # cycled to the hospital" left the nap without a time, live chat 22)
        elif event["start"] is None and event["importance"] != "major" and event["how_long"] \
                and event["event_type"] != "travel" and event["status"]["start"] == "not_asked" \
                and before and interval(before) and before["how_long"] and chainable(event, before) \
                and not END_OF_DAY.search(event["event_label"]) \
                and all(interval(e)[0] >= interval(before)[1] + event["how_long"]
                        for e in state["events"].values() if e["after"] == ref and interval(e)):
            set_start(state, ref, interval(before)[1], turn)
            event["approximate"] = True
            event["start_inferred"] = event["after"]
            event["time_words"] = f"right after {before['refer_as']}"
        # (bedtime right after an activity known only by its end: "Eva and I watched a series until 10, then we went
        # to bed", live chat 19)
        # (any activity told so, not only bedtime: "tea and the newspaper till 8, then the garden all morning", live
        # chat 27; not one gone to, which has a trip first)
        elif event["start"] is None and (END_OF_DAY.search(event["event_label"]) or not moved_to(event)) and before \
                and not interval(before) and before.get("end_known") and event["human_turn"] and before["human_turn"] \
                and event["human_turn"][0]["turn_id"] == before["human_turn"][-1]["turn_id"] \
                and re.search(r"\b(?:until|till|til)\s+[^.;!?]{0,30}?\bthen\b", event["human_turn"][0]["utterance"], re.I):
            set_start(state, ref, to_minutes(before["end_known"]), turn)
            event["approximate"] = True
            event["start_inferred"] = event["after"]
            event["time_words"] = f"right after {before['refer_as']}"
    for ref, event in state["events"].items():
        # "Gym until 16:30 ... I biked home, it took about 20 minutes": people go home when the activity ends,
        # so the ride is 16:30-16:50, not the 20 minutes before the next known start (live test 3 December:
        # 17:40-18:00, right before the relaxing). A trip somewhere else keeps rule 1 (it ends when the
        # activity there starts).
        before = state["events"].get(event["after"]) if event["after"] else None
        if event["start"] is None and event["event_type"] == "travel" and event["how_long"] \
                and re.search(r"\bhome\b", event["event_label"]) and before and interval(before) and before["how_long"]:
            set_start(state, ref, interval(before)[1], turn)
            event["approximate"] = True
            event["start_inferred"] = event["after"]
            event["time_words"] = event["time_words"] or f"right after {before['refer_as']}"
    for ref, event in state["events"].items():
        # "cooked pasta and had dinner at 20:00", the cooking took 40 minutes: it ended when dinner started
        # (live chat 3 December: the cooking stayed without a time and 19:20-20:00 was asked about)
        following = [e for e in state["events"].values() if e["after"] == ref and e["start"]]
        if event["start"] is None and event["how_long"] and event["how_long"] <= 120 and len(following) == 1 \
                and COOKING.search(event["event_label"] + " " + event["description"]) \
                and following[0]["event_type"] == "meal":
            set_start(state, ref, interval(following[0])[0] - event["how_long"], turn)
            event["approximate"] = True
        # ... and a cooking with a start lasts until that meal ("started cooking at 19:00", dinner at 19:30)
        elif event["start"] and not event["how_long"] and len(following) == 1 \
                and COOKING.search(event["event_label"] + " " + event["description"]) \
                and following[0]["event_type"] == "meal" \
                and 0 < interval(following[0])[0] - interval(event)[0] <= 120:
            record(state, ref, "how_long", interval(following[0])[0] - interval(event)[0], turn)
            event["approximate"] = True
        # ... and a cooking without any time, told right after an activity that ended before that meal, fills the
        # time between them ("showered for 10 minutes, then Lisa and I cooked pasta, we ate around 9", live chat 9)
        elif event["start"] is None and not event["how_long"] and len(following) == 1 \
                and COOKING.search(event["event_label"] + " " + event["description"]) \
                and following[0]["event_type"] == "meal" and event["after"] in state["events"] \
                and interval(state["events"][event["after"]]) and state["events"][event["after"]]["how_long"] \
                and chainable(event, state["events"][event["after"]]) \
                and 0 < interval(following[0])[0] - interval(state["events"][event["after"]])[1] <= 120:
            begin = interval(state["events"][event["after"]])[1]
            set_start(state, ref, begin % (24 * 60), turn)
            record(state, ref, "how_long", interval(following[0])[0] - begin, turn)
            event["approximate"] = True
            event["start_inferred"] = event["after"]
        # ... and any other activity without a time, told with 'then' right after a timed one, before an activity
        # that starts at most 45 minutes later, fills that short window ("coffee, maybe 15 minutes, then I got
        # dressed", and left at 5:45: 5:25-5:45, live chat 10)
        elif event["start"] is None and not event["how_long"] and event["event_type"] != "travel" \
                and len(following) == 1 and event["after"] in state["events"] \
                and interval(state["events"][event["after"]]) and state["events"][event["after"]]["how_long"] \
                and THEN.search(" ".join(t["utterance"] for t in event["human_turn"][:1])) \
                and 0 < interval(following[0])[0] - interval(state["events"][event["after"]])[1] <= 45:
            begin = interval(state["events"][event["after"]])[1]
            set_start(state, ref, begin % (24 * 60), turn)
            record(state, ref, "how_long", interval(following[0])[0] - begin, turn)
            event["approximate"] = True
            event["start_inferred"] = event["after"]
    for ref, event in state["events"].items():
        # A trip somewhere with a duration ends when the activity there starts: "the train to work took 40 minutes,
        # I worked from 9" -> 8:20-9:00 (live chat 3 December: 8:15-9:00)
        arrival = [e for e in state["events"].values() if e["after"] == ref and e["start"]]
        # (also when its length was asked after it had been guessed from the gap: "15 minutes" for the ride to the
        # 9:00 lecture is 8:45-9:00)
        if event.pop("reanchor", None) and event["event_type"] == "travel" and event["how_long"] \
                and len(arrival) == 1 and interval(arrival[0])[0] - event["how_long"] >= 0:
            set_start(state, ref, interval(arrival[0])[0] - event["how_long"], turn)
            event["approximate"] = True
            continue
        if event["start"] is None and event["event_type"] == "travel" and event["how_long"] \
                and event["how_long"] <= MAX_TRIP and len(arrival) == 1 and not re.search(r"\bhome\b", event["event_label"]):
            set_start(state, ref, interval(arrival[0])[0] - event["how_long"], turn)
            event["approximate"] = True
            continue
        # Only short, minor activities: a two-hour nap mentioned before going to bed did not
        # necessarily end at bedtime.
        # (or one done to get ready for what follows: 'preparing for the interview', 10 minutes, live chat 30)
        following = [e for e in state["events"].values() if e["after"] == ref and e["start"]]
        ready = len(following) == 1 and any(names_event(m.group(1), following[0]) for m in re.finditer(
            r"\bfor\s+(?:the\s+|my\s+|our\s+)?(\w+)", event["description"] + " " + event["event_label"], re.I))
        if event["start"] is None and event["how_long"] and event["how_long"] <= 30 \
                and (event["importance"] == "minor" or ready):
            before = state["events"].get(event["after"]) if event["after"] else None
            if before and interval(before) and before["how_long"] and chainable(event, before) \
                    and THEN.search(" ".join(t["utterance"] for t in event["human_turn"][:1])):
                # "I biked home ... and then I showered": right after the ride, not right before the next known
                # start (live test 3 December: 17:45, and Leolani asked about 16:50-17:45)
                set_start(state, ref, interval(before)[1], turn)
                event["approximate"] = True
                event["start_inferred"] = event["after"]
            elif len(following) == 1:
                set_start(state, ref, interval(following[0])[0] - event["how_long"], turn)
                event["approximate"] = True
    for ref, event in state["events"].items():
        before = state["events"].get(event["after"]) if event["after"] else None
        # (also one put right after it without a length: 'going home' at 15:00 after the first shift stayed a point,
        # and the nap after it untimed, live chat 25)
        chained = event["start"] is not None and not event["how_long"] and event.get("start_inferred") == event["after"] \
            and any(e["after"] == ref and e["how_long"] and not e["start"] and e["importance"] != "major"
                    for e in state["events"].values()) \
            and not any(e["after"] == ref and e["start"] for e in state["events"].values())
        if (event["start"] is None or event.get("trip_guess") or chained) and event["event_type"] == "travel" \
                and before and interval(before) and before["how_long"]:
            begin = interval(before)[1]
            # The arrival was said ("drove home, got there around 18:00", live chat 4): from the end of the
            # activity before until then, whatever comes next
            arrived = to_minutes(event.get("end_known"))
            # (also once put right after it: "then bus home w Zoe, got home like 5:40" after practice till 5 got the
            # morning ride's 55 minutes, live chat 28)
            if arrived is not None and (event["start"] is None or interval(event)[0] % (24 * 60) == begin % (24 * 60)):
                if 0 < arrived - begin % (24 * 60) <= MAX_TRIP:
                    set_start(state, ref, begin, turn)
                    record(state, ref, "how_long", arrived - begin % (24 * 60), turn)
                    event["approximate"] = True
                continue
            # (its own length said: "security, which took ages, like 50 minutes" right after the taxi, live chat 18)
            if event["how_long"] and event["start"] is None and not event.get("trip_guess") \
                    and not GOING_TO.match(event["event_label"]) and not re.search(r"\bhome\b", event["event_label"]):
                set_start(state, ref, begin % (24 * 60), turn)
                event["approximate"] = True
                event["start_inferred"] = event["after"]
                continue
            following = [e for e in state["events"].values() if e["after"] == ref and e["start"]]
            # A trip already timed today is the measure: back home from Uni after a 20-minute ride there is not
            # an hour (live chat 3 December: going home 13:00-14:00 filled the whole gap before studying)
            known = [e["how_long"] for r, e in state["events"].items()
                     if r != ref and e["event_type"] == "travel" and e["how_long"]]
            # (never under half an hour: a 5-minute walk home worked out from the shower at 9:50 kept the 30-minute
            # ride to class at 5 minutes, live test 6 December)
            limit = min(MAX_TRIP, max(2 * max(known) + 15, 30)) if known else MAX_TRIP
            gap = interval(following[0])[0] - begin if len(following) == 1 else None
            if gap is not None and 0 < gap <= limit:
                set_start(state, ref, begin, turn)
                record(state, ref, "how_long", gap, turn)
                event["approximate"] = True
                event.pop("trip_guess", None)
                event.pop("reanchor", None)
                # (the ride home too: "Then I cycled back home" after work until 17:00, the gym at 18:00, was saved
                # 17:00-18:00 without asking, Martín's spoken test, 8 December), when the gap makes it a long one
                # (a short one is likely right, and asking moved rides home that were, live chats 24, 25 and 45)
                if event["status"]["how_long"] != "asked" and (gap > 30 or not re.search(r"\bhome\b",
                                                                                         event["event_label"])):
                    event["how_long_guessed"] = True     # asked: see next_fields
                    # (back among the activities to ask about: the ride was told, and left, before the gym at 6
                    # gave its length, so it was never asked, Martín's spoken test, 8 December)
                    queue = state.setdefault("agenda", {}).setdefault("queue", [])
                    if ref not in queue:
                        queue.append(ref)
            # (not when a short one with its length comes next: it is placed by what follows it, rule 1 -- the
            # shower before dinner at 22:10; a long one does not wait: "went home and crashed ... for like 2 hours",
            # live chat 24)
            elif gap is None and known and not following and not any(
                    e["after"] == ref and e["how_long"] and e["how_long"] <= 30 for e in state["events"].values()):
                # Nothing after it has a time yet ("went home, cooked pasta and had dinner at 20:00" after the gym):
                # the trip starts when the activity before ended and takes as long as the trip already timed
                set_start(state, ref, begin, turn)
                record(state, ref, "how_long", max(known), turn)
                event["approximate"] = True
                event["trip_guess"] = True          # filled again once the next activity has a time
            elif gap is not None and known and gap > limit and not (event.get("trip_guess")
                                                                     and event.get("length_checked")):
                # Same length as that trip; the rest of the time is asked about
                set_start(state, ref, begin, turn)
                record(state, ref, "how_long", max(known), turn)
                event["approximate"] = True
                # (and the ride itself is asked, once: "Then I cycled back home" after work until 17:00, the gym at 6,
                # kept the 15 minutes guessed from the morning ride without asking, simulated spoken test 8 December)
                if not event.get("length_checked") and event["status"]["how_long"] != "asked":
                    event["length_checked"] = True
                    event["how_long_guessed"] = True
                    queue = state.setdefault("agenda", {}).setdefault("queue", [])
                    if ref not in queue:
                        queue.append(ref)
    for ref, event in state["events"].items():
        # "I read a book in bed and went to sleep at 23:00": the reading lasted until bedtime
        following = [e for e in state["events"].values() if e["after"] == ref and e["start"]]
        # (not when its end was said: "watched a movie until midnight, then I went to sleep at like 12:30")
        # (nor a short care activity: "I bathed the little one and was in bed by 9:30" is not an 80-minute bath,
        # live chat 10)
        if event["start"] and event["how_long"] is None and not event.get("end_known") and len(following) == 1 and \
                not (event["event_type"] == "personal_care" and event["importance"] == "minor") and \
                END_OF_DAY.search(following[0]["event_label"] + " " + following[0]["description"]) and \
                following[0]["human_turn"][0]["turn_id"] == event["human_turn"][0]["turn_id"] and \
                0 < interval(following[0])[0] - interval(event)[0] <= 4 * 60:
            record(state, ref, "how_long", interval(following[0])[0] - interval(event)[0], turn)
            event["approximate"] = True
    order = [ref for ref in chronological(state) if interval(state["events"][ref])]
    for ref, following in zip(order, order[1:]):
        event = state["events"][ref]
        if event["event_type"] != "travel" or event["how_long"] or event.get("end_known"):
            continue
        # (not over an activity told right after it, without a start yet: "cycled back home around 12, and then I
        # did some laundry until lunch" is not a ride until lunch, live chat 14)
        if any(e["after"] == ref and not e["start"] for e in state["events"].values()):
            continue
        gap = interval(state["events"][following])[0] - interval(event)[0]
        if 0 < gap <= MAX_TRIP:
            record(state, ref, "how_long", gap, turn)
            event["approximate"] = True


def apply_details(state, ref, details, turn, correction):
    event = state["events"][ref]
    start, end, duration = to_minutes(details["start"]), to_minutes(details["end"]), details["duration"]
    known_start = interval(event)[0] if event["start"] else None
    if start is None and end is not None and duration:
        start = end - duration
    # (a length told later for an activity whose end is known: "laundry until lunch", then "it took like 40
    # minutes" -> 12:20-13:00, live chat 14)
    if start is None and end is None and duration and known_start is None and event.get("end_known"):
        start = to_minutes(event["end_known"]) - duration
        if start < 0:
            start += 24 * 60
    # (a 12-hour end a little after the start: "until like 12.20" for the staff meal after a service until 23:00 is
    # 00:20, live chat 25 -- the start was dropped as a wrong guess)
    if end is not None and start is None and known_start is not None and end < known_start:
        shift = next((add for add in (12 * 60, 24 * 60) if 0 < end + add - known_start <= 6 * 60
                      and (add == 24 * 60 or end < 13 * 60)), None)
        if shift:
            end += shift
    if end is not None and start is None and known_start is not None:
        if event.get("start_inferred") and end < known_start:
            # The said end is before the start we guessed: the guess was wrong, not the end
            # (live test 3 December: "until 9:30" with a guessed start of 12:00 became 12:00-21:30)
            event["start"], event["start_inferred"] = None, None
            known_start = None
        else:
            start = known_start
    # "A nap until six": the end arrives before the start. Keep it until the start is known.
    if end is not None and start is None and duration is None:
        event["end_known"] = to_clock(end)
    if end is None and start is not None and duration is None and event.get("end_known") and not event["how_long"]:
        end = to_minutes(event["end_known"])
    if start is not None and end is not None and duration is None:
        # "from 11 to 1" (12-hour clock); not when start and end are the same ('read until 21:45' with a
        # start of 21:45 gave 12 hours) and not for an afternoon start (then it is past midnight, below)
        if end < start and start < 13 * 60 and end + 12 * 60 > start:
            end += 12 * 60
        elif end < start and end + 24 * 60 - start <= 12 * 60:
            end += 24 * 60  # "from 23:00 to 00:30"
        if end > start:
            duration = end - start
    if start is not None:
        set_start(state, ref, start, turn, correction)
        if details["start"]:
            # A start the person said replaces the guess for good (bench r10q, Youssef: dinner said 16:40 was
            # later moved to 16:00 because it still counted as 'right after homework')
            event["start_inferred"] = None
            event["approximate"] = bool(details["approximate"])
    if duration is not None:
        record(state, ref, "how_long", duration, turn, correction)
    if details["approximate"] and (start is not None or duration is not None):
        event["approximate"] = True
    if details["time_words"] and (start is not None or duration is not None):
        event["time_words"] = details["time_words"]
    for field in ("where", "what", "with_what"):
        if details[field]:
            record(state, ref, field, details[field], turn, correction)
    # "on my own" / "my own" is not a person (live test 3 December: saved as a companion, then asked about again)
    own = re.compile(ALONE.pattern + r"|^\s*(on |in )?(my|your) own\s*$", re.I)
    if any(own.search(person_name(p)) or own.search(str(p.get("mention", ""))) for p in details["with_whom"]):
        details = {**details, "alone": True,
                   "with_whom": [p for p in details["with_whom"]
                                 if not (own.search(person_name(p)) or own.search(str(p.get("mention", ""))))]}
    said_alone = bool(ALONE.search(next((t["utterance"] for t in state["turns"] if t["turn_id"] == turn), "")))
    if details["alone"] and not details["with_whom"]:
        # (a said "on my own" replaces a companion copied before: the relaxing kept Ines)
        if event["with_whom"] and not (correction or said_alone):
            pass
        else:
            event["with_whom"] = []
            event["status"]["with_whom"] = "explicit_none"
            if all(t["turn_id"] != turn for t in event["human_turn"]):
                event["human_turn"].append({"turn_id": turn, "utterance": state["turns"][turn - 1]["utterance"]})
    elif details["with_whom"]:
        names = []
        # (one mention, two people: "Paco and his colleague" kept only Paco, live chat 43)
        more = []
        for person in details["with_whom"]:
            pair = re.fullmatch(r"\s*([A-Z][\wÀ-ÿ]+)\s+and\s+(his|her|their|my|a|the)\s+([a-z]+)\s*", str(person.get("mention", "")))
            if pair and person_name(person) == pair.group(1) and pair.group(3) not in STOPWORDS:
                second = f"{pair.group(1)}'s {pair.group(3)}" if pair.group(2) in ("his", "her", "their") \
                    else f"{pair.group(2)} {pair.group(3)}"
                person["mention"] = pair.group(1)
                if not any(person_name(p).casefold() == second.casefold() for p in details["with_whom"]):
                    more.append({"mention": second, "person": second})
        details = {**details, "with_whom": details["with_whom"] + more}
        for person in details["with_whom"]:
            name = person["person"]
            if name == "?":
                # Only an unknown 'he'/'she' needs asking; 'friends', 'my neighbour', 'teammates' are fine
                # as they are (a simulated person was asked "who do you mean by 'friends'?")
                if re.fullmatch(r"(he|she|him|her|they|them)", person["mention"], re.I):
                    state["agenda"]["unclear_person"] = {"event_id": ref, "mention": person["mention"]}
                    continue
                name = person["mention"]
            # (the mention ends with the person: not 'my cat Mochi on my chest', live chat 42)
            cut = re.split(r"\s+(?:on|in|at|from|while|during|lol|haha)\b", person["mention"], maxsplit=1, flags=re.I)[0]
            if cut != person["mention"] and name.casefold() in cut.casefold():
                person = {**person, "mention": cut}
            name = resolve_person(state, name, person["mention"])
            # (not a mention of several: 'the other nurses and Dr. Okafor' for Dr. Okafor, live chat 39)
            names.append(person["mention"] if person["mention"].casefold() != name.casefold() and
                         not re.fullmatch(r"(he|she|him|her|they|them|we|us)", person["mention"], re.I)
                         and not re.search(r"\band\b|,|&", person["mention"], re.I) else name)
            state["people"][name]["mentions"].append({"event_id": ref, "mention": names[-1]})
        if names:
            # ('my colleague Pieter' and later 'Pieter' are one person, live chat 4, night 3 December)
            merged = list(event["with_whom"])
            for name in names:
                if not any(name.split() and other.split() and name.split()[-1].casefold() == other.split()[-1].casefold()
                           for other in merged):
                    merged.append(name)
            record(state, ref, "with_whom", names if correction else merged, turn, correction)


def resolve_person(state, name, mention):
    """One entry per person; 'my flatmate Lotte', 'Lotte' and 'her' point to the same person."""
    for known in state["people"]:
        # (one person named out of a group is not the group: "my colleague Sara" after "my colleagues" was saved
        # as the colleagues, Martín's spoken day, 8 December; the course matches companions through these chains)
        group = any(re.search(rf"\b{re.escape(known)}s\b", m["mention"], re.I)
                    for m in state["people"][known]["mentions"])
        if known.casefold() == name.casefold() or (known.casefold() in mention.casefold() and not group):
            return known
    state["people"][name] = {"name": name, "mentions": [],
                             "type": "animal" if ANIMALS.search(name + " " + mention) else "person"}
    return name


# ================================================================ timeline
def interval(event):
    """(start, end) in minutes from midnight; after midnight at the end of the day counts as 24:00+."""
    start = to_minutes(event["start"])
    if start is None:
        return None
    start += 24 * 60 if event.get("next_day") else 0
    return start, start + (event["how_long"] or 0)


def set_start(state, ref, minutes, turn, correction=False):
    """Record a start time. 'Went to bed at 00:30' after an evening is after midnight, not the start of
    the day (a live test put bedtime first and the agent never noticed the day had ended). A baker who
    starts at 03:30 before anything else is still early morning."""
    event = state["events"][ref]
    if minutes >= 24 * 60:
        minutes -= 24 * 60
        event["next_day"] = True
    elif minutes < 5 * 60:
        # (also after an activity that ran into the evening: bed at 00:30 after a wedding shoot 09:00-22:00, live
        # chat 34: put first in the day)
        event["next_day"] = any(interval(e) and (interval(e)[0] >= 18 * 60 or interval(e)[1] >= 20 * 60)
                                for r, e in state["events"].items() if r != ref)
    else:
        event.pop("next_day", None)
        # (after a night that ran into the next morning: "metro home at 8:15" after a shift 20:00-08:00, before the
        # day began at noon, live chat 39: put first in the day)
        first = min([interval(e)[0] for r, e in state["events"].items() if r != ref and interval(e)] or [0])
        if minutes < first and any(interval(e) and interval(e)[1] > 24 * 60 and minutes + 24 * 60 >= interval(e)[1] - 120
                                   for r, e in state["events"].items() if r != ref):
            event["next_day"] = True
    return record(state, ref, "start", to_clock(minutes), turn, correction)


def chronological(state):
    """Events in day order: by clock time, untimed events right after the event they followed."""
    keys = {}

    def key(ref, depth=0):
        if ref in keys:
            return keys[ref]
        event = state["events"][ref]
        span = interval(event)
        if span:
            value = span[0]
        elif event["after"] in state["events"] and depth < 20:
            value = key(event["after"], depth + 1) + 1
        else:
            value = 9999 + int(ref.replace("event", ""))
        keys[ref] = value
        return value

    return sorted(state["events"], key=lambda ref: (key(ref), int(ref.replace("event", ""))))


def latest_event(state):
    order = chronological(state)
    if not order:
        return None
    # (not a break inside a longer activity: after the dinner break at 19:00 of a shift until 23:00 the story goes on
    # from the shift, "cycled home after handover" was put after the dinner, live chat 22)
    last = interval(state["events"][order[-1]])
    for ref in order[:-1]:
        span = interval(state["events"][ref])
        if last and span and state["events"][ref]["how_long"] and span[0] < last[0] < span[1] \
                and last[1] < span[1]:
            return ref
    return order[-1]


def open_gaps(state):
    """Time windows between consecutive timed activities that nobody has explained yet.

    Walks through the day in time order. After an activity whose end is known
    (start + duration, or waking up, which is a moment), the next activity should
    start; if it starts at least MIN_GAP minutes later, that window is a gap.
    Windows the person called "nothing" or could not remember are not asked again.
    An activity without a duration stops the walk: its duration is asked first.
    """
    timed = []
    for ref, event in state["events"].items():
        span = interval(event)
        if not span:
            continue
        moment = bool(WAKE.search(event["event_label"]))
        end = span[0] if moment else (span[1] if event["how_long"] else None)
        timed.append((span[0], end, ref))
    for window in state["idle"]:
        timed.append((window[0], window[1], None))
    timed.sort(key=lambda item: (item[0], item[1] if item[1] is not None else 99999))
    gaps, cursor, before = [], None, None
    for start, end, ref in timed:
        if cursor is not None and start - cursor >= MIN_GAP and ref is not None:
            window = [cursor, start]
            if window not in state["skipped_gaps"]:
                gaps.append((window, before, ref))
        if end is None:
            cursor, before = None, None
            continue
        if cursor is None or end >= cursor:
            cursor = end
            before = ref if ref is not None else before
    return gaps


# =============================================================== the agenda
def missing(event):
    return [field for field in ASKABLE if event["status"][field] == "not_asked"]


TRIP_VEHICLES = [(r"\be-?bike\b", "e-bike"), (r"\b(?:cycl\w*|bik\w*|bicycle)\b", "bicycle"),
                 (r"\bbus\b", "bus"), (r"\btram\b", "tram"), (r"\btrain\b", "train"),
                 (r"\b(?:metro|subway|underground)\b", "metro"), (r"\b(?:taxi|cab|uber)\b", "taxi"),
                 (r"\bscooter\b", "scooter"), (r"\b(?:ferry|boat)\b", "ferry"), (r"\b(?:plane|flight|flew|flying)\b", "plane"),
                 (r"\b(?:car|driv\w*|drove)\b", "car")]

# What the activity was about and what was used, asked at the end for the main activities (the example days fill
# 'what' for 67 and 'with_what' for 90 of their 100 events; Leolani saved almost none, 8 December). At most
# CONTENT_QUESTIONS of these besides the meals, so the end does not become an interrogation.
CONTENT_QUESTIONS = 3


def content_question(event):
    """The question about what an activity was about, or None when there is none worth asking."""
    label = event["event_label"].lower()
    if event["event_type"] == "meal" or re.search(r"\bcook\w*", label):
        if re.search(r"\b(?:cook|prepar|mak)\w*", label):
            return "What did you cook?"
        meal = MEAL_WORD.search(label)
        return f"What did you have for {meal.group(1).lower()}?" if meal else "What did you eat?"
    # (shopping and watching even when told as small things: "I went to the supermarket at 6" was not asked what
    # was bought, Martín's spoken day, 8 December)
    if event["event_type"] == "shopping" or re.search(r"\b(?:shop\w*|buy\w*|bought|supermarket)\b", label):
        return "What did you buy?"
    if re.search(r"\b(?:watch\w*|movie|film|series)\b", label):
        return "What did you watch, and on what?"
    if event.get("importance") != "major":
        return None
    if re.search(r"\bread\w*", label):
        return "What did you read?"
    if re.search(r"\bplay\w*", label):
        return "What did you play?"
    # (not meeting someone: 'meeting the granddaughter', live test as Henk, 8 December)
    if re.search(r"\bmeeting\b(?!\s+(?:the|my|his|her|our|their|a|an|with|up)\b)", label):
        return "What was the meeting about?"
    if event["event_type"] == "work":
        return "What did you work on, and what did you use for it?"
    if event["event_type"] == "study":
        return "What did you study, and what did you use for it?"
    if event["event_type"] == "communication" or re.search(r"\b(?:call\w*|talk\w*|chat\w*)\b", label):
        return "What did you talk about?"
    if event["event_type"] == "hobby":
        return "What did you do exactly, and what did you use?"
    return None


def content_to_ask(event):
    """A main activity, not a meal, whose content was not told and not asked yet, with a question for it."""
    return event["event_type"] != "meal" and not event["what"] and not event["with_what"] \
        and event["status"].get("what", "not_asked") == "not_asked" and content_question(event) is not None


def food_to_ask(event):
    """A meal whose food was not told and not asked yet. The example days of the course keep the food of every meal
    in 'what' ('yoghurt, granola, coffee' for breakfast, 'pasta, vegetables' for cooking dinner), and Leolani never
    asked it (Martín, 8 December: "no haría falta que Leolani preguntara qué he comido, desayunado o cenado?")."""
    label = event["event_label"]
    return event["event_type"] == "meal" and not event["what"] \
        and event["status"].get("what", "not_asked") == "not_asked" \
        and bool(MEAL_WORD.search(label) or re.search(r"\b(?:cook\w*|eating|snack\w*|meal)\b", label, re.I))


def content_asked_before(state, ref):
    """What it was about was already asked of another activity with the same name (a teacher's second classes,
    chat 38 replayed): not asked again."""
    label = state["events"][ref]["event_label"].lower()
    return any(other != ref and e["event_label"].lower() == label and e["status"].get("what", "not_asked") != "not_asked"
               for other, e in state["events"].items())


def next_fields(state, ref):
    """Which details to ask next for an activity, in one question, or None when it is done. At a meal, what was eaten
    goes with its first question of one detail ("How long did breakfast take? And what did you have?"), or alone when
    nothing else is left (Martín, 8 December: "si digo que he desayunado a las 9, que me pregunte qué he desayunado y
    cuánto ha durado"). What was not asked then is asked before the summary (see choose_goal)."""
    fields = timing_and_company(state, ref)
    # (and what any main activity was about, the same way: "When I say I went to the supermarket, ask what I bought;
    # when I say I watched a film, which film", Martín, 8 December; the end only catches what was missed)
    if ref not in state["events"] or not (food_to_ask(state["events"][ref])
                                          or (content_to_ask(state["events"][ref]) and not content_asked_before(state, ref))):
        return fields
    if fields is None:
        # (alone only right after the meal was told: an earlier one waits for the end, so the story is not cut)
        last = state["turns"][-1]["turn_id"] if state["turns"] else None
        told_now = any(t["turn_id"] == last for t in state["events"][ref].get("human_turn") or [])
        return ["what"] if told_now else None
    if fields in (["start"], ["how_long"], ["with_whom"]):
        return fields + ["what"]
    return fields


def timing_and_company(state, ref):
    """Which time, place or company to ask next for an activity, in one question, or None when it is done."""
    event = state["events"][ref]
    if event["questions"] >= MAX_QUESTIONS[event["importance"]]:
        return None
    todo = missing(event)
    # Going to sleep ends the day: only its time ("And falling asleep: how long did it take?", live chat 4)
    if END_OF_DAY.search(event["event_label"] + " " + event["description"]) or \
            re.search(r"\b(sleep\w*|asleep|bed\s*time|going to bed)\b", event["event_label"], re.I):
        return ["start"] if "start" in todo and not event["start"] else None
    if event.get("end_known") and "how_long" in todo:
        # The end was said ("until 17:30"): the length follows from the start, never asked
        todo = [f for f in todo if f != "how_long"]
    if event.get("how_long_guessed") and event["status"]["how_long"] != "asked":
        # A trip's length worked out from the gap before the next activity is asked, not assumed (Martín's spoken
        # test, 8 December: "Then I cycled to the university", lecture at 9, saved 08:35-09:00 without asking)
        return ["how_long"]
    if event["event_type"] == "travel" and event["after"] in state["events"] \
            and interval(state["events"][event["after"]]) and state["events"][event["after"]]["how_long"]:
        # (once the next activity has a time and the trip is still without a length, the gap being too long to be
        # the ride, it is asked: "After studying I went back home", the run at 6:30, was saved '~17:00 going home'
        # and never asked, Martín's spoken test, 8 December)
        if event["start"] and not event["how_long"] and event["status"]["how_long"] == "not_asked" \
                and any(e["after"] == ref and e["start"] for e in state["events"].values()):
            return ["how_long"]
        return None  # a trip after a timed activity is placed once the next activity has a time
    # (going somewhere says where: 'going to the library' was asked "where was that?", live chat 13)
    if GOING_TO.match(event["event_label"]):
        todo = [f for f in todo if f != "where"]
    if event["importance"] == "minor" or WAKE.search(event["event_label"]):
        # Minor activities only need a place in the timeline
        # (and their length when a long stretch follows them: the bath at 20:10 and bed at 21:30 hid 80 minutes,
        # live chat 10)
        span = interval(event)
        later = [interval(e)[0] for r, e in state["events"].items() if r != ref and interval(e)
                 and span and interval(e)[0] > span[0]]
        if span and not event["how_long"] and not event.get("end_known") and "how_long" in todo \
                and not WAKE.search(event["event_label"]) and later and min(later) - span[0] > 45:
            return ["how_long"]
        return ["start"] if "start" in todo and not placed_by_neighbours(state, ref) else None
    timing = [field for field in ("start", "how_long") if field in todo]
    # A short stretch before the next activity starts: it lasted until then, not asked ("then I set the table, we
    # ate at 1:30" after helping in the kitchen until 13:20, live chat 8)
    span = interval(event)
    if timing == ["how_long"] and span:
        order = chronological(state)
        later = [interval(state["events"][r]) for r in order[order.index(ref) + 1:]
                 if interval(state["events"][r])] if ref in order else []
        if later and 0 < later[0][0] - span[0] <= 15:
            event["how_long"] = later[0][0] - span[0]
            event["approximate"] = True
            timing = []
    if timing:
        return timing
    # After a trip to a place ('biking to Uni'), the activity is there: not asked (live chat 3 December)
    before = state["events"].get(event["after"]) if event["after"] else None
    if moved_to(event) or (before and before.get("stay")):
        before = None                        # they went somewhere else for it ("went grocery shopping")
    if "where" in todo and before and before["event_type"] == "travel" and before["where"] and goes_somewhere(before) \
            and not re.search(r"\bhome\b", " ".join(before["where"]), re.I):
        if not event["where"]:
            event["where"] = list(before["where"])
        todo = [f for f in todo if f != "where"]
    elif "where" in todo and before and before["event_type"] == "travel" and re.search(
            r"\bhome\b", before["event_label"] + " " + " ".join(before["where"]), re.I):
        if not event["where"]:
            event["where"] = ["home"]
        todo = [f for f in todo if f != "where"]
    elif "where" in todo and before and not moved_to(event) and event["event_type"] in ("work", "study"):
        # (only work or study at the workplace: lunch after the gym is not at the gym)
        # No trip since the last place told: still there ("the afternoon answering emails: where did you do that?"
        # after a day at the office, live chat 4, night 3 December)
        order = chronological(state)
        for other in reversed(order[:order.index(ref)] if ref in order else []):
            if state["events"][other]["event_type"] == "travel":
                if goes_somewhere(state["events"][other]):
                    break
                continue
            if state["events"][other]["where"] and state["events"][other]["event_type"] in ("work", "study"):
                # (a room named after that activity is its own: the 'consult room' of the consults is not where the
                # surgery was, live chat 20)
                own = {root(w) for w in words(state["events"][other]["event_label"]) if len(w) > 3}
                if any(root(w) in own for w in words(state["events"][other]["where"][0]) if len(w) > 3):
                    break
                if not event["where"]:
                    event["where"] = list(state["events"][other]["where"][:1])
                todo = [f for f in todo if f != "where"]
                break
    # Company and place in one question; a place alone is not worth an extra question
    if "with_whom" in todo:
        return ["with_whom", "where"] if "where" in todo else ["with_whom"]
    return None


def placed_by_neighbours(state, ref):
    return state["events"][ref]["after"] is not None and state["events"][ref]["how_long"] is not None


def companion_hint(state, ref):
    """The most recent companion of an earlier activity, e.g. 'Ines' for lunch after breakfast with Ines.
    Not suggested again if one of Leolani's last three questions already suggested the same person."""
    last_agent = " ".join(t["utterance"] for t in state["turns"][-6:] if t["speaker"] == "agent")
    order = chronological(state)
    # (the same activity just before, with a break between: its company, "two more classes" after the classes with
    # the teenagers, not Marco of the break, live chat 38)
    same = [r for r in order[max(0, order.index(ref) - 2):order.index(ref)]
            if same_activity(state["events"][r]["event_label"], state["events"][ref]["event_label"])
            and state["events"][r]["with_whom"]]
    if same:
        hint = re.sub(r"\b(my|our)\b", "your", person_name(state["events"][same[-1]]["with_whom"][-1]), flags=re.I)
        return None if hint in last_agent else hint
    # Only the activity right before (or the one before that): a companion from hours earlier is a
    # strange suggestion ("Where did you feed the dog, and was your granddaughter there too?")
    for other in reversed(order[max(0, order.index(ref) - 2):order.index(ref)]):
        # (not across a trip made without them: "the team meeting: were you with your sister Ana again?" after
        # breakfast with Ana and the drive to work, live chat 4, night 3 December)
        if state["events"][other]["event_type"] == "travel" and not state["events"][other]["with_whom"]:
            return None
        # (nor the other side of a call: "was a client there too?" for the emails after a call with a client)
        # (also one met online: "just me and the recruiter on zoom", then "was the recruiter on zoom there too?" for
        # the run after it, live chat 30)
        # (or done online: "were you with Emma?" after tutoring Emma on zoom, live chat 38)
        if any(re.search(r"\b(?:online|zoom|teams|skype|facetime|video call)\b", p, re.I)
               for p in state["events"][other]["where"]):
            continue
        if state["events"][other]["event_type"] == "communication" or any(
                re.search(r"\b(?:on|via|over)\s+(?:zoom|teams|skype|facetime|the phone|phone|video|a call)\b", str(p), re.I)
                for p in state["events"][other]["with_whom"]):
            continue
        if state["events"][other]["with_whom"]:
            hint = state["events"][other]["with_whom"][-1]
            # (not someone who had left: "after Emma left we watched the news", live chat 8)
            told = " ".join(t["utterance"] for t in state["events"][ref]["human_turn"])
            if any(re.search(rf"\b{re.escape(w)}\s+(?:had\s+)?(?:left|went home|had gone|was gone)\b", told, re.I)
                   for w in words(hint) if w not in ("my", "our", "the", "your") and len(w) > 2):
                return None
            # Leolani speaks to the person: 'my parents' -> 'your parents' ("Were my parents there too?")
            hint = re.sub(r"\b(my|our)\b", "your", hint, flags=re.I)
            return None if hint in last_agent else hint
    return None


def highlights_ahead(state, text):
    """Take out (and return) the activities of photos that the story has not reached yet.

    The photos come first, so the training at 20:00 of a photo is known before the day is told from waking up;
    every bare hour after it was read after 20:00 ("breakfast at 9" saved at 21:00, "class at 11" at 23:00). Until
    the story gets there, those activities are not in the day the message is read against. One the message names
    ("then I biked to the training") is where the story is."""
    goal = state["agenda"].get("goal") or {}
    told = [interval(e) for e in state["events"].values() if not e.get("photo") and interval(e)]
    reached = max((span[1] for span in told), default=None)
    ahead = {}
    for ref, event in list(state["events"].items()):
        # (nor the one the activity asked about leads to: the ride to the training)
        if not event.get("photo") or (goal.get("event_id") and goal["event_id"] in (ref, event.get("after"))) or mentioned_at(
                {"label": event["event_label"], "description": ""}, text) < len(text):
            continue
        # (one starting soon after is reached: after the shower until 8:50 comes the photo's breakfast at 9)
        if reached is None or (event["start"] and to_minutes(event["start"]) > reached + 30):
            ahead[ref] = state["events"].pop(ref)
    state["agenda"]["ahead"] = list(ahead)
    return ahead


def highlights_back(state, ahead, created, turn):
    """Put the photos' activities back; one told again as the story reaches it ("then at 8 I had training") is that
    photo's activity, not a second one."""
    for ref in list(created):
        new = state["events"].get(ref)
        if not new:
            continue
        # (by name or what was had: 'making pancakes' is the photo's 'breakfast' with pancakes)
        mine = {w[:5] for w in words(" ".join([new["event_label"]] + new["what"]))
                if len(w) > 3 and w not in STOPWORDS}
        for old_ref, old in list(ahead.items()):
            theirs = {w[:5] for w in words(" ".join([old["event_label"]] + old["what"]))
                      if len(w) > 3 and w not in STOPWORDS}
            near = not new["start"] or not old["start"] or abs(to_minutes(new["start"]) - to_minutes(old["start"])) <= 90
            if near and (same_activity(new["event_label"], old["event_label"]) or mine & theirs):
                state["events"][old_ref] = ahead.pop(old_ref)
                join_events(state, old_ref, ref, turn)
                created.remove(ref)
                break
    return created


def meal_fits(event, window):
    """Whether a meal named by its time of day can be in this window (in minutes): no lunch at 9:20."""
    meal = re.search(r"\b(breakfast|brunch|lunch|dinner|supper)\b", event["event_label"], re.I)
    if not meal:
        return True
    first, last = MEAL_HOURS[meal.group(1).lower()]
    return window[0] < last and window[1] > first


def next_photo(state):
    """The goal of asking about the first photo not asked about yet, or None."""
    for index, photo in enumerate(state.get("photos", [])):
        if not photo["asked"]:
            photo["asked"] = True
            return {"kind": "photo", "photo": index}
    return None


def photo_seen(description):
    """What Leolani says she sees in a photo, from the VLM's description: 'a modern kitchen with blue cabinets'."""
    seen = re.split(r"(?<=[.!?])\s+", description.strip())[0].rstrip(".!? ")
    seen = re.sub(r"^(?:the|this)\s+(?:image|photo|picture)\s+(?:shows|depicts|features|contains)\s+", "", seen,
                  flags=re.I)
    seen = re.sub(r"^(?:an?\s+)?(?:image|photo|picture)\s+of\s+", "", seen, flags=re.I)
    parts = seen.split(", ")
    while len(parts) > 1 and len(", ".join(parts).split()) > 16:
        parts.pop()
    seen = ", ".join(parts)
    return seen[:1].lower() + seen[1:] if not re.match(r"[A-Z]{2}|I\b", seen) else seen


def overlap_to_check(state):
    """The first two activities, one after the other, where the first one's told times run at least 10 minutes into
    the second one's start (not one inside the other, nor a length Leolani worked out herself), not checked yet."""
    checked = [tuple(pair) for pair in state.get("overlaps_checked", [])]
    order = [ref for ref in chronological(state) if interval(state["events"][ref])
             and state["events"][ref]["how_long"]]
    for i, first in enumerate(order):
        a = state["events"][first]
        if a.get("how_long_guessed") or a.get("trip_guess"):
            continue
        for second in order[i + 1:]:
            b = state["events"][second]
            (a0, a1), (b0, b1) = interval(a), interval(b)
            if a0 < b0 and a1 - b0 >= 10 and a1 < b1 and (first, second) not in checked \
                    and not b.get("start_inferred") and not b.get("approximate"):
                # (only a start the person said: not cooking at 19:00 worked out from "cooked for like an hour, ate
                # around 8", live chat 7)
                return first, second
    return None


def choose_goal(state, reading, created):
    """The next goal; before the summary, what was eaten at each meal whose food was not told, one meal at a time
    (the example days keep it in 'what'). Asked at the end, so the story of the day is not cut by it."""
    previous = state["agenda"].get("goal") or {}
    if previous.get("food") and not created and reading["intent"] not in ("question",):
        goal = {"kind": "finish"}
    else:
        goal = plan_goal(state, reading, created)
    # (what it was about is asked once: not again with the company asked a second time, chat 38 replayed)
    if goal.get("kind") == "fields" and "what" in (goal.get("fields") or []) \
            and goal.get("event_id") in state["events"]:
        state["events"][goal["event_id"]]["status"]["what"] = "asked"
    said = (state["turns"][-1].get("utterance") or "") if state["turns"] else ""
    # (not when they are leaving: "That's all, bye.")
    # ("Continue." to one of these questions skips only that one, Martín's spoken day, 8 December)
    if goal.get("kind") == "finish" and (reading["intent"] not in ("move_on",) or previous.get("food")) \
            and not re.search(r"\b(?:bye|goodbye|gotta go|have to go)\b", said, re.I):
        # (in the order of the day; a meal without a time last)
        asked = state["agenda"].get("content_asked", 0)
        meals = sorted((ref for ref in state["events"] if food_to_ask(state["events"][ref])
                        or (asked < CONTENT_QUESTIONS and content_to_ask(state["events"][ref])
                            and not content_asked_before(state, ref))),
                       key=lambda r: (interval(state["events"][r]) or (10 ** 6,))[0])
        if meals:
            state["events"][meals[0]]["status"]["what"] = "asked"
            if not food_to_ask(state["events"][meals[0]]):
                state["agenda"]["content_asked"] = asked + 1
            return {"kind": "fields", "event_id": meals[0], "fields": ["what"], "food": True,
                    "react": bool(previous.get("food"))}
    return goal


def plan_goal(state, reading, created):
    """Decide WHAT the next turn must achieve. The LLM only decides how to say it.

    Order of priorities:
      0. the person wants to stop, did not understand, wants to move on, or named someone unclear
      1. the activity in focus: ask its key details (at most two questions per activity)
      2. activities already mentioned but not discussed yet, in the order they happened
      3. unexplained time windows between activities ("between breakfast and the gym")
      4. the next thing after the last activity; then the next part of the day; then finish
    """
    agenda = state["agenda"]
    previous = agenda.get("goal") or {}
    # A short reaction ("Oh nice!") when the person told something new or answered with real
    # content, but never two turns in a row, so it stays natural and not over the top.
    told = bool(created) or bool(reading["updates"]) or reading["intent"] == "nothing"
    # At most two reactions in a row, then a plain question: a mix of short and longer turns
    react = told and agenda.get("reactions_in_row", 0) < 2

    # "nope, that's it, thanks!" after the summary: say goodbye, not the summary again (live chat 6, 4 December)
    # (also when Qwen repeats an update that changes nothing: "that's everything, thank you" came with the meeting's
    # company again, and the summary was shown a third time, live chat 18)
    turn = state["turns"][-1]["turn_id"] if state["turns"] else None
    changed = any(c.get("turn_id") == turn for c in state["changes"])
    # (nor when nothing changed at all: "I don't know." came with an empty update of the YouTube, and the summary was
    # shown again, Martín's spoken test 8 December)
    if previous.get("kind") in ("finish", "goodbye") and not created and (
            not reading["updates"] or not changed or (reading["intent"] == "finish" and not changed)):
        return {"kind": "goodbye"}
    if reading["intent"] == "finish":
        # "That's all" in the afternoon often means "that's all for now": ask once about the rest of the day
        last = latest_event(state)
        span = interval(state["events"][last]) if last else None
        ended = any(END_OF_DAY.search(e["event_label"] + " " + e["description"]) for e in state["events"].values())
        if span and span[1] < 18 * 60 and not ended and not agenda.get("asked_rest"):
            agenda["asked_rest"] = True
            agenda["part"] = "evening"
            return {"kind": "part", "part": "evening", "react": False, "rest": True}
        return {"kind": "finish"}
    if previous.get("kind") == "greet" and not created:
        return next_photo(state) or {"kind": "wake"}
    if reading["intent"] == "question" and previous.get("kind") not in (None, "greet", "finish"):
        return {**{k: v for k, v in previous.items() if k not in ("text", "turn_id")}, "rephrase": True,
                "react": False}
    # Nothing understood ("Hada Sour", speech heard wrong, asked what came after waking up): the question again, once,
    # not the next part of the day ("How about lunchtime?" came at 7:50, Martín's spoken test 8 December)
    if reading["intent"] == "small_talk" and not created and not reading["updates"] and not reading.get("name") \
            and previous.get("kind") in ("continue", "fields", "wake", "gap") and not previous.get("rephrase") \
            and (previous.get("event_id") is None or previous["event_id"] in state["events"]) \
            and not re.search(r"\b(?:thanks?|thank you|good|fine|ok(?:ay)?|right|nothing|no ?one|nobody|don'?t know|"
                              r"not sure|no idea|forgot|can'?t remember|skip|never ?mind)\b",
                              (turn and state["turns"][-1].get("utterance") or "").lower()):
        return {**{k: v for k, v in previous.items() if k not in ("text", "turn_id")}, "rephrase": True,
                "react": False}
    unclear = agenda.get("unclear_person")
    if unclear and unclear["event_id"] in state["events"]:
        return {"kind": "clarify_person", "event_id": unclear["event_id"], "mention": unclear["mention"]}
    # Two activities whose times run into each other are checked with the person, once (Martín's spoken test, 8
    # December: "I took the bus to university which took me one hour" after resting until 9:20, then "From 10 to 12
    # I had a seminar": the bus was saved 9:20-10:20, over the seminar's start, and nothing was said)
    clash = overlap_to_check(state)
    if clash and reading["intent"] not in ("finish", "move_on"):
        state.setdefault("overlaps_checked", []).append(list(clash))
        return {"kind": "overlap", "event_id": clash[0], "other": clash[1], "react": False}
    if reading["intent"] == "move_on":
        agenda["queue"] = []
        if previous.get("kind") == "gap":
            state["skipped_gaps"].append(previous["window"])
        return next_part(state)
    # Asked about the stretch before an activity they told ("between working and the training at 20:00"), nothing
    # new: that stretch is not asked again ("I already told you")
    # (also without naming it: "I already told you" ended the conversation, live test 3 December)
    if previous.get("kind") == "continue" and previous.get("window") and not created and not reading["updates"]:
        state["skipped_gaps"].append(previous["window"])
        last = latest_event(state)
        if last and reading["intent"] != "finish" and not END_OF_DAY.search(state["events"][last]["event_label"]):
            return {"kind": "continue", "event_id": last, "react": False}

    # 1-2. Activities mentioned and not discussed yet, in the order they happened
    queue = agenda["queue"]
    # (and a trip whose length is still open once what came after it has a time: "After studying I went back home",
    # the run at 6:30, was left at '~17:00 going home', Martín's spoken test, 8 December)
    for ref, event in state["events"].items():
        if event["event_type"] == "travel" and ref not in queue and event["status"]["how_long"] == "not_asked" \
                and not event["how_long"] and event["start"] and next_fields(state, ref) == ["how_long"]:
            queue.append(ref)
    queue.sort(key=chronological(state).index)
    while queue:
        ref = queue[0]
        fields = next_fields(state, ref)
        if not fields:
            queue.pop(0)
            continue
        state["events"][ref]["questions"] += 1
        # Name the activity when the last question was about something else,
        # unless the person just told us about this one activity only.
        # Also when the person has just told about other activities: after "I went to bed at 11", "How long did it
        # take?" about the cooking reads as a question about bedtime (live test 3 December).
        # (also when the message changed another activity: "the bus was at 8, not 7:45" then "Where was that?" about
        # the exam, live chat 6)
        # (also the one activity just told, when the message changed others too: "What time was that?" for the shower
        # told with the bike ride put right, live chat 35)
        others_changed = any(u["event_id"] != ref and u["event_id"] in state["events"] for u in reading["updates"])
        mention = (previous.get("event_id") != ref or any(r != ref for r in created) or others_changed) \
            and (created != [ref] or others_changed)
        goal = {"kind": "fields", "event_id": ref, "fields": fields, "mention": mention, "react": react,
                "just_mentioned": ref in created}
        if "with_whom" in fields:
            hint = companion_hint(state, ref)
            if hint:
                goal["hint"] = hint
        return goal

    # The photos of the day's highlights first; then the day from waking up (not the time between two photos)
    photo = next_photo(state)
    if photo:
        return photo
    if state.get("photos") and not agenda.get("asked_wake") and not any(
            re.search(r"\b(wak\w*|woke|got up|getting up)\b", e["event_label"]) for e in state["events"].values()):
        agenda["asked_wake"] = True
        return {"kind": "wake", "after_photos": True}

    # 3. Unexplained time between activities
    gaps = open_gaps(state)
    if gaps:
        window, before, after = gaps[0]
        # (an activity known to end where the window ends, with no start: when it started is the question, not what
        # was done then -- "And midnight, what did you do?" for the drive home that got in at midnight, live chat 34)
        ending = [r for r, e in state["events"].items() if not e["start"] and e.get("after") == before
                  and to_minutes(e.get("end_known")) is not None
                  and to_minutes(e["end_known"]) % (24 * 60) == window[1] % (24 * 60)]
        if len(ending) == 1 and "start" not in state["events"][ending[0]].get("asked", []):
            state["events"][ending[0]].setdefault("asked", []).append("start")
            return {"kind": "fields", "event_id": ending[0], "fields": ["start"], "mention": True, "react": react,
                    "just_mentioned": False}
        if window[1] - window[0] <= MAX_GAP:
            return {"kind": "gap", "window": window, "before": before, "after": after, "react": react}
        # A long stretch: continue the story from the last thing before it
        order = chronological(state)
        earlier = [ref for ref in order[:order.index(after)]]
        # The question names the activity after the stretch too: "How did your day continue after working?" right
        # after the person told the basketball training at 20:00 sounded like going back (live test 3 December)
        # (not for most of a day: "between your nap and going to bed" says nothing)
        return {"kind": "continue", "event_id": earlier[-1] if earlier else before, "window": window,
                "until": after if window[1] - window[0] <= 8 * 60 else None, "react": react}

    # 3b. A trip that could not be placed: the time between its neighbours is too long for just the trip
    # (a terse person's 'school run' between breakfast at 7:50 and the stand-up at 9:00)
    for ref in chronological(state):
        event = state["events"][ref]
        following = [e for e in state["events"].values() if e["after"] == ref and e["start"]]
        before = state["events"].get(event["after"]) if event["after"] else None
        if event["event_type"] == "travel" and event["start"] is None and event["questions"] == 0 and following \
                and before and interval(before) and \
                interval(following[0])[0] - interval(before)[1] > MAX_TRIP:
            event["questions"] += 1
            return {"kind": "fields", "event_id": ref, "fields": ["start"], "mention": True, "react": react,
                    "just_mentioned": False}

    # 4. The rest of the day
    last = latest_event(state)
    if last is None:
        return {"kind": "wake"}
    # (the story goes on after work 9-18, not after the call 15:30-17:00 inside it, live chat 7)
    last_span = interval(state["events"][last])
    if last_span:
        holders = [r for r, e in state["events"].items() if r != last and interval(e) and e["how_long"]
                   and interval(e)[0] <= last_span[0] and interval(e)[1] > max(last_span[1], last_span[0])]
        if holders:
            last = max(holders, key=lambda r: interval(state["events"][r])[1])
    event = state["events"][last]
    span = interval(event)
    if span:
        agenda["part"] = part_of_day(span[1] if event["how_long"] else span[0])
    # (also a bare 'sleep' at night: "I read a book and sleep at 22.30" asked "How did your day continue after
    # sleep?", live chat 37)
    if (END_OF_DAY.search(event["event_label"] + " " + event["description"])
            or re.fullmatch(r"\s*(?:sleep|sleeping|asleep|falling asleep|fell asleep)\s*", event["event_label"], re.I)) and (
            agenda["part"] in ("evening", "night") or (span and span[0] >= 19 * 60)):
        return {"kind": "finish"}
    nothing_new = not created and not reading["updates"]
    if previous.get("kind") in ("continue", "part") and nothing_new:
        return next_part(state)
    # "What came next after lunch?" asked again and again while the person keeps telling the same thing again
    # (bench r10q, Emma terse: 21 repeated questions). After two tries with nothing new, go on to the next part.
    if previous.get("kind") == "continue" and previous.get("event_id") == last and not created:
        agenda["stuck"] = agenda.get("stuck", 0) + 1
        if agenda["stuck"] >= 2:
            agenda["stuck"] = 0
            return next_part(state)
    else:
        agenda["stuck"] = 0
    return {"kind": "continue", "event_id": last, "react": react}


def next_part(state):
    order = ["morning", "midday", "afternoon", "evening"]
    agenda = state["agenda"]
    current = agenda.get("part", "morning")
    index = order.index(current) + 1 if current in order else 1
    # (a part the told activities already fill from end to end is not asked about: "What did you do around noon?"
    # to a night nurse who slept from 08:15 to 14:00, live chat 33)
    spans = sorted(s for s in (interval(e) for e in state["events"].values()) if s and s[1] > s[0])
    while index < len(order) and part_filled(order[index], spans):
        index += 1
    if index >= len(order):
        return {"kind": "finish"}
    agenda["part"] = order[index]
    return {"kind": "part", "part": order[index], "react": False}


def part_filled(part, spans):
    """Do these (start, end) minute spans cover the whole part of the day, short gaps aside? (An activity with only a
    start, 'getting ready ~20:45' before a ride at 21:15, leaves a half hour that is no reason to ask for the
    evening.)"""
    window = next(((a * 60, b * 60) for name, a, b in PARTS if name == part), None)
    if not window:
        return False
    reached = window[0]
    for start, end in spans:
        if start > reached + 30:
            break
        reached = max(reached, end)
    return reached >= window[1]


def goal_events(goal):
    return [goal["event_id"]] if goal.get("event_id") else []


# ================================================================ wording
def refer(state, ref):
    """How to name an activity in a question. Two activities with the same name are told apart by the part of
    the day ("the morning relaxing" / "the evening relaxing"), so the person knows which one is meant."""
    event = state["events"][ref]
    twins = [e for r, e in state["events"].items() if r != ref and same_activity(e["event_label"], event["event_label"])]
    if twins:
        part = event_part(state, event)
        if part and all(event_part(state, e) != part for e in twins):
            return f"the {part} {event['event_label']}"
    # (a known activity is 'the': not "between a nap and making pasta", live chat 42)
    return re.sub(r"^(?:a|an)\s+(?=\w)", "the ", event["refer_as"], flags=re.I)


def ending(state, ref):
    """How to talk about the end of an activity: 'waking up', 'breakfast', 'the gym'."""
    return refer(state, ref)


def fallback_text(state, goal):
    """Planned wording, used when the LLM is not available or its wording fails the checks."""
    kind = goal["kind"]
    name = state.get("name")
    hello = f"Nice to meet you, {name}! " if name and not any(
        t["speaker"] == "agent" and "Nice to meet you" in t["utterance"] for t in state["turns"]) else ""
    if kind == "greet" and goal.get("photo"):
        greeted = any(t["speaker"] == "agent" for t in state["turns"])
        return ("Thanks, another nice photo! " if greeted and len(state.get("photos", [])) > 1 else
                "Thanks for the photo! ") + ("" if greeted else "Hi, I'm Leolani! ") + "What's your name?"
    if kind == "greet" and any(t["speaker"] == "agent" and "I'm Leolani" in t["utterance"] for t in state["turns"]):
        return "Hi! What's your name?"
    if kind == "greet":
        return "Hi, I'm Leolani! What's your name?"
    if kind == "photo":
        photos = state.get("photos", [])
        seen = photo_seen(photos[goal["photo"]]["description"])
        if hello and goal["photo"] == 0:
            start = f"Let's start with your photo{'s' if len(photos) > 1 else ''}. "
        elif goal["photo"] > 0 and not any(t["speaker"] == "agent" and "Thanks for the photo" in t["utterance"]
                                           for t in state["turns"][-1:]):
            start = "Now your next photo. "
        else:
            start = "Thanks for the photo! "
        return f"{hello}{start}I see {seen}. What were you doing there, and what time was it?"
    if kind == "wake" and goal.get("after_photos"):
        return hello + "Now let's go through the rest of your day. What time did you wake up?"
    if kind == "wake":
        return hello + "Let's go through your day. What time did you wake up?"
    if kind == "goodbye":
        return f"Great, then I have your whole day. Thanks for sharing it with me{', ' + name if name else ''}. Bye!"
    if kind == "finish":
        return ("Thanks for telling me about your day! Here is what I saved:\n" + timeline_summary(state)
                + "\nIs anything missing or wrong?")
    if kind == "part" and goal.get("rest"):
        return "Before we finish: what did you do in the evening?"
    if kind == "part":
        return {"midday": "How about lunchtime, what did you do around noon?",
                "afternoon": "How did your afternoon go?",
                "evening": "And what did you do in the evening?"}.get(goal["part"], "What else did you do today?")
    if kind == "gap":
        before, after = ending(state, goal["before"]), refer(state, goal["after"])
        times = f"({to_clock(goal['window'][0])}, {to_clock(goal['window'][1])})"
        return f"What did you do between {before} and {after} {times}?"
    if kind == "continue" and goal.get("until") in state["events"]:
        x, y = ending(state, goal["event_id"]), refer(state, goal["until"])
        return f"And between {x} and {y} at {state['events'][goal['until']]['start']}, what did you do?"
    if kind == "continue":
        x = refer(state, goal["event_id"])
        variants = [f"What did you do after {x}?", f"And after {x}, what came next?",
                    f"What was next after {x}?", f"How did your day continue after {x}?"]
        return variants[state["agenda"].get("continues", 0) % len(variants)]
    if kind == "fields" and "what" in goal["fields"] and len(goal["fields"]) > 1:
        # (the food with another detail: that question, then "And what did you have?")
        first = fallback_text(state, {**goal, "fields": [f for f in goal["fields"] if f != "what"]})
        food = content_question(state["events"][goal["event_id"]]) or "What did you have?"
        food = "What did you have?" if food.startswith("What did you have for") else food
        return f"{first} And {food[0].lower()}{food[1:]}"
    if kind == "fields":
        ref, fields, hint = goal["event_id"], goal["fields"], goal.get("hint")
        x = refer(state, ref)
        inferred = state["events"][ref].get("start_inferred")
        if fields == ["how_long"] and inferred in state["events"]:
            # The start was worked out from the previous activity: say it, so the person can correct it
            # Several wordings in turn: the same sentence eight times was the judge's main complaint (bench r5)
            # (said as people say it: "around 8:40", not "08:40", live chat 7)
            y, t = refer(state, inferred), re.sub(r"^0(\d)", r"\1", state["events"][ref]["start"])
            variants = [f"So {x} started right after {y}, around {t}. How long did it last?",
                        f"I guess {x} began right after {y}, around {t}. How long did it take?",
                        f"Right after {y} then, around {t}. How long was {x}?",
                        f"So {x} started around {t}, right after {y}. How long did it take?"]
            return variants[len(state["turns"]) // 2 % len(variants)]
        if goal.get("mention") and goal.get("just_mentioned"):
            # Several activities were just mentioned: name the one we start with, without echoing the sentence
            when = f"What time did you start {x}" if re.match(r"\w+ing\b", x) else f"What time was {x}"
            prefix = {"start": when, "how_long": f"How long did {x} take"}
            if fields == ["start", "how_long"]:
                # ("What time was buying fish and vegetables" -> "What time did you start buying ...", live chat 8)
                return f"{when}, and how long did it take?"
            if fields[0] in prefix:
                return prefix[fields[0]] + "?"
        lead = f"And {x}: " if goal.get("mention") else ""
        if fields == ["start", "how_long"]:
            question = "what time was that, and how long did it take?"
        elif fields == ["start"]:
            question = "what time was that?"
        elif fields == ["how_long"]:
            question = "how long did it take?"
        elif fields == ["with_whom", "where"]:
            # ("was classmates there too?", live chat 6)
            # (not "were your old teacher Mr. Vos": a name ending in s is one person, live chat 14)
            be = "were" if hint and (" and " in hint or re.search(r"\b[a-z]\w*s$|\b(people|children|kids)$", hint)) else "was"
            question = (f"where was that, and {be} {hint} there too?" if hint
                        else "where was that, and was anyone with you?")
        elif fields == ["with_whom"]:
            question = f"were you with {hint} again, or with someone else?" if hint else "was anyone with you?"
        elif fields == ["what"]:
            question = content_question(state["events"][ref]) or "What did you do exactly?"
            # (a meal is named in its question; anything else is named first: "And the morning rounds: what did you
            # work on, ...")
            if state["events"][ref]["event_type"] == "meal" or "cook" in question:
                return question
            return f"And {x}: {question[0].lower()}{question[1:]}"
        else:
            question = "where was that?"
        return lead + question if lead else question[0].upper() + question[1:]
    if kind == "overlap":
        first, second = state["events"][goal["event_id"]], state["events"][goal["other"]]
        span = interval(first)
        return (f"Wait, I have {refer(state, goal['event_id'])} from {to_clock(span[0] % (24 * 60))} to "
                f"{to_clock(span[1] % (24 * 60))}, but {refer(state, goal['other'])} started at {second['start']}. "
                f"Which time is right?")
    if kind == "clarify_person":
        return f"Sorry, who do you mean by \"{goal['mention']}\"?"
    return "What else did you do today?"


def describe_goal(state, goal):
    kind = goal["kind"]
    if kind == "wake":
        last_user = next((t["utterance"] for t in reversed(state["turns"]) if t["speaker"] == "user"), "")
        greeted = any(t["speaker"] == "agent" and "Nice to meet you" in t["utterance"] for t in state["turns"])
        return ("You talked about their photos; now go through the rest of the day from the start. "
                if goal.get("after_photos") else "") + "Ask what time they woke up today." + (
            f" Greet them warmly by their name first (e.g. 'Nice to meet you, {state['name']}!')."
            if state.get("name") and not greeted else "") + (
            " They asked how you are: answer in a few words first (e.g. 'I'm great, thanks for asking!')."
            if re.search(r"how are you|how's it going|how is your day|how's your day", last_user, re.I) else "")
    if kind == "part" and goal.get("rest"):
        return ("They said that was all, but it is only the afternoon. Before finishing, ask kindly whether "
                "anything happened later, in the evening.")
    if kind == "part":
        return f"Move the conversation on: ask what they did in the {goal['part']}."
    if kind == "continue" and goal.get("until") in state["events"]:
        return (f"They already told about {refer(state, goal['until'])} at {state['events'][goal['until']]['start']}. "
                f"Ask what they did between {refer(state, goal['event_id'])} and {refer(state, goal['until'])}; "
                "name both so it is clear.")
    if kind == "continue":
        return (f"Ask what they did after {refer(state, goal['event_id'])} (the next thing in their day). "
                "Vary the wording: do not start with 'What did you do' if Leolani's last question did.")
    if kind == "gap":
        a, b = state["events"][goal["before"]], state["events"][goal["after"]]
        return (f"There is unexplained time between {refer(state, goal['before'])} (ended {to_clock(goal['window'][0])}) "
                f"and {refer(state, goal['after'])} (started {to_clock(goal['window'][1])}). Ask what they did in between. "
                f"Mention both activities so the question is clear; you may add the times in brackets.")
    if kind == "fields":
        event = state["events"][goal["event_id"]]
        labels = {"start": "what time it started", "how_long": "how long it took",
                  "with_whom": "who they were with", "where": "where it was",
                  "what": "what it was about (what they ate, cooked, bought, worked on, watched) and what they used"}
        wanted = " and ".join(labels[f] for f in goal["fields"])
        text = f"Ask about {refer(state, goal['event_id'])} ({event['description'] or event['event_label']}): {wanted}."
        inferred = event.get("start_inferred")
        if inferred in state["events"] and "start" not in goal["fields"]:
            text += (f" We assume it started right after {refer(state, inferred)}, around {event['start']}: "
                     "say that briefly so they can correct it.")
        if goal.get("hint") and "with_whom" in goal["fields"]:
            text += f" Earlier they were with {goal['hint']}; you can ask whether {goal['hint']} was there too."
        if goal.get("rephrase"):
            text += " They did not understand the last question, so say it more simply."
        return text
    return None


def good_reaction(reply, last_user):
    """The reaction sentence(s) of a reply, if they are a short, real reaction: at most 10 words, no clock time,
    not a copy of the person's words, no question. Otherwise None."""
    sentences = re.split(r"(?<=[.!])\s+", " ".join(str(reply).split()))
    if len(sentences) < 2:
        return None
    reaction = " ".join(sentences[:-1])
    if "?" in reaction or len(reaction.split()) > 10 or re.search(r"\d", reaction):
        return None
    if re.search(r"right after|\bstart(ed|s)?\b|\bbegan\b|got it|done for the day", reaction, re.I):
        return None
    content = [w for w in words(reaction) if w not in ("so", "oh", "ah", "and", "the", "a", "you")]
    user = words(last_user)
    if len(content) >= 2 and all(w in user for w in content):
        return None
    grams = {tuple(user[i:i + 4]) for i in range(len(user) - 3)}
    if any(tuple(content[i:i + 4]) in grams for i in range(len(content) - 3)):
        return None
    return reaction


COMPANY_WORDS = {"friend", "friends", "family", "colleague", "colleagues", "classmate", "classmates", "roommate",
                 "roommates", "flatmate", "flatmates", "partner", "girlfriend", "boyfriend", "wife", "husband",
                 "kids", "children", "parents", "mom", "mum", "dad", "mother", "father", "brother", "sister",
                 "teammates", "coworkers"}


REACTION_FILLER = {"that's", "that", "this", "what", "sounds", "like", "nice", "lovely", "great", "cool", "really",
                   "must", "have", "been", "with", "your", "well", "done", "good", "very", "such", "yummy", "wow",
                   "then", "they", "there", "were", "just", "some", "much", "from", "into", "after"}


def invented_company(text, state):
    """People named after 'with' in Leolani's words that the person never mentioned and the memory does not hold
    ("a breakfast with friends!" when nobody was mentioned). Generic words (someone, others) and options offered
    with 'or' ("Were you with friends or alone?") are questions, not statements, and are not checked."""
    told = set()
    for t in state["turns"]:
        if t["speaker"] == "user":
            told.update(words(t["utterance"]))
    for e in state["events"].values():
        for person in e.get("with_whom") or []:
            told.update(words(str(person)))
    found = []
    for match in re.finditer(r"\bwith\s+(?:your\s+|my\s+|the\s+|some\s+|a\s+few\s+|a\s+)?([A-Za-z]+)", text):
        word = match.group(1)
        person = word.lower() in COMPANY_WORDS or (word[0].isupper() and match.start(1) > 0)
        if person and not {word.lower(), word.lower().rstrip("s"), word.lower() + "s"} & told:
            found.append(word)
    return found


def check_reply(reply, last_user, goal, state, allow_reaction):
    """Reject wording that breaks the rules; the planned wording is used instead."""
    reply = " ".join(str(reply).split())
    if CORRECTION_CUE.search(last_user) or RETELL.search(last_user):
        # "Oh nice," right after "Sorry, lunch was at 12:30, not 12" (live chat 3 December): no reaction to a correction
        allow_reaction = False
    if not reply.endswith("?") or reply.count("?") != 1:
        raise ValueError("Needs exactly one question at the end")
    if len(reply.split()) > 40:
        raise ValueError("Too long")
    if re.search(r"\bgot it\b", reply, re.I):
        raise ValueError("Uses 'got it'")
    # (the first question after the name greets the person by it: "heyy im mei" got only "What time did you wake up
    # today?", live chat 35)
    if goal.get("kind") == "wake" and state.get("name") and state["name"] not in reply and not any(
            t["speaker"] == "agent" and state["name"] in t["utterance"] for t in state.get("turns", [])):
        raise ValueError("Does not greet the person by name")
    sentences = re.split(r"(?<=[.!])\s+", reply)
    if len(sentences) > 1:
        first = [w for w in words(sentences[0]) if w not in ("so", "oh", "ah", "and", "the", "a", "you")]
        if len(first) >= 2 and all(w in words(last_user) for w in first):
            raise ValueError("Starts by echoing what the person said")
    user = words(last_user)
    grams = {tuple(user[i:i + 5]) for i in range(len(user) - 4)}
    said = words(reply)
    if any(tuple(said[i:i + 5]) in grams for i in range(len(said) - 4)):
        raise ValueError("Repeats the person's words")
    sentences = re.split(r"(?<=[.!])\s+", reply)
    if len(sentences) > 1:
        reaction = " ".join(sentences[:-1])
        # A first sentence that states the assumed start ("So it started right after lunch, around 14:00.")
        # is information, not a reaction: keep it
        states_time = bool(re.search(r"right after|\bstart(ed|s)?\b|\bbegan\b", reaction, re.I))
        # A reaction that only repeats a time ("Oh nice, at 10:00!") is an echo, not interest
        # ... also with a bare hour ("Oh nice, at 9!", live test 3 December)
        echo = bool(re.search(r"\d{1,2}[:.]\d{2}|\b(at|around|by)\s+\d{1,2}\b", reaction, re.I)) and not states_time
        # A reaction Leolani already used ("That's a good workout!" twice in a row, live test 3 December)
        used = " ".join(t["utterance"] for t in state["turns"] if t["speaker"] == "agent").casefold()
        reused = reaction.casefold().strip() in used
        # A reaction must not add company nobody mentioned ("Oh nice, a breakfast with friends!", live test 3 December)
        invented = bool(invented_company(reaction, state))
        # ... nor react to something they did not just tell: Qwen copies the prompt's examples ("Pizza place, ..."
        # after "I took 15 minutes", "That's an early start!" after studying until 1; live tests 3 December).
        # A reaction must share a content word with the person's last message (first 5 letters: study/studying)
        heard = {w[:5] for w in words(last_user) if len(w) >= 4 and w not in REACTION_FILLER}
        # ("Cooking alone, that sounds nice!" when nobody said alone, live chat 3 December)
        invented = invented or bool(ALONE.search(reaction) and not ALONE.search(last_user))
        content = [w[:5] for w in words(reaction) if len(w) >= 4 and w not in REACTION_FILLER]
        # A bare "Oh nice!" says nothing new and stays
        invented = invented or bool(content) and not any(w in heard for w in content)
        if not states_time and (not allow_reaction or len(reaction.split()) > 10 or echo or reused or invented):
            reply = sentences[-1]
            reply = reply[0].upper() + reply[1:]
    if not allow_reaction:
        # A reaction glued to the question ("Oh nice, between class at 11:30 and lunch...?" after a correction)
        bare = re.sub(r"^(oh nice|oh|nice|lovely|great|cool|wow|aww|ah)\s*[,!]\s*", "", reply, flags=re.I)
        reply = bare[0].upper() + bare[1:] if bare else reply
    question = re.split(r"(?<=[.!])\s+", reply)[-1]
    # A clock time or a 'right after X' that is not in the planned wording, the memory or the person's words is made
    # up: "So the walk began around 14:30, right after the dike" for 13:30 right after the nap (live chat 27)
    planned = goal.get("text") or ""
    known = {to_minutes(c) for c in re.findall(r"\b\d{1,2}:\d{2}\b", planned + " " + last_user)}
    for e in state["events"].values():
        span = interval(e)
        known.update({span[0] % 1440, span[1] % 1440} if span else set())
        known.update({to_minutes(e.get(k)) for k in ("start", "end_known")})
    # (also said on a 12-hour clock: '1:30' for 13:30)
    known.update(m % 1440 for m in goal.get("window") or [])
    if planned and any(m is not None and m not in known and (m + 720) % 1440 not in known
           for m in (to_minutes(c) for c in re.findall(r"\b\d{1,2}:\d{2}\b", reply))):
        raise ValueError("Gives a time nobody told or worked out")
    after_said, after_planned = (re.search(r"right after\s+([^,.?!]+)", s, re.I) for s in (reply, planned))
    if after_said and after_planned and not set(words(after_said.group(1))) & (
            set(words(after_planned.group(1))) - {"the", "your", "a", "my"}):
        raise ValueError("Puts it right after another activity than planned")
    # (nor after something nobody told: "And after the movie, what time did you start breakfast?" with no movie in the
    # day, live chat 35)
    named = {w for e in state["events"].values() for w in words(e["event_label"] + " " + (e.get("refer_as") or "")
                                                                 + " " + e.get("description", ""))}
    for match in re.finditer(r"\b(?:after|before)\s+(?:the|your)\s+([a-z]+)", reply, re.I):
        thing = match.group(1).lower()
        if thing not in named and thing not in words(planned) and thing not in words(last_user):
            raise ValueError("Names an activity nobody told")
    # ... nor put two told activities in the other order: "Oh nice, the shower after breakfast" for "took a shower and
    # had breakfast" (live test 6 December)
    for match in re.finditer(r"\b([a-z]+)\s+(after|before)\s+(?:the\s+|your\s+|my\s+)?([a-z]+)", reply, re.I):
        first, second = (event_named(state, match.group(i)) for i in (1, 3))
        if first and second and first != second:
            earlier = (second, first) if match.group(2).lower() == "after" else (first, second)
            if told_before(state, earlier[1], earlier[0]):
                raise ValueError("Puts two activities in the wrong order")
    if goal["kind"] == "gap" and goal.get("window"):
        # "Between 13:20 and studying, what did you do (14:00-17:00)?": a range that is not the window misleads
        window = {to_clock(goal["window"][0]), to_clock(goal["window"][1])}
        # (also "Between 10:45 and 22:00" for 22:00-22:45, live chat 34)
        for a, b in re.findall(r"(\d{1,2}:\d{2})\s*(?:[-–]|to|and|until|till)\s*(\d{1,2}:\d{2})", reply):
            if {to_clock(to_minutes(a)), to_clock(to_minutes(b))} != window:
                raise ValueError("Gives another time range than the gap")
        # (nor other activities: "Between the yoga class and watching netflix" for the window between the tutoring
        # and the yoga, live chat 38)
        between = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)(?:[,:?.(]|$)", reply, re.I)
        sides = [goal.get("before"), goal.get("after")]
        if between and all(s in state["events"] for s in sides):
            for said in between.groups():
                named = [r for r, e in state["events"].items() if names_event(said, e)]
                if named and not set(named) & set(sides):
                    raise ValueError("Names other activities than the gap's")
    if re.search(r"^\W*\w+(\s+\w+)?\s+with who\b", question, re.I):
        # "Breakfast with who, and where was it?" reads like a form (live chat 3 December)
        raise ValueError("Starts with 'X with who'")
    if re.search(r"\b(was|were|is) (she|he|they|her|him)\b", question, re.I):
        # "Was she there too?" (live test 3 December: Martín answered "Who?"): name the person
        raise ValueError("Uses a pronoun instead of the person's name")
    if re.search(r"\balone\b", question, re.I) and not re.search(r"\bor alone\b|\balone or\b", question, re.I):
        # ("Between 5 and 7 pm, what did you do alone?", live chat 3 December)
        # "Cooking pasta alone, any company?" assumes the answer (live chat 3 December)
        raise ValueError("Assumes they were alone")
    if " or " not in question and invented_company(question, state):
        # "How long did breakfast with your friends take?" states company the person never mentioned
        raise ValueError("Mentions company nobody told")
    if goal["kind"] != "gap" and re.search(r"\d{1,2}[:.]\d{2}", " ".join(question.split()[:4])):
        # "And after 05:45, what did you do?" / "Lunch at 12:15, how long...?" sound like a form
        raise ValueError("Question starts with a clock time")
    opener = re.match(r"([^,:;.!?]+),\s*(?:and\s+)?(what|how|were|was|where|who|when|did)\b", question, re.I)
    # (up to 6 words: "That gym session with Pablo, how did the evening go after that?", live chat 3 December)
    if opener and len(opener.group(1).split()) <= 6 and not re.match(
            r"(what|how|when|where|who|was|were|did|do|is|are|"
            r"and|so|after|before|between|oh|nice|okay|ok|great|well|then|wow|ah|aww|lovely|cool|"
            r"sounds|by the way|apart from|besides|other than)\b", opener.group(1), re.I):
        # A fragment before the question ("That done, what...", "Got ready, what time...",
        # "Cycling home alone, what happened next?") reads like a form
        raise ValueError("Question starts with a fragment")
    ing = re.match(r"(\w+ing)\b[^,?!.]{0,60},", question)
    if ing and ing.group(1).lower() not in ("during", "morning", "evening", "something", "anything", "nothing",
                                            "speaking", "thing", "everything"):
        # "Cleaning the kitchen after breakfast, around 11:00, how long did it take?" (live chat 5)
        raise ValueError("Question starts with an -ing fragment")
    agent_questions = [re.split(r"(?<=[.!])\s+", t["utterance"])[-1]
                       for t in state["turns"] if t["speaker"] == "agent"][-2:]
    if words(question)[:2] == ["and", "after"] and any(words(q)[:2] == ["and", "after"] for q in agent_questions):
        # "And after X, ..." over and over is the most common complaint of the judge
        raise ValueError("'And after' again")
    if words(question)[:2] in (["after", "the"], ["after", "that"]) and any(
            words(q)[:3] == words(question)[:3] for q in agent_questions[-1:]):
        # "After the meeting, did answering emails take long?" / "After the meeting, were you with ...?" (live
        # chat 4, night 3 December)
        raise ValueError("'After the X' again")
    if goal["kind"] in ("continue", "part"):
        # Do not start two questions in a row the same way ("What did you do after... What did you do after...")
        last_agent = next((t["utterance"] for t in reversed(state["turns"]) if t["speaker"] == "agent"), "")
        if words(question)[:4] and words(question)[:4] == words(re.split(r"(?<=[.!])\s+", last_agent)[-1])[:4]:
            raise ValueError("Starts the same way as the previous question")
    if goal["kind"] == "continue" and goal.get("event_id") in state["events"]:
        # "How did the evening go?" right after lunch skips the afternoon: the part of the day in the
        # question must be the one where the last activity ended (or no part of the day at all)
        span = interval(state["events"][goal["event_id"]])
        named = set(re.findall(r"\b(morning|afternoon|evening|night)\b", reply.lower()))
        if named and span and named != {"afternoon" if part_of_day(span[1]) == "midday" else part_of_day(span[1])}:
            raise ValueError("Mentions another part of the day")
    if goal["kind"] == "continue" and goal.get("event_id") in state["events"] and re.search(r"\bafter\b", reply, re.I):
        # "And after talking to mom, what did you do?" when the story goes on after dinner (live chat 3 December):
        # 'after' must be followed by the activity we continue from
        key = {w[:4] for w in words(refer(state, goal["event_id"]) + " " + state["events"][goal["event_id"]]["event_label"])
               if w not in ("the", "your", "a", "my", "that") and len(w) > 2}
        tail = re.split(r"\bafter\b", reply, maxsplit=1, flags=re.I)[1]
        if key and not any(w[:4] in key for w in words(tail)[:5]) and not re.match(r"\W*(that|this|it)\b", tail, re.I):
            raise ValueError("Continues after another activity")
        # "And after that walk, what came next?" when the story was at the emails until 17:30 (live chat 4)
        that = re.match(r"\W*(?:that|this)\s+([a-z]+)", tail, re.I)
        if key and that and that.group(1).lower()[:4] not in key and that.group(1).lower() not in (
                "one", "activity", "part", "bit", "time", "and", "was", "is"):
            raise ValueError("Continues after another activity")
    if goal["kind"] == "fields":
        # The question must ask what is missing: "How did the studying go after lunch?" was asked for its start time
        # (live chat 3 December)
        asks = {"start": r"\b(what time|when|start|began|begin|at what)\b", "how_long": r"\b(how long|long)\b",
                "with_whom": r"\b(who|with|anyone|anybody|alone|company)\b", "where": r"\bwhere\b"}
        wanted = [f for f in goal.get("fields", []) if f in asks]
        if wanted and not any(re.search(asks[f], question, re.I) for f in wanted):
            raise ValueError("Does not ask for the missing detail")
    if goal["kind"] == "fields" and goal.get("event_id") in state["events"]:
        # "And the bath with Leo, what time was that?" -- Leo was at the shopping (live chat 5): a known person said
        # with the activity must be its companion
        own = " ".join(state["events"][goal["event_id"]]["with_whom"]).casefold()
        known = {w for e in state["events"].values() for p in e["with_whom"] for w in words(p)
                 if w not in ("my", "the", "your", "and", "kids", "friends", "family")}
        # (also "Was Clara with you on the call?" about the series, live chat 5)
        for match in re.finditer(r"\b([A-Z][a-z]+)\b", question):
            name = match.group(1).casefold()
            if name in known and name not in own and goal.get("hint", "").casefold().find(name) < 0:
                raise ValueError("Gives the activity someone else's company")
        # "And the team meeting at 10:00, ...?" for a meeting that ended at 10 (live chat 4, night 3 December)
        start = state["events"][goal["event_id"]]["start"]
        for match in re.finditer(r"\b(?:at|from)\s+(\d{1,2})[:.](\d{2})\b", reply, re.I):
            said = int(match.group(1)) * 60 + int(match.group(2))
            if start is None or said % (12 * 60) != to_minutes(start) % (12 * 60):
                raise ValueError("Gives the activity another time")
        # "And after the shower, what time did you head to work?" was asked for the shower's start, although
        # the drive to work at 8:15 was told (live chat 4, night 3 December): it asks about the next activity
        key = {w[:4] for w in words(refer(state, goal["event_id"]) + " " + state["events"][goal["event_id"]]["event_label"])
               if w not in ("the", "your", "a", "my", "that") and len(w) > 2}
        for tail in re.split(r"\bafter\b", reply, flags=re.I)[1:]:
            if key and any(w[:4] in key for w in words(tail)[:3]):
                raise ValueError("Asks about what came after the activity")
    if goal["kind"] in ("continue", "part", "gap") and re.search(
            r"\b(something|anything)\s+(relaxing|fun|nice|exciting|special|interesting|productive|tasty|healthy|"
            r"active|social|creative)\b", reply, re.I):
        # "After the call, did you do something relaxing?" (live chat 7): suggests an answer instead of asking
        raise ValueError("Suggests what came next")
    if goal["kind"] == "fields" and goal.get("event_id") in state["events"] and re.search(
            r"\bwho\s+(joined|was with|came with|went with|did you (go|do|have|walk|eat) \w*\s*with)\b", reply, re.I):
        # "Who joined you for the walk?" when nobody was said to be there (live chat 7): it takes company for granted
        raise ValueError("Takes company for granted")
    if goal["kind"] == "fields" and goal.get("event_id") in state["events"]:
        # "That call with the client: how long did it take?" was asked about the standup meeting (live chat 7): the
        # question must not point at another known activity
        focus = state["events"][goal["event_id"]]
        own = {w[:4] for w in words(focus["event_label"] + " " + refer(state, goal["event_id"]))}
        for ref, other in state["events"].items():
            if ref == goal["event_id"]:
                continue
            for w in words(other["event_label"]):
                if len(w) > 2 and w not in STOPWORDS and w not in LIGHT_VERBS and w[:4] not in own and re.search(
                        # (also after a part of the day: "And the evening chilling: what time did you start
                        # showering?", live chat 9)
                        rf"\b(that|this|the|your)\s+(?:(?:morning|afternoon|evening|midday|night|first|second|"
                        rf"other|earlier|later)\s+)?{re.escape(w)}\b", reply, re.I):
                    raise ValueError("Names another activity")
    if goal["kind"] == "fields" and goal.get("mention"):
        key = [w for w in words(refer(state, goal["event_id"])) if w not in ("the", "your", "a", "my")]
        if key and not any(w in words(reply) for w in key):
            raise ValueError("Does not name the activity although we switched topic")
    if re.search(r"done for the day|that'?s done\b|end of (your|the) day|day is (over|done)", reply, re.I) \
            and goal["kind"] != "finish":
        raise ValueError("Says the day is over")
    if re.search(r"\b(did|do) you \w+ (it|that) with\b|\b(walk|do|eat|have|spend) it with\b", reply, re.I):
        raise ValueError("Clumsy 'it' ('Who did you walk it with?')")
    if goal["kind"] == "gap":
        if not any(w in words(reply) for w in ("between", "after", "before", "until", "and")):
            raise ValueError("Gap question lost its window")
    previous = [t["utterance"] for t in state["turns"] if t["speaker"] == "agent"][-3:]
    if any(reply.casefold() == p.casefold() for p in previous):
        raise ValueError("Same question as before")
    return reply


# ============================================================ summaries
def describe_time(event):
    span = interval(event)
    if not span:
        return "time unknown"
    text = to_clock(span[0]) + (f", {to_clock(span[1])}" if event["how_long"] else "")
    return ("~" if event["approximate"] else "") + text


def place_phrase(where):
    """'at the bakery', but 'in bed' and 'on the sofa' (not "at bed", "at sofa": live chat 42)."""
    said = []
    for place in where:
        bare = re.sub(r"^(?:the|my|our)\s+", "", place.strip(), flags=re.I)
        if re.fullmatch(r"(?:(?:my|our|the)\s+)?bed", place.strip(), re.I):
            said.append("in bed")
        elif re.fullmatch(r"sofa|couch|floor|balcony|terrace|train|bus|tram|plane|phone|(?:road|highway|motorway)\b.*",
                          bare, re.I):
            said.append(f"on the {bare}")
        elif re.fullmatch(r"(?:truck|car|van|cab|truck cab|taxi|kitchen|garden|shower|bath|pool|(?:home\s+)?office|car park|street|"
                          r"(?:\w+\s+)?room|bedroom|flat|apartment|house)", bare, re.I):
            said.append("in " + (place.strip() if re.match(r"(?:the|my|our)\s", place.strip(), re.I) else f"the {bare}"))
        elif re.fullmatch(r"home", bare, re.I):
            said.append("at home")
        elif re.match(r"(?:at|in|on|by|near|outside|inside|next\s+to|behind|across|opposite)\s", place.strip(), re.I) \
                or re.fullmatch(r"backstage|downtown|upstairs|downstairs|outside|outdoors|indoors|abroad", bare, re.I):
            said.append(place.strip())   # ("backstage", not "at backstage": live chat 46)
        # ('at the gym', not "at gym": live chat 47; 'at the kitchen counter', live chat 50)
        elif re.fullmatch(r"[a-z]+(?:\s+[a-z]+){0,2}", place.strip()):
            said.append(f"at {place.strip()}" if bare != place.strip() else f"at the {bare}")
        else:
            said.append(f"at {place.strip()}")
    return ", ".join(said)


def memory_summary(state):
    if not state["events"]:
        return "Nothing saved yet."
    lines = [f"Name: {state['name'] or 'unknown'}"]
    for ref in chronological(state):
        e = state["events"][ref]
        parts = [describe_time(e)]
        if e["how_long"]:
            parts.append(f"{e['how_long']} min")
        if e["with_whom"]:
            parts.append("with " + ", ".join(e["with_whom"]))
        elif e["status"]["with_whom"] == "explicit_none":
            parts.append("alone")
        if e["where"]:
            parts.append(place_phrase(e["where"]))
        if e["what"]:
            parts.append("what: " + ", ".join(e["what"]))
        lines.append(f"{ref}: {e['event_label']}, " + "; ".join(parts))
    if state["people"]:
        lines.append("People: " + ", ".join(state["people"]))
    return "\n".join(lines)


def timeline_summary(state):
    """The day in time order, including windows marked as 'nothing' and gaps still open."""
    if not state["events"]:
        return "Nothing saved yet."
    rows, untimed, placed = [], [], None
    for ref in chronological(state):
        event = state["events"][ref]
        span = interval(event)
        # The details saved with each activity, so they can be checked too (Martín, 3 December: "I only see the
        # activities, not with whom or where")
        details = []
        if event["with_whom"]:
            details.append("with " + ", ".join(event["with_whom"]))
        elif event["status"].get("with_whom") == "explicit_none":
            details.append("alone")
        # (a trip names where it went: 'cycling to the university (at the university)' read oddly, Martín, 8 December)
        shown = [w for w in event["where"] if not (event["event_type"] == "travel" and re.search(
            rf"\b{re.escape(re.sub(r'^(?:the|my|a)\s+', '', w.lower()))}\b", event["event_label"].lower()))]
        if shown:
            details.append(place_phrase(shown))
        if event["what"]:
            details.append(", ".join(event["what"]))
        if event["with_what"]:
            details.append("using " + ", ".join(event["with_what"]))
        extra = f"  ({'; '.join(details)})" if details else ""
        # (only its end known: shown at its place in the day, "?–21:30", not after going to bed, live chat 45)
        if span is None and to_minutes(event.get("end_known")) is not None:
            rows.append((to_minutes(event["end_known"]) - 1,
                         f"  {'?, ' + event['end_known']:<13} {event['event_label']}{extra}"))
        elif span is None and placed is not None and event.get("after") in state["events"]:
            # (an untimed one whose order is known is shown in its place: the shower and the sandwich told "first",
            # before the loading, were listed after the gig, live chat 46)
            placed += 0.01
            rows.append((placed, f"  {'?':<13} {event['event_label']} (time unknown){extra}"))
        elif span is None:
            untimed.append(f"  {'?':<13} {event['event_label']} (time unknown){extra}")
        else:
            rows.append((span[0], f"  {describe_time(event):<13} {event['event_label']}{extra}"))
            placed = max(span[1] - 0.5, span[0] + 0.001)
    notes = {int(key.split("-")[0]): note for key, note in state.get("idle_notes", {}).items()}
    for window in state["idle"]:
        note = f"  ({notes[window[0]]})" if window[0] in notes else ""
        rows.append((window[0], f"  {to_clock(window[0]) + ', ' + to_clock(window[1]):<13} nothing in particular{note}"))
    for window, _, _ in open_gaps(state):
        rows.append((window[0], f"  {to_clock(window[0]) + ', ' + to_clock(window[1]):<13} not accounted for yet"))
    return "\n".join([line for _, line in sorted(rows, key=lambda row: row[0])] + untimed)


# ============================================================ course export
def export_day(state):
    """The day in the format of data/example_days, events renumbered in day order."""
    name = state.get("name") or "I"
    order = chronological(state)
    keys = {ref: f"event{i + 1}" for i, ref in enumerate(order)}
    day = {}
    for ref in order:
        e = state["events"][ref]
        if e["start"]:
            when = course_when(e["start"])
            if e["time_words"]:
                when.insert(1, e["time_words"])
        else:
            when = [e.get("part") or "morning"]  # no clock time: the part of the day, as the course agent does
        day[keys[ref]] = {
            "event_type": e["event_type"], "event_label": e["event_label"], "who": [name],
            "what": e["what"], "description": e["description"],
            "agent_turn": e["agent_turn"], "human_turn": e["human_turn"],
            "where": e["where"], "when": when, "how_long": e["how_long"],
            "with_what": e["with_what"], "with_whom": e["with_whom"],
        }
    chains = [{"entity_id": slug(name), "name": name, "type": "person", "description": "the narrator",
               "mentions": [{"event": keys[ref], "field": "who", "mention": name} for ref in order]}]
    for person, data in state["people"].items():
        # (companions are saved as the person alone, "Laura" for "my friend Laura": see short_person; the words they
        # were told with stay as the chain's description, "my friend Laura" -> "friend")
        said = [m["mention"] for m in data["mentions"]]
        mentions = [{"event": keys[m["event_id"]], "field": "with_whom", "mention": short_person(m["mention"])}
                    for m in data["mentions"] if m["event_id"] in keys
                    and short_person(m["mention"]) in state["events"][m["event_id"]]["with_whom"]]
        relation = next((r.group(0).strip() for r in (RELATION_NAMED.match(PERSON_LEAD.sub("", m)) for m in said)
                         if r), "")
        if mentions:
            name = short_person(person)
            chains.append({"entity_id": slug(name), "name": name, "type": data.get("type", "person"),
                           "description": relation,
                           "mentions": list({json.dumps(m, sort_keys=True): m for m in mentions}.values())})
    day["coreference_chains"] = chains
    return day


# ============================================================ prompt for interpretation
def interpret_prompt(state, text):
    goal = state["agenda"].get("goal") or {}
    lines = [f"PERSON: {state.get('name') or 'unknown name'}", "KNOWN ACTIVITIES (in day order):"]
    for ref in chronological(state):
        e = state["events"][ref]
        parts = [f"{ref}: {e['event_label']}"]
        parts.append("start " + (e["start"] or "?"))
        parts.append("duration " + (f"{e['how_long']} min" if e["how_long"] else "?"))
        if e["with_whom"]:
            parts.append("with " + ", ".join(e["with_whom"]))
        if e["where"]:
            parts.append(place_phrase(e["where"]))
        lines.append(" | ".join(parts))
    if not state["events"]:
        lines.append("(none yet)")
    lines.append("PEOPLE: " + (", ".join(state["people"]) or "(none yet)"))
    about = {"fields": lambda: f"{goal['event_id']} {state['events'][goal['event_id']]['event_label']}: "
                               + ", ".join(goal["fields"]) + (
                                   " (the food, topic or things it was about in 'what'; tools, devices or vehicles "
                                   "used in 'with_what')" if "what" in goal["fields"] else ""),
             "gap": lambda: f"what they did between {to_clock(goal['window'][0])} and {to_clock(goal['window'][1])}",
             "wake": lambda: "what time they woke up (create a 'waking up' activity)",
             "greet": lambda: "their name",
             "photo": lambda: "what they were doing in their photo, and when (a NEW activity, a highlight of the "
                              f"day; the photo shows: {state['photos'][goal['photo']]['description']})",
             "continue": lambda: "the next thing they did",
             "part": lambda: f"what they did in the {goal['part']}",
             "overlap": lambda: f"which times are right: {goal['event_id']} "
                                f"{state['events'][goal['event_id']]['event_label']} or {goal['other']} "
                                f"{state['events'][goal['other']]['event_label']}, which overlap (a correction: put "
                                f"the right times of the activity they correct in updates, correction true)",
             "clarify_person": lambda: f"who '{goal['mention']}' is, for {goal['event_id']} "
                                       f"{state['events'][goal['event_id']]['event_label']} (put the person in updates)"}.get(goal.get("kind"), lambda: "general")()
    lines.append(f"LAST QUESTION: \"{goal.get('text', '')}\" (about: {about})")
    lines.append("RECENT CONVERSATION:")
    for turn in state["turns"][-7:-1]:
        lines.append(f"{'Leolani' if turn['speaker'] == 'agent' else 'Person'}: {turn['utterance']}")
    lines.append(f"PERSON SAID: \"{text}\"")
    lines.append("JSON:")
    return "\n".join(lines)
