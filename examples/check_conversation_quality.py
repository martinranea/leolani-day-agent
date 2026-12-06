"""Local-Qwen regression conversations. Saves transcripts and verifies actual JSON.

These are development checks, not a general language-accuracy benchmark.
Run with the same server as conversation_demo.py; creates isolated new sessions.
"""
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_dialogue import DayDialogue
from cltl.llm.llama_cpp import LLMImpl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--cases", nargs="+", default=["flight-detail", "flight", "ambiguity", "university", "social"])
    args = parser.parse_args()
    run = args.output / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6])
    agent = DayDialogue(LLMImpl(host=args.host, temperature=0, max_tokens=2500), run)
    reports = []

    for name in args.cases:
        session = name + "-" + uuid4().hex[:8]
        report = {"case": name, "folder": str(agent.folder(session)), "turns": [], "checks": []}
        reports.append(report)

        def check(description, success):
            report["checks"].append({"description": description, "passed": bool(success)})

        def say(text):
            answer = agent.respond(session, text)
            report["turns"].append({"user": text, "agent": answer})
            print(name + " | " + text + "\n  " + answer, flush=True)
            return answer

        def events():
            return list(agent.memory(session).state["events"].values())

        def event_containing(word):
            return next((e for e in events() if word.lower() in
                         (e["event_label"] + " " + " ".join(e["what"])).lower()), {})

        try:
            agent.start(session)
            if name == "flight-detail":
                say("good")
                say("I had a flight from malaga to amsterdam at 6:10")
                original = event_containing("flight").get("what", [])
                reply = say("It was very early, so I fell asleep for the entire flight, it took 3 hours.")
                flight = event_containing("flight")
                check("same flight keeps route, time and original description",
                      len(events()) == 1 and all(item in flight["what"] for item in original)
                      and "6:10" in " ".join(flight["when"])
                      and all(place in " ".join(flight["where"]).lower() for place in ["malaga", "amsterdam"]))
                check("sleep and duration are added", "asleep" in " ".join(flight.get("what", [])).lower()
                      and flight.get("how_long") == 180)
                check("compatible details require no replacement or repeated duration question",
                      not any(word in reply.lower() for word in
                              ("replace", "should i change", "how long", "saved what", "where did you land")))
                say("The flight lasted 3 hours.")
                changes = agent.memory(session).state["changes"]
                check("repeating the duration confirms the same fact", changes[-1].get("operation") == "confirmation"
                      and changes[-1].get("field") == "how_long" and len(events()) == 1)
                reply = say("The flight took 4 hours.")
                check("different duration awaits confirmation", "3 hours" in reply and "4 hours" in reply
                      and event_containing("flight").get("how_long") == 180)
                agent = DayDialogue(agent.llm, run)
                say("No")
                check("rejecting keeps original duration", event_containing("flight").get("how_long") == 180)
                say("The flight took about 3h30m.")
                say("Yes")
                flight = event_containing("flight")
                check("confirmation keeps the same flight and approximate duration", len(events()) == 1
                      and flight.get("how_long") == 210 and flight["field_qualifiers"]["how_long"]["approximate"])
                check("both decisions recorded", [issue["status"] for issue in
                      agent.memory(session).state["dialogue"].get("field_clarifications", [])] == ["rejected", "accepted"])
            elif name == "flight":
                say("good")
                reply = say("I took a flight from malaga to amsterdam at 6:10, and it took 3h. Then I got home at 10:00 and had breakfast.")
                flight = event_containing("flight")
                breakfast = event_containing("breakfast")
                check("three separate activities", len(events()) == 3)
                check("flight duration 180 minutes", flight.get("how_long") == 180)
                check("flight departure and route retained", "6:10" in " ".join(flight.get("when", []))
                      and all(place in " ".join(flight.get("where", [])).lower() for place in ["malaga", "amsterdam"]))
                check("home arrival time retained", any("10:00" in " ".join(e["when"]) and "home" in " ".join(e["where"]).lower() for e in events()))
                check("breakfast does not inherit exact arrival time", breakfast and not breakfast["when"])
                check("does not ask for flight duration already given", not ("flight" in reply.lower() and "how long" in reply.lower()))
                say("Actually, the flight took 2h45m.")
                check("corrects same flight to 165 minutes", event_containing("flight").get("how_long") == 165 and len(events()) == 3)
                say("move on")
                check("moves to next period", agent.memory(session).state["dialogue"]["controller"]["period"] == 1)
            elif name == "ambiguity":
                say("I walked in the park for 2 or 3h. Then I had lunch with Ana.")
                walk = event_containing("walk")
                check("valid activities survive ambiguous duration", len(events()) == 2 and walk.get("how_long") is None)
                check("park and Ana retained", "park" in " ".join(walk.get("where", [])) and event_containing("lunch").get("with_whom") == ["Ana"])
                before = json.dumps(events(), sort_keys=True)
                reply = say("The duration of what?")
                check("clarification names walk without changing facts", "walk" in reply.lower() and json.dumps(events(), sort_keys=True) == before)
                say("About 2h")
                check("short reply resolves same walk to 120 minutes", event_containing("walk").get("how_long") == 120 and len(events()) == 2)
            elif name == "university":
                say("I had breakfast with Ines at home at 11:00 for 25 minutes, then went to Uni at around 13:00.")
                breakfast = event_containing("breakfast")
                check("breakfast actor, companions, place, time and duration", breakfast.get("who") == ["I"]
                      and breakfast.get("with_whom") == ["Ines"] and breakfast.get("how_long") == 25
                      and "11:00" in " ".join(breakfast.get("when", [])) and breakfast.get("where") == ["home"])
                check("university trip keeps its own time", any(
                    "uni" in (event["event_label"] + " " + " ".join(event["what"] + event["where"])).lower()
                    and "13:00" in " ".join(event["when"]) for event in events()))
                reply = say("We first had a presentation from 13:00 to 13:30, and then we had class until 15:15.")
                check("asks to confirm class starts after presentation", "13:30" in reply and "?" in reply)
                say("Yes")
                check("presentation and class durations", event_containing("presentation").get("how_long") == 30 and event_containing("class").get("how_long") == 105)
                say("Why are you asking?")
                say("move on")
                check("no loop after meta question and skip", agent.memory(session).state["dialogue"]["controller"]["period"] == 1)
            elif name == "social":
                previous_question = ""
                for text in ["It has been a bit busy to be honest.", "I'm feeling all over the place today.", "Nothing else, can we move on?"]:
                    answer = say(text)
                    questions = re.findall(r"[^.!?]*\?", answer)
                    question = questions[-1].strip().lower() if questions else ""
                    check("does not immediately repeat a question", not question or question != previous_question)
                    previous_question = question
                    check("no storage jargon for " + text, not any(term in answer.lower() for term in ["extraction", "haven't added", "field", "saved facts"]))
                check("no invented activities from social turns", len(events()) == 0)
                check("natural move-on understood", agent.memory(session).state["dialogue"]["controller"]["period"] == 1)
            else:
                raise ValueError("Unknown case: " + name)
            saved = agent.memory(session).state
            restored = DayDialogue(agent.llm, run).memory(session).state
            check("disk reload equals memory", restored == saved)
            exported = json.loads((agent.folder(session) / "reconstructed_day.json").read_text(encoding="utf-8"))
            check("saved day JSON equals the event projection", exported == agent.memory(session).export_day())
            check("no interpretation failure diagnostics", not saved["dialogue"].get("diagnostics"))
        except Exception as error:
            report["error"] = type(error).__name__ + ": " + str(error)
            check("scenario completed", False)
        report["passed"] = all(item["passed"] for item in report["checks"])
        run.mkdir(parents=True, exist_ok=True)
        (run / "report.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        print("RESULT", name, report["passed"], flush=True)
    print("Report:", run / "report.json")
    return 0 if all(report["passed"] for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
