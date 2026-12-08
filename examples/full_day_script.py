"""Full-day script (Martín, 19 activities) for the v2 agent.

SCRIPT lists what the person types and the interpretation Qwen SHOULD return for it.
Running this file replays the script with a fake LLM that returns exactly those
interpretations, and prints Leolani's questions, the timeline and the saved day:
it shows what the agent is expected to ask and store if Qwen understands correctly.
Use it as the reference when testing live with Qwen (type the same sentences).
tests/test_day_agent.py runs it as a regression test.

    python examples/full_day_script.py
"""
import json, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
from test_day_agent import FakeLLM, activity, update, reading
from cltl.llm.day_agent import DayAgent, export_day

llm = FakeLLM(); agent = DayAgent(llm, tempfile.mkdtemp())
P = lambda name, mention=None: {"mention": mention or name, "person": name}
def ev(label):  # id of the latest activity with this label
    return [r for r, e in agent.memory("s")["events"].items() if e["event_label"] == label][-1]
U = lambda label, **d: (lambda: update(ev(label), **d))
A = activity

SCRIPT = [
 ("I'm Martin.", lambda: reading("answer", name="Martin")),
 ("I woke up at 8.", lambda: reading(new=[A("waking up", "waking up", "personal_care", start="08:00", time_words="at 8")])),
 ("I took a shower and then had toast and coffee for breakfast with Ines at home.", lambda: reading(new=[
    A("shower", "your shower", "personal_care", description="took a shower"),
    A("breakfast", "breakfast", "meal", where=["home"], what=["toast", "coffee"], with_whom=[P("Ines")], description="had toast and coffee for breakfast with Ines at home")])),
 ("At 8:10, it was a quick one, 10 minutes.", lambda: reading("answer", updates=[U("shower", start="08:10", duration=10, time_words="at 8:10")()])),
 ("We started at 8:30 and it took about 20 minutes.", lambda: reading("answer", updates=[U("breakfast", start="08:30", duration=20, approximate=True, time_words="at 8:30")()])),
 ("Then I cycled to university, and from 10 to 12 I had a lecture.", lambda: reading(new=[
    A("cycling to university", "the bike ride", "travel", with_what=["bike"], description="cycled to university"),
    A("lecture", "the lecture", "study", start="10:00", end="12:00", time_words="from 10 to 12", description="attended a lecture")])),
 ("It was at the VU, with my friend Lotte.", lambda: reading("answer", updates=[U("lecture", where=["the VU"], with_whom=[P("Lotte", "my friend Lotte")])()])),
 # What the main activities were about is asked when they are told (the example days keep it in 'what' and
 # 'with_what'; Martín, 8 December: "que las preguntas las haga en el momento")
 ("Statistics, on my laptop.", lambda: reading("answer", updates=[U("lecture", what=["statistics"], with_what=["laptop"])()])),
 ("I relaxed at home until 9:30, and then the ride took 20 minutes.", lambda: reading("answer", updates=[U("cycling to university", start="09:30", duration=20, time_words="at 9:30")()])),
 ("At 12:30 I had a sandwich for lunch with her in the canteen.", lambda: reading(new=[A("lunch", "lunch", "meal", start="12:30", time_words="at 12:30", where=["the canteen"], what=["sandwich"], with_whom=[P("Lotte", "her")], description="had a sandwich for lunch with Lotte in the canteen")])),
 ("About 45 minutes.", lambda: reading("answer", updates=[U("lunch", duration=45, approximate=True)()])),
 ("After lunch I studied in the library.", lambda: reading(new=[A("studying", "your studying", "study", where=["the library"], description="studied in the library")])),
 ("Two hours, alone, with my summary notes and the textbook.", lambda: reading("answer", updates=[U("studying", duration=120, alone=True, what=["summary notes", "textbook"])()])),
 ("At 4 I went grocery shopping at Albert Heijn.", lambda: reading(new=[A("grocery shopping", "the shopping", "shopping", start="16:00", time_words="at 4", where=["Albert Heijn"], description="went grocery shopping")])),
 ("Half an hour, on my own. Pasta, vegetables and some cheese.", lambda: reading("answer", updates=[U("grocery shopping", duration=30, alone=True, what=["pasta", "vegetables", "cheese"])()])),
 ("I had a coffee with Lotte at the campus.", lambda: reading(new=[A("coffee", "the coffee", "social", where=["the campus"], with_whom=[P("Lotte")], description="had a coffee with Lotte")])),
 ("Then I went home and took a nap until six.", lambda: reading(new=[
    A("going home", "going home", "travel", description="went home"),
    A("nap", "your nap", "personal_care", end="18:00", time_words="until six", description="took a nap")])),
 ("I fell asleep at around 5.", lambda: reading("answer", updates=[U("nap", start="17:00", approximate=True, time_words="at around 5")()])),
 ("At 6 I cooked dinner with Ines, and then we ate together.", lambda: reading(new=[
    A("cooking dinner", "the cooking", "household", start="18:00", time_words="at 6", with_whom=[P("Ines")], description="cooked dinner with Ines"),
    A("dinner", "dinner", "meal", with_whom=[P("Ines")], description="ate dinner with Ines")])),
 ("About 45 minutes, we made pasta.", lambda: reading("answer", updates=[U("cooking dinner", duration=45, what=["pasta"], approximate=True)()])),
 ("Half an hour, we ate the pasta.", lambda: reading("answer", updates=[U("dinner", duration=30, what=["pasta"])()])),
 ("I called my parents.", lambda: reading(new=[A("calling parents", "the call", "communication", with_whom=[P("my parents")], description="called my parents")])),
 ("20 minutes, about my week.", lambda: reading("answer", updates=[U("calling parents", duration=20, what=["my week"])()])),
 ("At 20:00 I had basketball training at the sports centre.", lambda: reading(new=[A("basketball training", "the training", "sport", start="20:00", time_words="at 20:00", where=["the sports centre"], description="had basketball training")])),
 ("An hour and a half, with my teammates.", lambda: reading("answer", updates=[U("basketball training", duration=90, with_whom=[P("my teammates")])()])),
 ("I cycled back home, took a quick 5 minute shower and watched a series with Ines.", lambda: reading(new=[
    A("cycling home", "the ride home", "travel", with_what=["bike"], description="cycled back home"),
    A("shower", "your shower", "personal_care", duration=5, description="took a quick shower"),
    A("watching a series", "the series", "leisure", with_whom=[P("Ines")], description="watched a series with Ines")])),
 ("At 22:10, for an hour.", lambda: reading("answer", updates=[U("watching a series", start="22:10", duration=60)()])),
 ("Then I went to bed at 23:30.", lambda: reading(new=[A("going to bed", "going to bed", "personal_care", start="23:30", time_words="at 23:30", description="went to bed")])),
 # (what was missed when it was told is asked before the summary)
 ("A comedy, on Netflix.", lambda: reading("answer", updates=[U("watching a series", what=["a comedy"], with_what=["Netflix"])()])),
]
def run(show=print):
    show("LEOLANI: " + agent.start("s"))
    for n, (text, make) in enumerate(SCRIPT, 1):
        llm.readings.append(make())
        show(f"\n[{n}] YOU: {text}\nLEOLANI: {agent.respond('s', text)}")
    return agent


if __name__ == "__main__":
    run()
    print("\n/timeline\n" + agent.respond("s", "/timeline"))
    day = export_day(agent.memory("s"))
    print("\n=== reconstructed_day.json (main fields) ===")
    print(json.dumps({k: ({f: v[f] for f in ("event_type", "event_label", "who", "where", "when", "how_long", "with_what", "with_whom")}
                          if k.startswith("event") else v) for k, v in day.items()}, indent=1, ensure_ascii=False))
