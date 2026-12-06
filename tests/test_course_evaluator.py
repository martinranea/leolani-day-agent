"""Checks that the day exported by the agent can be scored by the course evaluator.

Uses ma-communicative-robots/src/cltl/task_evaluation/day_evaluation.py and the GOLD
day data/example_days/day1_emma_student.json. The conversation is scripted with the
fake LLM from test_day_agent, so this tests the export format, not Qwen.
Skipped when the course repository is not next to this project.
"""
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cltl.llm.day_agent import DayAgent
try:
    from test_day_agent import FakeLLM, activity, reading, update
except ImportError:
    from tests.test_day_agent import FakeLLM, activity, reading, update

COURSE = Path(__file__).resolve().parents[2]
EVALUATOR = COURSE / "src" / "cltl" / "task_evaluation" / "day_evaluation.py"
GOLD = COURSE / "data" / "example_days" / "day1_emma_student.json"


@unittest.skipUnless(EVALUATOR.exists() and GOLD.exists(), "course repository not found")
class CourseEvaluatorTest(unittest.TestCase):
    def test_exported_morning_aligns_with_gold(self):
        try:
            sys.path.insert(0, str(COURSE))
            evaluation = importlib.import_module("src.cltl.task_evaluation.day_evaluation")
        except ImportError as error:
            self.skipTest(f"evaluator dependencies missing: {error}")
        llm = FakeLLM()
        with tempfile.TemporaryDirectory() as folder:
            agent = DayAgent(llm, folder)
            agent.start("emma")

            def say(text, interpretation):
                llm.readings.append(interpretation)
                return agent.respond("emma", text)

            say("I'm Emma", reading("answer", name="Emma"))
            say("At half past seven", reading(new=[activity(
                "waking up", kind="personal_care", importance="minor", start="07:30")]))
            say("I showered and then had breakfast with my flatmate Lotte", reading(new=[
                activity("showering", "your shower", kind="personal_care", importance="minor"),
                activity("breakfast", kind="meal", with_whom=[{"mention": "flatmate Lotte", "person": "Lotte"}])]))
            say("At 7:40, about 20 minutes", reading("answer", updates=[update("event2", start="07:40", duration=20)]))
            say("Breakfast at 8 for 20 minutes", reading("answer", updates=[update("event3", start="08:00",
                                                                                    duration=20)]))
            say("In the kitchen", reading("answer", updates=[update("event3", where=["kitchen"])]))
            say("I cycled to university at 8:25, took 20 minutes", reading(new=[activity(
                "cycling to university", "the bike ride", kind="travel", importance="minor",
                start="08:25", duration=20, with_what=["bike"])]))
            day = json.loads((agent.folder("emma") / "reconstructed_day.json").read_text(encoding="utf-8"))

        gold = json.loads(GOLD.read_text(encoding="utf-8"))
        result = evaluation.evaluate_day(gold, day, "jaccard", max_gold_events=4)
        aligned = {(a["gold"], a["system"]) for a in result["event_alignment"]}
        self.assertEqual(aligned, {("event1", "event1"), ("event2", "event2"), ("event3", "event3"),
                                   ("event4", "event4")})
        self.assertEqual(result["events"].fp, 0)
        # Lotte is found through the coreference chains
        self.assertGreater(result["role_fillers"]["with_whom"].tp, 0)


if __name__ == "__main__":
    unittest.main()
