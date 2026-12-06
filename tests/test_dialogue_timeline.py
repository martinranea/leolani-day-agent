import tempfile
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_dialogue import DayDialogue
from cltl.llm.day_memory import DayMemory
from cltl.llm.dialogue_timeline import explicit_subevents, confirm_interval
from cltl.llm.dialogue_interpreter import DialogueInterpreter, FIELDS


class TimelineTests(unittest.TestCase):
    def test_distinct_events_and_confirmed_start_for_both_clock_forms(self):
        for message in (
            "We first had a presentation from 13:00 to 13:30, and then we had class until 15:15",
            "I had a presentation from 13:00 to 13:30 and the class until 15:15",
            "We first had a presentation from 1 to 1:30, and then we had class until 3:15"):
            with self.subTest(message=message):
                memory, refs, pending = explicit_subevents(DayMemory("test"), message)
                first, second = (memory.state["events"][ref] for ref in refs)
                self.assertEqual(first["how_long"], 30)
                self.assertIsNone(second["how_long"])
                self.assertEqual(second["when"], [])
                confirmed, accepted = confirm_interval(memory, "yes", pending)
                self.assertTrue(accepted)
                self.assertEqual(confirmed.state["events"][refs[1]]["how_long"], 105)
                self.assertEqual(confirmed.state["events"][refs[1]]["when"], [pending["proposed_start"]])

    def test_no_does_not_invent_start_or_duration(self):
        memory, refs, pending = explicit_subevents(DayMemory("test"),
            "I had a presentation from 13:00 to 13:30 and then we had class until 15:15")
        result, accepted = confirm_interval(memory, "no", pending)
        self.assertFalse(accepted)
        self.assertEqual(result.state["events"][refs[1]]["when"], [])
        self.assertIsNone(result.state["events"][refs[1]]["how_long"])

    def test_meta_question_does_not_modify_facts_and_yes_completes_class(self):
        with tempfile.TemporaryDirectory() as output:
            agent = DayDialogue(None, output)
            agent.start("test")
            answer = agent.respond("test",
                "We first had a presentation from 13:00 to 13:30, and then we had class until 15:15")
            self.assertIn("straight after", answer)
            before = agent.memory("test").export_day()
            answer = agent.respond("test", "you mean the presentation or the class?")
            self.assertIn("I mean class", answer)
            self.assertEqual(agent.memory("test").export_day(), before)
            answer = agent.respond("test", "yes")
            self.assertIn("1 hour and 45 minutes", answer)
            self.assertNotIn("how long", answer.lower())
            self.assertEqual(len(agent.memory("test").state["events"]), 2)

    def test_time_cannot_overwrite_companion_even_if_model_claims_correction(self):
        memory = DayMemory("test")
        turn = memory.add_turn("I had breakfast with Ines")
        memory.add_event("meal", "breakfast", turn)
        memory.set_field("event1", "with_whom", ["Ines"], turn)
        memory.state["dialogue"]["pending_question"] = {"kind": "field", "event_id": "event1", "field": "when"}
        message = "We had breakfast at 11:00"
        raw = {"intent": "facts", "after": [], "events": [{"ref": "event1", "event_type": "",
            "event_label": "", "evidence": message, "correction": True,
            "fields": {field: {"when": "at 11:00", "with_whom": "at 11:00", "who": "We"}.get(field, "") for field in FIELDS}}]}
        proposal = DialogueInterpreter(None).convert(raw, message, memory)
        self.assertNotIn("with_whom", proposal["events"][0]["fields"])

    def test_time_in_second_activity_is_recovered_without_leaking_to_first(self):
        text = "I had breakfast with Ines at home and then went to Uni at around 13:00"
        events = []
        for ref, label, evidence in (("new1", "breakfast", "had breakfast"), ("new2", "Uni", "went to Uni")):
            events.append({"ref": ref, "event_type": "activity", "event_label": label,
                "evidence": evidence, "correction": False, "fields": {field: "" for field in FIELDS}})
        proposal = DialogueInterpreter(None).convert({"intent": "facts", "events": events, "after": []}, text, DayMemory("test"))
        self.assertNotIn("when", proposal["events"][0]["fields"])
        self.assertIn("around 13:00", proposal["events"][1]["fields"]["when"]["value"][0])


if __name__ == "__main__":
    unittest.main()
