import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from cltl.llm.day_memory import DayMemory
from memory_demo import run


class DayMemoryTests(unittest.TestCase):
    def test_scripted_turns_preserve_identity_and_unknowns(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            memory = run(Path(folder))
            self.assertEqual(list(memory.state["events"]), ["event1", "event2"])
            self.assertEqual(memory.state["events"]["event1"]["when"][0], "09:00")
            self.assertEqual(memory.state["events"]["event1"]["how_long"], 20)
            self.assertIsNone(memory.state["events"]["event2"]["how_long"])
            self.assertEqual(memory.state["events"]["event2"]["when"], [])
            self.assertEqual(memory.state["periods"]["afternoon"]["status"], "not_explored")
            changes = [item for item in memory.state["changes"]
                       if item["event_id"] == "event1" and item["field"] == "when"]
            self.assertEqual(changes[-1]["previous_value"][0], "08:30")
            self.assertEqual(changes[-1]["source_turn"], 5)
            early = DayMemory.load(Path(folder) / "step-2/session_state.json")
            self.assertIsNone(early.state["events"]["event1"]["how_long"])
            self.assertEqual(early.state["field_states"]["event1"]["with_whom"]["status"], "not_asked")
            restored = DayMemory.load(Path(folder) / "step-6/session_state.json")
            self.assertEqual(restored.state, memory.state)
            exported = json.loads((Path(folder) / "step-6/reconstructed_day.json").read_text(encoding="utf-8"))
            self.assertEqual(exported, memory.export_day())
            self.assertNotIn("field_states", exported)

    def test_unknown_is_not_confirmed_absence(self):
        memory = DayMemory("test")
        turn = memory.add_turn("I had lunch alone, but I don't remember where.")
        event = memory.add_event("meal", "lunch", turn)
        memory.set_field(event, "with_whom", [], turn, status="explicit_none")
        memory.set_field(event, "where", [], turn, status="unknown_after_asking")
        states = memory.state["field_states"][event]
        self.assertNotEqual(states["where"]["status"], states["with_whom"]["status"])
        self.assertNotIn("where", memory.missing_fields(event))
        self.assertIn("when", memory.missing_fields(event))

    def test_invalid_update_does_not_change_memory(self):
        memory = DayMemory("test")
        turn = memory.add_turn("I had breakfast at nine.")
        event = memory.add_event("meal", "breakfast", turn)
        memory.set_field(event, "when", ["09:00"], turn)
        before = json.dumps(memory.state)
        for field, value, source in [("how_long", -5, turn), ("where", "home", turn),
                                     ("when", ["10:00"], turn), ("what", ["food"], 99)]:
            with self.assertRaises(ValueError):
                memory.set_field(event, field, value, source)
            self.assertEqual(json.dumps(memory.state), before)

    def test_activity_details_accumulate_confirm_and_explicitly_replace(self):
        memory = DayMemory("test")
        first = memory.add_turn("I had breakfast with toast.")
        event = memory.add_event("meal", "breakfast", first)
        memory.set_field(event, "what", ["toast"], first, evidence="toast")
        second = memory.add_turn("Breakfast also included coffee.")
        memory.set_field(event, "what", ["coffee"], second, evidence="coffee")
        self.assertEqual(memory.state["events"][event]["what"], ["toast", "coffee"])
        change = memory.state["changes"][-1]
        self.assertEqual(change["operation"], "addition")
        self.assertEqual(change["previous_value"], ["toast"])
        self.assertEqual(change["submitted_value"], ["coffee"])
        self.assertEqual(change["evidence"], "coffee")
        self.assertEqual(memory.state["changes"][0]["evidence"], "toast")
        self.assertEqual(memory.state["field_states"][event]["what"]["source_turns"], [first, second])
        self.assertEqual([turn["turn_id"] for turn in memory.state["events"][event]["human_turn"]],
                         [first, second])

        third = memory.add_turn("Yes, COFFEE.")
        memory.set_field(event, "what", ["COFFEE", " coffee "], third, evidence="COFFEE")
        self.assertEqual(memory.state["events"][event]["what"], ["toast", "coffee"])
        self.assertEqual(memory.state["changes"][-1]["operation"], "confirmation")

        fourth = memory.add_turn("Actually breakfast was only cereal.")
        memory.set_field(event, "what", ["cereal"], fourth, correction=True, evidence="cereal")
        self.assertEqual(memory.state["events"][event]["what"], ["cereal"])
        self.assertEqual(memory.state["changes"][-1]["previous_value"], ["toast", "coffee"])
        self.assertEqual(memory.state["changes"][-1]["operation"], "correction")

    def test_other_fields_still_require_correction(self):
        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast at home at nine with Sam for ten minutes.")
        event = memory.add_event("meal", "breakfast", turn)
        for field, initial, changed in (("when", ["nine"], ["ten"]),
                                        ("where", ["home"], ["cafe"]),
                                        ("with_whom", ["Sam"], ["Alex"]),
                                        ("how_long", 10, 20)):
            with self.subTest(field=field):
                memory.set_field(event, field, initial, turn)
                before = json.dumps(memory.state)
                with self.assertRaisesRegex(ValueError, "explicit correction"):
                    memory.set_field(event, field, changed, turn)
                self.assertEqual(json.dumps(memory.state), before)

    def test_invalid_evidence_does_not_change_memory(self):
        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast included toast.")
        event = memory.add_event("meal", "breakfast", turn)
        before = json.dumps(memory.state)
        with self.assertRaisesRegex(ValueError, "exact quote"):
            memory.set_field(event, "what", ["toast"], turn, evidence="coffee")
        self.assertEqual(json.dumps(memory.state), before)


if __name__ == "__main__":
    unittest.main()
