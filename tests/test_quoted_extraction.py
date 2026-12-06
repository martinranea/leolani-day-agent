"""Regression checks for source-grounded extraction; no model or network calls."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_extractor import DayExtractor, NeedsClarification, proposal_schema, quoted_patch, prepare_update
from cltl.llm.day_memory import DayMemory, LIST_FIELDS


def raw_event(text, label="breakfast", **fields):
    return {"events": [{"ref": "new1", "event_type": "activity", "event_label": label,
                         "evidence": text, "correction": False,
                         "fields": {field: fields.get(field, "") for field in (*LIST_FIELDS, "how_long")}}],
            "after": []}


class QuotedExtractionTests(unittest.TestCase):
    def test_standalone_thanks_never_becomes_an_activity_or_calls_model(self):
        class NoCalls:
            def extract_json(self, *args):
                raise AssertionError("A standalone thank-you must not call the model")

        memory = DayMemory("test")
        before = copy.deepcopy(memory.state)
        for text in ("Thank you.", "Thanks!", "Thank you very much."):
            proposal = DayExtractor(NoCalls()).propose(text, memory)
            self.assertEqual(proposal, {"events": [], "after": []})
        self.assertEqual(memory.state, before)

    def test_details_from_another_activity_sentence_are_not_copied(self):
        text = "I had breakfast at home around nine. After breakfast, I went to class with Ana."
        memory = DayMemory("test")
        raw = raw_event("I had breakfast at home around nine", who="I", where="home", when="around nine")
        second = raw_event("After breakfast, I went to class with Ana", label="class",
                           who="I", where="home", when="around nine", with_whom="Ana")["events"][0]
        second["ref"] = "new2"
        raw["events"].append(second)
        candidate = prepare_update(memory, text, quoted_patch(raw, text, memory))
        self.assertEqual(candidate.state["events"]["event1"]["where"], ["home"])
        self.assertEqual(candidate.state["events"]["event2"]["where"], [])
        self.assertEqual(candidate.state["events"]["event2"]["when"], [])
        self.assertEqual(candidate.state["events"]["event2"]["with_whom"], ["Ana"])

    def test_schema_limits_place_and_time_to_supported_source_phrases(self):
        schema = proposal_schema(source="I had breakfast at home for 20 minutes.")
        fields = schema["properties"]["events"]["items"]["anyOf"][0]["properties"]["fields"]
        self.assertEqual(fields["properties"]["when"]["enum"], [""])
        self.assertEqual(fields["properties"]["where"]["enum"], ["", "home"])
        self.assertIn("20 minutes", fields["properties"]["how_long"]["enum"])
        self.assertEqual(set(fields["required"]), set((*LIST_FIELDS, "how_long")))

    def test_omitted_fields_remain_not_asked(self):
        text = "I had breakfast at home."
        memory = DayMemory("test")
        candidate = prepare_update(memory, text, quoted_patch(raw_event(text, who="I", where="home"), text, memory))
        self.assertEqual(candidate.state["field_states"]["event1"]["how_long"]["status"], "not_asked")
        self.assertEqual(candidate.state["field_states"]["event1"]["with_whom"]["status"], "not_asked")

    def test_duration_does_not_overwrite_time_and_alone_is_recorded(self):
        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast around nine.")
        memory.add_event("meal", "breakfast", turn)
        memory.set_field("event1", "when", ["around nine"], turn)
        memory.set_field("event1", "who", ["I"], turn)
        text = "Breakfast lasted 20 minutes, and I ate alone."
        raw = raw_event(text, how_long="20 minutes", who="I")
        raw["events"][0]["ref"] = "event1"
        candidate = prepare_update(memory, text, quoted_patch(raw, text, memory))
        self.assertEqual(candidate.state["events"]["event1"]["when"], ["around nine"])
        self.assertEqual(candidate.state["events"]["event1"]["how_long"], 20)
        self.assertEqual(candidate.state["field_states"]["event1"]["with_whom"]["status"], "explicit_none")

    def test_explicit_unknown_and_refusal_are_not_unasked(self):
        for text, field, status in (
            ("I had lunch, but I don't remember where.", "where", "unknown_after_asking"),
            ("I had dinner, but I'd rather not say who I ate with.", "with_whom", "declined"),
        ):
            memory = DayMemory("test")
            candidate = prepare_update(memory, text, quoted_patch(raw_event(text), text, memory))
            self.assertEqual(candidate.state["field_states"]["event1"][field]["status"], status)

    def test_unjustified_model_order_is_not_imported(self):
        text = "In the afternoon, I studied at the library with Sam."
        memory = DayMemory("test")
        raw = raw_event(text, label="study", where="library", when="afternoon", with_whom="Sam")
        raw["after"] = [{"ref": "new1", "earlier_ref": "event1", "evidence": "afternoon"}]
        candidate = prepare_update(memory, text, quoted_patch(raw, text, memory))
        self.assertEqual(candidate.state["temporal_relations"], [])

    def test_negated_and_hypothetical_claims_abstain_without_mutation(self):
        for text in ("I did not go swimming.", "If it stops raining, I might go running."):
            memory = DayMemory("test")
            before = copy.deepcopy(memory.state)
            with self.assertRaises(NeedsClarification):
                quoted_patch(raw_event(text), text, memory)
            self.assertEqual(memory.state, before)

    def test_explicit_order_is_resolved_from_source(self):
        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast.")
        memory.add_event("meal", "breakfast", turn)
        text = "After breakfast, I went to class with Ana."
        raw = raw_event(text, label="class", who="I", with_whom="Ana")
        candidate = prepare_update(memory, text, quoted_patch(raw, text, memory))
        relation = candidate.state["temporal_relations"][0]
        self.assertEqual((relation["event_id"], relation["other_event_id"]), ("event2", "event1"))

    def test_automatic_repair_is_bounded_and_keeps_memory_unchanged(self):
        text = "I had breakfast at home."
        memory = DayMemory("test")
        before = copy.deepcopy(memory.state)

        class BadModel:
            calls = 0

            def extract_json(self, *args):
                self.calls += 1
                return raw_event(text, where="invented place")

        model = BadModel()
        with self.assertRaisesRegex(ValueError, "3 attempts"):
            DayExtractor(model).propose(text, memory)
        self.assertEqual(model.calls, 3)
        self.assertEqual(memory.state, before)
