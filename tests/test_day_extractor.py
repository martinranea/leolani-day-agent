import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_extractor import DayExtractor, prepare_update, proposal_schema
from cltl.llm.day_memory import DayMemory


class ExtractionValidationTests(unittest.TestCase):
    def test_schema_requires_metadata_for_new_events_and_limits_update_ids(self):
        # Regression: the generated contract must not allow the exact missing-
        # metadata new-event shape observed in the user's failed live request.
        empty_variants = proposal_schema()["properties"]["events"]["items"]["anyOf"]
        self.assertEqual(len(empty_variants), 1)
        self.assertTrue({"event_type", "event_label"} <= set(empty_variants[0]["required"]))
        variants = proposal_schema(("event1", "event2"))["properties"]["events"]["items"]["anyOf"]
        self.assertEqual(len(variants), 2)
        self.assertTrue({"event_type", "event_label"} <= set(variants[0]["required"]))
        self.assertEqual(variants[1]["properties"]["ref"]["enum"], ["event1", "event2"])
        self.assertEqual(variants[1]["properties"]["event_type"], {"const": ""})
        self.assertEqual(variants[1]["properties"]["event_label"], {"const": ""})

    def test_model_context_keeps_facts_but_excludes_old_transcripts(self):
        import json

        class RecordingModel:
            def extract_json(self, statement, instruction, schema):
                self.context = json.loads(statement)
                self.schema = schema
                self.instruction = instruction
                return {"events": [], "after": []}

        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast was around nine.")
        event = memory.add_event("meal", "breakfast", turn)
        model = RecordingModel()
        DayExtractor(model).propose("After breakfast, I went to class.", memory)
        self.assertNotIn("recent_turns", model.context)
        self.assertNotIn("human_turn", model.context["existing_events"][event])
        self.assertEqual(model.context["existing_events"][event]["event_label"], "breakfast")
        self.assertEqual(model.context["current_message"], "After breakfast, I went to class.")
        self.assertEqual(model.schema["required"], ["events", "after"])
        self.assertIn("extract facts", model.instruction.lower())

    def test_afternoon_is_not_evidence_for_order(self):
        memory = DayMemory("test")
        turn = memory.add_turn("I went to class.")
        memory.add_event("education", "class", turn)
        before = copy.deepcopy(memory.state)
        proposal = {"events": [{"ref": "new1", "event_type": "education", "event_label": "study",
            "evidence": "I studied at the library with Sam", "fields": {}}],
            "after": [{"ref": "new1", "earlier_ref": "event1", "evidence": "In the afternoon"}]}
        with self.assertRaisesRegex(ValueError, "Order needs explicit"):
            prepare_update(memory, "In the afternoon, I studied at the library with Sam.", proposal)
        self.assertEqual(memory.state, before)

    def test_new_study_preserves_place_period_and_companion(self):
        text = "In the afternoon, I studied at the library with Sam."
        fields = {key: {"value": value, "status": "known", "correction": False, "evidence": evidence}
                  for key, value, evidence in (
                      ("where", ["library"], "at the library"),
                      ("when", ["afternoon"], "In the afternoon"),
                      ("with_whom", ["Sam"], "with Sam"))}
        proposal = {"events": [{"ref": "new1", "event_type": "education", "event_label": "study",
                                "evidence": "I studied", "fields": fields}], "after": []}
        candidate = prepare_update(DayMemory("test"), text, proposal)
        event = candidate.state["events"]["event1"]
        self.assertEqual(event["where"], ["library"])
        self.assertEqual(event["when"], ["afternoon"])
        self.assertEqual(event["with_whom"], ["Sam"])
        self.assertEqual(candidate.state["temporal_relations"], [])

    def test_explicit_order_is_accepted_but_cycle_is_rejected(self):
        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast and class.")
        breakfast = memory.add_event("meal", "breakfast", turn)
        lesson = memory.add_event("education", "class", turn)
        proposal = {"events": [], "after": [
            {"ref": lesson, "earlier_ref": breakfast, "evidence": "After breakfast"}]}
        candidate = prepare_update(memory, "After breakfast, I went to class.", proposal)
        self.assertEqual(len(candidate.state["temporal_relations"]), 1)
        reverse = {"events": [], "after": [
            {"ref": breakfast, "earlier_ref": lesson, "evidence": "After class"}]}
        with self.assertRaisesRegex(ValueError, "cycle"):
            prepare_update(candidate, "After class, I had breakfast.", reverse)

    def test_structured_connector_uses_schema_and_rejects_truncation(self):
        from types import SimpleNamespace
        from cltl.llm.llama_cpp import LLMImpl

        class FakeCompletions:
            finish_reason = "stop"

            def create(self, **kwargs):
                self.request = kwargs
                return SimpleNamespace(choices=[SimpleNamespace(
                    finish_reason=self.finish_reason,
                    message=SimpleNamespace(content='{"events":[],"after":[]}'))])

        llm = object.__new__(LLMImpl)
        completions = FakeCompletions()
        llm._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        llm._model = "test"
        llm._max_tokens = 2500
        schema = proposal_schema()
        self.assertEqual(llm.extract_json("input", "extract only", schema), {"events": [], "after": []})
        self.assertEqual(completions.request["messages"][0]["content"], "extract only")
        self.assertEqual(completions.request["response_format"], {"type": "json_object", "schema": schema})
        completions.finish_reason = "length"
        with self.assertRaisesRegex(ValueError, "finish"):
            llm.extract_json("input", "extract only", schema)

    def test_invalid_late_field_does_not_partially_apply(self):
        memory = DayMemory("test")
        before = copy.deepcopy(memory.state)
        proposal = {"events": [{"ref": "new1", "event_type": "meal", "event_label": "breakfast",
            "evidence": "breakfast", "fields": {
                "where": {"value": ["home"], "status": "known", "correction": False, "evidence": "home"},
                "how_long": {"value": -5, "status": "known", "correction": False, "evidence": "breakfast"}}}],
            "after": []}
        with self.assertRaises(ValueError):
            prepare_update(memory, "I had breakfast at home.", proposal)
        self.assertEqual(memory.state, before)

    def test_added_detail_uses_current_quote_and_preserves_old_detail_source(self):
        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast included toast.")
        event = memory.add_event("meal", "breakfast", turn)
        memory.set_field(event, "what", ["toast"], turn, evidence="toast")
        before = copy.deepcopy(memory.state)
        proposal = {"events": [{"ref": event, "fields": {
            "what": {"value": ["coffee"], "status": "known", "correction": False,
                     "evidence": "coffee"}}}], "after": []}
        candidate = prepare_update(memory, "Breakfast also included coffee.", proposal)
        self.assertEqual(candidate.state["events"][event]["what"], ["toast", "coffee"])
        self.assertEqual(candidate.state["changes"][-1]["submitted_value"], ["coffee"])
        self.assertEqual(candidate.state["changes"][-1]["evidence"], "coffee")
        self.assertEqual(candidate.state["changes"][0], before["changes"][0])
        self.assertEqual(candidate.state["field_states"][event]["what"]["source_turns"], [1, 2])
        self.assertEqual(memory.state, before)

        repeated = prepare_update(candidate, "Breakfast also included coffee.", proposal)
        self.assertEqual(repeated.state["events"][event]["what"], ["toast", "coffee"])
        self.assertEqual(repeated.state["changes"][-1]["operation"], "confirmation")

    def test_invalid_later_field_rejects_additive_detail_atomically(self):
        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast included toast.")
        event = memory.add_event("meal", "breakfast", turn)
        memory.set_field(event, "what", ["toast"], turn)
        before = copy.deepcopy(memory.state)
        proposal = {"events": [{"ref": event, "fields": {
            "what": {"value": ["coffee"], "status": "known", "correction": False,
                     "evidence": "coffee"},
            "how_long": {"value": -5, "status": "known", "correction": False,
                         "evidence": "Breakfast"}}}], "after": []}
        with self.assertRaises(ValueError):
            prepare_update(memory, "Breakfast also included coffee.", proposal)
        self.assertEqual(memory.state, before)

    def test_correction_reuses_event_and_preserves_original_until_accepted(self):
        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast at eight.")
        event = memory.add_event("meal", "breakfast", turn)
        memory.set_field(event, "when", ["08:00"], turn)
        proposal = {"events": [{"ref": event, "evidence": "nine", "fields": {
            "when": {"value": ["09:00"], "status": "known", "correction": True, "evidence": "nine"}}}],
            "after": []}
        candidate = prepare_update(memory, "Actually, breakfast was at nine.", proposal)
        self.assertEqual(len(candidate.state["events"]), 1)
        self.assertEqual(candidate.state["events"][event]["when"], ["09:00"])
        self.assertEqual(memory.state["events"][event]["when"], ["08:00"])

    def test_evidence_must_be_in_current_message(self):
        proposal = {"events": [{"ref": "new1", "event_type": "meal", "event_label": "lunch",
                               "evidence": "lunch", "fields": {}}], "after": []}
        with self.assertRaises(ValueError):
            prepare_update(DayMemory("test"), "I went to class.", proposal)

    def test_existing_update_accepts_field_evidence_and_unchanged_labels(self):
        memory = DayMemory("test")
        turn = memory.add_turn("Breakfast around nine.")
        event = memory.add_event("meal", "breakfast", turn)
        memory.set_field(event, "when", ["around nine"], turn)
        proposal = {"events": [{"ref": event, "event_type": "meal", "event_label": "breakfast",
            "fields": {"when": {"value": ["around ten"], "status": "known",
                                 "correction": True, "evidence": "breakfast was around ten"}}}],
            "after": []}
        candidate = prepare_update(memory, "Actually, breakfast was around ten.", proposal)
        self.assertEqual(candidate.state["events"][event]["when"], ["around ten"])
        self.assertEqual(len(candidate.state["events"]), 1)
        proposal["events"][0]["event_label"] = "lunch"
        with self.assertRaises(ValueError):
            prepare_update(memory, "Actually, breakfast was around ten.", proposal)
        proposal["events"][0]["event_label"] = "breakfast"
        proposal["events"][0]["fields"]["when"]["evidence"] = "around eleven"
        with self.assertRaises(ValueError):
            prepare_update(memory, "Actually, breakfast was around ten.", proposal)
