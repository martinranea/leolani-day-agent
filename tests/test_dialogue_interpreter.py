"""Context and provenance regressions, independent of model wording."""
import copy
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_memory import DayMemory
from cltl.llm.day_extractor import NeedsClarification, prepare_update
from cltl.llm.dialogue_interpreter import DialogueInterpreter, FIELDS, duration_minutes
from cltl.llm.day_dialogue import DayDialogue
from cltl.llm.day_preview import DayMemoryPreview


def raw(text, ref="event1", correction=False, label="", **fields):
    return {"intent": "facts", "events": [{"ref": ref, "event_type": "activity" if ref.startswith("new") else "",
        "event_label": label, "evidence": text, "correction": correction,
        "fields": {field: fields.get(field, "") for field in FIELDS}}], "after": []}


class ScriptedModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
    def extract_json(self, *args):
        return next(self.outputs)


class InterpreterTests(unittest.TestCase):
    def test_recent_started_activity_accepts_result_but_later_occurrence_stays_distinct(self):
        memory = self.memory
        turn = memory.add_turn("Then I started cooking.")
        memory.state["turns"][-1]["speaker"] = "user"
        ref = memory.add_event("activity", "started cooking", turn)
        memory.state["dialogue"]["pending_question"] = {"kind": "broad"}
        message = "I cooked carbonara."
        proposal = raw(message, ref="new1", label="cooked carbonara", what="cooked carbonara")
        self.assertEqual(self.interpreter.convert(proposal, message, memory)["events"][0]["ref"], ref)
        message = "Later I cooked carbonara again."
        proposal = raw(message, ref="new1", label="cooked carbonara", what="cooked carbonara")
        self.assertEqual(self.interpreter.convert(proposal, message, memory)["events"][0]["ref"], "new1")

    def test_unsupported_order_does_not_discard_independent_facts(self):
        memory = self.memory
        message = "I had lunch with Ines."
        proposal = raw(message, ref="new1", label="lunch", with_whom="Ines")
        proposal["after"] = [{"ref": "new1", "earlier_ref": "event1", "evidence": message}]
        converted = self.interpreter.convert(proposal, message, memory)
        self.assertFalse(self.interpreter.relations)
        result = prepare_update(memory, message, converted)
        self.assertEqual(result.state["events"]["event2"]["with_whom"], ["Ines"])

    def test_explicit_clock_time_takes_priority_over_a_generic_day_period(self):
        memory = DayMemory("flight")
        message = "I had a flight this morning from Malaga to Amstedam at 6:10 that took 3 hours."
        proposal = DialogueInterpreter(None).convert(raw(message, ref="new1", label="flight",
                                                        when="morning", how_long="3 hours"), message, memory)
        event = prepare_update(memory, message, proposal).state["events"]["event1"]
        self.assertIn("6:10", " ".join(event["when"]))
        self.assertEqual(event["how_long"], 180)

    def test_explicit_past_activity_is_rechecked_when_model_returns_no_facts(self):
        memory = DayMemory("breakfast")
        message = "I went back home and had breakfast with Ines."
        model = ScriptedModel([{"intent": "social", "events": [], "after": []},
                               raw(message, ref="new1", label="breakfast", with_whom="Ines")])
        proposal = DialogueInterpreter(model).propose(message, memory)
        event = prepare_update(memory, message, proposal).state["events"]["event1"]
        self.assertEqual(event["with_whom"], ["Ines"])

    def test_explicit_actor_and_route_survive_model_field_errors(self):
        memory = DayMemory("travel")
        for message, label, fields, expected in (
            ("I had a flight from Malaga to Amsterdam at 6:10", "flight", {},
             ("where", ["from Malaga to Amsterdam"])),
            ("I had breakfast with Ines at home", "breakfast", {"who": "Ines", "with_whom": "Ines"},
             ("who", ["I"])),
        ):
            with self.subTest(message=message):
                proposal = DialogueInterpreter(None).convert(raw(message, ref="new1", label=label, **fields),
                                                             message, memory)
                result = prepare_update(memory, message, proposal)
                field, value = expected
                self.assertEqual(result.state["events"]["event1"][field], value)

    def setUp(self):
        self.memory = DayMemory("test")
        turn = self.memory.add_turn("I had breakfast.")
        self.memory.add_event("meal", "breakfast", turn)
        self.memory.state["dialogue"]["pending_question"] = {
            "kind": "field", "event_id": "event1", "field": "how_long", "turn_id": 1, "text": "How long?"}
        self.interpreter = DialogueInterpreter(None)

    def test_duration_forms_and_precision(self):
        for phrase, expected in (
            ("About 30 minutes", (30, True)), ("half an hour", (30, False)),
            ("around half an hour", (30, True)), ("one hour and a half", (90, False)),
            ("one hour and thirty minutes", (90, False)), ("1.5 hours", (90, False)),
            ("for twenty minutes", (20, False)), ("30 mins", (30, False)),
            ("3h", (180, False)), ("3 h", (180, False)), ("180min", (180, False)),
            ("1h30m", (90, False)), ("1 hr and 15 min", (75, False)),
            ("about 1.5h", (90, True)), (".5 hours", (30, False)),
            ("twenty-five minutes", (25, False)), ("forty five minutes", (45, False)),
            ("two and a half hours", (150, False)), ("two hours and a half", (150, False)),
            ("a quarter of an hour", (15, False)), ("it took 3h", (180, False)),
            ("20 or 30 minutes", None), ("-20 minutes", None), ("0 minutes", None),
            ("2-3h", None), ("3 to 4 h", None), ("1h2h", None),
            ("1:30", None), ("from 13:00 to 13:30", None), ("30 seconds", None),
            ("1h 30", None), ("2h or 3h", None), ("3h ago", None),
            ("at nine", None), ("three days", None)):
            with self.subTest(phrase=phrase):
                self.assertEqual(duration_minutes(phrase), expected)

    def test_approximate_duration_is_recorded_as_estimate(self):
        message = "About 30 minutes"
        proposal = self.interpreter.convert(raw(message, how_long=message), message, self.memory)
        result = prepare_update(self.memory, message, proposal)
        self.assertEqual(result.state["events"]["event1"]["how_long"], 30)
        self.assertTrue(self.interpreter.metadata[("event1", "how_long")]["approximate"])
        self.assertEqual(self.interpreter.metadata[("event1", "how_long")]["source_text"], message)

    def test_unknown_refused_and_alone_are_distinct(self):
        for phrase, field, status in (
            ("I don't remember", "when", "unknown_after_asking"),
            ("I'd rather not say", "with_whom", "declined"),
            ("alone", "with_whom", "explicit_none")):
            with self.subTest(phrase=phrase):
                proposal = self.interpreter.convert(raw(phrase, **{field: phrase}), phrase, self.memory)
                result = prepare_update(self.memory, phrase, proposal)
                self.assertEqual(result.state["field_states"]["event1"][field]["status"], status)

    def test_unknown_provenance_and_wrong_event_evidence_are_rejected(self):
        before = copy.deepcopy(self.memory.state)
        message = "I had breakfast. I went to the gym with Fran."
        value = raw("I had breakfast", with_whom="Fran")
        proposal = self.interpreter.convert(value, message, self.memory)
        self.assertNotIn("with_whom", proposal["events"][0]["fields"])
        self.assertEqual(self.memory.state, before)
        with self.assertRaises(ValueError):
            self.interpreter.convert(raw("30 minutes", how_long="90 minutes"), "30 minutes", self.memory)

    def test_conflict_requires_correction_and_preserves_other_fields(self):
        self.memory.set_field("event1", "when", ["around nine"], 1)
        message = "At home around ten for 30 minutes"
        proposal = self.interpreter.convert(raw(message, when="around ten", where="home", how_long="30 minutes"),
                                            message, self.memory)
        result = prepare_update(self.memory, message, proposal)
        self.assertEqual(result.state["events"]["event1"]["when"], ["around nine"])
        self.assertEqual(result.state["events"]["event1"]["where"], ["home"])
        self.assertEqual(result.state["events"]["event1"]["how_long"], 30)
        issue = self.interpreter.clarifications[0]
        self.assertEqual({key: value for key, value in issue.items() if key != "question"}, {
            "kind": "conflict", "ref": "event1", "field": "when", "quote": "around ten",
            "value": ["around ten"], "status": "known", "previous_value": ["around nine"],
            "metadata": {"source_text": "around ten", "approximate": True, "uncertain": False},
        })
        self.assertIn("breakfast", issue["question"])
        self.assertIn("time", issue["question"])
        self.assertIn("around nine", issue["question"])
        self.assertIn("around ten", issue["question"])
        proposal = self.interpreter.convert(raw("Actually, around ten", correction=True, when="around ten"),
                                            "Actually, around ten", self.memory)
        result = prepare_update(self.memory, "Actually, around ten", proposal)
        self.assertEqual(len(result.state["events"]), 1)
        self.assertEqual(result.state["events"]["event1"]["when"], ["around ten"])
        self.assertEqual(self.interpreter.clarifications, [])

    def test_description_and_duration_extend_flight_during_any_pending_question(self):
        self.memory.state["events"]["event1"]["event_label"] = "flight"
        self.memory.set_field("event1", "what", ["flew to Amsterdam"], 1)
        message = "It was very early, so I fell asleep for the entire flight, it took 3 hours."
        detail = "I fell asleep for the entire flight"
        for field in ("what", "when", "how_long", "with_whom", None):
            with self.subTest(pending_field=field):
                self.memory.state["dialogue"]["pending_question"]["field"] = field
                proposal = self.interpreter.convert(raw(message, what=detail, how_long="3 hours"), message, self.memory)
                self.assertEqual(proposal["events"][0]["fields"]["what"]["value"], [detail])
                result = prepare_update(self.memory, message, proposal)
                self.assertEqual(result.state["events"]["event1"]["what"], ["flew to Amsterdam", detail])
                self.assertEqual(result.state["events"]["event1"]["how_long"], 180)
                self.assertEqual(len(result.state["events"]), 1)
                self.assertEqual(self.interpreter.clarifications, [])

    def test_existing_trip_recovers_sleep_detail_when_model_labels_it_as_a_place(self):
        memory = self.memory
        memory.state["events"]["event1"]["event_label"] = "flight"
        memory.set_field("event1", "where", ["from Malaga to Amsterdam"], 1)
        message = "I fell asleep for the entire flight, it took 3 hours."
        proposal = self.interpreter.convert(raw(message, what="flight", where="for the entire flight", how_long="3 hours"),
                                            message, memory)
        event = prepare_update(memory, message, proposal).state["events"]["event1"]
        self.assertEqual(event["where"], ["from Malaga to Amsterdam"])
        self.assertEqual(event["what"], ["fell asleep for the entire flight"])
        self.assertEqual(event["how_long"], 180)
        self.assertFalse(self.interpreter.clarifications)

    def test_explicit_first_trip_survives_an_empty_model_interpretation(self):
        memory = DayMemory("travel")
        message = "I caught a train from Utrecht to Amsterdam at 8:05."
        interpreter = DialogueInterpreter(ScriptedModel([{"intent": "social", "events": [], "after": []}]))
        proposal = interpreter.propose(message, memory)
        event = prepare_update(memory, message, proposal).state["events"]["event1"]
        self.assertEqual(event["where"], ["from Utrecht to Amsterdam"])
        self.assertEqual(event["when"], ["8:05"])

    def test_only_time_or_company_is_not_an_activity_description(self):
        self.memory.state["coreference_chains"] = [{"name": "Ines", "kind": "person"}]
        for phrase, fields in (("at 6:10", {"when": "at 6:10"}),
                               ("It was at 6:10", {"when": "6:10"}),
                               ("in the morning", {"when": "morning"}),
                               ("3 hours", {"how_long": "3 hours"}),
                               ("I was with Ines", {"with_whom": "Ines"}),
                               ("Ines", {})):
            with self.subTest(phrase=phrase):
                proposal = self.interpreter.convert(raw(phrase, what=phrase, **fields), phrase, self.memory)
                self.assertNotIn("what", proposal["events"][0]["fields"])
        phrase = "I fell asleep with Ines at 6:10"
        proposal = self.interpreter.convert(raw(phrase, what=phrase, with_whom="Ines", when="6:10"), phrase, self.memory)
        self.assertEqual(proposal["events"][0]["fields"]["what"]["value"], [phrase])

    def test_equivalent_place_name_and_time_preserve_existing_representation(self):
        for field, previous, quote in (("where", "Malaga", "malaga"),
                                       ("with_whom", "Ines", "ines"),
                                       ("when", "at 6:10", "6:10")):
            with self.subTest(field=field):
                self.memory.set_field("event1", field, [previous], 1)
                proposal = self.interpreter.convert(raw(quote, **{field: quote}), quote, self.memory)
                result = prepare_update(self.memory, quote, proposal)
                self.assertEqual(result.state["events"]["event1"][field], [previous])
                self.assertEqual(self.interpreter.clarifications, [])

    def test_approximation_and_am_pm_are_not_silently_equivalent(self):
        for previous, quote in (("6:10", "around 6:10"), ("6:10 am", "6:10 pm")):
            with self.subTest(previous=previous, quote=quote):
                memory = copy.deepcopy(self.memory)
                memory.set_field("event1", "when", [previous], 1)
                proposal = self.interpreter.convert(raw(quote, when=quote), quote, memory)
                self.assertNotIn("when", proposal["events"][0]["fields"])
                self.assertEqual(self.interpreter.clarifications[0]["kind"], "conflict")

    def test_uncertainty_or_refusal_does_not_replace_a_known_answer(self):
        self.memory.set_field("event1", "where", ["home"], 1)
        for quote in ("I don't remember", "I'd rather not say"):
            with self.subTest(quote=quote):
                proposal = self.interpreter.convert(raw(quote, where=quote), quote, self.memory)
                result = prepare_update(self.memory, quote, proposal)
                self.assertEqual(result.state["events"]["event1"]["where"], ["home"])
                self.assertEqual(self.interpreter.clarifications, [])

    def test_duration_and_explicit_none_conflicts_have_natural_questions(self):
        self.memory.set_field("event1", "how_long", 30, 1)
        self.memory.set_field("event1", "with_whom", ["Ines"], 1)
        message = "alone for 45 minutes"
        proposal = self.interpreter.convert(raw(message, with_whom="alone", how_long="45 minutes"), message, self.memory)
        self.assertNotIn("how_long", proposal["events"][0]["fields"])
        self.assertNotIn("with_whom", proposal["events"][0]["fields"])
        issues = {issue["field"]: issue for issue in self.interpreter.clarifications}
        self.assertIn("30 minutes", issues["how_long"]["question"])
        self.assertIn("45 minutes", issues["how_long"]["question"])
        self.assertIn("company", issues["with_whom"]["question"])
        self.assertIn("Ines", issues["with_whom"]["question"])
        self.assertEqual(issues["with_whom"]["status"], "explicit_none")

    def test_model_context_only_includes_active_field_clarifications(self):
        from unittest.mock import Mock
        import json
        self.memory.state["dialogue"]["field_clarifications"] = [
            {"status": status, "value": status} for status in ("open", "accepted", "rejected", "unresolved")]
        model = Mock()
        model.extract_json.return_value = {"intent": "clarify", "events": [], "after": []}
        DialogueInterpreter(model).propose("What do you mean?", self.memory)
        context = json.loads(model.extract_json.call_args.args[0])
        self.assertEqual([issue["status"] for issue in context["field_clarifications"]], ["open", "unresolved"])

    def test_person_and_place_references_resolve_only_when_unambiguous(self):
        self.memory.state["coreference_chains"] = [{"entity_id": "p1", "name": "Ines", "kind": "person", "mentions": []}]
        proposal = self.interpreter.convert(raw("with her", with_whom="her"), "with her", self.memory)
        self.assertEqual(proposal["events"][0]["fields"]["with_whom"]["value"], ["Ines"])
        self.memory.state["coreference_chains"].append({"entity_id": "p2", "name": "Fran", "kind": "person", "mentions": []})
        with self.assertRaises(NeedsClarification):
            self.interpreter.convert(raw("with her", with_whom="her"), "with her", self.memory)
        self.memory.set_field("event1", "where", ["home"], 1)
        proposal = self.interpreter.convert(raw("there", where="there"), "there", self.memory)
        self.assertEqual(proposal["events"][0]["fields"]["where"]["value"], ["home"])
        turn = self.memory.add_turn("I went to the gym.")
        second = self.memory.add_event("exercise", "gym", turn)
        self.memory.set_field(second, "where", ["gym"], turn)
        with self.assertRaises(NeedsClarification):
            self.interpreter.convert(raw("there", where="there"), "there", self.memory)

    def test_negated_hypothetical_and_invalid_clock_are_not_asserted(self):
        for text, fields in (
            ("I didn't have breakfast", {}), ("I might have breakfast", {}),
            ("at 29:99", {"when": "29:99"})):
            with self.subTest(text=text), self.assertRaises(NeedsClarification):
                self.interpreter.convert(raw(text, **fields), text, self.memory)

    def test_compact_duration_saved_for_flight_without_losing_other_activities(self):
        message = "I took a flight from malaga to amsterdam at 6:10, and it took 3h. Then I got home at 10:00 and had breakfast."
        flight = raw(message.split(". Then")[0], ref="new1", label="flight",
                     where="from malaga to amsterdam", when="6:10", how_long="3h")
        breakfast = raw("had breakfast", ref="new2", label="breakfast")["events"][0]
        flight["events"].append(breakfast)
        memory = DayMemory("flight")
        proposal = self.interpreter.convert(flight, message, memory)
        result = prepare_update(memory, message, proposal)
        self.assertEqual(result.state["events"]["event1"]["how_long"], 180)
        self.assertEqual(result.state["events"]["event1"]["when"], ["6:10"])
        self.assertEqual(len(result.state["events"]), 2)
        self.assertEqual(self.interpreter.clarifications, [])

    def test_unclear_duration_keeps_known_facts_and_requests_named_clarification(self):
        message = "The flight from Malaga took 2 or 3h. Then I had breakfast."
        proposal = raw("The flight from Malaga took 2 or 3h", ref="new1", label="flight",
                       where="Malaga", how_long="2 or 3h")
        proposal["events"].append(raw("Then I had breakfast", ref="new2", label="breakfast")["events"][0])
        memory = DayMemory("flight")
        result = prepare_update(memory, message, self.interpreter.convert(proposal, message, memory))
        self.assertEqual(result.state["events"]["event1"]["where"], ["Malaga"])
        self.assertIsNone(result.state["events"]["event1"]["how_long"])
        self.assertEqual(result.state["events"]["event1"]["when"], [])
        self.assertEqual(len(result.state["events"]), 2)
        clarification = self.interpreter.clarifications[0]
        self.assertEqual((clarification["ref"], clarification["field"]), ("new1", "how_long"))
        self.assertIn("flight", clarification["question"])
        self.assertEqual(clarification["quote"], "2 or 3h")

    def test_duration_is_neither_a_person_nor_a_clock_time(self):
        for duration in ("3h", "3 h", "180 min", "1h30m"):
            with self.subTest(duration=duration):
                message = "The flight took " + duration
                proposal = self.interpreter.convert(raw(message, ref="new1", label="flight",
                    with_whom=duration, when=duration, how_long=duration), message, DayMemory("flight"))
                fields = proposal["events"][0]["fields"]
                self.assertNotIn("when", fields)
                self.assertNotIn("with_whom", fields)
                self.assertIn("how_long", fields)
                proposal = self.interpreter.convert(raw(message, ref="new1", label="flight",
                    how_long=duration), message, DayMemory("flight"))
                self.assertNotIn("when", proposal["events"][0]["fields"])

    def test_conversation_clarification_is_an_intent_not_an_extraction_error(self):
        result = self.interpreter.convert({"intent": "clarify", "events": [], "after": []},
                                           "The duration of what?", self.memory)
        self.assertEqual(result, {"events": [], "after": []})
        self.assertEqual(self.interpreter.intent, "clarify")

    def test_arrival_time_does_not_spread_to_breakfast_in_same_clause(self):
        message = "I got home at 10:00 and had breakfast."
        proposal = raw("I got home at 10:00", ref="new1", label="arrived home", when="10:00", where="home")
        proposal["events"].append(raw("had breakfast", ref="new2", label="breakfast")["events"][0])
        converted = self.interpreter.convert(proposal, message, DayMemory("arrival"))
        self.assertEqual(converted["events"][0]["fields"]["when"]["value"], ["10:00"])
        self.assertNotIn("when", converted["events"][1]["fields"])

    def test_explicitly_misassigned_arrival_time_is_removed_from_breakfast(self):
        message = "I got home at 10:00 and had breakfast."
        proposal = raw(message, ref="new1", label="got home", when="10:00", where="home")
        proposal["events"].append(raw(message, ref="new2", label="breakfast", when="10:00", where="home")["events"][0])
        converted = self.interpreter.convert(proposal, message, DayMemory("arrival"))
        self.assertEqual(converted["events"][0]["fields"]["when"]["value"], ["10:00"])
        self.assertNotIn("when", converted["events"][1]["fields"])

    def test_activity_scope_keeps_coordinated_companions_and_time(self):
        message = "I had breakfast with Ines and Ana at 09:00."
        proposal = self.interpreter.convert(raw(message, ref="new1", label="breakfast",
            when="09:00", with_whom="Ines and Ana"), message, DayMemory("names"))
        self.assertEqual(proposal["events"][0]["fields"]["with_whom"]["value"], ["Ines", "Ana"])
        self.assertEqual(proposal["events"][0]["fields"]["when"]["value"], ["09:00"])

    def test_repairs_missing_ordered_activity_without_losing_valid_details(self):
        text = "I had breakfast with Ines, then went to Uni at 13:00."
        first = raw("I had breakfast with Ines", ref="new1", label="breakfast", who="with Ines", with_whom="Ines")
        first["after"] = [{"ref": "new2", "earlier_ref": "new1", "evidence": "then went to Uni at 13:00"}]
        repaired = copy.deepcopy(first)
        repaired["events"].extend(raw("then went to Uni at 13:00", ref="new2", label="university",
                                      where="Uni", when="13:00")["events"])
        interpreter = DialogueInterpreter(ScriptedModel([first, repaired]))
        proposal = interpreter.propose(text, DayMemory("test"))
        breakfast, university = proposal["events"]
        self.assertEqual(breakfast["fields"]["who"]["value"], ["I"])
        self.assertEqual(breakfast["fields"]["with_whom"]["value"], ["Ines"])
        self.assertEqual(university["fields"]["when"]["value"], ["13:00"])
        self.assertEqual(interpreter.relations, first["after"])

    def test_explicit_home_location_is_retained_when_model_omits_place_field(self):
        for verb in ("got", "arrived", "returned", "stayed"):
            message = "I " + verb + " home at 10:00."
            proposal = self.interpreter.convert(raw(message, ref="new1", label="arrival at home", when="10:00", where="10:00"),
                                               message, DayMemory("home"))
            self.assertEqual(proposal["events"][0]["fields"]["where"]["value"], ["home"])

    def test_ambiguous_person_can_be_clarified_without_losing_original_message(self):
        with tempfile.TemporaryDirectory() as output:
            agent = DayDialogue(ScriptedModel([raw("with her", with_whom="her")]), output)
            agent.memories["test"] = copy.deepcopy(self.memory)
            control = {"started": True, "period": 0, "asked": {}, "finished": False}
            agent.memories["test"].state["dialogue"]["controller"] = control
            agent.memories["test"].state["coreference_chains"] = [
                {"entity_id": "p1", "name": "Ines", "kind": "person", "mentions": []},
                {"entity_id": "p2", "name": "Fran", "kind": "person", "mentions": []}]
            answer = agent.respond("test", "with her")
            self.assertIn("Who", answer)
            self.assertEqual(agent.memory("test").state["events"]["event1"]["with_whom"], [])
            agent.respond("test", "I mean Ines")
            restored = DayDialogue(None, output).memory("test")
            self.assertEqual(restored.state["events"]["event1"]["with_whom"], ["Ines"])
            utterances = [t["utterance"] for t in restored.state["turns"]]
            self.assertEqual(utterances.count("with her"), 1)
            self.assertIn("I mean Ines", utterances)

    def test_short_approximate_duration_retains_qualifier_in_saved_summary(self):
        with tempfile.TemporaryDirectory() as output:
            agent = DayDialogue(None, output)
            agent.memories["test"] = copy.deepcopy(self.memory)
            agent.memories["test"].state["dialogue"]["controller"] = {
                "started": True, "period": 0, "asked": {}, "finished": False}
            agent.respond("test", "About 30 minutes")
            restored = DayDialogue(None, output).memory("test")
            self.assertIn("About 30 minutes", DayMemoryPreview.summary(restored))
            self.assertTrue(restored.export_day()["event1"]["field_qualifiers"]["how_long"]["approximate"])

    def test_save_failure_blocks_later_updates(self):
        with tempfile.TemporaryDirectory() as output:
            agent = DayDialogue(None, output)
            with patch.object(DayMemory, "save", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    agent.start("test")
            with self.assertRaises(OSError):
                agent.respond("test", "30 minutes")

    def test_empty_long_and_social_inputs_are_safe(self):
        with tempfile.TemporaryDirectory() as output:
            agent = DayDialogue(None, output)
            agent.respond("test", "")
            agent.respond("test", "x" * 4001)
            self.assertFalse(agent.memories)

    def test_order_cue_is_not_saved_as_clock_time(self):
        proposal = self.interpreter.convert(raw("Then I studied", when="Then"), "Then I studied", self.memory)
        self.assertNotIn("when", proposal["events"][0]["fields"])

    def test_multiple_companions_remain_distinct_for_later_references(self):
        proposal = self.interpreter.convert(raw("with Ines and Fran", with_whom="Ines and Fran"),
                                            "with Ines and Fran", self.memory)
        self.assertEqual(proposal["events"][0]["fields"]["with_whom"]["value"], ["Ines", "Fran"])


if __name__ == "__main__":
    unittest.main()
