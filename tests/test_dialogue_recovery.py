"""End-to-end controller contracts with deterministic model responses."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_dialogue import DayDialogue
from cltl.llm.dialogue_interpreter import FIELDS


class Model:
    def __init__(self):
        self.raw = None
        self.contexts = []
        self.plan = {"choice": "broad", "question": "What happened next?"}

    def extract_json(self, *args):
        return copy.deepcopy(self.raw)

    def plan_dialogue(self, context):
        self.contexts.append(context)
        return self.plan


def activity(ref, label, evidence, **fields):
    return {"ref": ref, "event_type": "activity" if label else "", "event_label": label,
            "evidence": evidence, "correction": False,
            "fields": {field: fields.get(field, "") for field in FIELDS}}


class RecoveryTests(unittest.TestCase):
    def open_gap(self):
        memory = self.agent.memory("recovery")
        for label, when, duration in (("woke up", "10:00", None), ("breakfast", "10:15", 5),
                                      ("lunch", "10:30", None)):
            turn = memory.add_turn(f"{label} at {when}")
            ref = memory.add_event("activity", label, turn)
            memory.set_field(ref, "when", [when], turn)
            if duration is not None:
                memory.set_field(ref, "how_long", duration, turn)
            memory.state["periods"]["morning"]["event_ids"].append(ref)
        question, goal = self.agent._morning_question(memory)
        self.agent._answer("recovery", memory, question, goal)

    def test_activity_answer_inherits_the_asked_gap_after_reload(self):
        self.open_gap()
        self.agent = DayDialogue(self.model, self.folder.name)
        message = "I read a book."
        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "reading", message, what="read a book")], "after": []}
        reply = self.agent.respond("recovery", message)
        self.assertIn("between finishing breakfast and lunch (10:20–10:30)", reply)
        saved = self.agent.memory("recovery").state
        event = saved["events"]["event4"]
        self.assertEqual(event["when"], ["10:00"])
        self.assertEqual(event["how_long"], 15)
        provenance = event["field_qualifiers"]["how_long"]
        self.assertEqual(provenance["basis"], "question_window")
        self.assertIn("between waking up and breakfast (10:00–10:15)",
                      saved["turns"][provenance["question_turn"] - 1]["utterance"])
        self.assertEqual(saved["turns"][provenance["source_turn"] - 1]["utterance"], message)

    def test_several_gap_activities_do_not_each_inherit_the_full_window(self):
        self.open_gap()
        message = "I showered, then read a book."
        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "shower", "I showered"), activity("new2", "reading", "read a book")], "after": []}
        self.agent.respond("recovery", message)
        saved = self.agent.memory("recovery").state["events"]
        for ref in ("event4", "event5"):
            self.assertEqual(saved[ref]["when"], [])
            self.assertIsNone(saved[ref]["how_long"])

    def test_idle_closes_gap_but_unknown_stays_open(self):
        self.open_gap()
        reply = self.agent.respond("recovery", "I didn't do anything.")
        self.assertIn("finishing breakfast and lunch", reply)
        timeline = self.agent.respond("recovery", "/timeline")
        self.assertIn("10:00–10:15  no activity reported (confirmed)", timeline)
        self.assertIn("10:20–10:30  not accounted for yet", timeline)
        reply = self.agent.respond("recovery", "I don't remember.")
        self.assertIn("move on to lunch", reply)
        self.assertIn("10:20–10:30  not accounted for yet", self.agent.respond("recovery", "/timeline"))
        self.assertEqual(len(self.agent.memory("recovery").state["events"]), 3)
        reply = self.agent.respond("recovery", "Move on to lunch.")
        self.assertIn("Who did you have lunch with", reply)

    def test_old_stored_clock_range_still_counts_as_covered_time(self):
        self.open_gap()
        memory = self.agent.memory("recovery")
        turn = memory.add_turn("I showered from 10:00 to 10:15.")
        ref = memory.add_event("activity", "shower", turn)
        memory.set_field(ref, "when", ["from 10:00 to 10:15"], turn)
        memory.state["periods"]["morning"]["event_ids"].append(ref)
        reply, _ = self.agent._morning_question(memory)
        self.assertIn("10:20–10:30", reply)
        self.assertIn("10:00–10:15  shower", self.agent.respond("recovery", "/timeline"))

    def test_preparation_fills_gap_separately_and_lunch_company_is_requested(self):
        self.open_gap()
        self.agent.respond("recovery", "Nothing.")
        message = "I got ready for lunch."
        self.model.raw = {"intent": "facts", "events": [
            activity("event3", "", message, what="got ready for lunch")], "after": []}
        reply = self.agent.respond("recovery", message)
        self.assertIn("Who did you have lunch with", reply)
        events = self.agent.memory("recovery").state["events"]
        self.assertEqual(events["event4"]["when"], ["10:20"])
        self.assertEqual(events["event4"]["how_long"], 10)
        self.assertEqual(events["event3"]["what"], [])
        self.agent.respond("recovery", "With Ines.")
        self.assertEqual(self.agent.memory("recovery").state["events"]["event3"]["with_whom"], ["Ines"])

    def test_plain_time_range_answers_a_pending_time_question_without_extraction(self):
        memory = self.seed()
        self.agent._answer("recovery", memory, "What time did breakfast start?",
                           {"kind": "field", "event_id": "event1", "field": "when", "purpose": "timeline_review"})
        self.agent.respond("recovery", "from 10:00 to 10:15")
        event = self.agent.memory("recovery").state["events"]["event1"]
        self.assertEqual(event["when"], ["10:00"])
        self.assertEqual(event["how_long"], 15)
        self.assertEqual(event["who"], [])

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.model = Model()
        self.agent = DayDialogue(self.model, self.folder.name)
        self.agent.start("recovery")

    def seed(self):
        memory = self.agent.memory("recovery")
        turn = memory.add_turn("I had breakfast, then went for a walk.")
        a = memory.add_event("meal", "breakfast", turn)
        b = memory.add_event("activity", "walk", turn)
        memory.mark_period("morning", "in_progress", [a, b])
        return memory

    def test_unclear_duration_preserves_activities_and_resumes_named_clarification(self):
        text = "I walked in the park for 2 or 3h. Then I had lunch with Ana."
        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "walk", "I walked in the park for 2 or 3h", where="park", how_long="2 or 3h"),
            activity("new2", "lunch", "I had lunch with Ana", with_whom="Ana")], "after": []}
        answer = self.agent.respond("recovery", text)
        self.assertIn("walk", answer)
        memory = self.agent.memory("recovery")
        self.assertEqual(len(memory.state["events"]), 2)
        self.assertEqual(memory.state["events"]["event1"]["where"], ["park"])
        self.assertIsNone(memory.state["events"]["event1"]["how_long"])
        self.assertEqual(memory.state["events"]["event2"]["with_whom"], ["Ana"])
        self.agent = DayDialogue(self.model, self.folder.name)
        before = copy.deepcopy(self.agent.memory("recovery").state["events"])
        answer = self.agent.respond("recovery", "The duration of what?")
        self.assertIn("walk", answer)
        self.assertEqual(self.agent.memory("recovery").state["events"], before)
        self.agent.respond("recovery", "About 2h")
        event = self.agent.memory("recovery").state["events"]["event1"]
        self.assertEqual(event["how_long"], 120)
        self.assertTrue(event["field_qualifiers"]["how_long"]["approximate"])

    def test_semantic_question_explains_target_without_writing_activity(self):
        memory = self.seed()
        self.agent._answer("recovery", memory, "How long did the walk last?",
                           {"kind": "field", "event_id": "event2", "field": "how_long"})
        before = copy.deepcopy(memory.state["events"])
        self.model.raw = {"intent": "clarify", "events": [], "after": []}
        answer = self.agent.respond("recovery", "Sorry, which bit are you referring to?")
        self.assertIn("walk", answer)
        self.assertEqual(self.agent.memory("recovery").state["events"], before)

    def test_conflicts_keep_clear_details_and_resume_in_order_after_reload(self):
        memory = self.seed()
        memory.set_field("event1", "when", ["nine"], 2)
        memory.set_field("event1", "how_long", 20, 2)
        text = "Breakfast was at ten with Ana and lasted 30 minutes."
        self.model.raw = {"intent": "facts", "events": [
            activity("event1", "", text, when="ten", with_whom="Ana", how_long="30 minutes")], "after": []}
        reply = self.agent.respond("recovery", text)
        self.assertIn("ten", reply)
        folder = self.agent.folder("recovery")
        export = json.loads((folder / "reconstructed_day.json").read_text(encoding="utf-8"))
        self.assertEqual(export["event1"]["when"], ["nine"])
        self.assertEqual(export["event1"]["how_long"], 20)
        self.assertEqual(export["event1"]["with_whom"], ["Ana"])

        self.agent = DayDialogue(self.model, self.folder.name)
        self.assertNotIn("?", self.agent.respond("recovery", "Why are you asking?"))
        reply = self.agent.respond("recovery", "No")
        self.assertIn("30 minutes", reply)
        reply = self.agent.respond("recovery", "About 25 minutes")
        self.assertIn("about 25 minutes", reply)
        self.assertEqual(reply.count("?"), 1)
        restored = DayDialogue(self.model, self.folder.name).memory("recovery")
        issues = restored.state["dialogue"]["field_clarifications"]
        self.assertEqual([item["status"] for item in issues], ["rejected", "accepted"])
        event = restored.state["events"]["event1"]
        self.assertEqual(event["when"], ["nine"])
        self.assertEqual(event["how_long"], 25)
        self.assertTrue(event["field_qualifiers"]["how_long"]["approximate"])
        change = restored.state["changes"][-1]
        self.assertEqual(change["source_turn"], issues[-1]["resolution_turn"])
        self.assertEqual(change["evidence"], "About 25 minutes")

        self.agent.respond("recovery", "Breakfast took 40 minutes.")
        self.agent.respond("recovery", "I'd rather not say.")
        restored = DayDialogue(self.model, self.folder.name).memory("recovery")
        self.assertEqual(restored.state["events"]["event1"]["how_long"], 25)
        self.assertEqual(restored.state["dialogue"]["field_clarifications"][-1]["status"], "unresolved")

    def test_missing_relation_endpoint_does_not_discard_valid_activity(self):
        text = "I had breakfast with Ana, then went to university."
        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "breakfast", "I had breakfast with Ana", with_whom="Ana")],
            "after": [{"ref": "new2", "earlier_ref": "new1", "evidence": "then went to university"}]}
        self.agent.respond("recovery", text)
        memory = self.agent.memory("recovery").state
        self.assertEqual(memory["events"]["event1"]["with_whom"], ["Ana"])
        self.assertEqual(memory["temporal_relations"], [])
        self.assertFalse(memory["dialogue"].get("diagnostics"))

    def test_incorrect_move_on_intent_does_not_advance_the_conversation(self):
        self.model.raw = {"intent": "move_on", "events": [], "after": []}
        self.agent.respond("recovery", "I'm feeling all over the place today.")
        self.assertEqual(self.agent.memory("recovery").state["dialogue"]["controller"]["period"], 0)
        self.agent.respond("recovery", "Nothing else, can we move on?")
        self.assertEqual(self.agent.memory("recovery").state["dialogue"]["controller"]["period"], 1)

    def test_comment_without_a_question_still_gives_the_user_a_next_turn(self):
        self.model.plan = {"choice": "broad", "question": "Breakfast at home sounds like a quiet start."}
        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "breakfast", "I had a quiet breakfast at home", where="home")], "after": []}
        answer = self.agent.respond("recovery", "I had a quiet breakfast at home.")
        self.assertEqual(answer.count("?"), 1)
        self.assertEqual(self.agent.memory("recovery").state["events"]["event1"]["where"], ["home"])
        self.assertNotEqual(self.agent.memory("recovery").state["dialogue"]["pending_question"]["kind"], "reflection")

    def test_one_reaction_then_useful_followup_then_move_on(self):
        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "cooking", "I started cooking")], "after": []}
        self.model.plan = {"choice": "explore:event1", "acknowledgement": "Nice.",
                           "question": "What did you cook while you were cooking?"}
        reply = self.agent.respond("recovery", "I started cooking")
        self.assertTrue(reply.startswith("Nice."))

        self.agent = DayDialogue(self.model, self.folder.name)
        self.model.raw = {"intent": "facts", "events": [
            activity("event1", "", "I cooked carbonara", what="cooked carbonara")], "after": []}
        self.model.plan = {"choice": "field:event1:when", "acknowledgement": "That sounds fantastic!",
                           "question": "What time did you start cooking?"}
        reply = self.agent.respond("recovery", "I cooked carbonara")
        self.assertEqual(reply, "What time did you start cooking?")
        self.assertFalse(self.model.contexts[-1]["allow_acknowledgement"])

        num_calls = len(self.model.contexts)
        reply = self.agent.respond("recovery", "Around one")
        self.assertEqual(reply, "What happened next?")
        self.assertEqual(len(self.model.contexts), num_calls)
        event = self.agent.memory("recovery").state["events"]["event1"]
        self.assertEqual(event["what"], ["cooked carbonara"])
        self.assertEqual(event["when"], ["Around one"])

    def test_cooking_answer_and_social_agreement_do_not_create_duplicate_events(self):
        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "started cooking", "I started cooking")], "after": []}
        self.model.plan = {"choice": "explore:event1", "question": "What did you start cooking?"}
        self.agent.respond("recovery", "I started cooking")

        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "cooked pasta carbonara", "I cooked some pasta carbonara.",
                     what="cooked some pasta carbonara")], "after": []}
        self.model.plan = {"choice": "broad", "question": "What happened next?"}
        self.agent.respond("recovery", "I cooked some pasta carbonara.")
        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "cooked pasta carbonara", "Yes, a lot!", what="Yes, a lot!")], "after": []}
        answer = self.agent.respond("recovery", "Yes, a lot!")
        self.assertEqual(answer.count("?"), 1)
        events = DayDialogue(self.model, self.folder.name).memory("recovery").state["events"]
        self.assertEqual(list(events), ["event1"])
        self.assertIn("cooked some pasta carbonara", events["event1"]["what"])

    def test_explicit_sequence_reviews_breakfast_then_gym_and_checks_morning_gaps(self):
        self.assertEqual(self.agent.respond("recovery", "Hi, I woke up at 10:00"),
                         "What did you do after waking up?")
        self.assertFalse(self.model.contexts)
        story = "I had breakfast with Ines and then went to the gym."
        self.model.raw = {"intent": "facts", "events": [
            activity("new2", "gym", "went to the gym", what="went to the gym"),
            activity("new1", "breakfast", "had breakfast with Ines", with_whom="Ines")],
            "after": [{"ref": "new1", "earlier_ref": "new2", "evidence": "then"}]}
        reply = self.agent.respond("recovery", story)
        self.assertEqual(reply, "What time did breakfast start?")
        self.agent = DayDialogue(self.model, self.folder.name)
        reply = self.agent.respond("recovery", "At 10:15, for 20 minutes.")
        self.assertEqual(reply, "What time did you get to the gym?")
        reply = self.agent.respond("recovery", "11:00")
        self.assertEqual(reply, "How long did it last?")
        reply = self.agent.respond("recovery", "One hour")
        self.assertEqual(reply, "What did you do after the gym?")

        lunch = "I had lunch at 12:30."
        self.model.raw = {"intent": "facts", "events": [
            activity("new1", "lunch", lunch, when="12:30")], "after": []}
        reply = self.agent.respond("recovery", lunch)
        self.assertIn("between waking up and breakfast (10:00–10:15)", reply)
        timeline = self.agent.respond("recovery", "/timeline")
        self.assertIn("10:15–10:35  breakfast", timeline)
        self.assertIn("11:00–12:00  the gym", timeline)
        self.assertIn("12:00–12:30  not accounted for yet", timeline)
        saved = self.agent.memory("recovery").state
        link = saved["temporal_relations"][0]
        self.assertEqual(saved["events"][link["event_id"]]["event_label"], "gym")
        self.assertEqual(saved["events"][link["other_event_id"]]["event_label"], "breakfast")
        self.assertFalse(saved["events"][link["event_id"]]["with_whom"])
        memory = self.agent.memory("recovery")
        for label, when, length in (("got ready", "10:00", 15), ("walked to the gym", "10:35", 25),
                                    ("went home", "12:00", 30)):
            turn = memory.add_turn(f"I {label} at {when} for {length} minutes.")
            ref = memory.add_event("activity", label, turn)
            memory.set_field(ref, "when", [when], turn)
            memory.set_field(ref, "how_long", length, turn)
            memory.state["periods"]["morning"]["event_ids"].append(ref)
        reply, goal = self.agent._next(memory, [ref])
        self.assertIn("10:15–10:35  breakfast", reply)
        self.assertIn("Who did you have lunch with, if anyone?", reply)
        self.assertEqual(goal["field"], "with_whom")
        self.assertEqual(goal["period"], "midday")

    def test_back_to_back_detail_questions_are_excluded_even_for_another_event(self):
        memory = self.seed()
        self.agent._answer("recovery", memory, "When was breakfast?",
                           {"kind": "field", "event_id": "event1", "field": "when"})
        self.agent.respond("recovery", "Around nine")
        self.assertFalse(any(option.startswith("field:") for option in self.model.contexts[-1]["options"]))

    def test_wrong_question_field_is_not_used_to_interpret_next_answer(self):
        memory = self.seed()
        self.model.plan = {"choice": "field:event1:when", "question": "Who was with you for breakfast?"}
        answer, goal = self.agent._next(memory, ["event1"])
        self.assertNotEqual(answer, self.model.plan["question"])
        self.assertEqual(goal["field"], "when")

    def test_acknowledgement_does_not_hide_wrong_followup_target(self):
        memory = self.seed()
        self.model.plan = {"choice": "field:event1:when", "acknowledgement": "Breakfast came first.",
                           "question": "When was the walk?"}
        answer, goal = self.agent._next(memory, ["event1"])
        self.assertIn("breakfast", answer)
        self.assertNotIn("When was the walk", answer)

    def test_broad_plan_cannot_repeat_a_known_fact_as_a_detail_question(self):
        memory = self.seed()
        memory.set_field("event1", "where", ["home"], 2)
        self.model.plan = {"choice": "broad", "question": "Where did you have breakfast?"}
        answer, _ = self.agent._next(memory, ["event1"])
        self.assertNotIn("Where did you have breakfast", answer)

    def test_rewording_does_not_repeat_question_in_acknowledgement(self):
        memory = self.seed()
        question = "What did you do after breakfast?"
        self.model.phrase_dialogue = lambda context: {
            "acknowledgement": "Sounds good. " + question, "question": question}
        answer = self.agent._wording(memory, "I had breakfast.", question, {"kind": "broad"})
        self.assertEqual(answer, question)

    def test_planner_does_not_repeat_same_question_with_new_acknowledgement(self):
        self.model.raw = {"intent": "social", "events": [], "after": []}
        question = "What kept you busy this morning?"
        self.model.plan = {"choice": "broad", "question": question}
        self.assertIn(question, self.agent.respond("recovery", "It's been a blur."))
        self.model.plan["acknowledgement"] = "That sounds exhausting."
        self.assertNotIn(question, self.agent.respond("recovery", "I'm all over the place today."))

    def test_social_reply_does_not_restart_the_mood_checkin(self):
        self.model.raw = {"intent": "social", "events": [], "after": []}
        question = "How's your day going so far?"
        self.model.plan = {"choice": "broad", "question": question}
        self.assertNotIn(question, self.agent.respond("recovery", "It's been a blur."))

    def test_correction_is_acknowledged_without_another_detail_question(self):
        memory = self.seed()
        turn = self.agent._turn(memory, "Actually, breakfast was at ten.", "user")
        memory.set_field("event1", "when", ["ten"], turn, correction=True)
        self.model.plan = {"choice": "reflect", "acknowledgement": "Breakfast was at ten, then.", "question": ""}
        answer, goal = self.agent._next(memory, ["event1"])
        self.assertFalse(self.model.contexts)
        self.assertIn("ten", answer)
        self.assertEqual(answer.count("?"), 1)
        self.assertEqual(goal["kind"], "broad")

    def test_complete_reply_in_acknowledgement_keeps_its_valid_question(self):
        memory = self.seed()
        self.model.plan = {"choice": "explore:event2", "acknowledgement": "You got out for a walk. How was the walk?", "question": ""}
        answer, goal = self.agent._next(memory, ["event2"])
        self.assertEqual(answer, self.model.plan["acknowledgement"])
        self.assertEqual(goal["event_id"], "event2")
        self.assertEqual(goal["field"], "what")

    def test_stray_question_in_reaction_does_not_discard_contextual_reply(self):
        memory = self.seed()
        self.model.plan = {"choice": "broad", "acknowledgement": "Breakfast with Ines sounds nice! How was the flight?",
                           "question": "What did you do after breakfast?"}
        answer, goal = self.agent._next(memory, ["event1"])
        self.assertEqual(answer, "Breakfast with Ines sounds nice! What did you do after breakfast?")
        self.assertEqual(goal["kind"], "broad")

    def test_first_activity_question_is_kept_even_if_model_calls_it_broad(self):
        memory = self.seed()
        self.model.plan = {"choice": "broad", "question": "How was breakfast?"}
        reply, goal = self.agent._next(memory, ["event1"])
        self.assertEqual(reply, "How was breakfast?")
        self.assertEqual(goal["event_id"], "event1")
        self.agent._answer("recovery", memory, reply, goal)
        reply, _ = self.agent._next(memory, ["event1"])
        self.assertEqual(reply, "What did you do after breakfast?")


if __name__ == "__main__":
    unittest.main()
