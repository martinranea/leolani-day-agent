"""Controller behaviour without a running LLM or event bus."""
import tempfile
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_dialogue import DayDialogue


class NoModel:
    def extract_json(self, *args):
        raise AssertionError("Unexpected model call")


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.agent = DayDialogue(NoModel(), self.folder.name)
        self.agent.start("test")

    def seed_breakfast(self):
        memory = self.agent.memory("test")
        source = memory.add_turn("I had breakfast at home.")
        ref = memory.add_event("meal", "breakfast", source)
        memory.set_field(ref, "where", ["home"], source)
        question, goal = self.agent._next(memory, [ref])
        self.agent._answer("test", memory, question, goal)

    def test_short_answer_updates_same_event_then_alone(self):
        self.seed_breakfast()
        answer = self.agent.respond("test", "Around nine.")
        self.assertIn("on your own", answer)
        memory = self.agent.memory("test")
        self.assertEqual(memory.state["events"]["event1"]["when"], ["Around nine"])
        self.agent.respond("test", "On my own.")
        memory = self.agent.memory("test")
        self.assertEqual(len(memory.state["events"]), 1)
        self.assertEqual(memory.state["field_states"]["event1"]["with_whom"]["status"], "explicit_none")
        self.assertEqual(memory.state["dialogue"]["pending_question"]["kind"], "broad")

    def test_unknown_not_reasked_and_resume_keeps_question(self):
        self.seed_breakfast()
        self.agent.respond("test", "I don't remember.")
        restored = DayDialogue(NoModel(), self.folder.name)
        memory = restored.memory("test")
        self.assertEqual(memory.state["field_states"]["event1"]["when"]["status"], "unknown_after_asking")
        self.assertEqual(memory.state["dialogue"]["pending_question"]["field"], "with_whom")

    def test_rejected_message_keeps_facts_and_other_session_is_empty(self):
        self.seed_breakfast()
        self.agent.respond("test", "Something unclear")
        self.assertEqual(self.agent.memory("test").state["events"]["event1"]["when"], [])
        self.assertFalse(self.agent.memory("other").state["events"])

    def test_next_moves_period_finish_retains_memory(self):
        self.seed_breakfast()
        answer = self.agent.respond("test", "/next")
        self.assertIn("lunchtime", answer)
        answer = self.agent.respond("test", "/finish")
        self.assertIn("breakfast", answer)
        self.assertTrue(self.agent.memory("test").state["dialogue"]["controller"]["finished"])

    def test_thanks_is_not_a_companion_and_natural_next_accepts_punctuation(self):
        self.seed_breakfast()
        self.agent.respond("test", "Around nine.")
        self.agent.respond("test", "Thanks!")
        memory = self.agent.memory("test")
        self.assertEqual(memory.state["events"]["event1"]["with_whom"], [])
        self.assertEqual(memory.state["dialogue"]["pending_question"]["field"], "with_whom")
        self.assertIn("lunchtime", self.agent.respond("test", "That's all."))

    def test_successful_extraction_records_question_and_auto_saves(self):
        self.agent.extractor.propose = lambda text, memory: {"events": [{
            "ref": "new1", "event_type": "meal", "event_label": "breakfast",
            "evidence": text, "fields": {"where": {"value": ["home"],
            "status": "known", "correction": False, "evidence": "home"}}}], "after": []}
        self.agent.respond("test", "I had breakfast at home.")
        restored = DayDialogue(NoModel(), self.folder.name).memory("test")
        self.assertEqual(restored.state["events"]["event1"]["agent_turn"][0]["turn_id"], 1)
        turns = restored.state["turns"]
        self.assertEqual([t["speaker"] for t in turns], ["agent", "user", "agent"])

    def test_companion_sentence_and_repetition_feedback_do_not_create_events(self):
        self.seed_breakfast()
        self.agent.respond("test", "Around nine.")
        answer = self.agent.respond("test", "I was with Ines, my gierlfriend!")
        memory = self.agent.memory("test")
        self.assertEqual(memory.state["events"]["event1"]["with_whom"], ["Ines"])
        self.assertNotIn("what time", answer)
        self.agent.respond("test", "I already said that before")
        self.assertEqual(len(self.agent.memory("test").state["events"]), 1)
        self.assertEqual(self.agent.memory("test").state["events"]["event1"]["when"], ["Around nine"])

    def test_bad_contextual_fragment_does_not_save_model_invented_event(self):
        self.seed_breakfast()
        self.agent.respond("test", "Around nine.")
        self.agent.extractor.propose = lambda text, memory: {"events": [{
            "ref": "new1", "event_type": "social", "event_label": "with",
            "evidence": text, "fields": {}}], "after": []}
        self.agent.respond("test", "I was with someone I can't identify")
        self.assertEqual(len(self.agent.memory("test").state["events"]), 1)

    def test_social_answers_never_call_extractor_or_create_activities(self):
        phrases = ("My morning has been great!", "I'm good, thanks!", "Good, and you?",
                   "My day was terrible.", "I'm tired.", "It was okay.", "Great!", "Hi!")
        for index, text in enumerate(phrases):
            with self.subTest(text=text):
                session = f"social-{index}"
                self.agent.start(session)
                answer = self.agent.respond(session, text)
                memory = self.agent.memory(session)
                self.assertEqual(memory.state["events"], {})
                self.assertNotIn("what time", answer.lower())
                self.assertEqual(memory.state["dialogue"]["pending_question"]["kind"], "broad")
                self.assertEqual(memory.state["turns"][-2]["utterance"], text)

    def test_mixed_social_and_activity_message_keeps_activity(self):
        self.agent.extractor.propose = lambda text, memory: {"events": [{
            "ref": "new1", "event_type": "meal", "event_label": "breakfast",
            "evidence": "I had breakfast", "fields": {}}], "after": []}
        self.agent.respond("test", "Great! I had breakfast.")
        self.assertEqual(len(self.agent.memory("test").state["events"]), 1)
        self.assertEqual(self.agent.memory("test").state["events"]["event1"]["event_label"], "breakfast")

    def test_social_reply_during_followup_preserves_pending_activity(self):
        self.seed_breakfast()
        self.agent.respond("test", "I'm good, thanks!")
        memory = self.agent.memory("test")
        self.assertEqual(len(memory.state["events"]), 1)
        self.assertEqual(memory.state["dialogue"]["pending_question"]["event_id"], "event1")
        self.assertEqual(memory.state["events"]["event1"]["when"], [])

    def test_named_time_answer_does_not_change_activity_details(self):
        memory = self.agent.memory("test")
        turn = memory.add_turn("I went to Uni")
        ref = memory.add_event("education", "Uni", turn)
        memory.set_field(ref, "what", ["went to Uni"], turn)
        question, goal = self.agent._next(memory, [ref])
        self.agent._answer("test", memory, question, goal)
        self.agent.respond("test", "Uni was at 13")
        event = self.agent.memory("test").state["events"][ref]
        self.assertEqual(event["when"], ["at 13"])
        self.assertEqual(event["what"], ["went to Uni"])

    def test_generated_wording_keeps_goal_and_cannot_write_memory(self):
        self.seed_breakfast()
        self.agent.llm.phrase_dialogue = lambda context: {
            "acknowledgement": "", "question": "Did you share breakfast with anyone?"}
        answer = self.agent.respond("test", "around 11")
        self.assertEqual(answer, "Did you share breakfast with anyone?")
        self.assertEqual(self.agent.memory("test").state["events"]["event1"]["with_whom"], [])
        self.agent.llm.phrase_dialogue = lambda context: {
            "acknowledgement": "You were with Ana.", "question": "What is your favourite colour?"}
        # Wrong goal must fall back rather than invent a new question.
        memory = self.agent.memory("test")
        question, goal = self.agent._next(memory, ["event1"])
        answer = self.agent._wording(memory, "Hello", question, goal)
        self.assertEqual(answer, question)

    def test_planner_can_explore_experience_instead_of_next_missing_field(self):
        self.seed_breakfast()
        self.agent.llm.plan_dialogue = lambda context: {
            "choice": "explore:event1", "question": "What did you eat for breakfast?"}
        memory = self.agent.memory("test")
        question, goal = self.agent._next(memory, ["event1"])
        self.assertEqual(goal["field"], "what")
        self.assertEqual(question, "What did you eat for breakfast?")
        self.assertTrue(goal["planned"])
        self.assertEqual(memory.state["events"]["event1"]["what"], [])

    def test_at_uni_is_place_not_companion_and_move_on_advances(self):
        self.seed_breakfast()
        memory = self.agent.memory("test")
        self.agent._answer("test", memory, "Where did breakfast take place?",
                           {"kind": "field", "event_id": "event1", "field": "where"})
        # Use the same place value as the existing fact so this is not a correction.
        memory.state["events"]["event1"]["where"] = []
        memory.state["field_states"]["event1"]["where"]["status"] = "not_asked"
        self.agent.memories["test"] = memory
        self.agent.respond("test", "At Uni")
        self.assertEqual(self.agent.memory("test").state["events"]["event1"]["where"], ["Uni"])
        self.assertEqual(self.agent.memory("test").state["events"]["event1"]["with_whom"], [])
        self.assertIn("lunchtime", self.agent.respond("test", "move on"))

    def test_recovery_keeps_canonical_question_without_growing_prefixes(self):
        self.seed_breakfast()
        self.agent.respond("test", "Thanks")
        self.agent.respond("test", "Thanks")
        pending = self.agent.memory("test").state["dialogue"]["pending_question"]
        self.assertNotIn("You're welcome", pending["text"])
        self.assertEqual(pending["text"].count("?"), 1)

    def test_plain_dont_remember_is_unknown_not_an_event(self):
        self.seed_breakfast()
        self.agent.respond("test", "I dont remember")
        memory = self.agent.memory("test")
        self.assertEqual(memory.state["field_states"]["event1"]["when"]["status"], "unknown_after_asking")
        self.assertEqual(len(memory.state["events"]), 1)

    def test_busy_social_reply_is_acknowledged_without_memory_jargon(self):
        answer = self.agent.respond("test", "It has been a bit busy to be honest.")
        self.assertIn("What kept you busy?", answer)
        self.assertNotIn("activity", answer)
        self.assertFalse(self.agent.memory("test").state["events"])

    def test_empty_extraction_continues_conversation_without_storage_message(self):
        self.agent.extractor.propose = lambda text, memory: {"events": [], "after": []}
        answer = self.agent.respond("test", "Lots going on lately")
        self.assertNotIn("haven't added", answer)
        self.assertNotIn("/next", answer)

    def test_unlisted_social_message_uses_semantic_intent_and_model_response(self):
        message = "Today has felt like a whirlwind."
        seen = {}
        self.agent.extractor.propose = lambda text, memory: (
            setattr(self.agent.extractor, "intent", "social") or {"events": [], "after": []})
        def planner(context):
            seen.update(context)
            return {"choice": "broad", "question": "Sounds hectic. What has been going on?"}
        self.agent.llm.plan_dialogue = planner
        answer = self.agent.respond("test", message)
        self.assertEqual(answer, "Sounds hectic. What has been going on?")
        self.assertEqual(seen["turn_intent"], "social")
        self.assertEqual(seen["recent_turns"][-1]["utterance"], message)
        self.assertEqual(seen["options"], ["broad"])
        self.assertFalse(self.agent.memory("test").state["events"])

    def test_unfamiliar_capitalised_feeling_is_not_assumed_to_be_a_name(self):
        self.agent.extractor.propose = lambda text, memory: (
            setattr(self.agent.extractor, "intent", "social") or {"events": [], "after": []})
        self.agent.respond("test", "I'm Overwhelmed")
        self.assertFalse(self.agent.memory("test").state["coreference_chains"])


if __name__ == "__main__":
    unittest.main()
