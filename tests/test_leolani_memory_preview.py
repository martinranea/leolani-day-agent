"""Service integration checks (text, photos, voice); no broker, Docker or LLM calls."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.service import LLMService


class PauseAfterEachPiece:
    """threading.Timer for speech heard with a pause after every piece: answered at once."""
    def __init__(self, seconds, function, args=()):
        self.function, self.args = function, args

    def start(self):
        self.function(*self.args)

    def cancel(self):
        pass


class NoPauseYet(PauseAfterEachPiece):
    """threading.Timer for pieces heard without a pause: nothing answered until the test calls pause()."""
    waiting = []

    def start(self):
        NoPauseYet.waiting.append(self)

    def cancel(self):
        NoPauseYet.waiting.remove(self)

    @classmethod
    def pause(cls):
        for timer in list(cls.waiting):
            cls.waiting.remove(timer)
            timer.function(*timer.args)


class ServiceTests(unittest.TestCase):
    def test_service_routes_to_preview_and_publishes_one_reply(self):
        bus, llm, preview = Mock(), Mock(), Mock()
        preview.respond.return_value = "[Memory preview] response"
        service = LLMService("text-in", "text-out", None, llm, bus, None, preview=preview)
        event = SimpleNamespace(payload=SimpleNamespace(signal=SimpleNamespace(text="I had breakfast.")))
        with patch("cltl.llm.service.extract_scenario_id", return_value="scenario-a"), \
             patch.object(service, "_create_payload", return_value="payload"), \
             patch("cltl.llm.service.Event.for_scenario_payload", return_value="out-event"):
            service._process_text(event)
        preview.respond.assert_called_once_with("scenario-a", "I had breakfast.")
        llm.respond.assert_not_called()
        bus.publish.assert_called_once_with("text-out", "out-event")

    def test_photo_from_the_vlm_goes_to_the_day_agent(self):
        # What the course server's VLM sent for a photo uploaded in the chat UI (cltl.topic.object_recognition.group5,
        # 7 December): the scene and a description, as annotations of one mention
        bus, llm, agent = Mock(), Mock(), Mock()
        agent.see.return_value = "Thanks for the photo! Hi, I'm Leolani! What's your name?"
        service = LLMService("text-in", "text-out", "objects", llm, bus, None, preview=agent)
        vlm = "python-type:cltl.vlm_object_recognition.api.Object"
        event = SimpleNamespace(metadata=SimpleNamespace(topic="objects"), payload={"mentions": [{"annotations": [
            {"type": vlm, "value": {"type": "scene", "label": "kitchen"}},
            {"type": vlm, "value": {"type": "scene_description", "label": "A modern kitchen with blue cabinets."}}]}]})
        with patch("cltl.llm.service.extract_scenario_id", return_value="scenario-a"), \
             patch.object(service, "_create_payload", return_value="payload"), \
             patch("cltl.llm.service.Event.for_scenario_payload", return_value="out-event"):
            service._process(event)
        agent.see.assert_called_once_with("scenario-a", "A modern kitchen with blue cabinets.", "kitchen")
        bus.publish.assert_called_once_with("text-out", "out-event")

    def test_speech_goes_to_the_day_agent_and_the_reply_is_spoken(self):
        # The microphone's text arrives on the speech topic: it is shown in the chat, answered there and said aloud
        bus, llm, agent = Mock(), Mock(), Mock()
        agent.respond.return_value = "What time did you wake up?"
        service = LLMService("text-in", "text-out", None, llm, bus, None, preview=agent,
                             speech_in_topic="speech-in", speech_out_topic="speech-out")
        event = SimpleNamespace(metadata=SimpleNamespace(topic="speech-in"),
                                payload=SimpleNamespace(signal=SimpleNamespace(text="Hi, I'm Sam.")))
        with patch("cltl.llm.service.extract_scenario_id", return_value="scenario-a"), \
             patch.object(service, "_create_payload", return_value="payload"), \
             patch("cltl.llm.service.TextSignalEvent.for_speaker", return_value="heard"), \
             patch("cltl.llm.service.Event.for_scenario_payload", side_effect=lambda s, p, source: p),              patch("cltl.llm.service.threading.Timer", PauseAfterEachPiece):
            service._process(event)
        agent.respond.assert_called_once_with("scenario-a", "Hi, I'm Sam.")
        self.assertEqual([("text-in", "heard"), ("text-out", "payload"), ("speech-out", "payload")],
                         [c.args for c in bus.publish.call_args_list])
        # The heard text comes back on the chat's input topic (the chat shows it as the user's): not answered twice
        echo = SimpleNamespace(metadata=SimpleNamespace(topic="text-in"), payload=SimpleNamespace(
            signal=SimpleNamespace(text="Hi, I'm Sam.", id=next(iter(service._echoed)))))
        service._process(echo)
        self.assertEqual(1, agent.respond.call_count)
        # What speech recognition made of noise (seen on the platform, 7 December) is not answered
        for noise in ("-", "- -", " "):
            event.payload.signal.text = noise
            service._process(event)
        event.payload.signal.text = "- Let's see. - Let's see."
        with patch("cltl.llm.service.extract_scenario_id", return_value="scenario-a"), \
             patch.object(service, "_create_payload", return_value="payload"), \
             patch("cltl.llm.service.TextSignalEvent.for_speaker", return_value="heard"), \
             patch("cltl.llm.service.Event.for_scenario_payload", side_effect=lambda s, p, source: p),              patch("cltl.llm.service.threading.Timer", PauseAfterEachPiece):
            service._process(event)
        self.assertEqual(2, agent.respond.call_count)
        agent.respond.assert_called_with("scenario-a", "Let's see. Let's see.")
        self.assertEqual(1, len(service._echoed))

    def test_leolani_does_not_answer_her_own_voice_or_noise(self):
        # On the platform (7 December) the microphone heard Leolani's spoken question back ("How about lunchtime?
        # What did you do around news?"), noise came out as "Thank you.", and two "Bye." got the goodbye twice
        bus, llm, agent = Mock(), Mock(), Mock()
        agent.respond.return_value = "Thanks, Sam. Bye!"
        service = LLMService("text-in", "text-out", None, llm, bus, None, preview=agent,
                             speech_in_topic="speech-in", speech_out_topic="speech-out")

        def event(topic, text):
            return SimpleNamespace(metadata=SimpleNamespace(topic=topic),
                                   payload=SimpleNamespace(signal=SimpleNamespace(text=text)))
        with patch("cltl.llm.service.extract_scenario_id", return_value="scenario-a"),              patch.object(service, "_create_payload", return_value="payload"),              patch("cltl.llm.service.TextSignalEvent.for_speaker", return_value="heard"),              patch("cltl.llm.service.Event.for_scenario_payload", side_effect=lambda s, p, source: p),              patch("cltl.llm.service.threading.Timer", PauseAfterEachPiece):
            service._process(event("speech-out", "How about lunchtime, what did you do around noon?"))
            service._process(event("speech-in", "How about lunchtime?"))
            service._process(event("speech-in", "What did you do around news?"))
            service._process(event("speech-in", "Thank you."))
            agent.respond.assert_not_called()
            service._process(event("speech-in", "Okay."))
            service._process(event("speech-in", "I had lunch with Pablo."))
            # the end of a message cut at a pause, only a time, is answered (8 December: "7:40." was dropped)
            service._process(event("speech-in", "7:40."))
            # a cut message's "Mm-hm?" is not said aloud: it would talk over the rest
            agent.respond.return_value = "Mm-hm?"
            service._process(event("speech-in", "It started around"))
            agent.respond.return_value = "Thanks, Sam. Bye!"
            # an answer that repeats words of the question is still answered
            service._process(event("speech-out", "What did you do in the afternoon?"))
            service._process(event("speech-in", "In the afternoon I did my homework."))
            service._process(event("speech-in", "Bye."))  # alone, mostly noise: not answered
            service._process(event("speech-in", "That's all, bye."))
            service._process(event("speech-in", "That's all, bye bye."))
            # a short answer with the question's words and one of its own is answered (simulated spoken test, 8
            # December: "At the gym, alone." after "Were anyone with you at the gym?" was taken for her voice)
            service._process(event("speech-out", "Were anyone with you at the gym?"))
            service._process(event("speech-in", "At the gym, alone."))
            service._process(event("speech-in", "with you at the gym?"))   # her voice: not answered
        self.assertEqual(7, agent.respond.call_count)
        self.assertEqual(1, [c.args for c in bus.publish.call_args_list].count(("speech-out", "payload")))

    def test_a_sentence_heard_in_pieces_is_answered_once(self):
        # Speech test, 8 December: "It started at 7:40" / "and lasted 5 minutes" (cut at a pause) got the breakfast
        # question after the first piece, and the 5 minutes were then read as the breakfast's
        bus, llm, agent = Mock(), Mock(), Mock()
        agent.respond.return_value = "And breakfast: what time did it start?"
        service = LLMService("text-in", "text-out", None, llm, bus, None, preview=agent,
                             speech_in_topic="speech-in", speech_out_topic="speech-out")
        heard = [SimpleNamespace(metadata=SimpleNamespace(topic="speech-in"),
                                 payload=SimpleNamespace(signal=SimpleNamespace(text=text)))
                 for text in ("It started at 7:40", "and lasted 5 minutes.")]
        with patch("cltl.llm.service.extract_scenario_id", return_value="scenario-a"),              patch.object(service, "_create_payload", return_value="payload"),              patch("cltl.llm.service.Event.for_scenario_payload", side_effect=lambda s, p, source: p),              patch("cltl.llm.service.threading.Timer", NoPauseYet):
            for event in heard:
                service._process(event)
            agent.respond.assert_not_called()
            NoPauseYet.pause()
        agent.respond.assert_called_once_with("scenario-a", "It started at 7:40 and lasted 5 minutes.")
        self.assertEqual(1, [c.args[0] for c in bus.publish.call_args_list].count("speech-out"))

    def test_voices_in_the_room_do_not_repeat_the_question(self):
        # Speech test, 8 December: voices in the room, heard as English, got "And after all that checking, what time
        # did you wake up?", "Let's go through your day. What time did you wake up?", "Mm-hm, let's start. What time
        # did you wake up today?"
        bus, llm, agent = Mock(), Mock(), Mock()
        service = LLMService("text-in", "text-out", None, llm, bus, None, preview=agent,
                             speech_in_topic="speech-in", speech_out_topic="speech-out")
        with patch("cltl.llm.service.extract_scenario_id", return_value="scenario-a"),              patch.object(service, "_create_payload", side_effect=lambda response, s: response),              patch("cltl.llm.service.Event.for_scenario_payload", side_effect=lambda s, p, source: p),              patch("cltl.llm.service.threading.Timer", PauseAfterEachPiece):
            for heard, reply in (("Although his mother is already doing the job.",
                                  "And after all that checking, what time did you wake up?"),
                                 ("and you will look at every five minutes.",
                                  "Let's go through your day. What time did you wake up?"),
                                 ("Yeah right.", "Mm-hm, let's start. What time did you wake up today?"),
                                 ("At 7 something.", "Sorry, what time did you wake up?"),
                                 ("At 7:30.", "And after waking up, what did you do?")):
                agent.respond.return_value = reply
                service._process(SimpleNamespace(metadata=SimpleNamespace(topic="speech-in"),
                                                 payload=SimpleNamespace(signal=SimpleNamespace(text=heard))))
        self.assertEqual(["And after all that checking, what time did you wake up?",
                          "Sorry, what time did you wake up?", "And after waking up, what did you do?"],
                         [c.args[1] for c in bus.publish.call_args_list if c.args[0] == "speech-out"])

    def test_leolani_opens_a_new_conversation(self):
        # Martín, 8 December: Leolani should always speak first. A ScenarioStarted from the platform's context
        # module gets her greeting, shown in the chat and said aloud
        bus, llm, agent = Mock(), Mock(), Mock()
        agent.start.return_value = "Hi, I'm Leolani! What's your name?"
        service = LLMService("text-in", "text-out", None, llm, bus, None, preview=agent,
                             speech_in_topic="speech-in", speech_out_topic="speech-out", scenario_topic="scenario")
        started = SimpleNamespace(metadata=SimpleNamespace(topic="scenario"), payload=SimpleNamespace(
            type="ScenarioStarted", scenario=SimpleNamespace(id="scenario-b")))
        with patch.object(service, "_create_payload", side_effect=lambda response, s: response),              patch("cltl.llm.service.Event.for_scenario_payload", side_effect=lambda s, p, source: (s, p)):
            service._process(started)
            started.payload.type = "ScenarioStopped"
            service._process(started)
        agent.start.assert_called_once_with("scenario-b")
        self.assertEqual([("text-out", ("scenario-b", "Hi, I'm Leolani! What's your name?")),
                          ("speech-out", ("scenario-b", "Hi, I'm Leolani! What's your name?"))],
                         [c.args for c in bus.publish.call_args_list])

    def test_original_chat_mode_still_uses_model(self):
        bus, llm = Mock(), Mock()
        llm.respond.return_value = "Hello"
        service = LLMService("text-in", "text-out", None, llm, bus, None)
        event = SimpleNamespace(payload=SimpleNamespace(signal=SimpleNamespace(text="hello")))
        with patch("cltl.llm.service.extract_scenario_id", return_value="scenario-a"), \
             patch.object(service, "_create_payload", return_value="payload"), \
             patch("cltl.llm.service.Event.for_scenario_payload", return_value="out-event"):
            service._process_text(event)
        llm.respond.assert_called_once()
        bus.publish.assert_called_once()
