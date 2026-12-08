import logging
from pathlib import Path
import re
import threading
import time
from collections import defaultdict, deque
from typing import Optional

from cltl.combot.event.emissor import TextSignalEvent
from cltl.combot.infra.config import ConfigurationManager
from cltl.combot.infra.event import Event, EventBus
from cltl.combot.infra.event.util import extract_scenario_id
from cltl.combot.infra.resource import ResourceManager
from cltl.combot.infra.time_util import timestamp_now
from cltl.combot.infra.topic_worker import TopicWorker
from emissor.representation.scenario import TextSignal

from cltl.llm.api import LLM
from cltl.llm.describe_objects import (SCENE_DESCRIPTION_TYPE, SCENE_TYPE, _count_phrase, describe_objects,
                                       extract_objects)

logger = logging.getLogger(__name__)

NR_OF_HISTORY_TURNS = 12
# Utterances that are answered with the latest object description without
# asking the LLM; compared after lowercasing and removing punctuation. Any
# other phrasing is classified by the LLM, see _is_look_request.
LOOK = {"what do you see", "what did you see", "look", "what is there", "what s there",
        "what can you see", "describe what you see"}
NOTHING_SEEN = "I don't see anything at the moment."
_PUNCTUATION = re.compile(r"[^\w\s]")
# What speech recognition writes for silence or noise (seen on the platform, 7 December)
NOISE = {"thank you", "thanks", "thank you for watching", "thanks for watching", "you", "okay", "ok", "bye", "bye bye"}
# Speech recognition sends a sentence in pieces where the speaker pauses ("It started at 7:40" / "and lasted 5
# minutes"): the pieces heard within this many seconds of each other are answered together, as one message
SPEECH_PAUSE = 2.5
ECHO_SECONDS = 60
ASK_AGAIN_SECONDS = 30  # what was said aloud this long ago may still come back through the microphone

class LLMService:
    """
    Answers user utterances with an LLM. Objects recognised by the object
    recognition service are kept per scenario and given to the LLM as what
    the agent currently sees.
    """
    @classmethod
    def from_config(cls, llm: LLM, event_bus: EventBus, resource_manager: ResourceManager,
                    config_manager: ConfigurationManager):
        config = config_manager.get_config("cltl.llm")
        topic_object = config.get("topic_object") if "topic_object" in config else None
        mode = config.get("mode") if "mode" in config else "chat"
        if mode not in ("chat", "memory_preview", "day_dialogue", "day_agent"):
            raise ValueError("Unknown LLM mode")
        preview = None
        if mode in ("memory_preview", "day_dialogue", "day_agent"):
            from cltl.llm.day_preview import DayMemoryPreview
            output = config.get("memory_dir")
            if not output or "$" in output or not Path(output).is_absolute():
                raise ValueError("Memory preview requires an absolute memory_dir")
            if mode == "day_agent":
                from cltl.llm.day_agent import DayAgent
                preview = DayAgent(llm, output)
            elif mode == "day_dialogue":
                from cltl.llm.day_dialogue import DayDialogue
                preview = DayDialogue(llm, output)
            else:
                preview = DayMemoryPreview(llm, output)
            if mode != "day_agent":
                topic_object = None  # preview accepts text only; the day agent also takes the photos

        speech_in = config.get("topic_speech_in") if "topic_speech_in" in config else None
        speech_out = config.get("topic_speech_out") if "topic_speech_out" in config else None
        scenario = config.get("topic_scenario") if "topic_scenario" in config else None
        return cls(config.get("topic_in"), config.get("topic_out"), topic_object,
                   llm, event_bus, resource_manager, preview=preview,
                   speech_in_topic=speech_in or None, speech_out_topic=speech_out or None,
                   scenario_topic=scenario or None)

    def __init__(self, input_topic: str, output_topic: str, object_topic: Optional[str], llm: LLM,
                 event_bus: EventBus, resource_manager: ResourceManager, preview=None,
                 speech_in_topic: Optional[str] = None, speech_out_topic: Optional[str] = None,
                 scenario_topic: Optional[str] = None):
        """speech_in_topic: where the platform's speech recognition publishes what the microphone heard, besides
        the typed input_topic; speech_out_topic: what the platform speaks aloud, besides the chat's output_topic;
        scenario_topic: where the platform announces a new conversation, which Leolani then opens herself."""
        self._scenario_topic = scenario_topic
        self._speech_in_topic = speech_in_topic
        self._speech_out_topic = speech_out_topic
        self._llm = llm
        self._preview = preview
        self._event_bus = event_bus
        self._resource_manager = resource_manager
        self._input_topic = input_topic
        self._output_topic = output_topic
        self._object_topic = object_topic
        self._history = defaultdict(lambda: deque(maxlen=NR_OF_HISTORY_TURNS))
        self._observations = {}
        self._last_description = {}
        self._echoed = set()  # ids of heard speech this service put on the input topic for the chat to show
        self._said = deque(maxlen=20)  # (time, words) of what was said aloud, by Leolani or the platform
        self._last_reply = {}  # scenario id -> (time, reply)
        self._heard = {}  # scenario id -> (pieces of speech not answered yet, timer, last event)
        self._lock = threading.RLock()  # the agent answers one message at a time (worker thread and speech timers)
        self._topic_worker = None

    def start(self, timeout=30):
        topics = [self._input_topic] + [t for t in (self._object_topic, self._speech_in_topic,
                                                    self._scenario_topic) if t]
        if self._speech_in_topic and self._speech_out_topic:
            topics.append(self._speech_out_topic)  # to recognise it when the microphone hears it again
        provides = [self._output_topic] + [t for t in (self._speech_out_topic, self._speech_in_topic and self._input_topic) if t]
        self._topic_worker = TopicWorker(topics, self._event_bus, provides=provides,
                                         resource_manager=self._resource_manager, processor=self._process,
                                         buffer_size=64, name=self.__class__.__name__)
        self._topic_worker.start().wait()

    def stop(self):
        if not self._topic_worker:
            return

        self._topic_worker.stop()
        self._topic_worker.await_stop()
        self._topic_worker = None

    def _process(self, event: Event):
        if self._scenario_topic and event.metadata.topic == self._scenario_topic:
            self._process_scenario(event)
        elif self._object_topic and event.metadata.topic == self._object_topic:
            self._process_object(event)
        elif event.metadata.topic == self._input_topic:
            self._process_text(event)
        elif self._speech_in_topic and event.metadata.topic == self._speech_in_topic:
            self._process_text(event, spoken=True)
        elif self._speech_out_topic and event.metadata.topic == self._speech_out_topic:
            self._said.append((time.monotonic(), _words(event.payload.signal.text or "")))
        else:
            logger.warning("Ignoring event on unexpected topic %s", event.metadata.topic)

    def _process_scenario(self, event: Event):
        """A new conversation: Leolani opens it herself (greets and asks the name), without waiting for the person."""
        payload = event.payload
        kind = payload.get("type") if isinstance(payload, dict) else getattr(payload, "type", None)
        scenario = payload.get("scenario") if isinstance(payload, dict) else getattr(payload, "scenario", None)
        scenario_id = scenario.get("id") if isinstance(scenario, dict) else getattr(scenario, "id", None)
        if kind != "ScenarioStarted" or not scenario_id or self._preview is None                 or not hasattr(self._preview, "start"):
            return
        with self._lock:
            response = self._preview.start(scenario_id)
            if response:
                self._reply(scenario_id, response, event)

    def _process_text(self, event: Event[TextSignalEvent], spoken=False):
        text = event.payload.signal.text
        if not text or not text.strip():
            return

        if not spoken and getattr(event.payload.signal, "id", None) in self._echoed:
            self._echoed.discard(event.payload.signal.id)  # heard speech shown in the chat: already answered
            return
        if spoken:
            # Speech recognition marks turns with dashes ("- Yes.", "-"): drop them, and noise with no word at all
            text = " ".join(part.strip() for part in text.split(" - ")).strip().lstrip("-").strip()
            if not re.search(r"[A-Za-z0-9]", text) or " ".join(_words(text)) in NOISE or self._is_echo(text):
                logger.info("Not answered (noise or Leolani's own voice): %s", text)
                return
        scenario_id = extract_scenario_id(event)
        if spoken:
            self._hear(scenario_id, text, event)
            return
        self._answer(scenario_id, text, event)

    def _hear(self, scenario_id, text, event):
        """Waits SPEECH_PAUSE seconds for more pieces of the same sentence before answering."""
        with self._lock:
            pieces, timer, _ = self._heard.get(scenario_id, ([], None, None))
            if timer:
                timer.cancel()
            timer = threading.Timer(SPEECH_PAUSE, self._answer_heard, args=(scenario_id,))
            timer.daemon = True
            self._heard[scenario_id] = (pieces + [text], timer, event)
            timer.start()

    def _answer_heard(self, scenario_id):
        with self._lock:
            pieces, _, event = self._heard.pop(scenario_id, ([], None, None))
            if not pieces:
                return
            text = " ".join(pieces)
            # The chat shows only its own topics, and everything on the output topic as Leolani's: what the
            # microphone heard is shown on the user's side by publishing it on the chat's input topic, which
            # this service hears again and skips (_echoed)
            signal = TextSignal.for_scenario(scenario_id, timestamp_now(), timestamp_now(), None, text)
            self._echoed.add(signal.id)
            self._event_bus.publish(self._input_topic, Event.for_scenario_payload(
                scenario_id, TextSignalEvent.for_speaker(signal), source=event))
            try:
                self._answer(scenario_id, text, event, spoken=True)
            except Exception:
                logger.exception("Failed to answer what was heard: %s", text)

    def _answer(self, scenario_id, text, event, spoken=False):
        with self._lock:
            self._answer_now(scenario_id, text, event, spoken)

    def _answer_now(self, scenario_id, text, event, spoken):
        history = self._history[scenario_id]
        if self._preview is not None:
            response = self._preview.respond(scenario_id, text)
        elif self._is_look_request(text, scenario_id):
            response = self._last_description.get(scenario_id) or NOTHING_SEEN
        else:
            response = self._llm.respond(text, list(history), self._observations.get(scenario_id, []))

        if not response or (spoken and response == "Mm-hm?"):
            # a message cut at a pause ("It started around" / "7:40."): said aloud, "Mm-hm?" would talk over the
            # rest and mute the microphone while it comes
            return

        if spoken and not re.search(r"[0-9]", text) and self._asked_again(scenario_id, response):
            # Voices in the room heard as speech ("Although his mother is already doing the job.", 8 December) got
            # "What time did you wake up?" three times in a row: the same question is not asked again so soon,
            # unless what was heard had a number (a time that was not understood is asked again)
            logger.info("Not asked again: %s (heard: %s)", response, text)
            return

        history.append(("user", text))
        history.append(("assistant", response))
        self._reply(scenario_id, response, event)

    def _asked_again(self, scenario_id, response):
        """Whether the reply's question is the one asked last, less than ASK_AGAIN_SECONDS ago."""
        last = self._last_reply.get(scenario_id)
        if not last or time.monotonic() - last[0] >= ASK_AGAIN_SECONDS:
            return False
        question, before = _words(_question(response)), set(_words(_question(last[1])))
        return bool(question) and sum(word in before for word in question) >= 0.7 * len(question)

    def _is_echo(self, text):
        """Whether the microphone heard what was just said aloud: most of its words were in one of those lines."""
        heard = _words(text)
        now = time.monotonic()
        for when, said in self._said:
            if now - when < ECHO_SECONDS and heard and (len(heard) >= 2 or len(said) <= 3):
                # (a short answer repeats the question's words and adds its own: "At the gym, alone." after "Was
                # anyone with you at the gym?" was taken for her voice, simulated spoken test 8 December; a short
                # echo has all its words in the line)
                share = 1.0 if len(heard) <= 5 else 0.7
                if sum(word in said for word in heard) >= share * len(heard):
                    return True
        return False

    def _reply(self, scenario_id, response, source):
        """Shows the reply in the chat and, with a speech output topic, has the platform say it aloud.

        The same reply twice within a minute is sent once: several messages heard in a row ("Bye." "Bye.")
        would otherwise have Leolani repeat herself."""
        last = self._last_reply.get(scenario_id)
        if last and last[1] == response and time.monotonic() - last[0] < ECHO_SECONDS:
            return
        self._last_reply[scenario_id] = (time.monotonic(), response)
        for topic in (self._output_topic, self._speech_out_topic):
            if topic:
                self._event_bus.publish(topic, Event.for_scenario_payload(
                    scenario_id, self._create_payload(response, scenario_id), source=source))

    def _is_look_request(self, text: str, scenario_id: str) -> bool:
        """Whether the user asks what the agent sees.

        An exact match with one of the LOOK phrases is accepted without asking
        the LLM. Otherwise the LLM decides, but only when there is something
        to describe: without a description the normal LLM reply is just as good,
        and it saves a call to the LLM.
        """
        normalized = " ".join(_PUNCTUATION.sub(" ", text.lower()).split())
        if normalized in LOOK:
            return True
        if not self._last_description.get(scenario_id):
            return False

        return self._llm.is_look_request(text)

    def _process_object(self, event: Event):
        scenario_id = extract_scenario_id(event)
        objects = extract_objects(event)
        if self._preview is not None and hasattr(self._preview, "see"):
            self._process_photo(event, scenario_id, objects)
            return
        self._observations[scenario_id] = list(dict.fromkeys(label for _, label in objects))
        description = describe_objects(objects)
        self._last_description[scenario_id] = description
        logger.info("Observations for scenario %s: %s", scenario_id, self._observations[scenario_id])

    def _process_photo(self, event: Event, scenario_id: str, objects):
        """A photo uploaded in the chat UI, as the VLM read it: the day agent asks about it (a highlight of the day).

        The chat UI publishes nothing on the utterance topic for an image, so Leolani's reply is sent from here."""
        scenes = [label for kind, label in objects if kind == SCENE_TYPE]
        described = [label for kind, label in objects if kind == SCENE_DESCRIPTION_TYPE]
        things = list(dict.fromkeys(label for kind, label in objects if kind not in (SCENE_TYPE, SCENE_DESCRIPTION_TYPE)))
        if described:
            description = described[0]
        elif scenes or things:
            description = (_count_phrase(scenes[0], 1) if scenes else "a place") + (
                " with " + ", ".join(_count_phrase(t, 1) for t in things[:4]) if things else "")
        else:
            logger.info("Photo for scenario %s without a description", scenario_id)
            return
        logger.info("Photo for scenario %s: %s", scenario_id, description)
        response = self._preview.see(scenario_id, description, scenes[0] if scenes else None)
        if response:
            self._reply(scenario_id, response, event)

    def _create_payload(self, response, scenario_id):
        signal = TextSignal.for_scenario(scenario_id, timestamp_now(), timestamp_now(), None, response)
        # for_agent, not for_speaker: annotates the signal as coming from the
        # agent, which is what puts the reply on the agent's side of the chat.
        return TextSignalEvent.for_agent(signal)


def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def _question(reply):
    """The last question of a reply ("Mm-hm, let's start. What time did you wake up today?" -> its last sentence)."""
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", reply.strip()) if part]
    asked = [part for part in sentences if part.endswith("?")]
    return asked[-1] if asked else ""
