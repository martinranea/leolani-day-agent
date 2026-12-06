"""Explicitly approved extraction preview for Leolani, isolated by scenario."""

from hashlib import sha256
import logging
from pathlib import Path

from cltl.llm.day_extractor import DayExtractor, NeedsClarification, prepare_update
from cltl.llm.day_memory import DayMemory, write_json

logger = logging.getLogger(__name__)


class DayMemoryPreview:
    def __init__(self, llm, output):
        self._extractor = DayExtractor(llm)
        self._output = Path(output)
        self._memories = {}
        self._pending = {}
        self._attempts = {}

    def _folder(self, scenario_id):
        return self._output / sha256(str(scenario_id).encode("utf-8")).hexdigest()

    def _memory(self, scenario_id):
        if scenario_id not in self._memories:
            path = self._folder(scenario_id) / "session_state.json"
            self._memories[scenario_id] = DayMemory.load(path) if path.exists() else DayMemory(str(scenario_id))
            numbers = [int(p.stem.split("-")[-1]) for p in path.parent.glob("proposal-*.json")
                       if p.stem.split("-")[-1].isdigit()]
            self._attempts[scenario_id] = max(numbers, default=0)
        return self._memories[scenario_id]

    @staticmethod
    def summary(memory):
        if not memory.state["events"]:
            return "No activities saved yet."
        lines = []
        for ref, event in memory.state["events"].items():
            details = []
            for field in ("who", "where", "when", "with_whom", "how_long"):
                value = event[field]
                status = memory.state["field_states"][ref][field]["status"]
                if status == "explicit_none":
                    details.append(f"{field}: none (explicit)")
                elif status == "known":
                    qualifier = memory.state["field_states"][ref][field].get("qualifier", {})
                    shown = qualifier.get("source_text") if qualifier.get("approximate") else None
                    details.append(f"{field}: {shown or (', '.join(value) if isinstance(value, list) else str(value) + ' minutes')}")
                elif status in ("declined", "unknown_after_asking"):
                    details.append(f"{field}: {status}")
            lines.append(f"{ref}: {event['event_label']} — " + "; ".join(details))
        for relation in memory.state["temporal_relations"]:
            lines.append(f"Order: {relation['event_id']} after {relation['other_event_id']}")
        return "\n".join(lines)

    def respond(self, scenario_id, text):
        if not scenario_id:
            return "[Memory preview] No conversation scenario is available yet."
        memory = self._memory(scenario_id)
        command = text.strip().lower()
        if command == "/memory":
            return "[Memory preview — saved]\n" + self.summary(memory)
        if command == "/discard":
            self._pending.pop(scenario_id, None)
            return "[Memory preview] Proposal discarded. Saved memory unchanged."
        if command == "/save":
            candidate = self._pending.get(scenario_id)
            if candidate is None:
                return "[Memory preview] No proposal to save. Tell me about an activity first."
            try:
                candidate.save(self._folder(scenario_id))
            except OSError:
                return "[Memory preview] Saving failed. Stop this preview and inspect the session files before continuing."
            self._memories[scenario_id] = candidate
            del self._pending[scenario_id]
            return "[Memory preview] Saved. You can add another activity or type /memory."
        if command == "/help" or command.startswith("/"):
            return "[Memory preview] Describe an activity. Review my proposed memory, then /save or /discard. /memory shows saved facts. This is an extraction test, not the final conversational agent."
        if scenario_id in self._pending:
            return "[Memory preview] First /save or /discard the pending proposal. Your new message has not been processed."
        self._attempts[scenario_id] = self._attempts.get(scenario_id, 0) + 1
        attempt = self._attempts[scenario_id]
        try:
            proposal = self._extractor.propose(text, memory)
            if not proposal["events"] and not proposal["after"]:
                return "[Memory preview] No new activity information in that message. Saved memory unchanged."
            candidate = prepare_update(memory, text, proposal)
            write_json(self._folder(scenario_id) / f"proposal-{attempt}.json",
                       {"message": text, "proposal": proposal,
                        "attempts": getattr(self._extractor, "last_attempts", [])})
        except NeedsClarification:
            return "[Memory preview] I need a clearer description of a confirmed activity. No changes saved."
        except Exception:
            logger.exception("Memory preview extraction failed")
            return "[Memory preview] I could not validate this message. No changes saved. Please check the module terminal."
        self._pending[scenario_id] = candidate
        return ("[Memory preview — NOT saved]\n" + self.summary(candidate)
                + "\nUnlisted details remain unknown. Check the facts: /save to accept or /discard to reject.")
