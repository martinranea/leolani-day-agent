"""Interactive extraction inspection; not a Leolani conversation."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_extractor import DayExtractor, NeedsClarification, prepare_update
from cltl.llm.day_memory import DayMemory, write_json
from cltl.llm.llama_cpp import LLMImpl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    folder = args.output / session
    memory = DayMemory(session)
    extractor = DayExtractor(LLMImpl(host=args.host, temperature=0, max_tokens=2500))
    print("LLM EXTRACTION CHECK — not a conversational agent")
    print("Type a message about your day. Review each proposal before saving.")
    print("Type /quit to stop. Each launch starts a new session; no resume yet.")
    print("Output folder:", folder.resolve())
    attempt = 0
    while True:
        try:
            text = input("\nYour message: ").strip()
            if text == "/quit":
                break
            if not text:
                continue
            attempt += 1
            print("Asking Qwen to extract information...")
            proposal = extractor.propose(text, memory)
            write_json(folder / f"attempts-{attempt}.json", extractor.last_attempts)
            print("EXTRACTION ATTEMPTS:", len(extractor.last_attempts))
            print("PROPOSED MEMORY UPDATE (Qwen quotes + Python rules):\n",
                  json.dumps(proposal, ensure_ascii=False, indent=2))
            write_json(folder / f"proposal-{attempt}.json", {"message": text, "proposal": proposal})
            candidate = prepare_update(memory, text, proposal)
            print("CANDIDATE EVENTS:\n", json.dumps(candidate.export_day(), ensure_ascii=False, indent=2))
            print("CANDIDATE ORDERING:\n", json.dumps(candidate.state["temporal_relations"], indent=2))
            print("ORIGINAL MESSAGE:", text)
            print("Review every stated activity, person, place, time and duration against the candidate.")
            print("Format, source quotes and explicit ordering checks passed.")
            print("These checks do NOT establish completeness or factual accuracy.")
            if input("Does it match what you said? Save it? [y/N]: ").strip().lower() != "y":
                print("Skipped. Memory unchanged; proposal file retained for inspection.")
                continue
            try:
                candidate.save(folder)
            except OSError as error:
                print("Saving failed:", error)
                print("Stopping to avoid overwriting a partially saved session. Inspect its files before resuming.")
                break
            memory = candidate
            print("Saved session_state.json and reconstructed_day.json in:", folder.resolve())
        except NeedsClarification as error:
            write_json(folder / f"attempts-{attempt}.json", extractor.last_attempts)
            print("Needs clarification:", error)
            print("No memory changes saved. Please describe a confirmed activity explicitly.")
        except (KeyboardInterrupt, EOFError):
            print("\nStopped.")
            break
        except Exception as error:
            if getattr(extractor, "last_attempts", None):
                write_json(folder / f"attempts-{attempt}.json", extractor.last_attempts)
            print(f"Could not complete update: {type(error).__name__}: {error}")
            print("In-memory state was not replaced. If saving failed, inspect output files before continuing.")


if __name__ == "__main__":
    main()
