"""First live text conversation, using the existing Qwen server."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_agent import DayAgent
from cltl.llm.day_dialogue import DayDialogue
from cltl.llm.llama_cpp import LLMImpl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--resume", type=Path, help="Existing session_state.json under the output folder")
    parser.add_argument("--agent", choices=["v2", "v1"], default="v2",
                        help="v2: new agent (day_agent.py, default); v1: previous agent (day_dialogue.py)")
    args = parser.parse_args()
    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    llm = LLMImpl(host=args.host, temperature=0, max_tokens=2500)
    agent = DayAgent(llm, args.output) if args.agent == "v2" else DayDialogue(llm, args.output)
    if args.resume and args.agent == "v2":
        import json
        session = json.loads(args.resume.read_text(encoding="utf-8"))["session_id"]
        if args.resume.resolve().parent != agent.folder(session).resolve():
            parser.error("--resume must point to a session_state.json inside this --output folder")
    elif args.resume:
        from cltl.llm.day_memory import DayMemory
        restored = DayMemory.load(args.resume)
        session = restored.state["session_id"]
        if args.resume.resolve().parent != agent.folder(session).resolve():
            parser.error("--resume must point to a session_state.json inside this --output folder")
    print(f"LEOLANI DAY AGENT {args.agent} — text only; everything is saved automatically after each turn.")
    print("Commands: /memory, /timeline, /next, /finish, /help, /quit. New session unless --resume is supplied.")
    print("Saved files:", agent.folder(session).resolve())
    try:
        print("Leolani:", agent.start(session))
        while True:
            text = input("\nYou: ").strip()
            if text == "/quit":
                break
            if text:
                print("Leolani:", agent.respond(session, text))
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Previously saved turns remain on disk.")
    except OSError as error:
        print("\nSaving failed; this session has stopped. Inspect the saved files before resuming:", error)


if __name__ == "__main__":
    main()
