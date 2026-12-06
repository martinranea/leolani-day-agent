"""Let the course's simulated user talk to our agent, then score the day with the course evaluator.

The simulated user (ma-communicative-robots/src/cltl/simulated_user/simulated_user.py) is Qwen
playing the person of a GOLD example day. It answers our agent's questions; the day our agent
reconstructs is then compared with that GOLD day by
ma-communicative-robots/src/cltl/task_evaluation/day_evaluation.py.

With --baseline, the course's own example agent (day_interviewer.py) is interviewed by the same
simulated user, so both agents are measured on the same days in the same way.

Run from the cltl-custom-llm folder, with Qwen running on port 8080:

    .\\.venv\\Scripts\\python.exe examples/simulate_and_evaluate.py --days day1_emma_student --baseline

Results: <output>/<day>/<agent>/ with transcript.txt, reconstructed_day.json and report.json,
plus a summary table printed at the end and saved as <output>/summary.json.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
COURSE = PROJECT.parent
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(COURSE))

from openai import OpenAI  # noqa: E402

from cltl.llm.day_agent import DayAgent  # noqa: E402
from cltl.llm.llama_cpp import LLMImpl  # noqa: E402
from src.cltl.simulated_user.simulated_user import SimulatedUser, MAX_REPEATS  # noqa: E402
from src.cltl.task_evaluation.day_evaluation import evaluate_day  # noqa: E402

EXAMPLE_DAYS = COURSE / "data" / "example_days"


def scores(gold, day, turns, seconds):
    result = {"turns": turns, "seconds": round(seconds)}
    for mode in ("jaccard", "exact"):
        evaluation = evaluate_day(gold, day, mode)
        result[mode] = {
            "events": evaluation["events"].to_dict(),
            "roles": {role: table.to_dict() for role, table in evaluation["roles"].items()},
            "role_fillers": {role: table.to_dict() for role, table in evaluation["role_fillers"].items()},
            "event_alignment": evaluation["event_alignment"],
        }
    return result


def run_ours(client, model, host, gold, folder, max_turns):
    user = SimulatedUser(client, model, gold)
    agent = DayAgent(LLMImpl(host=host, temperature=0, max_tokens=2500), folder)
    session = "simulated"
    lines, start = [], time.time()
    question = agent.start(session)
    lines.append(f"Leolani: {question}")
    repeats, turns = 1, 0
    while agent.memory(session)["phase"] != "finished":
        if turns >= max_turns or repeats >= MAX_REPEATS:
            answer = "/finish"
        else:
            answer = user.respond(question)
        turns += 1
        lines.append(f"{user.name}: {answer}")
        print(f"  {user.name}: {answer}")
        reply = agent.respond(session, answer)
        repeats = repeats + 1 if reply == question else 1
        question = reply
        lines.append(f"Leolani: {question}")
        print(f"  Leolani: {question}")
    day = json.loads((agent.folder(session) / "reconstructed_day.json").read_text(encoding="utf-8"))
    return day, lines, turns, time.time() - start


def run_baseline(client, model, gold_file, gold, folder, part_of_day, max_turns):
    from src.cltl.demo_chatbot.day_interviewer import DayInterviewer
    from src.cltl.simulated_user.simulated_user import run_interview
    user = SimulatedUser(client, model, gold)
    agent = DayInterviewer(client, model, output_folder=str(folder), part_of_day=part_of_day)
    start = time.time()
    conversation = run_interview(agent, user, max_turns=max_turns * 2,
                                 on_turn=lambda speaker, text: print(f"  {speaker}: {text}"))
    day = json.loads(Path(agent.path).read_text(encoding="utf-8")) if agent.path else {}
    lines = [f"{speaker}: {text}" for speaker, text in conversation]
    turns = sum(1 for speaker, _ in conversation if speaker != "Agent")
    return day, lines, turns, time.time() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", nargs="+", default=["day1_emma_student"],
                        help="Example day names (without .json), or 'all'")
    parser.add_argument("--host", default="http://127.0.0.1:8080")
    parser.add_argument("--output", type=Path, default=COURSE / "data" / "simulated_days" / "day_agent")
    parser.add_argument("--max-turns", type=int, default=80, help="Answers of the simulated user before /finish")
    parser.add_argument("--baseline", action="store_true",
                        help="Also run the course example agent (part of day and hour by hour)")
    args = parser.parse_args()

    client = OpenAI(base_url=f"{args.host.rstrip('/')}/v1", api_key="sk-no-key-required")
    model = client.models.list().data[0].id
    names = sorted(p.stem for p in EXAMPLE_DAYS.glob("day*.json") if not p.stem.endswith("_meta")) \
        if args.days == ["all"] else args.days
    run_folder = args.output / datetime.now().strftime("%Y%m%d_%H%M")
    summary = []
    for name in names:
        gold_file = EXAMPLE_DAYS / f"{name}.json"
        gold = json.loads(gold_file.read_text(encoding="utf-8"))
        runs = [("day_agent_v2", lambda folder: run_ours(client, model, args.host, gold, folder, args.max_turns))]
        if args.baseline:
            runs.append(("course_part_of_day", lambda folder: run_baseline(
                client, model, gold_file, gold, folder, True, args.max_turns)))
            runs.append(("course_hour_by_hour", lambda folder: run_baseline(
                client, model, gold_file, gold, folder, False, args.max_turns)))
        for agent_name, run in runs:
            folder = run_folder / name / agent_name
            folder.mkdir(parents=True, exist_ok=True)
            print(f"\n=== {name} — {agent_name} ===")
            day, lines, turns, seconds = run(folder)
            report = scores(gold, day, turns, seconds)
            (folder / "transcript.txt").write_text("\n".join(lines), encoding="utf-8")
            (folder / "reconstructed_day.json").write_text(json.dumps(day, indent=2, ensure_ascii=False),
                                                           encoding="utf-8")
            (folder / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            j = report["jaccard"]
            summary.append({"day": name, "agent": agent_name, "turns": turns, "minutes": round(seconds / 60, 1),
                            "events_f1": j["events"]["f1"], "events_recall": j["events"]["recall"],
                            "roles_f1": j["roles"]["total"]["f1"], "fillers_f1": j["role_fillers"]["total"]["f1"]})
    (run_folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nRESULTS (jaccard matching, course evaluator)")
    print(f"{'day':<22}{'agent':<22}{'turns':>6}{'events F1':>11}{'recall':>8}{'roles F1':>10}{'fillers F1':>12}")
    for row in summary:
        print(f"{row['day']:<22}{row['agent']:<22}{row['turns']:>6}{row['events_f1']:>11.2f}"
              f"{row['events_recall']:>8.2f}{row['roles_f1']:>10.2f}{row['fillers_f1']:>12.2f}")
    print("\nSaved in", run_folder)


if __name__ == "__main__":
    main()
