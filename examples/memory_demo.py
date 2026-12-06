"""Teaching example: manually specified interpretations, NOT an LLM interview.

Run: python examples/memory_demo.py --output <folder>
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltl.llm.day_memory import DayMemory


def show_step(memory, turn_id, explanation, folder, step_by_step, transition=None):
    """Display scripted input and actual saved state; never generate a reply."""
    print(f"\n--- Step {turn_id} ---")
    print("USER (scripted):", memory.state["turns"][turn_id - 1]["utterance"])
    print("MANUAL UPDATE:", explanation)
    print("CURRENT MEMORY:")
    for event_id, event in memory.state["events"].items():
        print(f"  {event_id}: {event['event_label']}")
        for field in ("who", "where", "when", "how_long", "with_whom"):
            value = event[field]
            status = memory.state["field_states"][event_id][field]["status"]
            if status == "explicit_none":
                display = "none (explicitly stated)"
            elif status == "known":
                display = ", ".join(value) if isinstance(value, list) else f"{value} minutes"
            else:
                display = f"unknown ({status})"
            print(f"    {field}: {display}")
    for relation in memory.state["temporal_relations"]:
        print(f"  Order: {relation['event_id']} {relation['relation']} {relation['other_event_id']}")
    question = memory.state["dialogue"]["pending_question"]
    if question:
        print("PREPARED QUESTION (scripted):", question["text"])
    elif transition:
        print("PREPARED QUESTION (scripted transition):", transition)
    else:
        print("PREPARED QUESTION: none at this step")
    print("Snapshot saved in:", folder.resolve())
    if step_by_step:
        input("Press Enter to continue (no free-text interpretation yet)... ")


def run(output, step_by_step=False):
    print("SCRIPTED MEMORY DEMONSTRATION — not a live chatbot")
    print("Messages, interpretations and questions are predefined. No LLM is used.")
    print("AGENT (scripted opening): Let's start with your morning. What did you do first?")
    memory = DayMemory("teaching-demo-001")
    first = memory.add_turn("I'm Martín. In the morning, I had breakfast at home.")
    breakfast = memory.add_event("meal", "breakfast", first)
    memory.set_field(breakfast, "who", ["Martín"], first)
    memory.set_field(breakfast, "where", ["home"], first)
    memory.set_field(breakfast, "when", ["morning"], first)
    memory.mark_period("morning", "in_progress", [breakfast])
    memory.set_pending_question(breakfast, "when", "What time did you have breakfast?")
    memory.save(output / "step-1")
    show_step(memory, first, "Created breakfast; exact time and duration remain unknown.",
              output / "step-1", step_by_step)

    second = memory.add_turn("I had breakfast at eight thirty.")
    memory.set_field(breakfast, "when", ["08:30", "morning"], second, correction=True)
    memory.set_pending_question(breakfast, "how_long", "About how long did you spend having breakfast?")
    memory.save(output / "step-2")
    show_step(memory, second, "Added only the time: 08:30. Duration and company are still unknown.",
              output / "step-2", step_by_step)

    third = memory.add_turn("About twenty minutes.")
    memory.set_field(breakfast, "how_long", 20, third)
    memory.set_pending_question(breakfast, "with_whom", "Did you have breakfast on your own or with someone?")
    memory.save(output / "step-3")
    show_step(memory, third, "Added duration: 20 minutes. Company is still unknown.",
              output / "step-3", step_by_step)

    fourth = memory.add_turn("On my own.")
    memory.set_field(breakfast, "with_whom", [], fourth, status="explicit_none")
    memory.state["dialogue"]["pending_question"] = None
    memory.save(output / "step-4")
    show_step(memory, fourth, "Recorded explicitly that breakfast was alone.",
              output / "step-4", step_by_step, transition="What did you do after breakfast?")

    fifth = memory.add_turn("Actually, sorry, breakfast was at nine, not eight thirty.")
    memory.set_field(breakfast, "when", ["09:00", "morning"], fifth, correction=True)
    memory.save(output / "step-5")
    show_step(memory, fifth, "Corrected the SAME breakfast from 08:30 to 09:00; no new activity.",
              output / "step-5", step_by_step,
              transition="Thanks for correcting that. What did you do afterwards?")

    sixth = memory.add_turn("I went to class with Ana.")
    lesson = memory.add_event("education", "attending class", sixth)
    memory.set_field(lesson, "who", ["Martín"], first)
    memory.set_field(lesson, "with_whom", ["Ana"], sixth)
    memory.add_after(lesson, breakfast, sixth)
    # "After breakfast" does not establish an exact time or a day period for the class.
    memory.set_pending_question(lesson, "where", "Where was the class?")
    # The demo does not claim to resolve arbitrary references automatically.
    memory.state["coreference_chains"] = [
        {"entity_id": "martin", "name": "Martín", "type": "person", "description": "narrator",
         "mentions": [{"event": event, "field": "who", "mention": "Martín"}
                      for event in (breakfast, lesson)]},
        {"entity_id": "ana", "name": "Ana", "type": "person", "description": "class companion",
         "mentions": [{"event": lesson, "field": "with_whom", "mention": "Ana"}]},
    ]
    memory.save(output / "step-6")
    show_step(memory, sixth, "Added class with Ana after breakfast; its place, time and duration remain unknown.",
              output / "step-6", step_by_step)
    print("Example uses manual interpretations; no LLM has been called.")
    print("Final event count:", len(memory.state["events"]))
    print("Corrected breakfast time:", memory.state["events"][breakfast]["when"])
    print("Unknown class duration:", memory.state["events"][lesson]["how_long"])
    print("Class fields not yet asked:", ", ".join(memory.missing_fields(lesson)))
    print("Files saved in:", output.resolve())
    return memory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--step-by-step", action="store_true",
                        help="Pause after each snapshot so you can inspect the memory")
    args = parser.parse_args()
    run(args.output, step_by_step=args.step_by_step)
