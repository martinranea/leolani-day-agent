"""Offline tests for the day agent (version 2), with a scripted fake LLM.

The fake LLM returns prepared interpretations, so these tests check the
Python side: memory updates, the choice of the next question, the timeline,
the wording checks and the course export. Live behaviour with Qwen is checked
separately with examples/agent_battery.py.
"""
import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cltl.llm.day_agent import (DayAgent, check_reply, chronological, duration_said, export_day, new_state,
                                open_gaps, suspicious_updates)
from cltl.llm import day_agent as d
from cltl.llm.day_agent_prompts import INTERPRET_INSTRUCTION, LIST_INSTRUCTION


def activity(label, refer_as=None, kind="special", importance="major", **details):
    item = {"label": label, "refer_as": refer_as or label, "type": kind, "importance": importance,
            "description": details.pop("description", label)}
    item.update(detail_defaults())
    item.update(details)
    return item


def update(event_id, correction=False, **details):
    item = {"event_id": event_id, "correction": correction}
    item.update(detail_defaults())
    item.update(details)
    return item


def detail_defaults():
    return {"start": None, "end": None, "duration": None, "time_words": None, "approximate": False,
            "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False}


def reading(intent="story", name=None, new=(), updates=()):
    return {"intent": intent, "name": name, "new_activities": list(new), "updates": list(updates)}


class FakeLLM:
    def __init__(self):
        self.readings = []
        self.reply = ""          # empty reply fails the checks, so the planned wording is used
        self.phrase_prompts = []

    def extract_json(self, statement, instruction, schema):
        if instruction == INTERPRET_INSTRUCTION:
            return self.readings.pop(0)
        self.phrase_prompts.append(statement)
        return {"reply": self.reply}


class DayAgentTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.llm = FakeLLM()
        self.agent = DayAgent(self.llm, self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def say(self, text, interpretation):
        self.llm.readings.append(interpretation)
        return self.agent.respond("s", text)

    def say_recorded(self, text, interpretation):
        """A turn of a recorded chat. The chats are older than the food question before the summary (8 December):
        it is answered "I don't remember." and the recording goes on."""
        reply = self.say(text, interpretation)
        while self.FOOD_QUESTION.match(reply):
            reply = self.say("I don't remember.", reading("dont_know"))
        return reply

    FOOD_QUESTION = re.compile(r"(?:And [^\n]*: )?[Ww]hat (?:did you|exactly) (?:have for \w+|eat|cook|buy|watch, and on what|read|play|talk about|study, and what did you use for it|work on, and what did you use for it|do exactly, and what did you use)\?$|^(?:And [^\n]*: )?[Ww]hat was the meeting about\?$")

    def start_morning(self):
        self.assertEqual(self.agent.start("s"), "Hi, I'm Leolani! What's your name?")
        reply = self.say("I'm Martín", reading("answer", name="Martín"))
        self.assertEqual(reply, "Nice to meet you, Martín! Let's go through your day. What time did you wake up?")
        reply = self.say("I woke up at 9", reading(new=[activity(
            "waking up", kind="personal_care", importance="minor", start="09:00")]))
        self.assertEqual(reply, "What did you do after waking up?")

    def test_ride_worked_out_from_the_gap_is_asked(self):
        # Martín's spoken test, 8 December: "Then I cycled to the university" after breakfast (8:15, 20 minutes), the
        # lecture from 9: the ride was saved 08:35-09:00 and never asked about
        self.start_morning()
        self.say("I had breakfast at 9:15, it took 20 minutes.", reading(new=[activity(
            "breakfast", kind="meal", start="09:15", duration=20)]))
        self.say("Then I cycled to the university.", reading(new=[activity(
            "cycling to the university", kind="travel", importance="minor", where=["university"])]))
        reply = self.say("I had a lecture from 10 to 12 with my classmates.", reading(new=[activity(
            "lecture", kind="study", start="10:00", end="12:00", duration=120,
            with_whom=[{"mention": "my classmates", "person": "classmates"}])]))
        print([(e["event_label"], e["start"], e["how_long"], e.get("how_long_guessed"), e["status"]["how_long"]) for e in self.agent.memory("s")["events"].values()]); self.assertIn("how long", reply.lower())
        ride = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_type"] == "travel")
        self.say("About 15 minutes.", reading(updates=[update(ride, duration=15)]))
        events = self.agent.memory("s")["events"]
        self.assertEqual((events[ride]["start"], events[ride]["how_long"]), ("09:45", 15))
        # (companions by one scheme: "my classmates" -> "classmates")
        lecture = next(e for e in events.values() if e["event_label"] == "lecture")
        self.assertEqual(lecture["with_whom"], ["classmates"])

    def test_ride_home_and_a_gap_answer_stay_where_they_were(self):
        # Martín's spoken test, 8 December: "Then I cycled back home" after work until 17:00, the gym at 6, was saved
        # 17:00-18:00 without asking; and "I biked home, which took me 15 minutes", asked about 19:00-20:00 after the
        # gym (Qwen read it at 18:00), became the length of that first ride, and 17:15-18:00 was asked next
        self.start_morning()
        self.say("I studied at home alone from 9 to 2.", reading(new=[activity(
            "studying", kind="study", start="09:00", end="14:00", duration=300, alone=True, where=["home"])]))
        self.say("In the afternoon I worked on a group project at the university from 2 to 5, alone.", reading(
            new=[activity("working on a group project", kind="study", start="14:00", end="17:00", duration=180, alone=True,
            where=["university"])]))
        self.say("Then I cycled back home.", reading(new=[activity(
            "cycling", refer_as="cycling back home", kind="travel", importance="minor", where=["home"])]))
        reply = self.say("At 6 I went to the gym alone for an hour.", reading(new=[activity(
            "gym", kind="sport", start="18:00", end="19:00", duration=60, where=["gym"], alone=True)]))
        self.assertIn("how long", reply.lower())
        ride = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_type"] == "travel")
        self.say("Half an hour.", reading("answer", updates=[update(ride, duration=30)]))
        reply = self.say("I went back home and had dinner at 8 with my roommate.", reading(new=[activity(
            "dinner", kind="meal", start="20:00", where=["home"],
            with_whom=[{"mention": "my roommate", "person": "roommate"}])]))
        dinner = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "dinner")
        reply = self.say("45 minutes", reading("answer", updates=[update(dinner, duration=45)]))
        self.assertIn("19:00", reply)
        reply = self.say("I biked home, which took me 15 minutes.", reading(new=[activity(
            "biking", refer_as="biking home", description="biked home", kind="sport", start="18:00", end="18:15",
            duration=15, time_words="15 minutes",
            where=["home"], what=["biked"])]))
        events = self.agent.memory("s")["events"]
        self.assertEqual((events[ride]["start"], events[ride]["how_long"]), ("17:30", 30))
        rides = sorted((e["start"], e["how_long"]) for e in events.values() if e["event_type"] == "travel"
                       or "bik" in e["event_label"])
        self.assertEqual(rides, [("17:30", 30), ("19:00", 15)])
        self.assertNotIn("17:", reply)

    def test_simulated_spoken_day_fixes(self):
        # Simulated spoken test, 8 December: 'my classmates' read as the lecture's what; "At the university, with
        # Peter and Max" gave them to 'cycling to the university'; "...15 minutes. And at 7.45, I prepared dinner" gave
        # 7.45 to the ride; "I went to bed at 11" read as 'bedding'
        self.start_morning()
        self.say("Then I cycled to the university at 8:30.", reading(new=[activity(
            "cycling to the university", kind="travel", importance="minor", start="08:30", where=["university"])]))
        self.say("I had a lecture from 9 to 11 with my classmates.", reading(new=[activity(
            "lecture", kind="study", start="09:00", end="11:00", duration=120, where=["university"],
            what=["my classmates"])]))
        reply = self.say("In the afternoon, I worked on a group project from 2 to 5.", reading(new=[activity(
            "working on a group project", kind="study", start="14:00", end="17:00", duration=180)]))
        project = next(r for r, e in self.agent.memory("s")["events"].items() if "project" in e["event_label"])
        self.say("At the university, with Peter and Max.", reading("answer", updates=[update(
            project, where=["university"], with_whom=[{"mention": "Peter", "person": "Peter"},
                                                      {"mention": "Max", "person": "Max"}])]))
        reading_two = reading(new=[
            activity("cycling home", kind="travel", importance="minor", description="biked home", start="19:15",
                     end="19:35", duration=20, time_words="15 minutes", where=["home"]),
            activity("preparing dinner", kind="meal", description="prepared dinner at 7:45", start="19:45",
                     end="20:30", duration=45, time_words="45 minutes")])
        clocks = copy.deepcopy(reading_two)
        d.own_clocks(clocks, "I biked home, which took me 15 minutes. And at 7.45, I prepared dinner.")
        self.assertEqual([a["start"] for a in clocks["new_activities"]], [None, "19:45"])
        self.say("I went to bed at 11.", reading(new=[activity(
            "bedding", kind="personal_care", importance="minor", description="went to bed", start="23:00")]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual((by["lecture"]["what"], by["lecture"]["with_whom"]), ([], ["classmates"]))
        self.assertEqual(by["working on a group project"]["with_whom"], ["Peter", "Max"])
        self.assertIn("going to bed", by)

    def test_overlapping_times_are_checked_once(self):
        # Martín's spoken test, 8 December: the bus 9:20-10:20 and "From 10 to 12 I had a seminar": nothing was said
        self.start_morning()
        self.say("At 9:20 I took the bus to university, it took one hour.", reading(new=[activity(
            "taking the bus to university", kind="travel", importance="minor", start="09:20", duration=60,
            time_words="at 9:20, one hour")]))
        reply = self.say("From 10 to 12 I had a seminar with my classmates.", reading(new=[activity(
            "seminar", kind="study", start="10:00", end="12:00", duration=120,
            with_whom=[{"mention": "my classmates", "person": "classmates"}])]))
        self.assertIn("09:20 to 10:20", reply)
        self.assertIn("Which time is right?", reply)
        bus = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_type"] == "travel")
        reply = self.say("Sorry, the bus took 30 minutes.", reading(updates=[update(
            bus, correction=True, duration=30, time_words="30 minutes")]))
        self.assertEqual(self.agent.memory("s")["events"][bus]["how_long"], 30)
        self.assertNotIn("Which time is right?", reply)

    def test_making_and_eating_a_meal(self):
        # Martín's spoken test, 8 December: asked how long dinner took after "we made pasta": "To make the pasta, it
        # took 15 minutes. And then to eat it, 30 minutes." saved dinner 20:00-20:15
        self.start_morning()
        self.say("I had dinner at 8 with my roommate. We made pasta!", reading(new=[activity(
            "dinner", kind="meal", start="20:00", what=["pasta"], where=["home"],
            with_whom=[{"mention": "my roommate", "person": "roommate"}])]))
        dinner = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "dinner")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": dinner, "fields": ["how_long"]}
        self.say("To make the pasta, it took 15 minutes. And then to eat it, 30 minutes.", reading(new=[
            activity("making pasta", kind="meal", start="15:00", end="15:15", duration=15,
                     time_words="To make the pasta, it took 15 minutes.", what=["making pasta"]),
            activity("eating pasta", kind="meal", start="15:15", end="15:45", duration=30,
                     time_words="And then to eat it, 30 minutes.")]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual((by["dinner"]["start"], by["dinner"]["how_long"]), ("20:00", 30))
        self.assertEqual((by["making pasta"]["start"], by["making pasta"]["how_long"]), ("19:45", 15))
        self.assertEqual(by["making pasta"]["what"], [])

    def test_going_home_with_a_long_gap_is_asked(self):
        # Martín's spoken test, 8 December: "After studying I went back home", the run at 6:30: '~17:00 going home'
        self.start_morning()
        self.say("At 9:30 I took the bus to the library, it took 30 minutes.", reading(new=[activity(
            "taking the bus", kind="travel", importance="minor", start="09:30", duration=30,
            time_words="at 9:30, 30 minutes", where=["library"])]))
        self.say("I studied in the library alone from 10 to 5.", reading(new=[activity(
            "studying", kind="study", start="10:00", end="17:00", duration=420, where=["library"], alone=True)]))
        self.say("After studying I went back home.", reading(new=[activity(
            "going home", refer_as="going back home", kind="travel", importance="minor",
            description="went back home")]))
        reply = self.say("At 6:30 I went running in the park alone for 45 minutes.", reading(new=[activity(
            "running", kind="sport", start="18:30", end="19:15", duration=45, where=["park"], alone=True)]))
        self.assertIn("how long", reply.lower())
        self.assertIn("home", reply.lower())

    def test_content_answer_is_not_a_new_activity(self):
        # Course evaluation, 8 December: asked what the call was about, "We talked about my day" became an activity
        # 'talk'; asked what the work was, "I worked on patient records" became 'work on patient records'
        self.start_morning()
        self.say("At 10 I called my parents for 15 minutes.", reading(new=[activity(
            "calling parents", kind="communication", start="10:00", duration=15,
            with_whom=[{"mention": "my parents", "person": "my parents"}])]))
        call = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "calling parents")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": call, "fields": ["what"]}
        self.say("We talked about my day at university.", reading(new=[activity(
            "talk", kind="communication", what=["my day at university"])]))
        events = self.agent.memory("s")["events"]
        self.assertNotIn("talk", [e["event_label"] for e in events.values()])
        self.assertEqual(events[call]["what"], ["my day at university"])
        self.say("From 11 to 12 I worked at the ward.", reading(new=[activity(
            "working", kind="work", start="11:00", end="12:00", duration=60, where=["ward"], alone=True)]))
        work = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "working")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": work, "fields": ["what"]}
        self.say("I worked on patient records with the computer.", reading(new=[activity(
            "work on patient records", kind="work", with_what=["computer"])]))
        events = self.agent.memory("s")["events"]
        self.assertEqual(len(events), 3)
        self.assertEqual((events[work]["what"], events[work]["with_what"]), (["patient records"], ["computer"]))

    def test_morning_told_after_the_photos_of_the_afternoon(self):
        # Live test as Daan, 8 December: the photos told the lunch and the first aid of the afternoon; asked when he
        # woke up, "Very early, at 5:45" was put at 17:45 and the breakfast at 18:10. Then "I cycled to the hospital
        # at 6:30" also moved the ride home of 16:20 to 06:30.
        self.agent.start("s")
        self.say("Hi, I'm Daan.", reading("answer", name="Daan"))
        self.say("My lunch in the canteen at 12:15, for half an hour.", reading(new=[activity(
            "lunch", kind="meal", start="12:15", duration=30, where=["canteen"], what=["tomato soup"])]))
        self.say("I gave first aid from 3:45 to 4:20 and then cycled home, 10 minutes.", reading(new=[activity(
            "giving first aid", kind="health", start="15:45", end="16:20", duration=35, alone=True), activity(
            "cycling", kind="travel", importance="minor", start="16:20", duration=10, alone=True)]))
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "wake"}
        self.say("Very early, at 5:45. I got ready for 20 minutes and then had breakfast at 6:10, alone.",
                 reading(new=[activity("waking up", kind="personal_care", importance="minor", start="05:45",
                                       time_words="Very early, at 5:45", alone=True),
                              activity("getting ready", kind="personal_care", importance="minor", duration=20),
                              activity("breakfast", kind="meal", start="06:10", alone=True)]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual((by["waking up"]["start"], by["breakfast"]["start"]), ("05:45", "06:10"))
        cycling = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"].startswith("cycling"))
        breakfast = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "breakfast")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "continue", "event_id": breakfast, "react": False}
        self.say("After breakfast I cycled to the hospital at 6:30, 20 minutes on my e-bike.", reading(
            new=[activity("cycling to the hospital", kind="travel", start="06:30", duration=20,
                          with_what=["e-bike"], alone=True)],
            updates=[update(cycling, correction=True, start="06:30", duration=20, where=["hospital"],
                            time_words="20 minutes on my e-bike", alone=True)]))
        events = self.agent.memory("s")["events"]
        self.assertEqual(events[cycling]["start"], "16:20")
        self.assertIn("06:30", [e["start"] for e in events.values() if e["event_type"] == "travel"])

    def test_range_after_a_known_meal_is_the_next_activity(self):
        # Live test as Daan, 8 December: "Then it was lunch. After lunch, from 12:50 to 1:50, I did paperwork" moved
        # the known lunch of 12:15 to 12:50-13:50 and put the paperwork at 11:25
        self.start_morning()
        self.say("At 10:40 I admitted a new patient, 45 minutes.", reading(new=[activity(
            "admitting patient", kind="work", start="10:40", duration=45, alone=True)]))
        self.say("At 12:15 I had lunch in the canteen with Mark, half an hour.", reading(new=[activity(
            "lunch", kind="meal", start="12:15", duration=30, where=["canteen"], what=["soup"],
            with_whom=[{"mention": "Mark", "person": "Mark"}])]))
        self.say("Then it was lunch. After lunch, from 12:50 to 1:50, I did paperwork at the nurses' station.",
                 reading(new=[activity("lunch", kind="meal"), activity(
                     "paperwork", kind="work", importance="minor", start="12:50", end="13:50", duration=60,
                     time_words="from 12:50 to 1:50", where=["nurses' station"], alone=True)]))
        by = {}
        for e in self.agent.memory("s")["events"].values():
            by.setdefault(e["event_label"], []).append(e)
        self.assertEqual([e["start"] for e in by["lunch"]], ["12:15"])
        self.assertEqual(by["paperwork"][0]["start"], "12:50")

    def test_people_who_helped_are_company(self):
        # Live test as Daan, 8 December: "Some people passing by helped too" was not read as company, and Leolani
        # asked who was there
        self.start_morning()
        reply = self.say("A cyclist fell, so I gave him first aid from 3:45 to 4:20. Some people passing by helped too.",
                         reading(new=[activity("giving first aid", kind="health", start="15:45", end="16:20",
                                               duration=35, where=["Biltstraat"])]))
        first_aid = next(e for e in self.agent.memory("s")["events"].values()
                         if e["event_label"] == "giving first aid")
        self.assertTrue(first_aid["with_whom"])
        self.assertNotIn("anyone", reply)

    def test_just_me_and_someone_is_company(self):
        # Live test as Daan, 8 December: "I admitted a new patient in room 4, ..., just me and the patient" lost
        # the patient and Leolani asked who was there
        self.start_morning()
        self.say("From 10:40 I admitted a new patient in room 4, that took 45 minutes, just me and the patient.",
                 reading(new=[activity("admitting patient", kind="work", start="10:40", duration=45,
                                       with_whom=[{"mention": "the patient", "person": "the patient"}])]))
        admitting = next(e for e in self.agent.memory("s")["events"].values()
                         if e["event_label"] == "admitting patient")
        self.assertTrue(admitting["with_whom"])

    def test_company_said_later_in_the_sentence(self):
        # Live test as Daan, 8 December: "At 2 I discharged a patient in room 8, half an hour, with the patient and
        # his wife" lost both people, and Qwen's 'discharging patient' and 'discharge a patient' were saved twice
        self.start_morning()
        both = [{"mention": "the patient", "person": "the patient"}, {"mention": "his wife", "person": "his wife"}]
        self.say("At 2 I discharged a patient in room 8, half an hour, with the patient and his wife. Then at 3 I had "
                 "the handover with Tom, 30 minutes.", reading(new=[
                     activity("discharging patient", kind="work", start="14:00", end="14:30", duration=30,
                              where=["room 8"], with_whom=both),
                     activity("discharge a patient", kind="work", start="14:00", end="14:30", duration=30,
                              where=["room 8"], with_whom=both),
                     activity("handover", kind="work", start="15:00", duration=30,
                              with_whom=[{"mention": "Tom", "person": "Tom"}])]))
        events = self.agent.memory("s")["events"].values()
        discharges = [e for e in events if e["event_label"].startswith("discharg")]
        self.assertEqual(len(discharges), 1)
        self.assertEqual(len(discharges[0]["with_whom"]), 2)

    def test_sentence_opening_with_a_clock_is_the_next_activity(self):
        # Live test as Daan, 8 December: "... for 40 minutes. Then at 7 Ruben and I had dinner" lost the 7
        self.start_morning()
        self.say("At 5:45 I went running in the park, alone, for 40 minutes. Then at 7 Ruben and I had dinner at home.",
                 reading(new=[activity("running", kind="sport", start="17:45", end="18:25", duration=40, alone=True),
                              activity("dinner", kind="meal", start="19:00", end="20:00", duration=60,
                                       time_words="1 hour", with_whom=[{"mention": "Ruben", "person": "Ruben"}])]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(by["dinner"]["start"], "19:00")

    def test_bare_hour_before_an_evening_activity(self):
        # Live test as Daan, 8 December: "I showered at 6:30, before dinner" (dinner at 19:00) was saved at 06:30
        self.start_morning()
        self.say("At 7 in the evening I had dinner with Ruben, 45 minutes.", reading(new=[activity(
            "dinner", kind="meal", start="19:00", duration=45, with_whom=[{"mention": "Ruben", "person": "Ruben"}])]))
        self.say("I showered at 6:30, before dinner.", reading(new=[activity(
            "shower", kind="personal_care", importance="minor", start="06:30", time_words="at 6:30")]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(by["shower"]["start"], "18:30")

    def test_answer_read_as_new_activity_goes_to_the_one_asked(self):
        # Live test as Daan, 8 December: asked where the admission was and who was there, "In room 4 on the
        # cardiology ward. No, only the patient and her daughter." was read as a new 'patient care' and saved on the
        # paperwork told after it
        self.start_morning()
        self.say("From 10:40 I admitted a new patient, 45 minutes. After lunch, from 12:50 to 1:50, I did paperwork, "
                 "patient records on the computer.", reading(new=[
                     activity("admitting patient", kind="work", start="10:40", duration=45),
                     activity("doing paperwork", kind="work", start="12:50", end="13:50", duration=60,
                              time_words="from 12:50 to 1:50", what=["patient records"], with_what=["computer"],
                              alone=True)]))
        events = self.agent.memory("s")["events"]
        admitting = next(r for r, e in events.items() if e["event_label"] == "admitting patient")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": admitting,
                                                   "fields": ["where", "with_whom"]}
        self.say("In room 4 on the cardiology ward. No, only the patient and her daughter.", reading(new=[activity(
            "patient care", kind="health", where=["room 4 on the cardiology ward"], what=["patient", "her daughter"],
            with_whom=[{"mention": "her daughter", "person": "her daughter"}])]))
        events = self.agent.memory("s")["events"]
        paperwork = next(e for e in events.values() if e["event_label"] == "doing paperwork")
        self.assertEqual(paperwork["with_whom"], [])
        self.assertTrue(events[admitting]["with_whom"])
        self.assertNotIn("patient care", [e["event_label"] for e in events.values()])

    def test_one_visit_read_as_two_activities(self):
        # Live test as Henk, 8 December: "We were there from about 2:35 for an hour and a half" gave 'visiting the
        # hospital' (14:35-16:05) and 'meeting the granddaughter' (14:35-16:00); the times were lost and asked again
        self.start_morning()
        told = "from about 2:35 for an hour and a half"
        self.say("That is the hospital in Deventer, where I met my first granddaughter. We were there from about 2:35 "
                 "for an hour and a half, with my wife Gerda.", reading(new=[
                     activity("visiting the hospital", kind="social", start="14:35", end="16:05", duration=90,
                              time_words=told, where=["hospital in Deventer"],
                              with_whom=[{"mention": "my wife Gerda", "person": "Gerda"}]),
                     activity("meeting the granddaughter", kind="social", start="14:35", end="16:00", duration=85,
                              time_words=told, with_whom=[{"mention": "my wife Gerda", "person": "Gerda"}])]))
        events = list(self.agent.memory("s")["events"].values())
        self.assertEqual([(e["event_label"], e["start"], e["how_long"]) for e in events if e["start"] != "09:00"],
                         [("meeting the granddaughter", "14:35", 90)])

    def test_bare_hour_of_a_known_afternoon_start(self):
        # Live test as Henk, 8 December: asked when the hospital visit was, "From 2:35 until about 4" was saved at
        # 02:35, while the meeting with the granddaughter there was known at 14:35
        self.start_morning()
        self.say("I met my granddaughter at the hospital from 2:35, an hour and a half. We visited the hospital.",
                 reading(new=[activity("meeting the granddaughter", kind="social", start="14:35", duration=90),
                              activity("visiting the hospital", kind="social", where=["hospital"])]))
        visit = next((r for r, e in self.agent.memory("s")["events"].items()
                      if e["event_label"] == "visiting the hospital"), None)
        if visit:
            self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": visit,
                                                       "fields": ["start", "how_long"]}
            self.say("From 2:35 until about 4.", reading("answer", updates=[update(
                visit, start="02:35", end="04:00", duration=85, time_words="From 2:35 until about 4")]))
        starts = [e["start"] for e in self.agent.memory("s")["events"].values()]
        self.assertNotIn("02:35", starts)

    def test_coffee_and_cake_with_a_neighbour(self):
        # Live test as Henk, 8 December: "At ten to eleven I had coffee and cake with my neighbour Willem" lost Willem
        # and Qwen put it at 10:25
        self.start_morning()
        self.say("At ten to eleven I had coffee and cake with my neighbour Willem on his front porch, half an hour.",
                 reading(new=[activity("coffee and cake", kind="social", start="10:50", duration=30,
                                       where=["front porch"],
                                       with_whom=[{"mention": "my neighbour Willem", "person": "Willem"}])]))
        coffee = next(e for e in self.agent.memory("s")["events"].values() if e["event_label"] == "coffee and cake")
        self.assertTrue(coffee["with_whom"])
        self.assertEqual(d.normalize_times("At ten to eleven I had coffee"), "At 10:50 I had coffee")

    def test_lone_from_clock_and_a_call_with_its_own_clock(self):
        # Live test as Henk, 8 December: "Then from 9:30 I worked in the back garden for an hour and a quarter" lost
        # its start; "at 11:25 Jeroen called ... Gerda and I were on the phone with him" went to the breakfast with
        # Gerda
        self.start_morning()
        self.say("At 9:15 I had breakfast with my wife Gerda, half an hour.", reading(new=[activity(
            "breakfast", kind="meal", start="09:15", duration=30, what=["bread"],
            with_whom=[{"mention": "my wife Gerda", "person": "Gerda"}])]))
        self.assertIn("75 minutes", d.normalize_times("for an hour and a quarter"))
        self.say("Then from 9:50 I worked in the back garden for an hour and a quarter, alone.", reading(new=[activity(
            "working in the garden", kind="hobby", duration=75, time_words="from 9:50", where=["back garden"],
            alone=True)]))
        self.say("When I came home at 11:25 Jeroen called. Gerda and I were on the phone with him for ten minutes.",
                 reading(new=[activity("talking on the phone", kind="communication", start="11:25", duration=10,
                                       with_whom=[{"mention": "Jeroen", "person": "Jeroen"},
                                                  {"mention": "Gerda", "person": "Gerda"}])]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(by["working in the garden"]["start"], "09:50")
        self.assertEqual(by["talking on the phone"]["start"], "11:25")
        self.assertEqual(len(by["breakfast"]["with_whom"]), 1)

    def test_just_me_and_a_name_answers_who_came(self):
        # Live test as Henk, 8 December: asked who came on the walk, "Just me and Bobbie, Gerda stays in bed a bit
        # longer" was read as Gerda's 'staying in bed' and the walk was asked again
        self.start_morning()
        self.say("At ten past seven I took our dog Bobbie for a walk along the IJssel, 40 minutes.", reading(new=[
            activity("walk", kind="leisure", start="07:10", duration=40, where=["IJssel"])]))
        walk = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "walk")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": walk, "fields": ["with_whom"]}
        self.say("Just me and Bobbie, Gerda stays in bed a bit longer.", reading(new=[activity(
            "staying in bed", kind="personal_care", importance="minor")]))
        events = self.agent.memory("s")["events"]
        self.assertEqual(events[walk]["with_whom"], ["Bobbie"])
        self.assertEqual(len(events), 2)

    def test_after_a_meal_with_a_lone_from_clock_and_on_my_own(self):
        # Live test as Henk, 8 December: asked how long breakfast took, "Half an hour. After breakfast I read the
        # newspaper on my own and did the crossword, from 8:30 for 45 minutes. At 9:15 I took my blood pressure
        # pills." put the crossword at 20:30 and the pills at 21:15 (after the dinner of a photo), made breakfast
        # alone, the newspaper 'at the own', and gave breakfast the phone camera told before
        self.start_morning()
        self.say("At 2:35 I met my granddaughter, I took a photo with my phone camera.", reading(new=[activity(
            "meeting the granddaughter", kind="social", start="14:35", duration=90, with_what=["my phone camera"])]))
        self.say("Dinner was at 6 in the evening with Gerda, 45 minutes.", reading(new=[activity(
            "dinner", kind="meal", start="18:00", duration=45, with_whom=[{"mention": "Gerda", "person": "Gerda"}])]))
        self.say("Breakfast at 9:15 in the morning with Gerda.", reading(new=[activity(
            "breakfast", kind="meal", start="09:15", with_whom=[{"mention": "Gerda", "person": "Gerda"}])]))
        events = self.agent.memory("s")["events"]
        breakfast = next(r for r, e in events.items() if e["event_label"] == "breakfast")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": breakfast, "fields": ["how_long"]}
        told = "from 9:45 for 45 minutes"
        self.say("Half an hour. After breakfast I read the newspaper on my own and did the crossword, from 9:45 for "
                 "45 minutes. At 10:30 I took my blood pressure pills.", reading(
                     new=[activity("reading the newspaper", kind="leisure", start="09:45", end="10:30", duration=45,
                                   time_words=told, alone=True),
                          activity("doing the crossword", kind="leisure", start="09:45", end="10:30", duration=45,
                                   time_words=told, alone=True),
                          activity("taking blood pressure pills", kind="health", start="10:30")],
                     updates=[update(breakfast, duration=30, time_words="half an hour", alone=True,
                                     with_what=["my phone camera"])]))
        events = self.agent.memory("s")["events"]
        by = {e["event_label"]: e for e in events.values()}
        self.assertNotIn("doing the crossword", by)
        self.assertEqual(by["reading the newspaper"]["start"], "09:45")
        self.assertIn("crossword", by["reading the newspaper"]["what"])
        self.assertNotIn("own", by["reading the newspaper"]["where"])
        self.assertEqual(by["taking blood pressure pills"]["start"], "10:30")
        self.assertEqual(events[breakfast]["with_whom"], ["Gerda"])
        self.assertNotIn("my phone camera", events[breakfast]["with_what"])

    def test_pills_read_twice_with_a_length_in_words(self):
        # Live test as Henk, 8 December: "At 9:15 I took my blood pressure pills, that takes two minutes." gave
        # 'taking medication' (no start, called 'taking blood pressure pills') and 'taking blood pressure pills' 9:15;
        # both were saved, and how long it took was asked
        self.start_morning()
        self.say("At 9:15 I took my blood pressure pills, that takes two minutes.", reading(new=[
            activity("taking medication", kind="health", duration=2, time_words="at 9:15 that takes two minutes",
                     refer_as="taking blood pressure pills"),
            activity("taking blood pressure pills", kind="health", start="09:15", end="09:17", duration=2,
                     time_words="that takes two minutes", refer_as="the pills")]))
        pills = [e for e in self.agent.memory("s")["events"].values() if e["event_type"] == "health"]
        self.assertEqual([(e["start"], e["how_long"]) for e in pills], [("09:15", 2)])

    def test_two_calls_read_twice_are_both_saved(self):
        # Live test as Henk, 8 December: "At twenty-five past eleven our son Jeroen called on the landline ... Gerda
        # and I talked with him for 10 minutes. After that I called my sister Annie and my brother Kees ..., from
        # 11:40 for 25 minutes." Qwen read each call twice; nothing was saved and 11:20-12:10 was asked about
        self.start_morning()
        self.say("At ten to eleven I had coffee and cake with my neighbour Willem on his porch, half an hour.",
                 reading(new=[activity("coffee and cake", kind="social", start="10:50", duration=30,
                                       where=["Willem's porch"],
                                       with_whom=[{"mention": "my neighbour Willem", "person": "Willem"}])]))
        jeroen = [{"mention": "our son Jeroen", "person": "Jeroen"}, {"mention": "Gerda", "person": "Gerda"}]
        siblings = [{"mention": "my sister Annie", "person": "Annie"}, {"mention": "my brother Kees", "person": "Kees"}]
        self.say("At twenty-five past eleven our son Jeroen called on the landline: our granddaughter was born! Gerda "
                 "and I talked with him for 10 minutes. After that I called my sister Annie and my brother Kees to "
                 "tell them the news, from 11:40 for 25 minutes.", reading(new=[
                     activity("call", kind="communication", start="11:25", end="11:35", duration=10,
                              time_words="for 10 minutes", refer_as="the call", where=["home"],
                              what=["our granddaughter was born"], with_whom=jeroen),
                     activity("call", kind="communication", start="11:40", end="12:05", duration=25,
                              time_words="for 25 minutes", refer_as="the call", where=["home"],
                              what=["told them the news"], with_whom=siblings),
                     activity("talking on the phone", kind="communication", importance="minor", start="11:25",
                              end="11:35", duration=10, time_words="10 minutes", refer_as="the call",
                              where=["landline"], with_whom=[{"mention": "Jeroen", "person": "Jeroen"}]),
                     activity("talking on the phone", kind="communication", importance="minor", start="11:40",
                              end="12:05", duration=25, time_words="25 minutes", refer_as="the call",
                              where=["phone"], with_whom=[{"mention": "Annie", "person": "Annie"},
                                                          {"mention": "Kees", "person": "Kees"}])]))
        calls = sorted((e["start"], e["how_long"]) for e in self.agent.memory("s")["events"].values()
                       if e["event_type"] == "communication")
        self.assertEqual(calls, [("11:25", 10), ("11:40", 25)])
        late = next(e for e in self.agent.memory("s")["events"].values() if e["start"] == "11:40")
        self.assertEqual(sorted(late["with_whom"]), ["Annie", "Kees"])

    def test_went_to_sleep_read_twice_is_one_bedtime(self):
        # Live test as Henk, 8 December: "At 10:15 we went to sleep." gave 'sleeping' 20:15-21:15 and 'going to
        # sleep' 22:10; both were saved and the bedtime was asked again
        self.start_morning()
        self.say("Dinner at 6 in the evening, 45 minutes, with Gerda, at home, meatballs.", reading(new=[activity(
            "dinner", kind="meal", start="18:00", duration=45, what=["meatballs"], where=["home"],
            with_whom=[{"mention": "Gerda", "person": "Gerda"}])]))
        self.say("From 7 until 8:30 in the evening we watched TV, Gerda and I. At 10:15 we went to sleep.", reading(new=[
            activity("watching TV", kind="leisure", start="19:00", end="20:30", duration=90,
                     time_words="From 7 until 8:30", with_whom=[{"mention": "Gerda", "person": "Gerda"}]),
            activity("sleeping", kind="personal_care", importance="minor", start="20:15", end="21:15", duration=60,
                     time_words="at 10:15 we went to sleep", with_whom=[{"mention": "Gerda", "person": "Gerda"}]),
            activity("going to sleep", kind="personal_care", importance="minor", start="22:10", end="22:10",
                     time_words="At 10:15 we went to sleep")]))
        sleeps = [e for e in self.agent.memory("s")["events"].values() if "sleep" in e["event_label"]]
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(sleeps[0]["start"], "22:15")

    def test_correction_with_a_new_name_for_a_known_bedtime(self):
        # Live test as Henk, 8 December: after the summary, "we went to sleep together, Gerda and I" gave the known
        # 'sleeping' Gerda and also a new 'going to sleep' without a time, which was saved and asked about
        self.start_morning()
        self.say("Dinner at 6 in the evening, 45 minutes, with Gerda, at home, meatballs.", reading(new=[activity(
            "dinner", kind="meal", start="18:00", duration=45, what=["meatballs"], where=["home"],
            with_whom=[{"mention": "Gerda", "person": "Gerda"}])]))
        self.say("At 10:15 I went to sleep.", reading(new=[activity(
            "sleeping", kind="personal_care", importance="minor", start="22:15", time_words="At 10:15")]))
        sleeping = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "sleeping")
        gerda = [{"mention": "Gerda", "person": "Gerda"}]
        self.say("Almost right! We went to sleep together, Gerda and I.", reading(
            new=[activity("going to sleep", kind="personal_care", refer_as="went to sleep together",
                          with_whom=gerda)],
            updates=[update(sleeping, correction=True, end="22:15", with_whom=gerda)]))
        events = self.agent.memory("s")["events"]
        sleeps = [e for e in events.values() if "sleep" in e["event_label"]]
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(events[sleeping]["with_whom"], ["Gerda"])

    def test_cooked_food_in_the_name_is_not_asked(self):
        # Simple live test as Sara, 8 December: "I went home and cooked pasta." was asked "What did you cook?"
        self.start_morning()
        self.say("I worked at the office from 10 to 5.", reading(new=[activity(
            "work", kind="work", start="10:00", end="17:00", duration=420, where=["office"])]))
        self.say("I went home and cooked pasta. Then I watched a movie with my boyfriend Tom.", reading(new=[
            activity("cooking pasta", kind="meal", what=["pasta"], where=["home"]),
            activity("watching a movie", kind="leisure", where=["home"],
                     with_whom=[{"mention": "my boyfriend Tom", "person": "Tom"}])]))
        cooking = next(e for e in self.agent.memory("s")["events"].values() if e["event_label"] == "cooking pasta")
        self.assertEqual(cooking["what"], ["pasta"])

    def test_company_told_with_the_food_is_kept(self):
        # Simple live test as Sara, 8 December: asked how long dinner took and what she had, "Yes, about half an hour,
        # the pasta, with Tom." was then asked "Where was that, and was anyone with you?"
        self.start_morning()
        self.say("From 5:30 I cooked pasta at home, alone, 30 minutes.", reading(new=[activity(
            "cooking pasta", kind="meal", start="17:30", duration=30, what=["pasta"], where=["home"], alone=True)]))
        self.say("At 6 in the evening I had dinner.", reading(new=[activity("dinner", kind="meal", start="18:00")]))
        dinner = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "dinner")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": dinner,
                                                    "fields": ["how_long", "what"]}
        self.say("Yes, about half an hour, the pasta, with Tom.", reading("answer", updates=[update(
            dinner, start="18:00", duration=30, what=["pasta"], where=["home"],
            with_whom=[{"mention": "Tom", "person": "Tom"}])]))
        self.assertEqual(self.agent.memory("s")["events"][dinner]["with_whom"], ["Tom"])

    def test_device_told_with_a_known_range_is_kept(self):
        # Simple live test as Sara, 8 December: "the movie was from 7 to 9, on the TV" lost the TV
        self.start_morning()
        self.say("Then I watched a movie with my boyfriend Tom.", reading(new=[activity(
            "watching a movie", kind="leisure", with_whom=[{"mention": "my boyfriend Tom", "person": "Tom"}])]))
        movie = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "watching a movie")
        self.say("The movie was from 7 to 9 in the evening, on the TV.", reading(updates=[update(
            movie, start="19:00", end="21:00", duration=120, what=["the TV"],
            with_whom=[{"mention": "Tom", "person": "Tom"}])]))
        event = self.agent.memory("s")["events"][movie]
        self.assertEqual((event["start"], event["how_long"]), ("19:00", 120))
        self.assertIn("the TV", event["with_what"])

    def test_me_and_a_name_read_as_one_person(self):
        # Live test as Henk, 8 December: "Just me and Bobbie." saved the walk with 'me and Bobbie'
        self.start_morning()
        self.say("At 9:30 I walked the dog for 40 minutes.", reading(new=[activity(
            "walking the dog", kind="leisure", start="09:30", duration=40)]))
        walk = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "walking the dog")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": walk, "fields": ["with_whom"]}
        self.say("Just me and Bobbie.", reading(updates=[update(
            walk, with_whom=[{"mention": "me and Bobbie", "person": "me and Bobbie"}])]))
        self.assertEqual(self.agent.memory("s")["events"][walk]["with_whom"], ["Bobbie"])

    def test_there_was_no_activity_removes_it(self):
        # Live test as Henk, 8 December: "There was no visit from Gerda, she is my wife, she was just in bed. After
        # breakfast I read the newspaper until a quarter past nine." kept the 'visit from Gerda'
        self.start_morning()
        self.say("Gerda came by.", reading(new=[activity("visit from Gerda", kind="social", importance="minor",
                                                         with_whom=[{"mention": "Gerda", "person": "Gerda"}])]))
        visit = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "visit from Gerda")
        self.say("There was no visit from Gerda, she is my wife, she was just in bed. After breakfast I read the "
                 "newspaper until a quarter past nine.", reading(
                     new=[activity("reading the newspaper", kind="leisure", end="09:15")],
                     updates=[update(visit, correction=True, alone=True)]))
        labels = [e["event_label"] for e in self.agent.memory("s")["events"].values()]
        self.assertNotIn("visit from Gerda", labels)
        self.assertIn("reading the newspaper", labels)

    def denial_of_one_of_two(self, said):
        self.start_morning()
        self.say("Breakfast at 9:30 in the morning with Mehmet.", reading(new=[activity(
            "breakfast", kind="meal", start="09:30", duration=20, with_whom=[{"mention": "Mehmet", "person": "Mehmet"}])]))
        events = self.agent.memory("s")["events"]
        first = next(e for e in events.values() if e["event_label"] == "breakfast")
        # the live run had a second 'breakfast' at 21:20 (the dessert); copy it in as it was
        events["event9"] = dict(copy.deepcopy(first), start="21:20", end="21:30", what=["dessert"])
        self.assertEqual(len([e for e in self.agent.memory("s")["events"].values()
                              if e["event_label"] == "breakfast"]), 2)
        self.say(said, reading(updates=[]))
        return [e["start"] for e in self.agent.memory("s")["events"].values() if e["event_label"] == "breakfast"]

    def test_there_was_no_activity_in_a_part_of_the_day(self):
        # Live test as Sofia, 9 December: "There was no breakfast in the evening, that was the dessert of the dinner."
        # with breakfast known at 07:30 and at 21:20: nothing was removed
        self.assertEqual(self.denial_of_one_of_two(
            "There was no breakfast in the evening, that was the dessert of the dinner."), ["09:30"])

    def test_there_was_no_activity_at_a_clock(self):
        # Martín, 9 December: "there was no breakfast at 9:20" takes away the one at that time
        self.assertEqual(self.denial_of_one_of_two("There was no breakfast at 9:20."), ["09:30"])

    def emma_labels(self):
        return [(e["event_label"], e["start"]) for e in self.agent.memory("s")["events"].values()]

    def test_alarm_and_a_shower_read_twice(self):
        # Live test as Emma, 9 December: "My phone alarm woke me at 7:30. Then I took a shower for 20 minutes and got
        # dressed." gave 'phone alarm', 'shower' and 'taking a shower': the wake-up was a 'phone alarm' and two showers
        self.assertEqual(self.agent.start("s"), "Hi, I'm Leolani! What's your name?")
        self.say("I'm Emma", reading("answer", name="Emma"))
        self.say("My phone alarm woke me at 7:30. Then I took a shower for 20 minutes and got dressed.", reading(
            new=[activity("phone alarm", kind="personal_care", start="07:30", end="07:50", duration=20,
                          time_words="at 7:30"),
                 activity("shower", kind="personal_care", start="07:30", end="07:50", duration=20,
                          time_words="20 minutes"),
                 activity("taking a shower", kind="personal_care", start="07:50", end="08:10", duration=20,
                          time_words="for 20 minutes"),
                 activity("getting dressed", kind="personal_care", start="08:10", end="08:20", duration=10,
                          time_words="and got dressed")],
            updates=[update("waking up", start="07:30")]))
        labels = self.emma_labels()
        self.assertIn(("waking up", "07:30"), labels)
        self.assertFalse(any("alarm" in label for label, _ in labels), labels)
        self.assertEqual(len([l for l, _ in labels if "shower" in l]), 1, labels)

    def test_known_activity_named_again_and_a_call_at_its_clock(self):
        # Live test as Emma, 9 December: "Then the contract signing at the hospital. Right after, at 1:50, I
        # video-called my parents" made a second 'contract signing' and the call was guessed at 13:05
        self.start_morning()
        self.say("At 12:35 I had lunch on a bench with Mila, 25 minutes.", reading(new=[activity(
            "lunch", kind="meal", start="12:35", duration=25, with_whom=[{"mention": "Mila", "person": "Mila"}])]))
        self.say("At 1:05 I signed my internship contract with Dr. Bakker at the hospital, 40 minutes.", reading(
            new=[activity("signing internship contract", kind="work", start="13:05", duration=40,
                          with_whom=[{"mention": "Dr. Bakker", "person": "Dr Bakker"}])]))
        self.say("Then the contract signing at the hospital. Right after, at 1:50, I video-called my parents on my phone "
                 "outside the hospital to tell them, 15 minutes.", reading(new=[
                     activity("lunch", kind="meal", with_whom=[{"mention": "Mila", "person": "Mila"}]),
                     activity("contract signing", kind="work",
                              with_whom=[{"mention": "Dr. Bakker", "person": "Dr Bakker"}]),
                     activity("video-call", kind="communication",
                              with_whom=[{"mention": "my parents", "person": "my parents"}])]))
        labels = self.emma_labels()
        self.assertEqual(len([l for l, _ in labels if "contract" in l]), 1, labels)
        self.assertEqual(len([l for l, _ in labels if "lunch" in l]), 1, labels)
        self.assertIn(("video-call", "13:50"), labels)

    def test_after_a_known_activity_at_a_clock(self):
        # Live test as Emma, 9 December: "After the gym, at 6:15, I cooked the dinner ... 40 minutes" made a second
        # 'going to the gym' at 18:15 and the cooking 16:45 by Qwen
        self.start_morning()
        self.say("At 5 I went to a spinning class at the sports centre, 45 minutes.", reading(new=[activity(
            "spinning class", kind="sport", start="17:00", duration=45, where=["sports centre"])]))
        self.say("After the gym, at 6:15, I cooked the dinner in our kitchen with Lotte, pasta with vegetables in the "
                 "oven, 40 minutes.", reading(new=[
                     activity("going to the gym", kind="sport", start="18:15", time_words="After the gym, at 6:15"),
                     activity("cooking", kind="household", start="16:45", end="17:25", duration=40,
                              time_words="after the gym, at 6:15", what=["pasta", "vegetables"],
                              with_whom=[{"mention": "Lotte", "person": "Lotte"}])]))
        labels = self.emma_labels()
        self.assertFalse(any("gym" in l for l, _ in labels), labels)
        self.assertIn(("cooking", "18:15"), labels)

    def test_dishes_read_at_8_and_at_20(self):
        # Live test as Emma, 9 December: "At 8 Ahmed and I did the dishes in the kitchen, 20 minutes" after dinner
        # gave 'dishes' at 20:00 and 'doing the dishes' at 08:00
        self.start_morning()
        self.say("Dinner was at 7 in the evening with Lotte and Ahmed, an hour.", reading(new=[activity(
            "dinner", kind="meal", start="19:00", duration=60,
            with_whom=[{"mention": "Lotte", "person": "Lotte"}, {"mention": "Ahmed", "person": "Ahmed"}])]))
        self.say("At 8 Ahmed and I did the dishes in the kitchen, 20 minutes. Then from 8:30 I watched a crime series "
                 "on my laptop in my bedroom for an hour and a half.", reading(new=[
                     activity("dishes", kind="household", start="20:00", end="20:20", duration=20,
                              with_whom=[{"mention": "Ahmed", "person": "Ahmed"}]),
                     activity("doing the dishes", kind="household", start="08:00", end="08:20", duration=20,
                              time_words="At 8", with_whom=[{"mention": "Ahmed", "person": "Ahmed"}]),
                     activity("watching series", kind="leisure", start="20:30", end="22:00", duration=90)]))
        labels = self.emma_labels()
        self.assertEqual(len([l for l, _ in labels if "dishes" in l]), 1, labels)

    def test_two_denials_and_what_it_was_instead(self):
        # Live test as Emma, 9 December: "There was no breakfast at 10:50, that was a coffee break. And there was no
        # gym at 6:15, the spinning class at 5 was the gym." took out the breakfast only, and the coffee break was lost
        self.start_morning()
        self.say("At 9:30 I had breakfast with Lotte, 20 minutes.", reading(new=[activity(
            "breakfast", kind="meal", start="09:30", duration=20, with_whom=[{"mention": "Lotte", "person": "Lotte"}])]))
        events = self.agent.memory("s")["events"]
        first = next(e for e in events.values() if e["event_label"] == "breakfast")
        events["event30"] = dict(copy.deepcopy(first), start="10:50", end="11:05", what=["cappuccino"], with_whom=["Mila"])
        self.say("At 5 I went to a spinning class at the sports centre, 45 minutes.", reading(new=[activity(
            "spinning class", kind="sport", start="17:00", duration=45)]))
        events = self.agent.memory("s")["events"]
        spinning = next(e for e in events.values() if e["event_label"] == "spinning class")
        events["event91"] = dict(copy.deepcopy(spinning), event_label="going to the gym", refer_as="going to the gym",
                                start="18:15", end="19:00")
        self.say("There was no breakfast at 10:50, that was a coffee break. And there was no gym at 6:15, the spinning "
                 "class at 5 was the gym.", reading(
                     new=[activity("coffee break", kind="meal", start="10:50", end="10:55", duration=5,
                                   time_words="from 10:50 to 10:55")],
                     updates=[update("event30", correction=True, start="10:50", end="11:05", duration=15)]))
        days = [(e["event_label"], e["start"]) for e in self.agent.memory("s")["events"].values()]
        self.assertIn(("coffee break", "10:50"), days)
        self.assertIn(("breakfast", "09:30"), days)
        self.assertNotIn(("going to the gym", "18:15"), days)
        self.assertIn(("spinning class", "17:00"), days)
        self.assertEqual(len([d for d in days if d[1] == "10:50"]), 1, days)

    def test_not_a_person_takes_them_off(self):
        # Live test as Sofia, 9 December: "the video call was with my own mother Elena and the kids, not Mehmet's
        # mother" added Elena and kept Mehmet's mother
        self.start_morning()
        self.say("At 9:30 in the evening we video-called the family, 15 minutes.", reading(new=[activity(
            "videoing call", kind="communication", start="21:30", duration=15,
            with_whom=[{"mention": "Mehmet's mother and the kids", "person": "Mehmet's mother and the kids"}])]))
        call = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "videoing call")
        self.say("And the video call was with my own mother Elena and the kids, not Mehmet's mother.", reading(
            updates=[update(call, with_whom=[{"mention": "my own mother Elena", "person": "Elena"}])]))
        people = self.agent.memory("s")["events"][call]["with_whom"]
        self.assertFalse(any("Mehmet" in p for p in people), people)
        self.assertTrue(any("Elena" in p for p in people), people)
        self.assertTrue(any("kids" in p for p in people), people)

    def test_my_mum_is_not_someone_elses_mother(self):
        # Live test as Sofia, 9 December: "video-called my mum and the kids" was read as "Mehmet's mother and the
        # kids", and that company also went onto the walk home
        self.start_morning()
        self.say("The dinner started at 7:30 at the restaurant by the Maas with Mehmet, until about 9:15.", reading(
            new=[activity("dinner", kind="meal", start="19:30", end="21:15",
                          with_whom=[{"mention": "Mehmet", "person": "Mehmet"}])]))
        self.say("At 9:30, outside on the quay, Mehmet and I video-called my mum and the kids on my phone to tell them "
                 "the news, 15 minutes. Then we walked home along the river and went to bed around 10:15.", reading(new=[
                     activity("video-call", kind="communication", start="21:30", end="21:45", duration=15,
                              what=["the news"], with_whom=[{"mention": "my mum and the kids",
                                                              "person": "Mehmet's mother and the kids"}]),
                     activity("walking", kind="leisure", start="21:45", end="22:00", duration=15,
                              description="walked home along the river")]))
        events = self.agent.memory("s")["events"].values()
        everyone = [p for e in events for p in e["with_whom"]]
        self.assertFalse(any("Mehmet's" in p for p in everyone), everyone)
        call = next(e for e in events if "call" in e["event_label"])
        self.assertTrue(any("mum" in p for p in call["with_whom"]), call["with_whom"])
        # ("Mehmet and I video-called": Mehmet was there too, and 'video-called' is past: the call keeps its 21:30)
        self.assertIn("Mehmet", call["with_whom"])
        self.assertEqual(call["start"], "21:30")
        # ('we walked home' is Mehmet and the person, not the ones called)
        walk = next(e for e in events if e["event_label"] == "walking")
        self.assertEqual(walk["with_whom"], ["Mehmet"])

    def test_title_dot_is_no_sentence_end(self):
        # Live test as Daan, 8 December: "At 9:15 Dr. Visser came for the doctor's visit" lost its 9:15
        self.start_morning()
        self.say("At 9:15 Dr. Visser came for the doctor's visit, an hour. Then at 10:20 I had a coffee break with "
                 "Ingrid, 15 minutes.", reading(new=[
                     activity("doctor's visit", kind="work", start="09:15", end="10:15", duration=60,
                              with_whom=[{"mention": "Dr Visser", "person": "Dr Visser"}]),
                     activity("coffee break", kind="meal", importance="minor", start="10:20", duration=15,
                              with_whom=[{"mention": "Ingrid", "person": "Ingrid"}])]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(by["doctor's visit"]["start"], "09:15")

    def test_one_activity_read_twice_is_saved_once(self):
        # Live test as Daan, 8 December: 'handover' and 'shift handover', both 07:00-07:30, were saved twice
        self.start_morning()
        self.say("At 7 I had the handover with the night nurse Fatima, half an hour.", reading(new=[
            activity("handover", kind="health", importance="minor", start="07:00", end="07:30", duration=30,
                     alone=True, refer_as="the handover"),
            activity("shift handover", kind="work", start="07:00", end="07:30", duration=30, refer_as="the handover",
                     with_whom=[{"mention": "the night nurse Fatima", "person": "Fatima"}])]))
        events = list(self.agent.memory("s")["events"].values())
        handovers = [e for e in events if "handover" in e["event_label"]]
        self.assertEqual(len(handovers), 1)
        self.assertTrue(handovers[0]["with_whom"])

    def test_one_named_out_of_a_group_is_her_own_chain(self):
        # Martín's spoken day, 8 December: "my colleague Sara" after "my colleagues" was saved as the colleagues
        self.start_morning()
        self.say("From 10 to 12 I worked at the office with my colleagues.", reading(new=[activity(
            "working", kind="work", start="10:00", end="12:00", duration=120, where=["office"],
            with_whom=[{"mention": "my colleagues", "person": "my colleagues"}])]))
        self.say("At 12 I had lunch with my colleague Sara.", reading(new=[activity(
            "lunch", kind="meal", start="12:00", duration=30, what=["salad"],
            with_whom=[{"mention": "my colleague Sara", "person": "Sara"}])]))
        chains = d.export_day(self.agent.memory("s"))["coreference_chains"]
        sara = [c for c in chains if any(m["mention"] == "Sara" for m in c["mentions"])]
        self.assertEqual(len(sara), 1)
        self.assertEqual([m["mention"] for m in sara[0]["mentions"]], ["Sara"])

    def test_work_told_after_the_train_is_not_the_train(self):
        # Martín's spoken day, 8 December: asked what came after "train to office", "From 9 to 1, I worked at the
        # office" was read as the times of the train (its destination named the office). It is asked again and
        # the work is a new activity; the train keeps no work times.
        self.agent.start("s")
        self.say("I'm Martín", reading("answer", name="Martín"))
        self.say("I woke up at 7:30.", reading(new=[activity(
            "waking up", kind="personal_care", importance="minor", start="07:30")]))
        self.say("I had breakfast at 8, about 15 minutes, yogurt with fruit, alone at home.", reading(new=[activity(
            "breakfast", kind="meal", start="08:00", duration=15, what=["yogurt with fruit"], where=["home"],
            alone=True)]))
        self.say("Then I took the train to the office.", reading(new=[activity(
            "train to office", kind="travel", importance="minor", description="took the train to the office")]))
        train = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "train to office")
        self.say("From 9 to 1, I worked at the office with my colleagues.", reading("story", updates=[update(
            train, start="09:00", end="13:00", duration=240, where=["office"], time_words="from 9 to 1",
            what=["worked at the office with my colleagues"],
            with_whom=[{"mention": "my colleagues", "person": "my colleagues"}])]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertNotEqual(by["train to office"]["start"], "09:00")
        self.assertEqual((by["working"]["start"], by["working"]["how_long"]), ("09:00", 240))
        self.assertTrue(by["working"]["with_whom"])

    def test_spoken_day_of_ines(self):
        # Martín's spoken test with Inés, 8 December: a garbled answer, a denied guess, times said bit by bit, cooking
        # and then dinner, and "I don't know." at the summary
        self.start_morning()
        reply = self.say("Hada Sour", reading("small_talk"))
        self.assertIn("after waking up", reply)
        self.say("At 1 I had lunch with Lucia at home for 40 minutes.", reading(new=[activity(
            "lunch", kind="meal", start="13:00", duration=40, time_words="at 1, 40 minutes", where=["home"],
            with_whom=[{"mention": "Lucia", "person": "Lucia"}])]))
        lunch = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "lunch")
        reply = self.say("Rice with vegetables.", reading("answer", updates=[update(lunch, what=["rice", "vegetables"])]))
        self.say("We had an app in the coach.", reading("answer", new=[activity(
            "studying", kind="study", importance="minor", description="had an app in the coach")]))
        ref = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "studying")
        reply = self.say("Did not study.", reading("small_talk", updates=[update(ref, start="13:40")]))
        events = self.agent.memory("s")["events"]
        self.assertNotIn("studying", [e["event_label"] for e in events.values()])
        self.assertIn("lunch", reply)
        self.say("At 3 we had a coffee in a cafeteria.", reading(new=[activity(
            "coffee", kind="meal", importance="minor", where=["cafeteria"])]))
        coffee = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "coffee")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": coffee,
                                                   "fields": ["start", "how_long"]}
        self.say("Coffee was at 5 pm and it took 45 minutes", reading("answer", updates=[update(
            coffee, start="15:00", duration=45, time_words="at 5 pm, 45 minutes")]))
        events = self.agent.memory("s")["events"]
        self.assertEqual((events[coffee]["start"], events[coffee]["how_long"]), ("17:00", 45))
        reply = self.say("I cooked dinner with my roommate Tom", reading(new=[activity(
            "cooking", kind="meal", description="cooked dinner with my roommate Tom", time_words="till 7:30 pm",
            with_whom=[{"mention": "my roommate Tom", "person": "Tom"}])]))
        self.assertIn("And what did you cook?", reply)              # asked right then (Martín, 8 December)
        cooking = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "cooking")
        reply = self.say("Started cooking at 7:30 and took half a an hour", reading("answer", updates=[update(
            cooking, start="19:30", duration=30, time_words="Started cooking at 7:30 and took half a an hour")]))
        self.say("We had dinner with Tom and Lucia.", reading(new=[activity(
            "dinner", kind="meal", start="19:30", duration=30, time_words="Started cooking at 7:30 and took half an hour",
            with_whom=[{"mention": "Tom", "person": "Tom"}, {"mention": "Lucia", "person": "Lucia"}])]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual((by["cooking"]["start"], by["cooking"]["how_long"]), ("19:30", 30))
        self.assertIn("dinner", by)
        self.assertNotEqual(by["dinner"]["start"], "19:30")
        # Before the summary, the food of each meal not told yet, one at a time (the example days keep it in 'what')
        # (the dinner's food was not asked when it was told: it is asked before the summary)
        dinner = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "dinner")
        reply = self.say("That's all.", reading("finish"))
        self.assertEqual(reply, "What did you have for dinner?")
        reply = self.say("Pasta.", reading("answer", updates=[update(dinner, what=["pasta"])]))
        self.assertIn("Is anything missing", reply)
        events = self.agent.memory("s")["events"]
        self.assertEqual((events[lunch]["what"], events[dinner]["what"]), (["rice", "vegetables"], ["pasta"]))
        reply = self.say("I don't know.", reading("dont_know", updates=[update(cooking)]))
        self.assertIn("Bye", reply)

    def test_food_is_asked_when_the_meal_is_told(self):
        # Martín, 8 December: "si digo que he desayunado a las 9, que me pregunte qué he desayunado y cuánto ha durado"
        self.start_morning()
        reply = self.say("I had breakfast at 9:30.", reading(new=[activity(
            "breakfast", kind="meal", start="09:30", time_words="at 9:30")]))
        self.assertTrue(reply.endswith("And what did you have?"), reply)
        self.assertIn("how long", reply.lower())
        ref = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "breakfast")
        self.say("20 minutes, toast and coffee.", reading("answer", updates=[update(
            ref, duration=20, what=["toast", "coffee"])]))
        event = self.agent.memory("s")["events"][ref]
        self.assertEqual((event["how_long"], event["what"]), (20, ["toast", "coffee"]))

    def test_roles_of_the_example_days_are_asked(self):
        # The example days fill 'with_what' for 90 and 'what' for 67 of their 100 events; Leolani saved almost none
        # (8 December). The vehicle of a trip comes from its name; what the main activities were about is asked at the
        # end, at most three besides the meals, and not of someone leaving.
        self.start_morning()
        self.say("At 9:30 I took the bus to university.", reading(new=[activity(
            "taking the bus to university", kind="travel", importance="minor", start="09:30", duration=20)]))
        # (asked when told, Martín's spoken day 8 December: "que las preguntas las haga en el momento")
        reply = self.say("From 10 to 12 I worked at the library, alone.", reading(new=[activity(
            "working", kind="work", start="10:00", end="12:00", duration=120, where=["library"], alone=True)]))
        self.assertEqual(reply, "And working: what did you work on, and what did you use for it?")
        working = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "working")
        reply = self.say("My thesis, on my laptop.", reading("answer", updates=[update(
            working, what=["thesis"], with_what=["laptop"])]))
        event = self.agent.memory("s")["events"][working]
        self.assertEqual((event["what"], event["with_what"]), (["thesis"], ["laptop"]))
        reply = self.say("From 4 to 5 I went shopping alone at the market.", reading(new=[activity(
            "shopping", kind="shopping", importance="minor", start="16:00", end="17:00", duration=60,
            where=["market"], alone=True)]))
        self.assertEqual(reply, "And shopping: what did you buy?")
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(by["taking the bus to university"]["with_what"], ["bus"])
        # What was not answered then is not asked again at the end
        reply = self.say("That's all.", reading("finish"))
        self.assertIn("evening", reply)
        reply = self.say("Nothing, really.", reading("finish"))
        self.assertIn("Thanks for telling me about your day", reply)
        # A meeting is asked what it was about (a missed one comes before the summary: the series of the full day
        # script)
        self.setUp()
        self.start_morning()
        reply = self.say("At 10 I had a meeting with my team.", reading(new=[
            activity("meeting", kind="work", start="10:00", with_whom=[{"mention": "my team", "person": "my team"}])]))
        self.assertTrue(reply.endswith("And what was the meeting about?"), reply)

    def test_bare_lengths_and_ends_go_to_what_was_asked(self):
        # Martín's spoken test with Inés, 8 December: "till 7:30 pm." after YouTube, "It takes me 15 minutes." after
        # going back home, and "takes us 30 minutes to get there" said of the gym
        self.start_morning()
        self.say("After the gym, I went back home.", reading(new=[activity(
            "returning home", kind="travel", importance="minor", start="10:30", description="went back home")]))
        self.say("It takes me 15 minutes.", reading("small_talk"))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(by["returning home"]["how_long"], 15)
        self.say("At 6 I was watching YouTube", reading(new=[activity(
            "watching youtube", kind="leisure", importance="minor", start="18:00", time_words="at 6")]))
        ref = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "watching youtube")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": ref, "fields": ["how_long"]}
        self.say("till 7:30 pm.", reading("answer"))
        event = self.agent.memory("s")["events"][ref]
        self.assertEqual(d.interval(event)[1] % (24 * 60), 19 * 60 + 30)

    def test_preparing_a_meal_is_not_the_meal(self):
        # Simulated spoken test, 8 December: "And at 7.45, I prepared dinner" read as 'dinner'; but "Agnieszka cooked
        # pierogi, we ate at 18:00" read as 'dinner' is the dinner (live chat 47)
        made = d.clean_reading(reading(new=[activity("dinner", kind="meal", description="prepared dinner")]))
        eaten = d.clean_reading(reading(new=[activity("dinner", kind="meal", description="cooked pierogi at 18:00")]))
        self.assertEqual(made["new_activities"][0]["label"], "preparing dinner")
        self.assertEqual(eaten["new_activities"][0]["label"], "dinner")

    def test_coffee_made_for_breakfast_is_part_of_it(self):
        # Martín's spoken test, 8 December: "I made coffee and had breakfast at home, alone." saved 'making coffee
        # (time unknown)' next to the breakfast
        self.start_morning()
        self.say("I made coffee and had breakfast at home, alone.", reading(new=[
            activity("making coffee", kind="personal_care", importance="minor"),
            activity("breakfast", kind="meal", where=["home"], alone=True)]))
        events = list(self.agent.memory("s")["events"].values())
        self.assertEqual([e["event_label"] for e in events], ["waking up", "breakfast"])
        self.assertEqual(events[1]["what"], ["coffee"])

    def test_a_task_is_not_a_place(self):
        # Martín's spoken test, 8 December: "I worked on a group project from 2 to 5" saved 'working (at the group
        # project)'; and 'lecture with my classmates' was saved in the lecture's 'what'
        self.start_morning()
        self.say("I had a lecture from 10 to 12 with my classmates.", reading(new=[activity(
            "lecture", kind="study", start="10:00", end="12:00", duration=120, what=["lecture with my classmates"],
            with_whom=[{"mention": "my classmates", "person": "classmates"}])]))
        self.say("In the afternoon I worked on a group project from 2 to 5.", reading(new=[activity(
            "working", kind="study", start="14:00", end="17:00", duration=180, where=["the group project"])]))
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(by["lecture"]["what"], [])
        self.assertEqual(by["working on the group project"]["what"], ["group project"])
        self.assertNotIn("group project", " ".join(by["working on the group project"]["where"]))

    def test_wake_up_told_with_the_name_is_kept(self):
        # Live test 3 December: "Hi, I'm Martin. I woke up at 9." -> only the name was kept, wake-up asked again
        self.agent.start("s")
        reply = self.say("Hi, I'm Martin. I woke up at 9.", reading("answer", name="Martin"))
        events = list(self.agent.memory("s")["events"].values())
        self.assertEqual([(e["event_label"], e["start"]) for e in events], [("waking up", "09:00")])
        self.assertNotIn("wake up", reply)

    def test_until_ends_chain_the_morning(self):
        # Live test 3 December: after "breakfast with Ines until 10:15 and then studied at home until 1"
        # Leolani asked "What time was studying, and how long did it take?"
        self.start_morning()
        self.say("I relaxed in bed from 9:30 to 9:45.", reading(new=[activity(
            "relaxing", kind="leisure", importance="minor", start="09:30", end="09:45", duration=15)]))
        reply = self.say("I had breakfast with Ines until 10:15 and then studied at home until 1.", reading(new=[
            activity("breakfast", kind="meal", with_whom=[{"mention": "Ines", "person": "Ines"}]),
            activity("studying", kind="study", where=["home"], description="studied at home")]))
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual((events["breakfast"]["start"], events["breakfast"]["how_long"]), ("09:45", 30))
        self.assertEqual((events["studying"]["start"], events["studying"]["how_long"]), ("10:15", 165))
        self.assertNotIn("What time was studying", reply)

    def test_evening_hour_and_meal_after_cooking(self):
        # Live test 3 December: "At 8 I cooked pasta and we ate together for half an hour" after an evening
        # relaxing -> cooking at 08:00 with the meal's 30 minutes, and no dinner
        self.start_morning()
        self.say("I studied from 10 until 7 in the evening.", reading(new=[activity(
            "studying", kind="study", start="10:00", end="19:00", duration=540)]))
        self.say("At 8 I cooked pasta and we ate together for half an hour.", reading(new=[activity(
            "cooking pasta", kind="household", start="08:00", duration=30, description="cooked pasta")]))
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual((events["cooking pasta"]["start"], events["cooking pasta"]["how_long"]), ("20:00", None))
        self.assertEqual(events["dinner"]["how_long"], 30)

    def test_bedtime_and_meal_duration_read_by_python(self):
        # Live test 3 December: "we ate together for half an hour" lost when Qwen gave no duration, and
        # "I watched a series and went to bed at 11" saved as a series at 23:00 without going to bed
        self.start_morning()
        self.say("I studied from 10 until 7 in the evening.", reading(new=[activity(
            "studying", kind="study", start="10:00", end="19:00", duration=540)]))
        self.say("At 8 I cooked pasta and we ate together for half an hour.", reading(new=[activity(
            "cooking pasta", kind="meal", description="cooked pasta")]))
        self.say("I watched a series and went to bed at 11.", reading(new=[activity(
            "watching a series", kind="leisure", start="23:00", description="watched a series")]))
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(events["dinner"]["how_long"], 30)
        self.assertEqual(events["cooking pasta"]["start"], "20:00")
        self.assertIsNone(events["watching a series"]["start"])
        self.assertEqual(events["going to bed"]["start"], "23:00")

    def test_retold_morning_time_is_not_moved_to_the_evening(self):
        # Bench r9: "I attended my lecture from 9:00 to 10:45" told again later became a lecture at 21:00-22:45
        self.start_morning()
        self.say("I had a lecture from 9:30 to 10:45.", reading(new=[activity(
            "lecture", kind="study", start="09:30", end="10:45", duration=75)]))
        self.say("Then lunch from 12:30 to 13:00.", reading(new=[activity(
            "lunch", kind="meal", start="12:30", end="13:00", duration=30)]))
        self.say("I attended my lecture from 9:30 to 10:45.", reading(new=[activity(
            "attending a lecture", kind="study", start="09:30", end="10:45", duration=75)]))
        starts = [e["start"] for e in self.agent.memory("s")["events"].values()]
        self.assertNotIn("21:30", starts)

    def test_answer_about_a_known_activity_does_not_copy_it(self):
        # Bench r9, Henk: "I was with my dog Bobbie again" created a second walk, and "I was alone while reading
        # the newspaper and doing the crossword puzzle" two more activities
        self.start_morning()
        self.say("I walked the dog for 40 minutes.", reading(new=[activity("walk", kind="pet_care", duration=40)]))
        walk = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "walk")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": walk, "fields": ["with_whom"]}
        self.say("I was with my dog Bobbie again. He always needs his morning walk.", reading("answer", new=[
            activity("taking a walk", kind="pet_care", with_whom=[{"mention": "my dog Bobbie", "person": "Bobbie"}])]))
        self.say("Then I read the newspaper and did a crossword puzzle for 45 minutes.", reading(new=[activity(
            "reading newspaper and doing crossword puzzle", kind="leisure", duration=45)]))
        paper = next(r for r, e in self.agent.memory("s")["events"].items() if "newspaper" in e["event_label"])
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": paper, "fields": ["with_whom"]}
        self.say("I was alone while reading the newspaper and doing the crossword puzzle.", reading("answer", new=[
            activity("reading the newspaper", kind="leisure", alone=True),
            activity("doing a crossword puzzle", kind="leisure", alone=True)]))
        labels = [e["event_label"] for e in self.agent.memory("s")["events"].values()]
        self.assertEqual(labels, ["waking up", "walk", "reading newspaper and doing crossword puzzle"])

    def test_same_time_retold_with_more_words_is_not_saved_twice(self):
        # Bench r9, Daan/Henk: "discharge" / "discharging a patient", "reading" / "reading a thriller novel" at the
        # same time were saved twice; "hearing the news" and "spreading the news" stay two activities
        self.start_morning()
        self.say("At 10 I went running for 45 minutes.", reading(new=[activity(
            "running", kind="sport", start="10:00", duration=45)]))
        self.say("Yes, from 10 to 10:45 I was going running in the park.", reading(new=[activity(
            "going running", kind="sport", start="10:00", end="10:45", duration=45)]))
        self.say("At 11:25 I heard the news, and at 11:40 I spread the news.", reading(new=[
            activity("hearing the news", kind="communication", start="11:25"),
            activity("spreading the news", kind="communication", start="11:40")]))
        labels = [e["event_label"] for e in self.agent.memory("s")["events"].values()]
        self.assertEqual(labels, ["waking up", "running", "hearing the news", "spreading the news"])

    def test_activity_named_after_after_is_only_a_reference(self):
        # Bench r9, Daan: "After cycling to the hospital, I had a shift handover from 07:00 to 07:30" saved the ride
        # a second time with the handover's times
        self.start_morning()
        self.say("I cycled to the hospital.", reading(new=[activity(
            "cycling to the hospital", kind="travel", importance="minor")]))
        self.say("After cycling to the hospital, I had a shift handover from 10:00 to 10:30.", reading(new=[
            activity("cycling to the hospital", kind="travel", start="10:00", end="10:30", duration=30),
            activity("shift handover", kind="work")]))
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        labels = [e["event_label"] for e in self.agent.memory("s")["events"].values()]
        self.assertEqual(labels.count("cycling to the hospital"), 1)
        self.assertEqual(events["shift handover"]["start"], "10:00")

    def test_same_story_told_again_does_not_loop(self):
        # Bench r10q, Emma terse: "Went to the library for a meeting" (the known meeting) again and again, and
        # Leolani asked "What came next after lunch?" 21 times
        self.start_morning()
        self.say("Meeting from 10 to 11.", reading(new=[activity("meeting", kind="work", start="10:00", duration=60)]))
        self.say("Lunch at 12, 30 minutes.", reading(new=[activity("lunch", kind="meal", start="12:00", duration=30)]))
        meeting = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "meeting")
        replies = [self.say("Went to the library for a meeting.", reading(updates=[update(meeting, where=["library"])]))
                   for _ in range(5)]
        # At most two "after lunch" in a row, then the next part of the day
        self.assertIn("afternoon", " ".join(replies).lower(), replies)
        self.assertLessEqual(sum("after lunch" in r.lower() for r in replies), 2, replies)

    def test_reaction_is_not_an_hour_or_a_repeat(self):
        # Live test 3 December: "Oh nice, at 9!" and "That's a good workout!" twice in a row
        state = new_state("s")
        state["turns"] = [{"turn_id": 1, "speaker": "agent",
                           "utterance": "That's a good workout! How did the rest of your day go after that?"}]
        goal = {"kind": "continue"}
        self.assertEqual(check_reply("Oh nice, at 9! And after waking up, what did you do?", "I woke up at 9",
                                     goal, state, True), "And after waking up, what did you do?")
        self.assertEqual(check_reply("That's a good workout! What came next after relaxing?", "I relaxed",
                                     goal, state, True), "What came next after relaxing?")

    def test_speech_recognition_clocks(self):
        # Whisper (the platform's ASR) writes clocks as "840", "nine fifteen" and "a.m." (ASR-style chats, 7 December:
        # the turns with them were lost)
        cases = {"I woke up at nine fifteen.": "I woke up at 9:15.",
                 "up at seven forty five": "up at 7:45",
                 "breakfast at eight oh five": "breakfast at 8:05",
                 "from two to three thirty": "from 2 to 3:30",
                 "I got to the office at 840 and had a meeting until 1030.":
                     "I got to the office at 8:40 and had a meeting until 10:30.",
                 "at 930 am": "at 9:30 am",
                 "My shift was from 8 a.m. to 4 p.m. Then I left.": "My shift was from 8 am to 4 pm. Then I left.",
                 # amounts stay
                 "I ran 100 km": "I ran 100 km",
                 "I had two ten minute breaks": "I had two ten minute breaks",
                 "I walked about 200 steps": "I walked about 200 steps"}
        for said, read in cases.items():
            self.assertEqual(d.normalize_times(said), read)

    def test_bare_greeting_first_asks_the_name(self):
        # Live test 7 December, Leolani's chat UI: the person opens with "Hi" (no /start) and got "What time did you
        # wake up today?" without being asked the name
        reply = self.agent.respond("g", "Hi")
        self.assertIn("name", reply.lower())
        self.assertEqual([t["speaker"] for t in self.agent.memory("g")["turns"]], ["user", "agent"])

    def test_a_few_words_caught_first_ask_the_name(self):
        # Speech test, 8 December: a new conversation opened with what the microphone caught ("Bye.", "and") and got
        # "How about lunchtime, what did you do around noon?"
        for first in ("Bye.", "and", "Okay."):
            with self.subTest(first=first):
                self.assertIn("name", self.agent.respond("w-" + first, first).lower())

    def test_day_closed_in_its_last_sentence_ends(self):
        # Speech test, 7 December: "... I went to bed at 11. That's it." got "And the meeting from 2 to 3 pm: were
        # you with anyone?"; "That's all, bye." the same
        for closing in ("That's it.", "That's all, bye."):
            with self.subTest(closing=closing):
                self.tearDown()
                self.setUp()
                self.start_morning()
                self.say("I worked from 10 to 6.", reading(new=[activity(
                    "working", kind="work", start="10:00", end="18:00", duration=480)]))
                reply = self.say(f"Then we watched TV and I went to bed at 11. {closing}", reading(new=[
                    activity("watching TV", kind="leisure"),
                    activity("going to bed", kind="sleep", importance="minor", start="23:00")]))
                # (what the work and the TV were about is asked first, but not of someone saying bye)
                if "bye" not in closing:
                    self.assertTrue(self.FOOD_QUESTION.match(reply), reply)
                    reply = self.say_recorded("I don't remember.", reading("dont_know"))
                self.assertEqual(self.agent.memory("s")["agenda"]["goal"]["kind"], "finish")
                self.assertIn("going to bed", reply)
        # (not when the day goes on: "That's it for work. Then I went home.")
        self.tearDown()
        self.setUp()
        self.start_morning()
        self.say("I worked from 10 to 6. That's it for work.", reading(new=[activity(
            "working", kind="work", start="10:00", end="18:00", duration=480)]))
        self.assertNotEqual(self.agent.memory("s")["agenda"]["goal"]["kind"], "finish")

    def test_message_cut_at_a_pause_waits_for_the_rest(self):
        # Speech test, 7 December: "And then I..." / "went for a run in the park." (the ASR splits at pauses); the
        # fragment got "How about lunchtime, what did you do around noon?" and the run was lost
        self.start_morning()
        self.assertEqual(self.agent.respond("s", "And then I..."), "Mm-hm?")
        self.assertEqual(self.llm.readings, [])
        self.say("went for a run in the park.", reading(new=[activity("run", kind="sport", where=["park"])]))
        log = (self.agent.folder("s") / "readings.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(log[-1])["text"], "And then I went for a run in the park.")
        utterances = [t["utterance"] for t in self.agent.memory("s")["turns"]]
        self.assertEqual(utterances[-4:-1], ["And then I...", "Mm-hm?", "went for a run in the park."])
        # (a full sentence is not a fragment)
        self.say("I ran for half an hour.", reading(updates=[update("event2", duration=30)]))
        self.assertNotIn("fragment", self.agent.memory("s")["agenda"])
        # Speech test, 8 December: "It started around" / "7:40." and "it took around" / "20 minutes."
        for cut in ("It started around", "It started at 8 and it took around", "I was there for"):
            with self.subTest(cut=cut):
                self.assertEqual(self.agent.respond("s", cut), "Mm-hm?")
                self.say("20 minutes.", reading(updates=[update("event2", duration=20)]))

    def test_photo_during_a_photo_question_waits(self):
        # Live test as Daan, 8 December: the second photo came in while the first was asked about; both questions
        # were sent at once and the answer about the lunch went to the street scene
        canteen = "Three medical staff members in scrubs are seated at a table in a hospital cafeteria."
        street = "An emergency scene on a city street where a man is lying injured on the ground."
        self.agent.see("s", canteen)
        self.say("Hi, I'm Daan.", reading("answer", name="Daan"))
        self.assertIsNone(self.agent.see("s", street))
        reply = self.say("That's my lunch in the canteen with Ingrid at 12:15, for half an hour, tomato soup.",
                         reading(new=[activity("lunch", kind="meal", start="12:15", duration=30, what=["tomato soup"],
                                               with_whom=[{"mention": "Ingrid", "person": "Ingrid"}])]))
        self.assertIn("next photo", reply)
        state = self.agent.memory("s")
        lunch = next(r for r, e in state["events"].items() if e["event_label"] == "lunch")
        self.assertEqual([p["events"] for p in state["photos"]][0], [lunch])

    def test_photo_during_the_wake_question_asks_it_again(self):
        # Live test as Henk, 8 December: the dinner photo came in right after "What time did you wake up today?";
        # after the photo's questions the conversation went on in the afternoon and ended without the morning
        hospital = "A family gathers around a newborn baby in a hospital room."
        dinner = "An elderly couple sits at a dining table."
        self.agent.see("s", hospital)
        self.say("I'm Henk.", reading("answer", name="Henk"))
        reply = self.say("I met my granddaughter there from 2:35 in the afternoon for an hour and a half, with Gerda.",
                         reading(new=[activity("meeting the granddaughter", kind="social", start="14:35", duration=90,
                                               with_whom=[{"mention": "Gerda", "person": "Gerda"}])]))
        self.assertIn("wake up", reply)
        self.assertIn("next photo", self.agent.see("s", dinner))
        self.say("That's dinner at home with Gerda, at 6 in the evening, 45 minutes, meatballs.", reading(new=[activity(
            "dinner", kind="meal", start="18:00", duration=45, what=["meatballs"], where=["home"],
            with_whom=[{"mention": "Gerda", "person": "Gerda"}])]))
        self.assertEqual(self.agent.memory("s")["agenda"]["goal"]["kind"], "wake")

    def test_sofia_morning_after_the_photos(self):
        # Live test as Sofia, 9 December: after the photos, "At 6:50, our son Luca climbed into our bed and woke me and
        # Mehmet up" was asked again ("What time did you wake up?"), and "got Luca and Yara ready for school ...:
        # clothes, school bags and lunch boxes" was followed by "What time did lunch start?"
        self.agent.see("s", "A family of four is gathered around a kitchen table.")
        self.agent.see("s", "A woman is being surprised with a proposal at an outdoor waterfront restaurant.")
        self.say("Hi, I'm Sofia.", reading("answer", name="Sofia"))
        self.say("That's breakfast at the kitchen table at 7:30, with my partner Mehmet and our kids Luca and Yara. It "
                 "took 20 minutes.", reading(new=[activity(
                     "breakfast", kind="meal", start="07:30", duration=20, where=["kitchen table"],
                     with_whom=[{"mention": "Mehmet", "person": "Mehmet"}, {"mention": "Luca", "person": "Luca"},
                                {"mention": "Yara", "person": "Yara"}])]))
        reply = self.say("Bread with cheese and tea, quick because of school.", reading(updates=[]))
        while "wake" not in reply:
            if "proposal" in reply and "time" in reply:
                reply = self.say("At 9:10 in the evening, during dessert, Mehmet proposed to me at a restaurant by the "
                                 "Maas. It lasted about 10 minutes.", reading(new=[activity(
                                     "proposal", kind="social", start="21:10", duration=10,
                                     with_whom=[{"mention": "Mehmet", "person": "Mehmet"}])]))
            else:
                reply = self.say("Just Mehmet.", reading(updates=[]))
        reply = self.say("At 6:50, our son Luca climbed into our bed and woke me and Mehmet up.", reading(
            "answer", updates=[update("waking up", start="06:50", time_words="at 6:50", where=["bed"],
                                      with_whom=[{"mention": "our son Luca", "person": "Luca"},
                                                 {"mention": "Mehmet", "person": "Mehmet"}])]))
        events = self.agent.memory("s")["events"]
        self.assertTrue(any(e["event_label"] == "waking up" and e["start"] == "06:50" for e in events.values()),
                        [(e["event_label"], e["start"]) for e in events.values()])
        self.assertNotIn("wake", reply)
        reply = self.say("From 7 I got Luca and Yara ready for school for half an hour: clothes, school bags and lunch "
                         "boxes.", reading(new=[activity(
                             "getting ready for school", refer_as="getting Luca and Yara ready for school",
                             kind="personal_care", importance="minor", start="07:00", end="07:30", duration=30,
                             time_words="from 7", what=["clothes", "school bags", "lunch boxes"],
                             description="got Luca and Yara ready for school for half an hour: clothes, school bags "
                                         "and lunch boxes",
                             with_whom=[{"mention": "Luca", "person": "Luca"}, {"mention": "Yara", "person": "Yara"}])]))
        labels = [(e["event_label"], e["start"]) for e in self.agent.memory("s")["events"].values()]
        self.assertNotIn("lunch", reply.lower(), labels)
        self.assertFalse(any(label == "lunch" for label, _ in labels), labels)
        self.assertTrue(any("ready" in label and start == "07:00" for label, start in labels), labels)

    def test_photos_of_the_highlights_start_the_conversation(self):
        # Course: the interaction starts with a couple of photos of the day's highlights (uploaded in the chat UI,
        # described by the platform's VLM); the agent starts from them. Photo test 7 December: the training at 20:00
        # of a photo made every bare hour after it an evening one ("breakfast at 9" saved at 21:00).
        training = "A group of young people playing basketball on an indoor court, with a coach watching."
        kitchen = "A modern kitchen with blue cabinets and countertops, featuring a toaster and bowl on the counter."
        self.assertEqual(self.agent.see("s", training), "Thanks for the photo! Hi, I'm Leolani! What's your name?")
        self.assertEqual(self.agent.see("s", kitchen), "Thanks, another nice photo! What's your name?")
        self.assertIsNone(self.agent.see("s", kitchen))
        self.assertEqual(self.agent.respond("s", "Hi"), "Hi! What's your name?")
        reply = self.say("I'm Martin", reading("answer", name="Martin"))
        self.assertEqual(reply, "Nice to meet you, Martin! Let's start with your photos. I see a group of young "
                                "people playing basketball on an indoor court, with a coach watching. What were you "
                                "doing there, and what "
                                "time was it?")
        reply = self.say("That's my basketball training with my team, from 8 to 9:30 in the evening.", reading(new=[
            activity("basketball training", kind="sport", start="20:00", end="21:30", duration=90,
                     with_whom=[{"mention": "team", "person": "team"}])]))
        self.assertTrue(reply.startswith("Now your next photo. I see a modern kitchen"))
        self.say("That's my kitchen, I made pancakes there for breakfast at 9.", reading(new=[
            activity("breakfast", kind="meal", start="09:00", duration=20, what=["pancakes"], where=["kitchen"])]))
        reply = self.say("I was alone.", reading(updates=[update("event2", alone=True)]))
        self.assertEqual(reply, "Now let's go through the rest of your day. What time did you wake up?")
        self.say("I woke up at 8:30.", reading(new=[activity("waking up", kind="personal_care", importance="minor",
                                                             start="08:30")]))
        self.say("I showered and then made the pancakes.", reading(new=[
            activity("shower", kind="personal_care", duration=10), activity("making pancakes", kind="meal")]))
        self.say("Then class from 11 to 1.", reading(new=[activity("class", kind="study", start="11:00",
                                                                     end="13:00", duration=120)]))
        events = self.agent.memory("s")["events"]
        self.assertEqual({e["event_label"]: e["start"] for e in events.values()},
                         {"waking up": "08:30", "shower": None, "breakfast": "09:00", "class": "11:00",
                          "basketball training": "20:00"})
        self.assertEqual(sorted(e["event_label"] for e in events.values() if e.get("photo")),
                         ["basketball training", "breakfast"])
        day = json.loads((self.agent.folder("s") / "reconstructed_day.json").read_text(encoding="utf-8"))
        self.assertEqual([day[k]["event_label"] for k in day if k.startswith("event")],
                         ["waking up", "shower", "breakfast", "class", "basketball training"])

    def test_reaction_keeps_the_told_order(self):
        # Martín's live test (6 December): "I then went back home, took a shower and had breakfast with Ines." got
        # "Oh nice, the shower after breakfast, what time did you start it?"
        state = json.loads((Path(__file__).parent / "live" / "martin_6dec_shower_breakfast_state.json")
                           .read_text(encoding="utf-8"))
        said = "I then went back home, took a shower and had breakfast with Ines."
        goal = {"kind": "fields", "event_id": "event4", "fields": ["start"], "text": ""}
        with self.assertRaisesRegex(ValueError, "wrong order"):
            check_reply("Oh nice, the shower after breakfast, what time did you start it?", said, goal, state, True)
        with self.assertRaisesRegex(ValueError, "wrong order"):
            check_reply("So breakfast before the shower. What time did you start the shower?", said, goal, state, True)
        self.assertEqual(check_reply("What time did you start the shower?", said, goal, state, True),
                         "What time did you start the shower?")

    def test_live_3_december_corrections_and_order(self):
        # Martín's live test (evening of 3 December): order corrections, retold activities saved twice, "on my own"
        # saved as a person, 'training' and 'basketball training' saved both, "I already told you" ended the talk
        self.start_morning()
        self.say("At 10:00 I went to class for 2 hours", reading(new=[activity("class", start="10:00", duration=120)]))
        self.say("I went back home and prepared lunch", reading(new=[
            activity("going home", kind="travel", importance="minor", description="went back home"),
            activity("preparing lunch", kind="household", description="prepared lunch")]))
        events = self.agent.memory("s")["events"]
        self.say("Actually, I first relaxed in the sofa for about 30 minutes and then I started preparing lunch at 13:00",
                 reading(new=[activity("relaxing", kind="leisure", duration=30, where=["sofa"],
                                       description="relaxed in the sofa")],
                         updates=[update("event4", start="13:00")]))
        events = self.agent.memory("s")["events"]
        self.assertEqual((events["event5"]["start"], events["event5"]["how_long"]), ("12:30", 30))
        # Told again as a correction: no second relaxing, no second preparing lunch
        self.say("No, I relaxed from around 12:30 to 13:00 and then I started preparing lunch at 13:00",
                 reading(new=[activity("relaxing", kind="leisure", start="12:30", end="13:00"),
                              activity("preparing lunch", kind="household", start="13:00")]))
        events = self.agent.memory("s")["events"]
        self.assertEqual(len(events), 5)
        # "on my own" is not a companion
        self.say("I relaxed in the sofa, on my own, I already said this", reading("answer", updates=[
            update("event5", with_whom=[{"mention": "on my own", "person": "on my own"}])]))
        events = self.agent.memory("s")["events"]
        self.assertEqual(events["event5"]["with_whom"], [])
        self.assertEqual(events["event5"]["status"]["with_whom"], "explicit_none")
        # One training, with the fuller name
        self.say("I had basketball training at 20:00 until 21:30", reading(new=[
            activity("training", start="20:00", end="21:30"),
            activity("basketball training", start="20:00", end="21:30")]))
        labels = [e["event_label"] for e in self.agent.memory("s")["events"].values()]
        self.assertEqual(labels.count("basketball training") + labels.count("training"), 1)
        self.assertIn("basketball training", labels)
        reply = self.say("I already told you", reading("finish"))
        self.assertNotIn("Here is what I saved", reply)

    def test_breakfast_answer_then_ride_to_class_at_ten(self):
        # Live test 3 December: "9:10" was lost (Qwen returned nothing); breakfast's 9:20 / 20 min went to the ride
        # and the class at 10:00 was not saved
        self.start_morning()
        self.say("I had a quick shower and then breakfast", reading(new=[
            activity("shower", kind="personal_care", importance="minor", description="quick shower"),
            activity("breakfast", kind="meal")]))
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": "event2", "fields": ["start"]}
        self.say("9:10", reading("answer"))
        self.assertEqual(self.agent.memory("s")["events"]["event2"]["start"], "09:10")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": "event3",
                                                    "fields": ["start", "how_long"]}
        self.say("It started at 9:20 and lasted 20 minutes. After that I biked to Uni because I had class at 10:00",
                 reading("answer", new=[activity("biking to Uni", kind="travel", importance="minor", start="09:20",
                                                 duration=20, where=["Uni"], description="biked to Uni")],
                         updates=[update("event3", start="09:20", duration=20)]))
        times = {e["event_label"]: (e["start"], e["how_long"]) for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(times["breakfast"], ("09:20", 20))
        self.assertEqual(times["biking to Uni"], ("09:40", 20))
        self.assertEqual(times["class"][0], "10:00")

    def test_live_4_five_activities_in_one_message(self):
        # Live chat 4 (night 3 December), with the readings Qwen gave: an arrival as an activity, labels with
        # underscores, ends invented for every activity, a twin of the coffee and company on the twin only
        self.start_morning()
        self.say("I drove to work at 9:15", reading(new=[activity("driving to work", kind="travel", importance="minor",
                                                                  start="09:15", where=["work"])]))
        text = ("I got to the office at 9:45, had a team meeting until 11, then answered emails, had a coffee with my "
                "colleague Pieter around 12 and worked on the budget report until lunch")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "continue", "event_id": "event2"}
        self.say(text, reading(new=[
            activity("arrive at the office", kind="work", start="09:45", end="10:00", duration=15),
            activity("team_meeting", kind="work", start="11:00", end="11:00", description="team meeting at the office"),
            activity("answering_emails", kind="work", start="11:00", end="11:00", description="answered emails"),
            activity("coffee break", kind="leisure", start="12:00", end="12:00", description="coffee at the office",
                     with_whom=[{"mention": "Pieter", "person": "Pieter"}]),
            activity("working on budget report", kind="work", start="12:00", end="13:00", duration=60),
            activity("have coffee", kind="leisure", start="12:00", end="12:30", duration=30,
                     with_whom=[{"mention": "Pieter", "person": "Pieter"}])]))
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertNotIn("arrive at the office", events)
        self.assertEqual((events["driving to work"]["start"], events["driving to work"]["how_long"]), ("09:15", 30))
        self.assertEqual((events["team meeting"]["start"], events["team meeting"]["how_long"]), ("09:45", 75))
        self.assertEqual(events["answering emails"]["start"], "11:00")
        self.assertEqual(events["coffee break"]["start"], "12:00")
        self.assertEqual(events["coffee break"]["with_whom"], ["Pieter"])
        self.assertIsNone(events["working on budget report"]["how_long"])
        # "the report until 13:30, lunch with Pieter and Sara until 14:15": the known report ends, lunch keeps Pieter
        ref = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "coffee break")
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "fields", "event_id": ref, "fields": ["how_long"]}
        self.say("like 20 minutes. Then the report until 13:30, lunch in the canteen with Pieter and Sara until 14:15",
                 reading("answer", new=[
                     activity("report writing", kind="work", start="13:00", end="13:30", duration=30),
                     activity("lunch", kind="meal", start="14:00", end="14:15", duration=15, where=["canteen"],
                              with_whom=[{"mention": "Pieter", "person": "Pieter"},
                                         {"mention": "Sara", "person": "Sara"}])],
                         updates=[update(ref, duration=20, with_whom=[{"mention": "Pieter", "person": "Pieter"}])]))
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertNotIn("report writing", events)
        self.assertEqual((events["working on budget report"]["start"], events["working on budget report"]["how_long"]),
                         ("12:20", 70))
        self.assertEqual((events["lunch"]["start"], events["lunch"]["how_long"]), ("13:30", 45))
        self.assertEqual(events["lunch"]["with_whom"], ["Pieter", "Sara"])
        self.assertEqual(events["coffee break"]["with_whom"], ["Pieter"])

    def test_live_6_exam_day_replayed(self):
        """Live chat 6 (4 December), Tom's exam day, replayed with the readings Qwen gave (tests/live/). The saved
        day must be the one told: breakfast named after 'coffee and toast', the beers 11:15-13:00, the walk home
        until 13:45, the scrolling between getting home and the nap, Jake's pasta as the dinner (not an activity),
        FIFA until 22:00, reading before bed, and a goodbye after the summary."""
        path = Path(__file__).parent / "live" / "chat6_tom_exam_day.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        replies = [self.say_recorded(t["text"], t["reading"]) for t in turns]
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        span = lambda label: (events[label]["start"], events[label]["how_long"])  # noqa: E731
        self.assertEqual(span("breakfast"), ("07:10", 30))
        self.assertEqual(span("taking the bus"), ("08:00", 30))
        self.assertEqual(span("exam"), ("09:00", 120))
        self.assertEqual(span("going for beers"), ("11:15", 105))
        self.assertEqual(span("lunch"), ("13:00", 15))
        self.assertEqual(span("walking home"), ("13:15", 30))
        self.assertEqual(span("scrolling on phone"), ("13:45", 45))
        self.assertEqual(span("napping"), ("14:30", 90))
        self.assertEqual(span("studying"), ("16:00", 180))
        self.assertEqual(span("dinner"), ("19:00", 30))
        self.assertEqual(span("playing FIFA"), ("19:30", 150))
        self.assertEqual(events["going to bed"]["start"], "23:30")
        self.assertEqual(events["going to bed"]["with_whom"], [])
        self.assertEqual(events["reading"]["with_whom"], [])
        self.assertNotIn("making pasta", events)
        self.assertNotIn("drinking at the bar", events)
        self.assertIn("Bye", replies[-1])

    def test_live_7_home_office_replayed(self):
        """Live chat 7 (4 December), Lucia works from home, replayed with Qwen's readings (tests/live/). 'right when I
        got up', 'till 6' answering about work, a lunch break with a walk inside it, a call that is not the standup,
        'alone' with a named boyfriend who had left, Marco getting home (not Lucia), 'then we cooked for like an
        hour', 'the show' as the known TV, and a goodbye."""
        path = Path(__file__).parent / "live" / "chat7_lucia_home_office.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        replies = [self.say_recorded(t["text"], t["reading"]) for t in turns]
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        span = lambda label: (events[label]["start"], events[label]["how_long"])  # noqa: E731
        self.assertEqual(span("yoga"), ("08:20", 20))
        self.assertEqual(span("breakfast"), ("08:40", 15))
        self.assertEqual(events["breakfast"]["with_whom"], [])
        self.assertEqual(span("working"), ("09:00", 540))
        self.assertEqual(events["standup meeting"]["with_whom"], ["team"])
        self.assertEqual(span("lunch break"), ("13:00", 45))
        self.assertEqual(span("walking to bakery"), ("13:00", 10))
        calls = sorted((e["start"], e["how_long"]) for e in self.agent.memory("s")["events"].values()
                       if e["event_label"] == "call")
        self.assertEqual(calls, [("15:30", 90), ("22:00", 20)])
        self.assertNotIn("going home", events)
        self.assertEqual(span("cooking")[1], 60)
        self.assertEqual(span("dinner"), ("20:00", 30))
        self.assertEqual(span("watching tv"), ("20:30", 90))
        self.assertNotIn("watching a show", events)
        self.assertEqual(events["going to bed"]["start"], "23:00")
        self.assertIn("Bye", replies[-1])

    def test_live_8_retired_day_replayed(self):
        """Live chat 8 (4 December), Pedro is retired, replayed with Qwen's readings (tests/live/). 'I walked the dog
        first, before breakfast', Carmen cooking lunch (Pedro's lunch), the daughter dropping Emma off (not company),
        'from 8 until about 9, then the crossword' answering about the news, a short table setting before lunch,
        'after the nap' answering about 16:00-17:00, 'until our daughter arrived', 'I read a bit of my novel'."""
        path = Path(__file__).parent / "live" / "chat8_pedro_retired.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        replies = [self.say_recorded(t["text"], t["reading"]) for t in turns]
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        span = lambda label: (events[label]["start"], events[label]["how_long"])  # noqa: E731
        self.assertEqual(span("walking the dog"), ("07:15", 60))
        self.assertEqual(span("breakfast"), ("08:15", 30))
        self.assertEqual(span("napping"), ("15:00", 60))
        self.assertEqual(span("watering the tomatoes"), ("12:00", 60))
        self.assertEqual(span("watching the news"), ("20:00", 60))
        coffees = sorted((e["start"], e["how_long"]) for e in self.agent.memory("s")["events"].values()
                         if e["event_label"] == "coffee")
        self.assertEqual(coffees, [("10:45", 45), ("16:00", 15)])
        self.assertEqual(events["going to bed"]["start"], "22:30")
        # The drive home after the coffee (until 11:30, lunch at 1:30) got the morning drive's 30 minutes; it is now
        # asked (simulated spoken test, 8 December). The recorded "about an hour" answered the lunch's length, so the
        # chat goes out of step there: the lunch, the table, the bike, the playground, the crossword and the reading
        # are no longer checked.
        self.assertTrue(any("driving home take" in r for r in replies))

    def test_live_9_student_day_replayed(self):
        """Live chat 9 (4 December), Sam the student, replayed with Qwen's readings (tests/live/). 'for the 12:15
        lecture', 'the bike ride is 20 minutes', '10 minutes' that is no clock, 'study until 6' after a lunch told
        later, the walk to the library between them, 'the chilling was before the gym', 'got home from the gym at
        8:15', 'we ate around 9', 'a movie until midnight', 'went to sleep at like 12:30', and two people in one
        mention."""
        path = Path(__file__).parent / "live" / "chat9_sam_student.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        replies = [self.say_recorded(t["text"], t["reading"]) for t in turns]
        events = self.agent.memory("s")["events"].values()
        span = lambda label, i=0: [(e["start"], e["how_long"]) for e in events  # noqa: E731
                                   if e["event_label"] == label][i]
        self.assertEqual(span("attending lecture"), ("12:15", 105))
        self.assertEqual(span("biking to uni"), ("11:55", 20))
        self.assertEqual(span("lunch"), ("14:00", 20))
        self.assertEqual(span("walking to library"), ("14:20", 10))
        self.assertEqual(span("studying"), ("14:30", 210))
        self.assertEqual(span("chilling"), ("18:20", 40))
        self.assertEqual(span("gym"), ("19:00", 60))
        self.assertEqual(len([e for e in events if e["event_label"] == "gym"]), 1)
        self.assertEqual(span("going home"), ("20:00", 15))
        # The ride home's length is now asked (Martín's spoken test, 8 December); the recorded chat answered with the
        # chilling, so it goes out of step there: the shower, the cooking, the dinner and the movie are no longer
        # checked.
        self.assertTrue(any(t["speaker"] == "agent" and "biking: how long" in t["utterance"]
                            for t in self.agent.memory("s")["turns"]))
        self.assertEqual(span("going to sleep")[0], "00:30")
        breakfast = next(e for e in events if e["event_label"] == "breakfast")
        self.assertEqual(breakfast["with_whom"], [])
        self.assertIn("Is anything missing", replies[-1])   # (one answer short of the goodbye, out of step)

    def test_live_10_nurse_day_replayed(self):
        """Live chat 10 (4 December), Anna the nurse, replayed with Qwen's readings (tests/live/). 'then I got
        dressed' after the coffee, 'morning rounds' (not a doing called morning), 'after the rounds I gave
        medication', 'at 11:15 for like 10 minutes', the husband who stayed home with the daughter, Marco named with
        the admissions, 'the reports I did alone', 'soup' of the meal not of the drive, 'his bath', 'read him a
        story', 'the tv was from like 9:10 until I went to bed'."""
        path = Path(__file__).parent / "live" / "chat10_anna_nurse.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        replies = [self.say_recorded(t["text"], t["reading"]) for t in turns]
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("making coffee"), ("05:10", 15))
        self.assertEqual(span("getting dressed"), ("05:25", 15))
        self.assertEqual(span("driving to hospital"), ("05:45", 25))
        self.assertEqual(span("shift"), ("06:30", 720))
        self.assertEqual(span("morning rounds"), ("06:50", 130))
        self.assertEqual(span("giving medication"), ("09:00", 120))
        self.assertEqual(span("calling my daughter"), ("11:15", 10))
        self.assertEqual(span("admitting new patients"), ("13:00", 120))
        self.assertEqual(span("writing reports"), ("15:00", 180))
        self.assertEqual(span("dinner"), ("19:30", 40))
        self.assertEqual(span("bathing"), ("20:10", 30))
        self.assertEqual(span("reading a story"), ("20:40", 20))
        self.assertEqual(span("watching tv"), ("21:10", 20))
        self.assertEqual(by["going to bed"]["start"], "21:30")
        self.assertEqual(len([e for e in events if "bath" in e["event_label"]]), 1)
        self.assertEqual(by["calling my daughter"]["with_whom"], [])
        self.assertEqual(by["admitting new patients"]["with_whom"], ["Marco"])
        self.assertEqual(by["writing reports"]["with_whom"], [])
        self.assertIn("Lucas", by["reading a story"]["with_whom"])
        self.assertNotIn("soup", by["driving home"]["what"])
        self.assertIn("Bye", replies[-1])

    def test_live_11_market_day_replayed(self):
        """Live chat 11 (4 December), Kai sells vegetables at the market, replayed with Qwen's readings
        (tests/live/). The waking said after the morning, 'got up at 4:20, not 4:30', 'around 4:45, took about 20
        minutes' for the loading asked about, 'a quick shower first', 'sold vegetables until 1' (no shopping),
        'lunch around 1:30' next to 'until 1', 'at 9 Lea came by' (a visit in the morning), 'were home by 3',
        'Lea and I cooked', 'the nap was until 5:30 not 5', 'I was asleep by 10'."""
        path = Path(__file__).parent / "live" / "chat11_kai_market.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        replies = [self.say_recorded(t["text"], t["reading"]) for t in turns]
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "04:20")
        self.assertEqual(span("shower"), ("04:20", 25))
        self.assertEqual(span("loading the van"), ("04:45", 20))
        self.assertEqual(span("driving to the square"), ("05:15", 20))
        self.assertEqual(span("setting up the stall"), ("05:35", 85))
        self.assertEqual(span("selling vegetables"), ("07:00", 360))
        self.assertEqual(span("girlfriend visiting"), ("09:00", 60))
        self.assertEqual(span("lunch"), ("13:30", 20))
        self.assertEqual(span("packing up"), ("14:00", 40))
        self.assertEqual(span("going home"), ("14:40", 20))
        self.assertEqual(span("napping"), ("15:30", 120))
        self.assertEqual(span("cooking"), ("17:30", 90))
        self.assertEqual(span("watching a film"), ("19:30", 135))
        self.assertEqual(by["going to bed"]["start"], "22:00")
        self.assertEqual(len([e for e in events if "pack" in e["event_label"]]), 1)
        self.assertEqual(len([e for e in events if "nap" in e["event_label"]]), 1)
        self.assertEqual(by["setting up the stall"]["with_whom"], ["Jonas"])
        self.assertEqual(by["packing up"]["with_whom"], ["Jonas"])
        self.assertEqual(by["cooking"]["with_whom"], ["Lea"])
        self.assertEqual(by["watching a film"]["with_whom"], ["Lea"])
        self.assertNotIn("home", by["girlfriend visiting"]["where"])
        self.assertIn("Bye", replies[-1])

    def test_live_12_sick_day_replayed(self):
        """Live chat 12 (4 December), Rosa stays home sick, replayed with Qwen's readings (tests/live/). Small
        chores at 10, 'called work around 10:15' (the calling in sick), 'back in bed by 10:30', 'mom brought medicine
        and stayed until 5' (a visit), the 17:00-18:00 window: 'a shower and made some toast. and after the nap I read
        in bed until 9', 'the toast was more like a snack', 'sat by the window with some tea until the nap', and
        'living room, also alone' that Qwen read as nothing."""
        path = Path(__file__).parent / "live" / "chat12_rosa_sick.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        replies = [self.say_recorded(t["text"], t["reading"]) for t in turns]
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["calling in sick"]["start"], "10:15")
        self.assertEqual(span("going back to bed"), ("10:30", 90))
        self.assertEqual(span("lunch"), ("13:00", 20))
        self.assertEqual(span("visit from my mom"), ("15:00", 120))
        self.assertEqual(span("shower"), ("17:00", 15))
        self.assertEqual(span("snack"), ("17:15", 10))
        self.assertEqual(by["sitting by the window"]["start"], "17:25")
        self.assertEqual(by["sitting by the window"]["end_known"], "18:00")
        self.assertEqual(span("sleeping"), ("18:00", 60))
        self.assertEqual(by["reading"]["start"], "19:00")
        self.assertEqual(by["reading"]["end_known"], "21:00")
        self.assertEqual(by["going to bed"]["start"], "21:00")
        self.assertNotIn("dinner", by)
        self.assertEqual(by["sitting by the window"]["where"], ["living room"])
        self.assertNotIn("some tea", " ".join(by["snack"]["what"]))
        self.assertIn("Bye", replies[-1])

    def test_live_13_student_day_replayed(self):
        """Live chat 13 (4 December), Leon the student, replayed with Qwen's readings (tests/live/). A dense first
        message ('8:15, I skipped breakfast and ran to catch the 8:40 bus, ...'), 'went to the library where I wrote',
        'a short break for a sandwich around 1', 'ate while watching a documentary', a roommate's 'until 7',
        'started the documentary at the same time', 'was in bed by 11:30', 'between that and bed', 'back by 6:25',
        and a length corrected at the end."""
        path = Path(__file__).parent / "live" / "chat13_leon_student.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        replies = [self.say_recorded(t["text"], t["reading"]) for t in turns]
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "08:15")
        self.assertNotIn("breakfast", by)
        self.assertEqual(span("running"), ("08:15", 5))
        self.assertEqual(span("lecture"), ("09:00", 120))
        self.assertEqual(by["grabbing a coffee"]["with_whom"], ["Mia"])
        self.assertEqual(by["grabbing a coffee"]["where"], ["campus cafe"])
        self.assertIn("going to the library", by)
        self.assertEqual(by["writing"]["start"], "11:40")
        self.assertEqual(by["sandwich"]["start"], "13:00")
        self.assertEqual(by["sandwich"]["how_long"], 15)
        self.assertEqual(by["shopping"]["end_known"], "18:25")
        self.assertEqual(by["cooking"]["start"], "18:30")
        self.assertEqual(by["cooking"]["with_whom"], ["Jan"])
        self.assertIn("Jan", " ".join(by["dinner"]["with_whom"]))
        self.assertEqual(by["watching a documentary"]["start"], by["dinner"]["start"])
        self.assertEqual(by["watching a documentary"]["how_long"], 90)
        self.assertEqual(span("showering"), ("20:55", 10))
        self.assertEqual(by["reading"]["where"], ["bed"])
        self.assertIn("texting", by)
        self.assertEqual(by["going to bed"]["start"], "23:30")
        self.assertNotIn("Bye", replies[-1])

    def test_live_14_saturday_replayed(self):
        """Live chat 14 (4 December), a Saturday with Marta, replayed with Qwen's readings (tests/live/). 'slept in
        until 9:30', pancakes eaten (breakfast, not dinner), 'cycled to the market, bought vegetables and cheese',
        'left around 11, the ride is 10 minutes', 'the chat with Mr. Vos', 'we ate around 8 ... until 9:30' with a
        quiz show watched while eating, 'between the nap and 7', 'tidied the kitchen', 'after the quiz we read in
        bed', 'laundry until lunch' then its length, and 'the lights went off at midnight'."""
        path = Path(__file__).parent / "live" / "chat14_saturday_marta_v2.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        for t in turns:
            self.say_recorded(t["text"], t["reading"])
        by = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "09:30")
        self.assertNotIn("sleeping", by)
        self.assertEqual(span("breakfast"), ("10:00", 60))
        self.assertEqual(span("cycling to the market"), ("11:00", 10))
        self.assertEqual(span("shopping at the market"), ("11:10", 30))
        self.assertEqual(by["shopping at the market"]["what"], ["vegetables", "cheese"])
        self.assertEqual(by["shopping at the market"]["with_whom"], [])
        self.assertEqual(span("talking"), ("11:40", 20))
        self.assertNotIn("chat", by)
        self.assertEqual(span("doing laundry"), ("12:20", 40))
        self.assertEqual(span("watching a film"), ("14:00", 120))
        self.assertEqual(by["watching a film"]["where"], [])
        self.assertEqual(span("calling my mum"), ("17:30", 30))
        self.assertEqual(by["tidying the kitchen"]["start"], "18:00")
        self.assertEqual(span("dinner"), ("20:00", 90))
        self.assertEqual(by["watching a quiz show"]["start"], "20:00")
        self.assertEqual(by["reading in bed"]["start"], "21:30")
        self.assertEqual(by["brushing teeth"]["start"], "23:00")
        self.assertEqual(by["chatting"]["with_whom"], ["Marta"])
        self.assertNotIn("lights went off", by)

    def test_live_15_office_day_replayed(self):
        """Live chat 15 (4 December), Joris's office day, replayed with Qwen's readings (tests/live/). 'snoozed until
        6:45', the walk to the station before the known 7:15 train, 'a 10 minute walk to the office', 'until lunch at
        12:30', 'the stand-up was 15 minutes', 'left the office at 5:30', 'between the walk and 5:30', 'I was home at
        7', 'Anne had made soup, we ate together', 'in bed by 10:30 reading' and 'one episode, 45 minutes, on the
        couch with Anne'."""
        path = Path(__file__).parent / "live" / "chat15_joris_office.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        for t in turns:
            self.say_recorded(t["text"], t["reading"])
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "06:45")
        self.assertEqual(span("walking to the station"), ("07:00", 15))
        self.assertEqual(span("walking to the office"), ("07:50", 10))
        self.assertEqual(span("stand-up meeting"), ("09:00", 15))
        self.assertEqual(span("work on a bug"), ("09:15", 195))
        self.assertEqual(span("lunch"), ("12:30", 30))
        self.assertEqual(span("walk"), ("15:00", 20))
        self.assertEqual(span("code reviews"), ("15:20", 130))
        self.assertEqual([e["start"] for e in events if e["event_label"] == "taking the train"], ["07:15", "17:45"])
        self.assertEqual(by["dinner"]["with_whom"], ["Anne"])
        self.assertEqual(span("watching a series"), ("20:00", 45))
        self.assertEqual(by["watching a series"]["where"], ["couch"])
        self.assertEqual(by["going to bed"]["start"], "22:30")
        self.assertEqual(span("reading"), ("22:30", 20))

    def test_live_16_cellist_day_replayed(self):
        """Live chat 16 (4 December), Lena the cellist, replayed with Qwen's readings (tests/live/). 'yoga right after
        waking up', 'a sound check at 6' after a 5 pm taxi, 'it took about 45 minutes', 'the warm up was maybe 30
        minutes in the dressing room', sandwiches 'until the concert', 'after the concert we walked to a bar called De
        Kroeg, got there around 10:40', 'the drinks were at De Kroeg, that's the same thing', 'home at 1:20' and
        'lights off by 2'."""
        path = Path(__file__).parent / "live" / "chat16_lena_cellist.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        for t in turns:
            self.say_recorded(t["text"], t["reading"])
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("sound check"), ("18:00", 45))
        self.assertEqual(by["sound check"]["where"], ["main stage"])
        self.assertEqual(span("warming up"), ("18:45", 30))
        self.assertEqual(by["warming up"]["where"], ["dressing room"])
        self.assertEqual(span("dinner"), ("19:15", 60))
        self.assertEqual(span("walking to a bar"), ("22:15", 25))
        self.assertEqual((by["drinks"]["start"], by["drinks"]["end_known"]), ("22:40", "01:00"))
        self.assertEqual(by["drinks"]["where"], ["De Kroeg"])
        self.assertNotIn("visiting a bar", by)
        self.assertEqual(span("going home"), ("01:00", 20))
        self.assertEqual(by["going to bed"]["start"], "02:00")
        self.assertNotIn("sleeping", by)

    def test_live_17_night_baker_replayed(self):
        """Live chat 17 (4 December), Pieter the night-shift baker, replayed with Qwen's readings (tests/live/). 'got up
        at 2:15 am, biked to the bakery in 10 minutes', 'shaped the loaves' and 'a coffee break at 5:30' (Qwen: 15:45
        and 17:30), 'we baked from 4 till 7' for the oven going by 4, 'Ilse and I took the dog to the vet' with 'alone'
        said elsewhere, 'the groceries were right after the vet, maybe 40 minutes, and then I biked home', 'dinner was
        only 40 minutes, after that we watched the news' and 'on the couch with Ilse'."""
        path = Path(__file__).parent / "live" / "chat17_pieter_baker.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        for t in turns:
            self.say_recorded(t["text"], t["reading"])
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "02:15")
        self.assertEqual(span("biking to the bakery"), ("02:20", 10))
        self.assertEqual(span("shaping the loaves"), ("03:45", 15))
        self.assertEqual(span("operating the oven"), ("04:00", 180))
        self.assertEqual(span("coffee break"), ("05:30", 20))
        self.assertEqual(by["taking the dog to the vet"]["with_whom"], ["Ilse"])
        self.assertEqual(span("doing groceries"), ("17:00", 40))
        self.assertEqual([e["start"] for e in events if e["event_label"] == "biking home"], ["07:30", "17:40"])
        self.assertEqual(by["cooking stamppot"]["with_whom"], [])
        self.assertEqual(span("dinner"), ("19:10", 40))
        self.assertEqual(span("watching the news"), ("19:50", 30))
        # (the dinner's place and company are now asked before the news, after the ride home's length is checked,
        # Martín's spoken test 8 December: the recorded "on the couch with Ilse" lands on the dinner, so the news'
        # place and company are no longer checked)

    def test_live_18_travel_day_replayed(self):
        """Live chat 18 (4 December), Amira's travel day Lisbon - Utrecht, replayed with Qwen's readings (tests/live/).
        Three trips Qwen named 'travel', 'landed at 11:55', 'at the airport I went through security, like 50
        minutes' in a window answer, 'grabbed a pastel de nata' (a snack, not lunch), 'packing was from 5 to 5:20 and
        checking out just 5 minutes', 'the meeting ended at 5:45', 'walked back to Noor's', 'fell asleep at like
        10:30', 'dinner was with Noor and her husband Sam' asked about the meeting, and 'two clients ... and my
        colleague Bas'."""
        path = Path(__file__).parent / "live" / "chat18_amira_travel.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        reply = ""
        for t in turns:
            reply = self.say_recorded(t["text"], t["reading"])
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("packing"), ("05:00", 20))
        self.assertEqual(span("checking out"), ("05:20", 5))
        self.assertEqual(span("taking a taxi to the airport"), ("05:30", 25))
        self.assertEqual(span("going through security"), ("05:55", 50))
        self.assertEqual(span("snack"), ("06:45", 10))
        self.assertEqual(span("flying to Amsterdam"), ("07:40", 255))
        self.assertIn("taking the train to Utrecht", by)
        self.assertEqual(span("client meeting"), ("14:30", 195))
        self.assertEqual(by["client meeting"]["with_whom"], ["two clients", "Bas"])
        self.assertEqual(span("walking to Noor's"), ("17:45", 20))
        self.assertEqual(by["dinner"]["with_whom"], ["Noor", "Sam"])
        self.assertEqual(by["going to bed"]["start"], "22:30")
        self.assertIn("Bye", reply)

    def test_live_19_parent_day_replayed(self):
        """Live chat 19 (4 December), Tom with a baby and twins, replayed with Qwen's readings (tests/live/). 'while my
        partner Eva showered', 'the pickup' / 'pick up' and 'drop-off' / 'dropping off', 'the school drop-off was
        actually at 7:45, not 7:30' before work from 8, 'emails until I left for the pickup at 3', 'between swimming
        and dinner we biked home', 'yes she was' for the baby, 'until 10, then we went to bed', 'about 20 minutes'
        as the answer's head, 'pajamas ... before the story', 'Joost ... sat with me', 'the pajamas started right at
        7:30' and 'the series started right after the story'."""
        path = Path(__file__).parent / "live" / "chat19_tom_parent.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        reply = ""
        for t in turns:
            reply = self.say_recorded(t["text"], t["reading"])
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("dropping off"), ("07:45", 15))
        self.assertEqual(span("call"), ("10:00", 15))
        self.assertEqual(span("fold laundry"), ("13:45", 40))
        self.assertEqual([d.person_name(p) for p in by["fold laundry"]["with_whom"]], ["baby"])
        self.assertEqual(span("answer emails"), ("14:25", 35))
        self.assertEqual(span("pick up"), ("15:15", 20))
        self.assertEqual([d.person_name(p) for p in by["watch swimming lessons"]["with_whom"]][:1][0][:5], "Joost")
        self.assertEqual(span("biking home"), ("17:00", 15))
        self.assertEqual(span("bathing"), ("17:15", 30))
        self.assertEqual(span("getting into pajamas"), ("19:30", 10))
        self.assertEqual(span("reading a story"), ("19:40", 20))
        self.assertEqual(span("watch a series"), ("20:00", 120))
        self.assertEqual(by["go to bed"]["start"], "22:00")
        for gone in ("pickup", "drop-off", "emailing", "swimming", "dining", "watching series", "telling a story",
                     "sitting at the pool"):
            self.assertNotIn(gone, by)
        self.assertIn("Bye", reply)

    def test_live_20_vet_day_replayed(self):
        """Live chat 20 (4 December), Femke the vet called out at night, replayed with Qwen's readings (tests/live/).
        'my phone woke me at 4:10', 'a cow with a difficult calving, so I drove out to his farm, 25 minutes, and we got
        the calf out by 5:30', 'slept again until 8', 'the drive home was the same 25 minutes', 'had a quick coffee'
        (left out by Qwen), 'calving assistance' as Qwen's name of the known one, 'lunch was a sandwich, 20 minutes,
        alone', 'about 40 minutes there, and was back home by 5:15', 'between lunch and the puppies', 'and fell asleep
        on the couch around 9:30', 'dinner wasn't that long, 45 minutes, then we watched TV', 'when I got home I took a
        long shower' and 'lay on the bed until I started cooking'."""
        path = Path(__file__).parent / "live" / "chat20_femke_vet.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        reply = ""
        for t in turns:
            reply = self.say_recorded(t["text"], t["reading"])
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "04:10")
        self.assertEqual(span("driving to a farm"), ("04:25", 25))
        self.assertEqual(span("assisting with calving"), ("04:50", 40))
        self.assertEqual(span("going home"), ("05:30", 25))
        self.assertEqual(span("sleeping"), ("05:55", 125))
        self.assertEqual(span("coffee"), ("08:00", 15))
        self.assertEqual(span("cycling to the clinic"), ("08:15", 20))
        self.assertEqual(span("consults"), ("09:30", 75))
        self.assertEqual(span("lunch"), ("12:15", 20))
        self.assertEqual(span("writing up patient records"), ("12:35", 55))
        self.assertEqual(span("driving to stable"), ("15:00", 30))
        self.assertEqual(span("checking a lame horse"), ("15:30", 40))
        self.assertEqual(span("driving home"), ("16:10", 65))
        self.assertEqual(span("taking a shower"), ("17:15", 30))
        self.assertEqual(span("lying on the bed"), ("17:45", 45))
        self.assertEqual(span("dinner"), ("19:00", 45))
        self.assertEqual(by["watching TV"]["start"], "19:45")
        self.assertEqual(by["watching TV"]["with_whom"], ["Daan"])     # "then we watched TV"
        self.assertNotIn("consult room", by["surgery"]["where"])                    # the consults' own room
        self.assertEqual(by["going to bed"]["start"], "21:30")
        for gone in ("woke up", "going to sleep", "calving assistance", "consulting", "dining", "eating dinner"):
            self.assertNotIn(gone, by)
        self.assertIn("Bye", reply)

    def test_live_21_dentist_day_replayed(self):
        """Live chat 21 (4 December), Jonas with a run, a dentist appointment and an office day, replayed with Qwen's
        readings (tests/live/). 'like 10 min after i got up', 'straight after the run, quick one, 10 min. then
        breakfast till about 9', 'had a filling. biked there, took 15 min or so', 'worked on the website redesign till
        lunch. lunch was at 1 with Sanne and Bas', 'lunch took an hour, then i had a call with a client from 2 to 3',
        'Bas was in another meeting', 'got home like 6.15', 'no, Ruben came home when it was almost ready' and 'we
        ate in front of the tv' (Qwen's 'pasta' of the dinner)."""
        path = Path(__file__).parent / "live" / "chat21_jonas_dentist.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        reply = ""
        for t in turns:
            reply = self.say_recorded(t["text"], t["reading"])
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("running"), ("07:40", 40))                          # 10 min after getting up
        self.assertEqual(span("showering"), ("08:20", 10))                        # 'the run' is the running
        self.assertEqual(span("breakfast"), ("08:30", 30))
        self.assertEqual(span("biking to dentist"), ("09:45", 15))                # biked there
        self.assertEqual(span("dentist appointment"), ("10:00", 45))
        self.assertNotIn("filling", by)                                           # what was done there
        self.assertEqual(span("office work"), ("10:45", 135))                     # till lunch at 1
        self.assertEqual(sorted(d.person_name(p) for p in by["lunch"]["with_whom"]), ["Bas", "Sanne"])
        self.assertEqual(span("call"), ("14:00", 60))
        self.assertEqual(span("fixing bugs"), ("15:00", 150))
        self.assertEqual(by["fixing bugs"]["with_whom"], [])                      # Bas was in another meeting
        self.assertEqual(span("biking home"), ("17:30", 45))                      # got home like 6.15
        self.assertEqual(by["cooking pasta"]["with_whom"], [])
        self.assertEqual(span("playing FIFA"), ("19:30", 120))
        self.assertIn("Bye", reply)

    def test_live_22_evening_shift_replayed(self):
        """Live chat 22 (4 December), Marieke the nurse on an evening shift, replayed with Qwen's readings
        (tests/live/). 'I slept till 10' (Qwen: 'slept' 10:00-10:00), 'pretty much right after waking, half an hour or
        so, scrolling my phone', 'the laundry was quick' (Qwen: 'laundry room'), 'after shopping I had a late lunch at
        home and a nap of maybe 45 min' (Qwen: the nap first, and twice), 'a quick dinner break around 7' inside the
        shift until 11, 'cycled home after handover, was home around 11.30, showered and was in bed by midnight'."""
        path = Path(__file__).parent / "live" / "chat22_marieke_evening_shift.json"
        turns = json.loads(path.read_text(encoding="utf-8"))
        self.agent.start("s")
        reply = ""
        for t in turns:
            reply = self.say_recorded(t["text"], t["reading"])
        events = list(self.agent.memory("s")["events"].values())
        by = {e["event_label"]: e for e in events}
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "10:00")
        self.assertNotIn("sleeping", by)
        self.assertEqual(span("breakfast"), ("10:00", 30))                        # right after waking
        self.assertIn("scrolling phone", by["breakfast"]["what"])                 # done during breakfast
        self.assertNotIn("laundry room", by["laundry"]["where"])
        self.assertEqual(span("late lunch"), ("13:30", 20))
        self.assertEqual(span("napping"), ("13:50", 45))                          # after the lunch, not before
        self.assertEqual(len([e for e in events if "nap" in e["event_label"]]), 1)
        self.assertEqual(span("shift"), ("15:00", 480))
        self.assertEqual(span("cycling home"), ("23:00", 30))                     # after the shift, not the break
        self.assertEqual(by["going to bed"]["start"], "00:00")                    # by midnight
        self.assertEqual(by["shift"]["what"], ["two admissions", "a patient who fell"])
        self.assertIn("Bye", reply)

    def replay(self, name):
        turns = json.loads((Path(__file__).parent / "live" / name).read_text(encoding="utf-8"))
        self.agent.start("s")
        reply = ""
        for t in turns:
            reply = self.say_recorded(t["text"], t["reading"])
        events = list(self.agent.memory("s")["events"].values())
        return {e["event_label"]: e for e in events}, events, reply


    def test_live_martin_6_december_trips_replayed(self):
        """Martín's live test (6 December), university and basketball: a walk home worked out as 5 minutes (shower at
        9:50) made every later trip 5 minutes ('biking to University' 10:30-10:35 before class at 11:00, 'return home'
        14:00-14:05 before lunch at 14:30), and "I had my basketball training at 20:00 until 21:30" gave its end to the
        known 'biking to the basketball court' (19:30-21:30)."""
        by, events, reply = self.replay("martin_6dec_university_basketball.json")
        span = lambda e: (e["start"], e["how_long"])  # noqa: E731
        trips = [span(e) for e in events if e["event_type"] == "travel"]
        self.assertIn(("10:30", 30), trips)
        self.assertIn(("14:00", 30), trips)
        self.assertEqual(span(by["biking to the basketball court"]), ("19:30", 30))
        self.assertEqual(span(by["basketball training"]), ("20:00", 90))

    def test_live_leolani_7_december_training_replayed(self):
        """Martín's day told in Leolani's chat UI (7 December): "At 19:30 I biked to the basketball court, and I had
        basketball training from 20:00 to 21:30 with my teammates" placed 'basketball training' at the 'basketball' of
        the court (19:30) and kept Qwen's 'training' at 20:00 apart: the training was saved twice and its length,
        company and the next shower were asked again. And "Then I biked home" at night was taken as the known 'biking
        home' before lunch."""
        by, events, reply = self.replay("leolani_7dec_basketball_training.json")
        span = lambda e: (e["start"], e["how_long"])  # noqa: E731
        trainings = [e for e in events if "training" in e["event_label"]]
        self.assertEqual([span(e) for e in trainings], [("20:00", 90)])
        self.assertEqual([span(e) for e in events if e["event_label"] == "biking home"], [("14:00", 30), ("21:30", 30)])

    def test_live_23_grandson_day_replayed(self):
        """Live chat 23 (4 December), Kees, retired, looking after his grandson: 'up at 6:15 as always, made porridge',
        'took the bus to my daughter's at 8 to look after my grandson Finn' (Qwen: no babysitting), 'the bus ride is
        about half an hour', 'until my daughter came home at half past five', 'he napped from 1 to 3 and I made him
        pancakes', 'till half 12', 'the pancakes were when he woke up, around 3', 'my daughter drove me home, we were
        back by 6. had a sandwich for dinner', 'she had already left by then', 'washed up, fed the cat and read a bit'
        for 06:50-08:00 and 'I read until I had to leave for the bus'."""
        by, events, reply = self.replay("chat23_kees_grandson.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "06:15")
        self.assertEqual(span("breakfast"), ("06:30", 20))
        self.assertEqual(span("washing up"), ("06:50", 10))
        self.assertEqual(span("feeding the cat"), ("07:00", 5))
        self.assertEqual(span("reading"), ("07:05", 55))
        self.assertEqual(span("taking the bus"), ("08:00", 30))
        self.assertEqual(span("looking after my grandson Finn"), ("08:30", 540))
        self.assertEqual(span("play at the playground"), ("10:00", 150))
        self.assertEqual(by["making pancakes"]["start"], "15:00")
        self.assertEqual([d.person_name(p) for p in by["play at the playground"]["with_whom"]][0][-4:], "Finn")
        self.assertEqual(span("driving home"), ("17:30", 30))
        self.assertEqual(span("dinner"), ("18:00", 15))
        self.assertEqual(by["dinner"]["with_whom"], [])
        self.assertEqual(span("watching a football match"), ("18:15", 225))
        self.assertEqual(by["going to bed"]["start"], "22:00")
        self.assertNotIn("going home", by)
        self.assertIn("Bye", reply)

    def test_live_24_exam_day_replayed(self):
        """Live chat 24 (4 December), Aylin, a student with a stats exam: 'snoozed until 8.20', 'train 9.05 to 9.35
        then walked to the exam hall' (the walk was merged into the train, then put at 21:35), 'no just me ... I met
        my friend Selin for lunch' (Selin removed as company), 'in the big exam hall' ('big'), 'crashed, slept on the
        couch for like 2 hours' and 'my mum called ... we were on the phone' (each saved twice), 'nothing much,
        scrolled on my phone and ordered pizza' (saved as nothing), 'like an hour and a bit', 'ate the pizza in like
        20 min before mum called' (a second call, dinner after the call), 'I ate it right when it arrived at 6.30'."""
        by, events, reply = self.replay("chat24_aylin_exam.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "08:20")
        self.assertEqual(span("taking the train"), ("09:05", 30))
        self.assertEqual(span("walking to exam"), ("09:35", 25))
        self.assertEqual(by["stats exam"]["where"], ["big exam hall"])
        self.assertEqual([d.person_name(p)[-5:] for p in by["lunch"]["with_whom"]], ["Selin"])
        self.assertEqual(span("crashing"), ("14:00", 120))
        self.assertNotIn("sleeping", by)
        self.assertEqual(span("scrolling on phone"), ("16:00", 150))
        self.assertEqual(span("dinner"), ("18:30", 20))
        self.assertEqual(span("talking on the phone"), ("19:00", 75))
        self.assertEqual(by["talking on the phone"]["where"], [])
        self.assertEqual(len([e for e in events if d.KINDS[1].search(e["event_label"])]), 1)
        self.assertEqual(by["watching a show"]["start"], "20:15")
        self.assertEqual(by["going to bed"]["start"], "22:00")

    def test_live_25_split_shift_replayed(self):
        """Live chat 25 (4 December), Tomás, a cook with a split shift: 'then showered and had eggs' (no breakfast
        read), 'right after the shower, so like 10.15. the ride is 20 minutes', 'back at 5.30 for dinner service until
        11' (the dot of 5.30 cut the clause), 'the whole kitchen team ... two others' given to the nap, 'same people
        plus the head chef Marco', 'biked back around 5' (not listed), 'before that I just hung around at home',
        'in bed by 1' (13:00), 'the staff meal ... until like 12.20' (the start dropped), 'to the restaurant, alone'."""
        by, events, reply = self.replay("chat25_tomas_split_shift.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("run"), ("09:30", 30))
        self.assertEqual(span("shower"), ("10:00", 15))
        self.assertEqual(span("breakfast"), ("10:15", 15))
        self.assertEqual(span("biking to restaurant"), ("10:30", 20))
        self.assertEqual(span("shift"), ("11:00", 240))
        self.assertEqual(span("napping"), ("15:20", 60))
        self.assertEqual(by["napping"]["with_whom"], [])
        self.assertEqual(span("hanging around"), ("16:20", 40))
        self.assertEqual(span("biking"), ("17:00", 20))
        self.assertEqual(by["biking"]["where"], ["restaurant"])
        self.assertEqual(span("dinner service"), ("17:30", 330))
        self.assertEqual(by["dinner service"]["with_whom"], ["kitchen team", "head chef Marco"])
        self.assertEqual(span("staff meal"), ("23:00", 80))  # its own name is kept (chat 31)
        self.assertEqual(by["going to bed"]["start"], "01:00")

    def test_live_26_sick_baby_replayed(self):
        """Live chat 26 (4 December), Noor, home with a sick baby: 'straight away, took about 25 min', 'we both dozed
        on the couch till the call' (made a waking up, then 'we both' as a person and the end at 20:00), 'worked till
        about 10.15 then drove to the GP' (a second 'working'), 'after the GP we went to the pharmacy' (after the
        afternoon work), 'the emails were part of the work log-in', four new activities overwriting each other after
        that join (event numbers), 'between work and Sam coming home I just played with Lina' (Sam as company)."""
        by, events, reply = self.replay("chat26_noor_sick_baby.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("feeding"), ("05:40", 25))
        self.assertEqual(span("dozing"), ("06:10", 110))
        self.assertEqual(by["dozing"]["with_whom"], ["Lina"])
        self.assertEqual(span("logging into work from home"), ("08:05", 130))
        self.assertIn("answering emails", by["logging into work from home"]["what"])
        self.assertNotIn("answering emails", by)
        self.assertEqual(span("driving to GP"), ("10:15", 10))
        self.assertEqual(by["going to the pharmacy"]["start"], "11:00")
        self.assertEqual(span("working"), ("12:00", 240))
        self.assertEqual(by["playing with Lina"]["with_whom"], ["Lina"])
        self.assertEqual(by["dinner"]["start"], "19:00")
        self.assertIn("putting Lina to bed", by)
        self.assertEqual(by["going to bed"]["start"], "21:00")
        self.assertEqual(len(events), len({e["event_label"] for e in events}))

    def test_live_27_retired_day_replayed(self):
        """Live chat 27 (4 December), Henk, retired, terse: 'tea and the newspaper till 8, then the garden all
        morning' (the garden lost 08:00 and its place), 'then lunch with Ria, soup', 'then walked the dog to the dike'
        (not a trip first), 'news was just half an hour, after that we did a crossword' (the crossword as a thing of
        the tv), 'an hour maybe, then read till bed' (the reading lost), 'fixed the shed door, took most of the
        afternoon' (after bedtime), 'after the walk, until Ria came home at 5'."""
        by, events, reply = self.replay("chat27_henk_retired.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("drinking tea"), ("07:00", 60))
        self.assertEqual(span("gardening"), ("08:00", 240))
        self.assertEqual(by["gardening"]["where"], ["garden"])
        self.assertEqual(by["lunch"]["what"], ["soup"])
        self.assertEqual(by["walking the dog"]["start"], "13:30")
        self.assertEqual(span("watching tv"), ("18:30", 30))
        self.assertEqual(span("doing crossword"), ("19:00", 60))
        self.assertEqual(span("reading"), ("20:00", 120))
        self.assertEqual(span("fixing the shed door"), ("14:30", 150))

    def test_live_28_school_day_replayed(self):
        """Live chat 28 (4 December), Priya, 16, texting style: 'mom drove me to school' then "school from 8:15 to 3"
        (the times went to the drive), 'math test 2nd period ... lunch w Zoe and Mila' (chained after school at
        15:00), 'mom just drops me off. my class ofc' (a habit as a new activity, the class lost), "2nd period is like
        9:05 to 9:55" (a new 'period'), 'got home like 5:40 and literally passed out on my bed for an hour' (a
        bedtime too, and the ride got the morning's 55 minutes), 'half hr'."""
        by, events, reply = self.replay("chat28_priya_school.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("driving to school"), ("07:20", 55))
        self.assertEqual(by["driving to school"]["where"], ["school"])
        self.assertEqual(span("school"), ("08:15", 405))
        # (the drive's 55 minutes, worked out from school at 8:15, is now asked, Martín's spoken test, 8 December:
        # the recorded "my class ofc" answered who was at school and now comes one question late, so it is not
        # checked here)
        self.assertTrue(any(t["speaker"] == "agent" and "driving to school: how long" in t["utterance"]
                            for t in self.agent.memory("s")["turns"]))
        self.assertEqual(span("math test"), ("09:05", 50))
        self.assertEqual(span("lunch"), ("12:20", 40))
        self.assertNotIn("dropping off", by)
        self.assertNotIn("period", by)
        self.assertEqual(span("riding bus"), ("17:00", 40))
        self.assertEqual(span("resting"), ("17:40", 60))
        self.assertNotIn("going to bed", by)
        self.assertEqual(span("dinner"), ("19:00", 30))

    def test_live_29_wedding_shoot_replayed(self):
        """Live chat 29 (4 December), Marieke, wedding photographer: 'packed my gear' put in the drive's things,
        'Started shooting the bride getting ready at 9' dropped as someone else's doing ('Started' as a subject),
        'little church' of the ceremony given to the shoot, "the bride's parents' house" cut to 'bride', 'I left
        around 10. drove home' (the drive lost 22:00), 'edit' as a label, 'then I shot the party until I left' lost,
        'in the barn where the party was' (a new 'party')."""
        by, events, reply = self.replay("chat29_marieke_wedding.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("packing my gear"), ("07:00", 20))
        self.assertEqual(span("driving to the venue"), ("07:30", 60))
        self.assertEqual(span("shooting"), ("09:00", 120))
        self.assertEqual(by["shooting"]["where"], ["the bride's parents' house"])
        self.assertEqual(by["ceremony"]["where"], ["a little church"])
        self.assertEqual(span("first dance"), ("20:30", 5))
        self.assertEqual(by["first dance"]["where"], ["barn"])
        self.assertNotIn("party", by)
        self.assertEqual(span("photographing"), ("20:35", 85))
        self.assertEqual(span("drive home"), ("22:00", 40))
        self.assertEqual(span("editing sneak peeks"), ("22:40", 140))

    def test_live_30_job_hunt_replayed(self):
        """Live chat 30 (4 December), Sam, job hunting, vague and flat: 'was going to go to the gym but didn't' (saved
        as an activity), 'on my laptop' as a place, 'a couple hours maybe', 'till lunchtime' (ends at lunch once
        timed), 'around half 12' (Qwen 12:00), 'doomscrolled and prepped for the interview' (put after it), 'just me
        and the recruiter on zoom' (alone), 'along the river, alone with my music', 'until kai got home' (Kai as
        company)."""
        by, events, reply = self.replay("chat30_sam_jobhunt.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertFalse(any("gym" in label for label in by))
        self.assertEqual(span("applying to jobs"), ("10:30", 120))
        self.assertEqual(span("lunch"), ("12:30", 20))
        self.assertEqual(span("doomscrolling"), ("12:50", 60))
        self.assertEqual(span("prepping"), ("13:50", 10))
        self.assertEqual(by["video interview"]["with_whom"], ["recruiter"])
        self.assertEqual(by["run"]["where"], ["river"])
        self.assertTrue(by["run"]["alone"] if "alone" in by["run"] else True)
        self.assertEqual(by["watching youtube"]["with_whom"], [])

    def test_live_31_chef_day_replayed(self):
        """Live chat 31 (5 December), Lucas, a chef: 'prep till 17:00, staff meal 17:00 - 17:30 with the whole brigade'
        (the staff meal's start dropped, renamed lunch and joined to it; prep kept Qwen's 17:30), 'the uber ride was
        like 20 min' (a new ride before the gym), 'kitchen, yeah with her, quick 10 min break' (Inès dropped as
        unsaid, the 10 minutes lost)."""
        by, events, reply = self.replay("chat31_lucas_chef.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("prep"), ("14:00", 180))
        self.assertEqual(span("staff meal"), ("17:00", 30))
        self.assertEqual(by["lunch"]["start"], "13:25")
        self.assertEqual(span("taking an Uber"), ("01:00", 20))
        self.assertEqual(by["taking an Uber"]["event_type"], "travel")
        self.assertFalse(any(label.startswith("uber") or label == "riding" for label in by))
        self.assertEqual(by["coffee"]["how_long"], 10)
        self.assertEqual(by["coffee"]["with_whom"], ["Inès"])

    def test_live_32_parcel_driver_replayed(self):
        """Live chat 32 (5 December), Yusuf, a parcel driver: 'I drive parcels' as one activity 05:15-15:30, 'at the
        depot by 6, loading the van took about 45 min' (lost), 'Mo helps me sometimes but he was sick' (Mo as company),
        'tea and then drove to the depot' (filled after the noon break), 'shower was 10 min and prayer maybe 10 too',
        'drove home. home around 16:30', 'picked up my daughter from football practice' (at home), 'fell asleep on the
        couch' (lost), 'slept till 8 when my wife woke me up' (20:00-08:00 with the wife), 'bed for real at 21:30',
        'right when I woke up' (from the nap, not the morning)."""
        by, events, reply = self.replay("chat32_yusuf_parcels.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("shower"), ("05:15", 10))
        self.assertEqual(span("praying fajr"), ("05:25", 10))
        self.assertEqual(span("driving to depot"), ("05:40", 20))
        self.assertEqual(span("loading the van"), ("06:00", 45))
        self.assertEqual(by["loading the van"]["where"], ["depot"])
        self.assertEqual(by["loading the van"]["with_whom"], ["other drivers"])
        self.assertEqual(span("delivering parcels"), ("06:45", 525))
        self.assertIn("Amersfoort north", by["delivering parcels"]["where"])
        self.assertEqual(span("driving home"), ("15:55", 35))
        self.assertEqual(by["picking up daughter from football practice"]["where"], [])
        self.assertEqual(span("dinner"), ("18:00", 30))
        self.assertEqual(span("sleeping"), ("18:30", 90))
        self.assertEqual(by["sleeping"]["with_whom"], [])
        self.assertEqual(span("showering"), ("20:00", 10))
        self.assertEqual(by["going to bed"]["start"], "21:30")

    def test_live_34_wedding_photographer_replayed(self):
        """Live chat 34 (5 December), Dimitri, a wedding photographer: 'about 6:30, ... got up early' (the 6:30 lost),
        'The ceremony was at 11 but I had to be at the bride's house at 9 for the getting ready shots' (the ceremony
        dropped as someone else's doing, the shots put after the shoot), 'The ceremony and reception were at a castle'
        (lost), 'pick up Anouk at 8:15' (20:15), 'Left home at 7:30, it's a 40 minute drive', 'around midnight', 'before
        bed, took like half an hour, so bed around 12:30' (the half hour went to the bed, bed at 12:30 first in the day),
        'left the castle around 10:45' (10:45 in the morning) and "And midnight, what did you do?"."""
        by, events, reply = self.replay("chat34_dimitri_wedding.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "06:30")
        self.assertEqual(span("charging batteries and cleaning lenses"), ("06:30", 45))
        self.assertEqual(span("driving to Amersfoort"), ("07:30", 40))
        self.assertEqual(by["picking up"]["start"], "08:15")
        self.assertEqual(span("wedding shoot"), ("09:00", 780))
        self.assertIn("ceremony at 11:00", by["wedding shoot"]["what"])
        self.assertNotIn("ceremony", by)
        self.assertIn("castle near Utrecht", by["wedding shoot"]["where"])
        self.assertEqual(span("packing up"), ("22:00", 45))
        self.assertEqual(span("driving home"), ("22:45", 75))
        self.assertEqual(span("backing up cards"), ("00:00", 30))
        self.assertEqual(by["going to bed"]["start"], "00:30")
        self.assertTrue(by["going to bed"].get("next_day"))
        self.assertNotIn("And midnight", " ".join(t["utterance"] for t in self.agent.memory("s")["turns"]))

    def test_live_35_student_replayed(self):
        """Live chat 35 (5 December), Mei, a student who writes casually: 'heyy im mei' (not greeted by name), 'had no
        class til 13:00 so i slept in lol. made toast and coffee and watched an episode of a kdrama' (a 10:00-13:00
        sleep, "What time was the nap?", breakfast lost, the kdrama at 13:00, "after the movie"), 'the episode was like
        an hour', 'yep same, in bed with my laptop' ('bed' an activity), 'i actually left at 12:30 ..., i showered
        first', 'before that i just scrolled tiktok', 'sat with Femke and Yara like always' (lost), 'then 20 min walk
        back' (lost), 'until dinner at 7, so 3 hours' (lost) and 'flashcards till like 11' (lost)."""
        by, events, reply = self.replay("chat35_mei_student.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        turns = " ".join(t["utterance"] for t in self.agent.memory("s")["turns"])
        self.assertIn("Nice to meet you, Mei", turns)
        self.assertNotIn("nap", turns)
        self.assertNotIn("sleeping", by)
        self.assertEqual(span("breakfast"), ("10:00", 20))
        self.assertEqual(span("watching a kdrama"), ("10:20", 60))
        self.assertEqual(by["watching a kdrama"]["status"]["with_whom"], "explicit_none")
        self.assertNotIn("bed", by)
        self.assertEqual(span("scrolling TikTok"), ("11:20", 40))
        self.assertEqual(by["shower"]["start"], "12:00")
        self.assertEqual(span("biking to campus"), ("12:30", 15))
        self.assertEqual(sorted(by["attending a lecture"]["with_whom"]), ["Femke", "Yara"])
        self.assertEqual(span("walking back"), ("15:30", 20))
        studying = sorted((e["start"], e["how_long"]) for e in events if e["event_label"] == "studying")
        self.assertEqual(studying, [("16:00", 180), ("20:30", 150)])
        self.assertEqual(by["dinner"]["start"], "19:00")
        self.assertIn("skincare", by)

    def test_live_50_night_nurse_replayed(self):
        """Live chat 50 (6 December), Amara, nurse on nights: 'cooking and eating took like 40 minutes' (a thing of the
        breakfast), 'I watched the news while I was eating, not after', 'My shift ended at 7:30, then I took the bus
        home, so around 7:35' asked about the way home ending at 8 (read 19:30/19:35, a second trip), 'tea before bed'
        (an untimed bedtime), 'asleep by 9' with the sleep from 9 known (a bedtime 21:00), 'it started at 8 pm
        yesterday' (the shift put this evening), 'Tonight I start again at 8' (lost), 'after my run I showered and
        cooked' (both at 16:15) and 'alone, Joy came home just before we ate' (Joy given to the cooking)."""
        by, events, reply = self.replay("chat50_amara_night_nurse.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["breakfast"]["what"], ["pancakes"])
        self.assertEqual(span("watching the news"), ("14:00", 20))
        self.assertEqual(by["watching the news"]["where"], ["kitchen counter"])
        self.assertEqual(by["shift end"].get("end_known"), "07:30")
        self.assertIsNone(by["shift end"]["start"])
        self.assertEqual(span("going home"), ("07:35", 25))
        self.assertEqual(len([e for e in events if e["event_type"] == "travel"]), 1)
        self.assertNotIn("going to bed", by)
        self.assertEqual(by["shift"]["start"], "20:00")
        showers = sorted((e["start"], e["how_long"]) for e in events if e["event_label"] == "showering")
        self.assertEqual(showers, [("08:00", 10), ("16:15", 15)])
        self.assertEqual(span("cooking"), ("16:30", 90))
        self.assertEqual(by["cooking"]["with_whom"], [])
        self.assertEqual(by["dinner"]["start"], "18:00")
        self.assertIn("Thanks", reply)

    def test_live_49_hospital_cleaner_replayed(self):
        """Live chat 49 (6 December), Rosa, hospital cleaner, simple English: 'shower and drink coffee, twenty
        minutes' then 'ten minutes shower and ten minutes coffee in the kitchen' (the coffee kept 20, a 'make coffee'
        stayed), 'I start work at 6' (lost), 'First I clean the operating rooms with my colleague Fatima, then at 10 we
        have a break' (Fatima and the rooms went to the break), 'I am home at half past two' (lost), 'he works nights'
        (lost Luis at lunch), 'We eat at 7, with Luis and my son Mateo' (an untimed snack), 'I buy vegetables and
        chicken' asked about going to the supermarket (merged into it), 'I am back home at 5' (the shopping's end) and
        'The walk back is also twenty minutes'."""
        by, events, reply = self.replay("chat49_rosa_cleaner.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("taking a shower"), ("05:00", 10))
        self.assertEqual(span("drinking coffee"), ("05:10", 10))
        self.assertEqual(by["drinking coffee"]["where"], ["kitchen"])
        self.assertNotIn("make coffee", by)
        self.assertEqual(by["work"]["start"], "06:00")
        self.assertEqual([d.person_name(p) for p in by["work"]["with_whom"]], ["Fatima"])
        self.assertEqual(by["break"]["where"], [])
        self.assertEqual(by["lunch"]["start"], "14:30")
        self.assertEqual([d.person_name(p) for p in by["lunch"]["with_whom"]], ["Luis"])
        self.assertEqual(by["dinner"]["start"], "19:00")
        self.assertEqual(by["cooking dinner"]["with_whom"], [])
        self.assertEqual(span("shopping"), ("16:20", 20))
        home = [e for e in events if e["event_label"] == "going home"]
        self.assertEqual([(e["start"], e["how_long"]) for e in home], [("14:00", 30), ("16:40", 20)])
        self.assertEqual(by["watching TV"]["start"], "17:00")

    def test_live_48_teen_school_day_replayed(self):
        """Live chat 48 (6 December), Jayden, 15, texting style: 'brushed teeth got dressed n ate cereal, then bus at
        7:40' (dressing merged, bus lost), 'idk like right away, all of it took maybe 25 min', 'teeth n dressing like 5
        min each', 'school starts 8:15' (lost), 'lunch w Dev n Ollie at 12' (given to school), 'my dad picked me up,
        got home 5:20' (put after lunch), 'played fortnite w Ollie online till dinner' (Ollie at dinner)."""
        by, events, reply = self.replay("chat48_jayden_teen.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("brushing teeth"), ("07:10", 5))
        self.assertEqual(span("getting dressed"), ("07:15", 5))
        self.assertEqual(span("breakfast"), ("07:20", 15))
        self.assertEqual(by["taking the bus"]["start"], "07:40")
        self.assertEqual(by["school"]["start"], "08:15")
        self.assertEqual(sorted(by["lunch"]["with_whom"]), ["Dev", "Ollie"])
        self.assertEqual(by["school"]["with_whom"], [])
        self.assertEqual(span("going home"), ("17:00", 20))
        self.assertEqual(by["dinner"]["with_whom"], ["fam"])
        self.assertEqual(span("homework"), ("19:00", 60))
        self.assertIn("Bye", reply)

    def test_live_47_remote_developer_replayed(self):
        """Live chat 47 (6 December), Tomasz, remote developer, '14h30' clocks: 'Cooking and eating together about 20
        minutes, the rest of the time was Slack', a distance as the gym's place, 'until 14h15. From 14h30 ...' (lunch
        at 14:15), 'I biked there first ... So I left home at 16h15' (given to the ride home), 'After dinner I did the
        dishes' (dinner lost its 18:00), 'Before that I helped Kuba', 'Between 16h55 and 17h30 Kuba had a snack and I
        answered emails', 'Dishes 20 minutes', and 'The film was with Kuba and Agnieszka, in the living room, from
        19h30'."""
        by, events, reply = self.replay("chat47_tomasz_remote_dev.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("breakfast"), ("06:45", 20))
        self.assertNotIn("cooking and eating", by)
        self.assertNotIn("using Slack", by)
        self.assertEqual(by["gym"]["where"], ["gym"])
        self.assertEqual(span("lunch"), ("13:45", 30))
        self.assertEqual(span("biking to school"), ("16:15", 15))
        self.assertEqual(span("cycling home"), ("16:40", 15))
        self.assertEqual(span("answering emails"), ("16:55", 35))
        self.assertEqual(span("helping with homework"), ("17:30", 30))
        self.assertEqual(span("dinner"), ("18:00", 40))
        self.assertEqual(span("doing the dishes"), ("18:40", 20))
        self.assertNotIn("snack", by)
        self.assertNotIn("dishes", by)
        self.assertEqual(span("watching a film"), ("19:30", 150))
        self.assertEqual(by["watching a film"]["where"], ["living room"])
        self.assertIn("Bye", reply)

    def test_live_46_bassist_gig_replayed(self):
        """Live chat 46 (6 December), Diego, bass player with a wedding gig past midnight: 'late lol, like 11 ... made
        eggs and coffee, ate on the balcony' (waking and breakfast lost), 'scrolling my phone the whole time' (an
        activity after the breakfast), 'nah more like 2, i had a quick shower first and ate a sandwich' (14:00 given to
        the shower), 'sandwich took like 15', 'the chilling was till i left', 'played till half 1' (13:30), 'we packed
        up, took forever, like 45 min' (lost), and 'leftover pasta in the kitchen before bed' (into the 16:45 dinner)."""
        by, events, reply = self.replay("chat46_diego_bassist.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "11:00")
        self.assertEqual(by["breakfast"]["where"], ["balcony"])
        self.assertIn("scrolling phone", by["breakfast"]["what"])
        self.assertNotIn("scrolling phone", by)
        self.assertEqual(span("loading the van"), ("14:00", 20))
        self.assertEqual(span("shower"), ("13:30", 10))
        self.assertEqual(span("snack"), ("13:40", 15))
        self.assertEqual(span("chilling"), ("14:20", 40))
        self.assertEqual(by["soundcheck"]["with_whom"], ["whole band"])
        self.assertEqual(by["dinner"]["where"], ["the venue"])
        self.assertEqual(span("gig"), ("20:00", 330))
        self.assertEqual(span("packing up"), ("01:30", 45))
        self.assertEqual(span("late-night snack"), ("03:15", 15))
        self.assertEqual(by["driving home"]["with_what"], [])
        self.assertIn("Bye", reply)

    def test_live_45_retired_gardener_replayed(self):
        """Live chat 45 (6 December), Henk, retired gardener: 'sat in the conservatory with the newspaper until 7:30'
        (one 'making coffee'), 'breakfast together' ('together' as a place), 'cycled to the allotment club for the board
        meeting, it started at 3:30 and went on till 5. Jan and Wim were there too' (the meeting lost), and the TV with
        only its end known shown after going to bed."""
        by, events, reply = self.replay("chat45_henk_retired.json")
        self.assertEqual(by["reading the newspaper"]["where"], ["conservatory"])
        self.assertEqual(by["breakfast"]["where"], [])
        meeting = by["board meeting"]
        self.assertEqual((meeting["start"], meeting["how_long"]), ("15:30", 90))
        self.assertEqual(meeting["with_whom"], ["Jan", "Wim"])
        self.assertEqual(meeting["where"], ["allotment club"])
        self.assertEqual(by["cycling to the allotment club"]["start"], "15:00")
        # The ride home after the meeting (until 17:00, dinner at 6) is now asked, not assumed to be an hour (Martín's
        # spoken test, 8 December). The recorded chat answered the dinner's length instead, so it goes out of step
        # here: the TV's length and the goodbye that came after are no longer checked.
        self.assertTrue(any(t["speaker"] == "agent" and "how long did the cycling" in t["utterance"].lower()
                            for t in self.agent.memory("s")["turns"][-12:]))
        self.assertEqual(by["going to bed"]["start"], "22:00")

    def test_live_44_student_cafe_replayed(self):
        """Live chat 44 (6 December), Noor, student with a cafe job, typed signs and 24h clocks: 'right after → 10
        min. breakfast ~15 min' (both lost), 'w/ Sami & Ilse' (one person), 'library till 15:30 working on the group
        assignment' (a 'library' activity), 'with my coworker Femke. the cafe is 10 min by bike from the library'
        (Femke given to the ride, the ride put after the shift), 'reheated leftover curry' (a second dinner), the
        reading given the homework's 'econometrics', and 'skincare' (skincare)."""
        by, events, reply = self.replay("chat44_noor_student.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("taking a shower"), ("07:45", 10))
        self.assertEqual(span("breakfast"), ("07:55", 15))
        self.assertEqual(by["lunch"]["with_whom"], ["Sami", "Ilse"])
        self.assertNotIn("library", by)
        self.assertEqual(by["working on the group assignment"]["where"], ["library"])
        self.assertEqual(by["shift at the cafe"]["with_whom"], ["Femke"])
        ride = by["biking to cafe"]
        self.assertEqual(by["shift at the cafe"]["after"], next(r for r, e in self.agent.memory("s")["events"].items()
                                                                if e is not None and e["event_label"] == "biking to cafe"))
        self.assertEqual(ride["how_long"], 10)
        self.assertEqual(span("reheating curry"), ("20:15", 5))
        self.assertEqual(span("dinner"), ("20:20", 45))
        self.assertEqual(by["reading"]["what"], [])
        self.assertEqual(by["skincare"]["what"], [])
        self.assertEqual(by["going to bed"]["start"], "23:30")
        self.assertIn("Bye", reply)

    def test_live_43_trucker_replayed(self):
        """Live chat 43 (6 December), Lucia, long-distance truck driver: 'had a coffee from my thermos' ('breakfast'),
        'checked the tires and the load' ('checking'), 'the checks maybe 20' (bare number), 'the mandatory break, 45
        min. I had breakfast at a truck stop' (breakfast after the break), 'called Rui' ('calling'), 'the forklift guy
        was on lunch' (a lunch), 'waited in the cab like an hour and then unloading was 40 min' (one unloading of 100),
        'Paco and his colleague', 'from 3 to 4. then I loaded the return cargo' (the range given to the loading),
        'Paco again. then the drive alone' (a new drive; Paco dropped), 'we talked till like 10' and 'after dinner I
        called Rui again' (a second dinner)."""
        by, events, reply = self.replay("chat43_lucia_trucker.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("coffee"), ("05:00", 10))
        self.assertEqual(span("checking the tires and the load"), ("05:10", 20))
        self.assertNotIn("break", by)
        self.assertEqual(span("breakfast"), ("09:30", 45))
        self.assertEqual(span("waiting"), ("13:00", 60))
        self.assertEqual(span("unloading"), ("14:00", 40))
        self.assertEqual(by["unloading"]["where"], ["warehouse"])
        self.assertEqual(by["unloading"]["with_whom"], ["Paco", "Paco's colleague"])
        self.assertEqual(span("lunch"), ("15:00", 60))
        self.assertEqual(span("loading the return cargo"), ("16:00", 60))
        self.assertEqual(by["loading the return cargo"]["with_whom"], ["Paco"])
        self.assertNotIn("drive", by)
        self.assertEqual(by["driving to hotel"]["status"]["with_whom"], "explicit_none")
        self.assertEqual(span("dinner"), ("20:30", 90))
        self.assertEqual([e["event_label"] for e in events].count("dinner"), 1)
        self.assertEqual([e["event_label"] for e in events].count("calling Rui"), 2)
        self.assertIn("Bye", reply)

    def test_live_42_baker_replayed(self):
        """Live chat 42 (6 December), Kenji, baker, terse lowercase: 'alarm at 3:15' (read as small talk), 'kenji btw'
        (name lost), 'splashed water on my face' ('at face'), 'biked to the bakery, there by 3:45' (arrival lost),
        'shaped the sourdough with Lotte till about 5:30' (started at 5:30), 'done at 7', 'i was on the counter till
        11' ('shopping'), 'lunch ..., quick sandwich' (given to the counter), 'lunch maybe 15 min', 'and did
        tomorrow's prep until 1' (lost), 'lotte helped with both' (a 'helping'), 'stopped at the pharmacy on the way'
        (a place of the ride), 'made pasta for dinner ..., ate it' ('snack'), 'the match went till 8:15' (lost) and
        'got up around 5:30' after scrolling in bed (lost)."""
        by, events, reply = self.replay("chat42_kenji_baker.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "03:15")
        self.assertEqual(self.agent.memory("s")["name"], "Kenji")
        self.assertEqual(by["splashing water on face"]["where"], [])
        self.assertEqual(by["biking to the bakery"]["end_known"], "03:45")
        self.assertEqual(span("shaping sourdough"), ("03:55", 95))
        self.assertEqual(span("making croissants"), ("05:30", 90))
        self.assertEqual(span("working the counter"), ("07:00", 240))
        self.assertNotIn("shopping", by)
        self.assertEqual(span("lunch"), ("11:00", 15))
        self.assertEqual(by["lunch"]["what"], ["quick sandwich"])
        self.assertEqual(span("doing tomorrow's prep"), ("11:45", 75))
        self.assertNotIn("helping", by)
        self.assertEqual(by["stopping at the pharmacy"]["where"], ["pharmacy"])
        self.assertEqual(by["napping"]["with_whom"], ["Mochi"])
        self.assertEqual(span("scrolling phone"), ("16:00", 90))
        self.assertEqual(by["calling mom"]["start"], "17:30")
        self.assertEqual(span("dinner"), ("18:20", 30))
        self.assertNotIn("snack", by)
        self.assertEqual(by["watching football"]["end_known"], "20:15")
        self.assertEqual(by["going to bed"]["start"], "20:30")
        self.assertIn("Bye", reply)

    def test_live_41_new_dad_replayed(self):
        """Live chat 41 (5 December), Dev, new dad on paternity leave, short lowercase: 'baby woke us up like 4 times.
        officially up at 6:30' (waking lost its 6:30), 'fed her a bottle, changed her, then coffee' (the change put
        first), 'just me and her', 'one meeting I couldn't skip, 8 to 9 on teams', 'lol a second', 'the shower was
        right after handing her over, so 7:10 till 7:30' (given to logging on), 'home office upstairs, alone' (a 'home
        office' activity), 'the walk was with Priya too', 'between the walk and lunch I did laundry', 'lunch was with
        her though', 'bath and bedtime routine ... then bed' (bed at 'bedtime'), 'we ate at 7:30' ('breakfast') and
        'then the movie on the couch till 10' (the dinner's 30 min)."""
        by, events, reply = self.replay("chat41_dev_new_dad.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["start"], "06:30")
        feeds = [(e["start"], e["how_long"]) for e in events if e["event_label"] == "feeding baby"]
        self.assertEqual(feeds, [("06:30", 15), ("17:30", 20)])
        self.assertEqual(span("changing baby"), ("06:45", 5))
        self.assertEqual(by["changing baby"]["with_whom"], ["baby"])
        self.assertEqual(span("showering"), ("07:10", 20))
        self.assertEqual(span("having a meeting"), ("08:00", 60))
        self.assertEqual(by["logging on for work"]["where"], ["home office upstairs"])
        self.assertNotIn("home office", by)
        self.assertIn("Priya", by["walk"]["with_whom"])
        self.assertNotIn("Priya", by["having a meeting"]["with_whom"])
        self.assertEqual(span("laundry"), ("10:00", 60))
        self.assertEqual(by["lunch"]["with_whom"], ["Priya"])
        self.assertEqual(span("bath and bedtime routine"), ("18:30", 45))
        self.assertNotIn("bathing", by)
        self.assertEqual(span("dinner"), ("19:30", 30))
        self.assertNotIn("breakfast", by)
        self.assertEqual(span("watching a movie"), ("20:00", 120))
        self.assertEqual(by["going to bed"]["start"], "22:00")
        self.assertIn("Bye", reply)

    def test_live_40_concert_day_replayed(self):
        """Live chat 40 (5 December), Ingrid, cellist on concert day, long messages: "So today was concert day!"
        ('concert day' 07:45-11:30), 'with the whole orchestra and our conductor Mr. Hendriks' (orchestra lost), 'with
        Sem, he's my stand partner. after the rehearsal we had a light dinner together' ('having a light', Sem lost),
        'took a taxi home and was asleep by 1' (no way home, sleep at 13:00), 'same hall as the rehearsal, the whole
        orchestra ..., and my parents' (Sem from 'same', place and company lost) and 'until we went on stage'."""
        by, events, reply = self.replay("chat40_ingrid_concert.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertNotIn("concert day", by)
        self.assertEqual(span("practicing"), ("09:00", 180))
        self.assertIn("orchestra", by["dress rehearsal"]["with_whom"])
        self.assertEqual(span("light dinner"), ("17:30", 45))
        self.assertEqual(by["light dinner"]["with_whom"], ["Sem"])
        self.assertEqual(by["concert"]["where"], ["Concertgebouw"])
        self.assertNotIn("Sem", by["concert"]["with_whom"])
        self.assertEqual(span("sitting quietly"), ("19:00", 60))
        self.assertIn("going home", by)
        self.assertEqual(by["sleeping"]["start"], "01:00")
        self.assertTrue(by["sleeping"].get("next_day"))
        self.assertIn("Bye", reply)

    def test_live_39_night_nurse_replayed(self):
        """Live chat 39 (5 December), Tomás, ER nurse on night shifts: 'woke up at noon cause I'm on night shifts at
        the hospital this week' (waking 'at hospital this'), 'went straight after, biked there in 10 min. did legs and
        some cardio' (no gym start, a second 'working out'), 'got home around 3, ... lazed around on my phone till the
        nap' (lazing placed at 'around', a second nap, the way home after the nap), 'same for the nap', 'my shift is
        8pm to 8am' (20:00-20:00), 'ate it with Pablo before leaving', 'cooked alone, Pablo just joined to eat', 'Dr.
        Okafor. busy night' (Okafor lost), 'break at 3' after '2am' (15:00) and the metro home at 8:15 (put first)."""
        by, events, reply = self.replay("chat39_tomas_night_nurse.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["waking up"]["where"], [])
        self.assertEqual(span("biking to the gym"), ("13:10", 10))
        self.assertEqual(span("gym"), ("13:20", 90))
        self.assertEqual(by["gym"]["what"], ["legs and some cardio"])
        self.assertNotIn("working out", by)
        self.assertEqual(span("going home"), ("14:50", 10))
        self.assertEqual(span("lazing around"), ("15:10", 50))
        self.assertNotIn("taking a nap", by)
        self.assertEqual(by["napping"]["where"], ["bed"])
        self.assertIn("taking the metro to the hospital", by)
        self.assertEqual(span("working"), ("20:00", 720))
        self.assertEqual([d.person_name(p) for p in by["working"]["with_whom"]], ["Dr. Okafor"])
        self.assertEqual(span("having a break"), ("03:00", 30))
        self.assertTrue(by["metro home"].get("next_day"))
        self.assertEqual([d.person_name(p) for p in by["dinner"]["with_whom"]], ["Pablo"])
        self.assertEqual(by["making dinner"]["with_whom"], [])
        self.assertIn("Bye", reply)

    def test_live_38_teacher_replayed(self):
        """Live chat 38 (5 December), Sofia, a teacher, casual lowercase: 'coffee ... while checking my lesson plans'
        (a second coffee), 'until 10:15. then a 20 min break ... then two more classes till 12:30' (the break and the
        second classes lost their clocks), 'just me and like 28 teenagers', 'library, with the whole english
        department' (a 'library session' saved), 'back home around 9' (the sushi at home), 'had a snack' (lost) and
        "the drive home was only 25 min" (a gap named between other activities)."""
        by, events, reply = self.replay("chat38_sofia_teacher.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        labels = [e["event_label"] for e in events]
        self.assertEqual(labels.count("drinking coffee"), 1)
        self.assertEqual(span("drinking coffee"), ("06:00", 10))
        self.assertEqual(span("break"), ("10:15", 20))
        classes = [e for e in events if e["event_label"] == "teaching classes"]
        self.assertEqual([(e["start"], e["how_long"]) for e in classes], [("07:30", 165), ("10:35", 115)])
        self.assertEqual([d.person_name(p) for p in classes[1]["with_whom"]], ["teenagers"])
        self.assertEqual(span("department meeting"), ("13:30", 90))
        self.assertEqual(by["department meeting"]["where"], ["library"])
        self.assertNotIn("library session", by)
        self.assertEqual(span("snack"), ("18:00", 10))
        self.assertEqual(span("driving home"), ("15:00", 25))
        self.assertNotIn("home", by["grabbing sushi"]["where"])

    def test_live_37_work_from_home_replayed(self):
        """Live chat 37 (5 December), Aisha, works from home with two kids, non-native English in the present tense:
        'we eat all together until 7' (breakfast lost), 'bring kids to school' and 'cycling to school' (twice), 'After
        I come back home' (no way home), 'I get the kids dressed and I shower quick, 10 minutes' (one 'getting
        ready'), 'Right after breakfast, 7. Takes 20 min' (19:00), 'my husband come home at 18.00 and we eat all 4'
        ('husband coming home' saved, dinner merged into the cooking), cooking 'at park', 'at 20.00 they go to bed'
        (the bath at 20:00), 'from 20.30 until I sleep' and "How did your day continue after sleep?"."""
        by, events, reply = self.replay("chat37_aisha_wfh.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("breakfast"), ("06:30", 30))
        self.assertEqual([d.person_name(p) for p in by["breakfast"]["with_whom"]], ["kids"])
        self.assertEqual(span("getting the kids dressed"), ("07:00", 20))
        self.assertEqual(span("showering"), ("07:20", 10))
        self.assertNotIn("getting ready", by)
        self.assertNotIn("cycling to school", by)
        self.assertEqual(by["bring kids to school"]["event_type"], "travel")
        self.assertIn("going home", by)
        self.assertNotIn("husband coming home", by)
        self.assertEqual(span("dinner"), ("18:00", 45))
        self.assertEqual([d.person_name(p) for p in by["dinner"]["with_whom"]], ["husband"])
        self.assertEqual(by["cooking dinner"]["where"], ["kitchen"])
        self.assertEqual(span("bath"), ("18:45", 30))
        self.assertEqual(span("reading a book"), ("20:30", 120))
        self.assertNotIn("continue after sleep", " ".join(t["utterance"] for t in self.agent.memory("s")["turns"]))

    def test_live_36_retired_replayed(self):
        """Live chat 36 (5 December), Gerrit, retired, short answers: 'The coop in the back.' (saved at 'back'), 'Lunch
        at twelve. Soup. Then a nap till half two.' (spoken hours not read; the nap 14:30-16:30), 'Drove to the doctor
        in town. Appointment at quarter past three' (one 'driving to the doctor' at 15:15), 'Then my grandson called,
        half an hour' (the call dropped as the grandson's doing, its length on the tea), 'TV after, bed by nine' (the
        TV and the 21:00 lost) and 'Living room. Annie too' (Annie lost)."""
        by, events, reply = self.replay("chat36_gerrit_retired.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(by["feeding chickens"]["where"], ["The coop in the back"])
        self.assertEqual(span("lunch"), ("12:00", 30))
        self.assertEqual(span("nap"), ("12:30", 120))
        self.assertEqual(by["driving to the doctor"]["start"], "14:30")
        self.assertEqual(span("doctor's appointment"), ("15:15", 20))
        # (the drive's length, worked out from the gap, is now asked (8 December): the recorded answers after it were
        # given to other questions, so what comes after the appointment is no longer checked here)

    def test_live_33_night_nurse_replayed(self):
        """Live chat 33 (5 December), Ingrid, a night nurse: 'slept until 2 pm' (08:15-14:00), 'The call was from home'
        (stayed at the supermarket), 'quarter past three' in words, 'Around 8:45, I packed my bag and changed. Before
        that we watched the news together' (packing and changing apart from the getting ready, the news at 20:45),
        'left for my night shift at 9:15', and 'What did you do around noon?' asked over the sleep."""
        by, events, reply = self.replay("chat33_ingrid_nights.json")
        span = lambda label: (by[label]["start"], by[label]["how_long"])  # noqa: E731
        self.assertEqual(span("sleeping"), ("08:15", 345))
        self.assertEqual(by["video call"]["where"], ["home"])
        self.assertEqual(span("walking to the supermarket"), ("15:15", 45))
        self.assertEqual(by["getting ready"]["start"], "20:45")
        self.assertNotIn("changing", by)
        self.assertNotIn("packing my bag", by)
        self.assertEqual(span("watching the news"), ("19:00", 105))
        self.assertEqual(by["watching the news"]["with_whom"], ["Pieter"])
        self.assertEqual(span("going to shift"), ("21:15", 45))
        self.assertEqual(span("night shift"), ("22:00", 540))
        self.assertNotIn("around noon", " ".join(t["utterance"] for t in self.agent.memory("s")["turns"]))

    def test_live_5_saturday_with_kids(self):
        # Live chat 5 (night 3 December), readings as Qwen gave them
        self.agent.start("s")
        self.say("Hey! I'm Sofia", reading("answer", name="Sofia"))
        kids = [{"mention": "Leo and Mia", "person": "Leo and Mia"}]
        self.say("it's Saturday so I slept in, woke up around 9:30, took my dog Max to the park for half an hour, then "
                 "made pancakes with my kids Leo and Mia and we ate them together", reading(new=[
                     activity("waking up", kind="personal_care", importance="minor", start="09:30"),
                     activity("walking the dog", kind="pet_care", start="09:30", end="10:00", duration=30,
                              where=["park"], with_whom=[{"mention": "Max", "person": "Max"}]),
                     activity("slept in", kind="personal_care", start="09:30", end="09:30"),
                     activity("took to the park", kind="leisure", start="09:30", end="10:00", duration=30),
                     activity("cooking", kind="household", start="10:00", end="10:30", duration=30, with_whom=kids,
                              description="made pancakes"),
                     activity("eating", kind="meal", start="10:30", end="11:00", duration=30, with_whom=kids,
                              description="ate pancakes")]))
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual(events["waking up"]["start"], "09:30")
        self.assertNotIn("slept in", events)
        self.assertNotIn("took to the park", events)
        self.assertNotIn("taking to the park", events)
        self.assertEqual(events["walking the dog"]["how_long"], 30)
        # "at 12 we drove to my parents' house for lunch, it took about 40 minutes, we stayed there until 4"
        ref = next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "walking the dog")
        self.agent.memory("s")["events"][ref]["start"] = "09:45"
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "continue", "event_id": ref}
        self.say("I drove to my parents' house for lunch at 12, it took about 40 minutes, we stayed there until 4",
                 reading(new=[activity("driving", kind="travel", importance="minor", start="12:00", duration=40,
                                       where=["parents' house"], description="drove to my parents' house"),
                              activity("staying", kind="social", start="12:00", end="16:00", duration=4,
                                       where=["parents' house"]),
                              activity("lunch", kind="meal", start="12:40", end="16:00", duration=180,
                                       where=["parents' house"])]))
        events = {e["event_label"]: e for e in self.agent.memory("s")["events"].values()}
        self.assertEqual((events["driving to parents"]["start"], events["driving to parents"]["how_long"]),
                         ("12:00", 40))
        self.assertEqual(events["lunch"]["start"], "12:40")
        self.assertIsNone(events["lunch"]["how_long"])
        self.assertEqual(events["visiting parents"].get("end_known"), "16:00")
        self.assertEqual(events["visiting parents"]["after"],
                         next(r for r, e in self.agent.memory("s")["events"].items() if e["event_label"] == "lunch"))

    def test_relaxing_was_before_lunch_moves_it(self):
        self.start_morning()
        self.say("I prepared lunch at 13:00 for half an hour", reading(new=[
            activity("preparing lunch", kind="household", start="13:00", duration=30)]))
        self.say("Then I relaxed for 30 minutes", reading(new=[activity("relaxing", kind="leisure", duration=30)]))
        events = self.agent.memory("s")["events"]
        self.assertEqual(events["event3"]["start"], "13:30")
        self.say("Relaxing was before preparing lunch, not after", reading("answer"))
        events = self.agent.memory("s")["events"]
        self.assertEqual(events["event3"]["start"], "12:30")
        self.assertEqual(events["event2"]["after"], "event3")

    def test_reaction_does_not_invent_company(self):
        # Live test 3 December: "I had breakfast at 9:30 and then went to class" -> "Oh nice, a breakfast with friends!"
        state = new_state("s")
        state["turns"] = [{"turn_id": 1, "speaker": "user",
                           "utterance": "I had breakfast at 9:30 and then went to class"}]
        goal = {"kind": "fields"}
        self.assertEqual(check_reply("Oh nice, a breakfast with friends! How long did it take?",
                                     "I had breakfast at 9:30 and then went to class", goal, state, True),
                         "How long did it take?")
        with self.assertRaises(ValueError):
            check_reply("How long was breakfast with your friends?", "I had breakfast", goal, state, True)
        # Live test: "I took 15 minutes" -> "Pizza place, and were you with anyone?" (copied prompt example)
        self.assertEqual(check_reply("Pizza place, yum! Were you with anyone?", "I took 15 minutes",
                                     goal, state, True), "Were you with anyone?")
        self.assertEqual(check_reply("Oh nice, class at the university! How long was it?", "Then I went to class",
                                     goal, state, True), "Oh nice, class at the university! How long was it?")
        # Offering options and company the person told are fine
        self.assertEqual(check_reply("Were you with friends or alone?", "I had breakfast", goal, state, True),
                         "Were you with friends or alone?")
        state["turns"].append({"turn_id": 2, "speaker": "user", "utterance": "With my friends from class"})
        self.assertEqual(check_reply("Oh nice, breakfast with friends! How long did it take?", "With my friends",
                                     goal, state, True), "Oh nice, breakfast with friends! How long did it take?")

    def test_two_activities_are_reviewed_in_order_without_echo(self):
        self.start_morning()
        reply = self.say("I had breakfast with Ines and then went to the gym", reading(new=[
            activity("breakfast", kind="meal", with_whom=[{"mention": "Ines", "person": "Ines"}]),
            activity("gym", "the gym", kind="sport", where=["gym"], description="went to the gym")]))
        # Names which activity we start with, but does not repeat the sentence
        self.assertEqual(reply, "What time was breakfast, and how long did it take?")
        self.assertNotIn("Breakfast with Ines.", reply)

        reply = self.say("At 10:15, for 20 minutes", reading("answer", updates=[
            update("event2", start="10:15", duration=20)]))
        # What was eaten is asked right then (Martín, 8 December)
        self.assertEqual(reply, "What did you have for breakfast?")
        reply = self.say("Toast and coffee.", reading("answer", updates=[update("event2", what=["toast", "coffee"])]))
        # Breakfast is complete (Ines known, place alone is not worth a question): switch to the gym, naming it
        self.assertEqual(reply, "And the gym: what time was that, and how long did it take?")
        self.assertNotIn("What did you do after", reply)

        reply = self.say("I got there at 11:30 and stayed an hour", reading("answer", updates=[
            update("event3", start="11:30", duration=60)]))
        # Uses what it knows from breakfast to ask about company
        self.assertEqual(reply, "Were you with Ines again, or with someone else?")

        reply = self.say("No, alone", reading("answer", updates=[update("event3", alone=True)]))
        # 75 minutes between waking up and breakfast: worth a question (30 minutes or less would not be)
        self.assertEqual(reply, "What did you do between waking up and breakfast (09:00, 10:15)?")

        state = self.agent.memory("s")
        self.assertEqual(len(state["events"]), 3)
        self.assertEqual(state["events"]["event2"]["with_whom"], ["Ines"])
        self.assertEqual(state["events"]["event3"]["with_whom"], [])
        self.assertEqual(state["events"]["event3"]["status"]["with_whom"], "explicit_none")

    def test_gap_answers_fill_the_window_and_nothing_closes_it(self):
        self.test_two_activities_are_reviewed_in_order_without_echo()
        reply = self.say("I had a shower", reading("answer", new=[
            activity("shower", "your shower", kind="personal_care", importance="minor")]))
        state = self.agent.memory("s")
        shower = state["events"]["event4"]
        self.assertEqual((shower["start"], shower["how_long"]), ("09:00", 75))
        # Does not ask "what time did the shower start" or "what happened next": the next open window
        self.assertEqual(reply, "What did you do between breakfast and the gym (10:35, 11:30)?")

        reply = self.say("Nothing really", reading("nothing"))
        self.assertIn([635, 690], self.agent.memory("s")["idle"])
        # Transitions vary instead of always "What did you do after ...?"
        self.assertEqual(reply, "And after the gym, what came next?")

    def test_lunch_uses_earlier_companion_and_window_after_gym(self):
        self.test_gap_answers_fill_the_window_and_nothing_closes_it()
        reply = self.say("I had lunch at 13:30", reading(new=[activity("lunch", kind="meal", start="13:30")]))
        self.assertEqual(reply, "How long did it take? And what did you have?")
        reply = self.say("About 45 minutes, I had pasta", reading("answer", updates=[update(
            "event5", duration=45, approximate=True, what=["pasta"])]))
        self.assertEqual(reply, "Where was that, and was Ines there too?")
        reply = self.say("At home with Ines", reading("answer", updates=[update(
            "event5", where=["home"], with_whom=[{"mention": "Ines", "person": "Ines"}])]))
        self.assertEqual(reply, "What did you do between the gym and lunch (12:30, 13:30)?")

    def test_unanswered_details_are_not_asked_again(self):
        self.start_morning()
        self.say("I went for a run", reading(new=[activity("run", "the run", kind="sport")]))
        reply = self.say("I don't remember", reading("dont_know"))
        event = self.agent.memory("s")["events"]["event2"]
        self.assertEqual(event["status"]["start"], "unknown_after_asking")
        self.assertNotIn("what time", reply.lower())

    def test_correction_keeps_history(self):
        self.start_morning()
        self.say("Breakfast at 10:15", reading(new=[activity("breakfast", kind="meal", start="10:15")]))
        self.say("Sorry, it was at 10:30", reading("answer", updates=[update("event2", correction=True,
                                                                           start="10:30")]))
        state = self.agent.memory("s")
        self.assertEqual(state["events"]["event2"]["start"], "10:30")
        change = [c for c in state["changes"] if c["field"] == "start" and c["event_id"] == "event2"][-1]
        self.assertEqual((change["old"], change["new"], change["kind"]), ("10:15", "10:30", "correction"))

    def test_same_activity_mentioned_again_is_not_duplicated(self):
        self.start_morning()
        self.say("I had breakfast with Ines", reading(new=[activity(
            "breakfast", kind="meal", with_whom=[{"mention": "Ines", "person": "Ines"}])]))
        self.say("I already said, breakfast with Ines at 10:15", reading(new=[activity(
            "breakfast", kind="meal", start="10:15")]))
        state = self.agent.memory("s")
        self.assertEqual([e["event_label"] for e in state["events"].values()], ["waking up", "breakfast"])
        self.assertEqual(state["events"]["event2"]["start"], "10:15")

    def test_small_talk_creates_nothing(self):
        self.start_morning()
        self.say("It has been a great day honestly", reading("small_talk"))
        self.assertEqual(len(self.agent.memory("s")["events"]), 1)

    def test_nap_does_not_end_the_day_but_bed_does(self):
        self.start_morning()
        reply = self.say("I had a two hour nap", reading(new=[activity("nap", "your nap", kind="personal_care",
                                                                       importance="minor", duration=120)]))
        self.assertNotIn("Here is what I saved", reply)
        reply = self.say("At 23:00 I went to bed", reading(new=[activity(
            "going to bed", kind="personal_care", importance="minor", start="23:00",
            description="went to bed")]))
        # Most of the day is still missing: continue the story instead of asking about 10:00-23:00
        self.assertEqual(reply, "What was next after your nap?")
        reply = self.say("Nothing else really", reading("nothing"))
        self.assertIn("Here is what I saved", reply)

    def test_unclear_person_is_asked(self):
        self.start_morning()
        reply = self.say("I went shopping with her", reading(new=[activity(
            "shopping", kind="shopping", with_whom=[{"mention": "her", "person": "?"}])]))
        self.assertEqual(reply, 'Sorry, who do you mean by "her"?')
        self.say("My sister Ana", reading("answer", updates=[update(
            "event2", with_whom=[{"mention": "Ana", "person": "Ana"}])]))
        self.assertEqual(self.agent.memory("s")["events"]["event2"]["with_whom"], ["Ana"])

    def test_move_on_and_finish(self):
        self.start_morning()
        reply = self.say("let's move on", reading("move_on"))
        self.assertEqual(reply, "How about lunchtime, what did you do around noon?")
        reply = self.say("that's all for today", reading("finish"))
        if "Here is what I saved" not in reply:
            # Still early in the day: Leolani asks once about the evening, a second "that's all" ends it
            self.assertIn("evening", reply)
            reply = self.say("no, that's really all", reading("finish"))
        self.assertIn("Here is what I saved", reply)
        self.assertEqual(self.agent.memory("s")["phase"], "finished")

    def test_finish_in_the_afternoon_asks_about_the_evening_once(self):
        """A simulated terse person said 'All for today' at 15:30; the whole evening of the GOLD day was lost."""
        self.agent.start("s")
        self.say("Sofia", reading("answer", name="Sofia"))
        self.say("06:50.", reading(new=[activity("waking up", kind="personal_care", start="06:50")]))
        self.say("Swimming lesson at 14:30, an hour.", reading(new=[
            activity("swimming lesson", kind="sport", start="14:30", duration=60, alone=True,
                     where=["pool"])]))
        reply = self.say("All for today.", reading("finish"))
        self.assertIn("evening", reply)
        reply = self.say("Nothing else, really.", reading("finish"))
        self.assertIn("Here is what I saved", reply)

    def test_model_wording_is_used_when_it_follows_the_rules(self):
        self.start_morning()
        self.llm.reply = "Oh nice! What time was breakfast, and how long did it take?"
        reply = self.say("I had breakfast with Ines and then went to the gym", reading(new=[
            activity("breakfast", kind="meal", with_whom=[{"mention": "Ines", "person": "Ines"}]),
            activity("gym", "the gym", kind="sport", description="went to the gym")]))
        self.assertEqual(reply, "Oh nice! What time was breakfast, and how long did it take?")

    def test_bad_model_wording_is_replaced(self):
        self.start_morning()
        self.llm.reply = "Breakfast with Ines. What time did breakfast start?"
        reply = self.say("I had breakfast with Ines and then went to the gym", reading(new=[
            activity("breakfast", kind="meal", with_whom=[{"mention": "Ines", "person": "Ines"}]),
            activity("gym", "the gym", kind="sport", description="went to the gym")]))
        self.assertEqual(reply, "What time was breakfast, and how long did it take?")

    def test_reply_checks(self):
        state = {"turns": [], "events": {}}
        goal = {"kind": "continue"}
        with self.assertRaises(ValueError):
            check_reply("Got it. What next?", "x", goal, state, True)
        with self.assertRaises(ValueError):
            check_reply("What time? And how long?", "x", goal, state, True)
        with self.assertRaises(ValueError):
            check_reply("You had breakfast with Ines and then the gym. What next?",
                        "I had breakfast with Ines and then went to the gym", goal, state, True)
        # A reaction is dropped when reactions are not allowed for this turn
        self.assertEqual(check_reply("Sounds fun! What did you do after that?", "x", goal, state, False),
                         "What did you do after that?")

    def test_export_matches_course_format_and_reloads(self):
        self.test_lunch_uses_earlier_companion_and_window_after_gym()
        day = json.loads((self.agent.folder("s") / "reconstructed_day.json").read_text(encoding="utf-8"))
        events = [day[k] for k in day if k.startswith("event")]
        self.assertEqual([e["event_label"] for e in events], ["waking up", "shower", "breakfast", "gym", "lunch"])
        for event in events:
            for key in ("event_type", "event_label", "who", "what", "description", "human_turn", "where",
                        "when", "how_long", "with_what", "with_whom"):
                self.assertIn(key, event)
            self.assertRegex(event["when"][0], r"^\d\d:\d\d$")
            self.assertEqual(event["who"], ["Martín"])
        self.assertEqual(events[2]["when"][:3], ["10:15", "quarter past ten", "10 o'clock"])
        chains = {c["entity_id"]: c for c in day["coreference_chains"]}
        self.assertEqual({m["event"] for m in chains["ines"]["mentions"]}, {"event3", "event5"})
        self.assertEqual(len(chains["martin"]["mentions"]), 5)
        # A new agent object continues from the saved files
        again = DayAgent(self.llm, self.folder.name)
        self.assertEqual(again.memory("s")["events"], self.agent.memory("s")["events"])


    def test_martin_live_session_2_december(self):
        """Replays Martín's live Qwen test of 2 December with the readings Qwen actually produced.

        Checks: short gaps are not asked, 'then' activities start when the previous one ended,
        invented times/places are dropped, a later shower/dinner do not overwrite earlier activities.
        """
        ines = {"mention": "Ines", "person": "Ines"}
        self.assertEqual(self.agent.start("s"), "Hi, I'm Leolani! What's your name?")
        self.say("My name is Martin", reading("answer", name="Martin"))
        # Qwen sent an update for an activity that did not exist yet: the wake-up time must still be saved
        reply = self.say("I woke up at 10:00", reading("answer", updates=[update("event1", start="10:00")]))
        self.assertEqual(self.agent.memory("s")["events"]["event1"]["start"], "10:00")
        self.assertNotIn("wake up", reply)
        self.say("I had breakfast with Ines and then wen to the gym", reading(new=[
            activity("breakfast", kind="meal", with_whom=[ines]), activity("gym", "the gym", kind="sport", where=["gym"], description="went to the gym")]))
        reply = self.say("It started at 10:15 and lasted for 30 minutes", reading("answer", updates=[
            update("event2", start="10:15", duration=30)]))
        self.assertEqual(reply, "What did you have for breakfast?")      # asked right then (8 December)
        self.say("Eggs and toast.", reading("answer", updates=[update("event2", what=["eggs", "toast"])]))
        self.say("I got there at 11:00 and I was there for 1 hour and 30 minutes", reading("answer", updates=[
            update("event3", start="11:00", duration=90)]))
        reply = self.say("I was alone", reading("answer", updates=[update("event3", alone=True)]))
        # 10:00-10:15 and 10:45-11:00 are only 15 minutes: transition time, not asked
        self.assertNotIn("between", reply)
        reply = self.say("I went back home and took a shower", reading(new=[
            activity("shower", "your shower", kind="personal_care", where=["at home"])]))
        # The way home is saved as its own trip (event4); the question is about the shower
        self.assertEqual(self.agent.memory("s")["events"]["event4"]["event_label"], "going home")
        self.assertIn("shower", reply)
        reply = self.say("At 13:00", reading("answer", updates=[update("event5", start="13:00", where=["at home"])]))
        # 12:30-13:00 (going home) is 30 minutes: not asked either
        self.assertNotIn("between", reply)
        self.say("I had lunch", reading(new=[activity("lunch", kind="meal")]))
        self.say("It started at 13:30 and finished at 14:00", reading("answer", updates=[
            update("event6", start="13:30", end="14:00")]))
        self.say("With Ines", reading("answer", updates=[update("event6", with_whom=[ines])]))
        # Qwen invented 14:00 for 60 minutes; no time was said, so the program works it out from lunch
        reply = self.say("We rested in the sofa and watched a movie", reading(new=[activity(
            "resting", "the movie", kind="leisure", importance="minor", start="14:00", duration=60,
            where=["sofa"], what=["watched a movie"], with_whom=[ines])]))
        rest = self.agent.memory("s")["events"]["event7"]
        self.assertEqual((rest["start"], rest["how_long"], rest["importance"]), ("14:00", None, "major"))
        self.assertEqual(reply, "I guess the movie began right after lunch, around 14:00. How long did it take?")
        self.say("About two hours", reading("answer", updates=[update("event7", duration=120, approximate=True)]))
        reply = self.say("I worked on some assignments.", reading(new=[activity(
            "work", "your work", kind="study", importance="minor", start="14:00", what=["assignments"])]))
        work = self.agent.memory("s")["events"]["event8"]
        self.assertEqual((work["start"], work["importance"]), ("16:00", "major"))
        self.assertIn("How long", reply)
        self.say("Three hours", reading("answer", updates=[update("event8", duration=180)]))
        # 'gym' was not said: no place is saved for the training
        self.say("I had basketball training at 20:00", reading(new=[activity(
            "basketball training", "the training", kind="sport", start="20:00", where=["gym"])]))
        self.assertEqual(self.agent.memory("s")["events"]["event9"]["where"], [])
        self.say("It took 1 hour and 30 minutes", reading("answer", updates=[update("event9", duration=90)]))
        self.say("I went on my own, but I trained with all my basketball teamates.", reading("answer", updates=[
            update("event9", with_whom=[{"mention": "all my basketball teamates", "person": "teammates"}])]))
        # Qwen first read the last message as new times for 'resting' and 'lunch'. That is rejected
        # and Qwen is asked again; its second reading has the new activities.
        self.llm.readings.append(reading(updates=[update("event7", start="21:35", duration=5),
                                                  update("event6", start="21:40", with_whom=[ines])]))
        self.say("I went back home, took a quick 5 minutes shower, and then had dinner with Ines.", reading(new=[
            activity("going home", kind="travel"),
            activity("shower", "your shower", kind="personal_care", duration=5),
            activity("dinner", kind="meal", with_whom=[ines])]))
        events = self.agent.memory("s")["events"]
        self.assertEqual((events["event6"]["start"], events["event7"]["start"]), ("13:30", "14:00"))
        self.assertEqual([e["event_label"] for e in events.values()].count("shower"), 2)
        self.assertIn("dinner", [e["event_label"] for e in events.values()])
        # Going home starts when training ends; once dinner has a time, the 5-minute shower goes right before it
        reply = self.say("At 22:10, for about 40 minutes", reading("answer", updates=[
            update("event12", start="22:10", duration=40, approximate=True)]))
        events = self.agent.memory("s")["events"]
        times = {e["event_label"]: (e["start"], e["how_long"]) for e in list(events.values())[9:]}
        self.assertEqual(times, {"going home": ("21:30", 35), "shower": ("22:05", 5), "dinner": ("22:10", 40)})
        self.assertNotIn("between", reply)

    def test_full_day_script(self):
        """examples/full_day_script.py: 19 activities in 29 turns (what the main activities were about asked when told; the series, missed then, at the end), the whole day accounted for."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "full_day_script", Path(__file__).resolve().parents[1] / "examples" / "full_day_script.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        agent = script.run(show=lambda text: None)
        state = agent.memory("s")
        self.assertEqual(len(state["events"]), 19)
        self.assertEqual(state["phase"], "finished")
        timeline = agent.respond("s", "/timeline")
        self.assertNotIn("not accounted for", timeline)
        self.assertNotIn("time unknown", timeline)
        for line in ("08:50, 09:30  nothing in particular", "~15:15, 16:00 coffee", "~16:30, 17:00 going home",
                     "~18:45, 19:15 dinner", "~19:15, 19:35 calling parents", "~21:30, 22:05 cycling home",
                     "~22:05, 22:10 shower"):
            self.assertIn(line, timeline)
        events = {e["event_label"]: e for e in state["events"].values()}
        self.assertEqual(events["lunch"]["with_whom"], ["Lotte"])   # "with her" = Lotte
        self.assertEqual(events["lecture"]["with_whom"], ["Lotte"])

    def test_ines_live_session_2_december(self):
        """Replays the second live Qwen test (as Ines) with the readings Qwen actually produced.

        Qwen invented a 30-minute shower and lunch at 13:30 from "It was at 13:00", and a 15:20
        start for "a movie that lasted 2 hours"; it also missed the name in "Hi, I am Ines".
        """
        martin = {"mention": "Martin", "person": "Martin"}
        self.agent.start("s")
        self.say("Hi, I am Ines", reading("answer"))
        self.assertEqual(self.agent.memory("s")["name"], "Ines")
        self.say("I woke up at 10:00", reading(new=[activity("waking up", kind="personal_care", start="10:00")]))
        self.say("I had breakfast with Martin", reading(new=[activity("breakfast", kind="meal", with_whom=[martin])]))
        self.say("It was at 10:15, and it took around 30 minutes", reading("answer", updates=[
            update("event2", start="10:15", duration=30, approximate=True)]))
        # They went somewhere: the gym does not start right after breakfast, so its time is asked
        reply = self.say("After that, we went to the gym for 1 hour and 30 minutes.", reading(new=[activity(
            "gym", "the gym", kind="sport", where=["gym"], duration=90, with_whom=[martin],
            description="went to the gym")]))
        self.assertIsNone(self.agent.memory("s")["events"]["event3"]["start"])
        self.assertIn("time", reply.lower())
        self.say("At 11:00", reading("answer", updates=[update("event3", start="11:00")]))
        self.say("After the gym we went back home, I took a shower and then had lunch.", reading(new=[
            activity("shower", "your shower", kind="personal_care", where=["home"]),
            activity("lunch", kind="meal", where=["home"])]))
        # Qwen's reading of "It was at 13:00": shower 13:00 for 30 minutes and lunch at 13:30
        reply = self.say("It was at 13:00", reading("answer", updates=[
            update("event5", start="13:00", duration=30), update("event6", start="13:30")]))
        events = self.agent.memory("s")["events"]
        self.assertEqual((events["event5"]["start"], events["event5"]["how_long"]), ("13:00", None))
        self.assertIsNone(events["event6"]["start"])
        self.assertIn("lunch", reply.lower())
        self.say("Lunch started at 13:20, and it lasted 30 minutes.", reading("answer", updates=[
            update("event6", start="13:20", duration=30)]))
        # Qwen's reading of the movie had a start of 15:20 that was never said
        reply = self.say("After lunch, Martin and I watched a movie that lasted 2 hours.", reading(new=[activity(
            "movie", "the movie", kind="leisure", start="15:20", duration=120, with_whom=[martin],
            description="watched a movie")]))
        movie = self.agent.memory("s")["events"]["event7"]
        self.assertEqual((movie["start"], movie["how_long"]), ("13:50", 120))
        self.assertNotIn("between", reply)

    def test_dog_live_session_3_december(self):
        """Replays the live Qwen test of 3 December (walking the dog) with Qwen's actual readings.

        Qwen saved the whole sentence 'I was alone with my dog' as the companion, labelled the
        activities 'walked my dog' and 'had something to eat', and left out the way home, so the
        meal was placed right after the walk ('So something to eat started around 12:40')."""
        dog = {"mention": "I was alone with my dog", "person": "the dog"}
        self.agent.start("s")
        self.say("Martin", reading("answer", name="Martin"))
        self.say("At 12", reading("answer"))
        self.say("I walked my dog", reading(new=[activity("walked my dog", "the walk", kind="leisure",
                                                          description="walked my dog")]))
        self.say("It was at around 12:15 and it took 25 minutes", reading("answer", updates=[
            update("event2", start="12:15", duration=25, approximate=True)]))
        self.say("I was alone with my dog, and it was through the park", reading("answer", updates=[
            update("event2", where=["park"], with_whom=[dog], alone=True)]))
        reply = self.say("I went back home and had something to eat", reading(new=[
            activity("had something to eat", "something to eat", kind="meal", where=["home"],
                     description="had something to eat")]))
        events = self.agent.memory("s")["events"]
        walk, trip, meal = events["event2"], events["event3"], events["event4"]
        self.assertEqual(walk["event_label"], "walking the dog")
        self.assertEqual(walk["with_whom"], ["dog"])
        self.assertEqual((trip["event_label"], trip["event_type"]), ("going home", "travel"))
        self.assertEqual((meal["event_label"], meal["refer_as"]), ("lunch", "lunch"))
        # There was a trip in between: the meal's time is asked, not assumed to be 12:40
        self.assertIsNone(meal["start"])
        self.assertNotIn("something to eat", reply)
        self.assertIn("lunch", reply)
        day = export_day(self.agent.memory("s"))
        dog_chain = next(c for c in day["coreference_chains"] if c["entity_id"] != "martin")
        self.assertEqual(dog_chain["type"], "animal")
        self.assertEqual({m["mention"] for m in dog_chain["mentions"]}, {"dog"})

    def test_duration_must_be_said(self):
        def said(duration, text, start=None, end=None):
            return duration_said({"duration": duration, "start": start, "end": end}, text)
        self.assertTrue(said(45, "About 45 minutes."))
        self.assertTrue(said(90, "It took 1 hour and 30 minutes"))
        self.assertTrue(said(90, "an hour and a half"))
        self.assertTrue(said(120, "a movie that lasted 2 hours"))
        self.assertTrue(said(30, "Half an hour, on my own."))
        self.assertTrue(said(180, "from 16:00 to 19:00", "16:00", "19:00"))
        self.assertTrue(said(60, "from 23:30 to 00:30", "23:30", "00:30"))
        # Live test: '30 minutes' was about the bike ride, not the dinner
        self.assertFalse(said(60, "Biked 30 minutes to basketball, then dinner with Ines."))
        self.assertFalse(said(30, "It was at 13:00"))

    def test_simulation_3_december_martin_style(self):
        """Readings Qwen produced in Claude's simulated Martin-style day of 3 December."""
        ines = {"mention": "Ines", "person": "Ines"}
        self.agent.start("s")
        self.say("Martin", reading("answer", name="Martin"))
        self.say("I woke up at 10:00", reading(new=[activity("waking up", kind="personal_care", start="10:00")]))
        self.say("Had breakfast with Ines at home from 10:15 to 10:45. Then biked to the gym.", reading(new=[
            activity("breakfast", kind="meal", start="10:15", end="10:45", duration=30, with_whom=[ines]),
            activity("biking", kind="travel", description="biked to the gym", where=["gym"])]))
        # The gym's times were also given to the bike ride
        self.say("Gym from 11:00 to 12:30, alone.", reading(
            new=[activity("gym", "the gym", kind="sport", start="11:00", end="12:30", duration=90, alone=True)],
            updates=[update("event3", start="11:00", duration=90)]))
        events = self.agent.memory("s")["events"]
        self.assertEqual((events["event4"]["start"], events["event4"]["how_long"]), ("11:00", 90))
        self.assertNotEqual(events["event3"]["start"], "11:00")
        # 'biking' typed as leisure, plus the shower: no second trip home is added, and the ride is travel
        self.say("Biked home. Took a short shower at 13:00.", reading(new=[
            activity("biking", kind="leisure", description="biked home"),
            activity("shower", "your shower", kind="personal_care", start="13:00")]))
        events = self.agent.memory("s")["events"]
        labels = [e["event_label"] for e in events.values()]
        self.assertEqual(labels.count("going home"), 0)
        self.assertEqual(events["event5"]["event_type"], "travel")
        # A late evening: bedtime after midnight ends the day instead of starting it
        self.say("Watched a series with Ines from 23:00 to 00:00, then went to bed.", reading(new=[
            activity("watching a series", kind="leisure", start="23:00", end="00:00", duration=90,
                     with_whom=[ines]),
            activity("going to bed", kind="personal_care", start="00:00")]))
        events = self.agent.memory("s")["events"]
        series = next(e for e in events.values() if e["event_label"] == "watching a series")
        self.assertEqual(series["how_long"], 60)
        order = chronological(self.agent.memory("s"))
        self.assertEqual(events[order[-1]]["event_label"], "going to bed")

    def test_update_for_old_activity_when_asked_what_came_next(self):
        """'Worked on assignments 16-19' was saved as the times of 'going home' (asked: what came next?)."""
        state = new_state("s")
        state["events"]["event1"] = {"event_label": "going home", "refer_as": "the way home", "start": None,
                                     "how_long": None}
        state["agenda"]["goal"] = {"kind": "continue", "event_id": "event1"}
        reading_ = {"updates": [{"event_id": "event1", "start": "16:00", "duration": 180}]}
        self.assertTrue(suspicious_updates(state, reading_, "Worked on university assignments from 16:00 to 19:00"))
        self.assertFalse(suspicious_updates(state, reading_, "I got home at 16:00 after 3 hours, sorry"))

    def test_terse_answers_from_bench_3_december(self):
        """Simulated terse Henk: short answers to 'what came next?' were folded into the previous activity
        (loop), guesses were chained on guesses, and one time was given to three activities."""
        self.agent.start("s")
        self.say("Henk.", reading("answer", name="Henk"))
        self.say("06:45.", reading(new=[activity("waking up", kind="personal_care", start="06:45")]))
        self.say("Walked dog at 07:10, 40 minutes.", reading(new=[activity(
            "walking the dog", kind="pet_care", start="07:10", duration=40)]))
        self.say("Had breakfast, read newspaper.", reading(new=[
            activity("breakfast", kind="meal"), activity("reading the newspaper", kind="leisure")]))
        events = self.agent.memory("s")["events"]
        self.assertEqual(events["event3"]["start"], "07:50")   # right after a time that was said
        self.assertIsNone(events["event4"]["start"])           # not a guess on a guess: asked
        # 'Driving home' answered to "what came next?" but read as a detail of the walk: becomes an activity
        memory = self.agent.memory("s")
        memory["agenda"]["goal"] = {"kind": "continue", "event_id": "event2"}
        self.agent.save("s", memory)
        self.llm.readings.append(reading("answer", updates=[update("event2", where=["home"])]))
        self.say("Driving home.", reading("answer", updates=[update("event2", where=["home"])]))
        labels = [e["event_label"] for e in self.agent.memory("s")["events"].values()]
        self.assertIn("driving home", labels)

    def test_one_time_for_one_activity(self):
        self.agent.start("s")
        self.say("Henk.", reading("answer", name="Henk"))
        self.say("I woke up at 7", reading(new=[activity("waking up", kind="personal_care", start="07:00")]))
        self.say("Fed the dog, cooked dinner and ate.", reading(new=[
            activity("feeding the dog", kind="pet_care"), activity("cooking dinner", kind="household"),
            activity("dinner", kind="meal")]))
        reply_goal = self.agent.memory("s")["agenda"]["goal"]
        self.say("17:20.", reading("answer", updates=[update(f"event{i}", start="17:20") for i in (2, 3, 4)]))
        starts = [e["start"] for e in self.agent.memory("s")["events"].values()][1:]
        self.assertEqual(starts.count("17:20"), 1)
        self.assertEqual(starts[int(reply_goal["event_id"][-1]) - 2], "17:20")

    def test_generic_companions_are_not_questioned(self):
        self.agent.start("s")
        self.say("Martin", reading("answer", name="Martin"))
        reply = self.say("Played video games online with friends from 21:00 to 23:00", reading(new=[activity(
            "playing video games", kind="leisure", start="21:00", end="23:00", duration=120,
            with_whom=[{"mention": "friends", "person": "?"}])]))
        self.assertNotIn("who do you mean", reply.lower())
        self.assertEqual(self.agent.memory("s")["events"]["event1"]["with_whom"], ["friends"])

    def test_greeting_kept_and_time_echo_dropped(self):
        state = new_state("s")
        state["turns"] = [{"turn_id": 1, "speaker": "user", "utterance": "Hi, I'm Martin"}]
        self.assertEqual(check_reply("Nice to meet you, Martin! What time did you wake up today?", "Hi, I'm Martin",
                                     {"kind": "wake"}, state, True),
                         "Nice to meet you, Martin! What time did you wake up today?")
        self.assertEqual(check_reply("Oh nice, at 10:00! And after waking up, what did you do?", "At 10:00",
                                     {"kind": "continue"}, state, True), "And after waking up, what did you do?")

    def test_lost_message_is_listed_again(self):
        """Simulated nurse: the full reading of 'shift handover at 7:30, followed by morning rounds until 9:00'
        found nothing new; the simpler listing finds both activities."""
        listed = {"activities": [activity("shift handover", kind="work", start="07:30"),
                                 activity("morning rounds", kind="work", end="09:00")]}
        original = self.llm.extract_json
        self.llm.extract_json = lambda s, i, schema: listed if i == LIST_INSTRUCTION else original(s, i, schema)
        self.agent.start("s")
        self.say("Daan", reading("answer", name="Daan"))
        self.say("I woke up at 5:45", reading(new=[activity("waking up", kind="personal_care", start="05:45")]))
        self.say("After waking up, I had breakfast at 6:10 for 15 minutes", reading(new=[
            activity("breakfast", kind="meal", start="06:10", duration=15)]))
        self.say("After the hospital, I had a shift handover at 7:30, followed by morning rounds until 9:00.",
                 reading("answer", updates=[update("event2", start="06:10", duration=15)]))
        labels = [e["event_label"] for e in self.agent.memory("s")["events"].values()]
        self.assertIn("shift handover", labels)
        self.assertIn("morning rounds", labels)

    def test_listing_adds_only_what_was_missed(self):
        """Round r3: the context-free listing replaced the full reading and duplicated activities.
        Now it only adds activities the full reading missed."""
        listed = {"activities": [activity("work on slides", kind="study", start="11:10"),
                                 activity("lunch", kind="meal", start="12:35"),
                                 activity("signing contract", kind="special", start="13:05")]}
        original = self.llm.extract_json
        self.llm.extract_json = lambda s, i, schema: listed if i == LIST_INSTRUCTION else original(s, i, schema)
        self.agent.start("s")
        self.say("Emma", reading("answer", name="Emma"))
        self.say("I woke up at 7:30", reading(new=[activity("waking up", kind="personal_care", start="07:30")]))
        self.say("From 11:10 to 12:30 I worked on the slides, then lunch at 12:35 and at 13:05 I signed my contract.",
                 reading(new=[activity("working on slides", kind="study", start="11:10", end="12:30", duration=80),
                              activity("lunch", kind="meal", start="12:35")]))
        labels = [e["event_label"] for e in self.agent.memory("s")["events"].values()]
        self.assertEqual(labels, ["waking up", "working on slides", "lunch", "signing contract"])

    def _morning_with_relaxing(self):
        """Martín, 3 December: relaxing 9:30-9:45 in the morning, relaxing again 18:00-19:00 in the evening."""
        self.agent.start("s")
        self.say("Martin", reading("answer", name="Martin"))
        self.say("I woke up at 9", reading(new=[activity("waking up", kind="personal_care", start="09:00")]))
        self.say("I relaxed from 9:30 to 9:45", reading(new=[activity(
            "relaxing", kind="leisure", start="09:30", end="09:45", duration=15)]))
        self.say("Then I had lunch at 13:00 for an hour with Ines", reading(new=[activity(
            "lunch", kind="meal", start="13:00", duration=60, with_whom=[{"mention": "Ines", "person": "Ines"}])]))
        self.say("Then I studied until 18:00", reading(new=[activity("studying", kind="study", end="18:00")]))
        # The said end gives the duration once the start is worked out (live test: "until 1" was asked again)
        studying = [e for e in self.agent.memory("s")["events"].values() if e["event_label"] == "studying"][0]
        self.assertEqual((studying["start"], studying["how_long"]), ("14:00", 240))
        return [ref for ref, e in self.agent.memory("s")["events"].items() if e["event_label"] == "relaxing"][0]

    def _relaxings(self):
        events = self.agent.memory("s")["events"]
        return sorted(((e["start"] or ""), e["how_long"]) for e in events.values() if e["event_label"] == "relaxing")

    def test_free_time_answer_is_not_a_detail_of_the_next_activity(self):
        # Live test 3 December: "Nothing special, I just checked my phone" (asked about 17:05-18:00) was saved as
        # what the evening relaxing was about
        from cltl.llm.day_agent import timeline_summary
        self._morning_with_relaxing()
        refs = {e["event_label"]: ref for ref, e in self.agent.memory("s")["events"].items()}
        self.agent.memory("s")["agenda"]["goal"] = {"kind": "gap", "window": [585, 780],
                                                    "before": refs["relaxing"], "after": refs["lunch"]}
        self.say("Nothing special, I just checked my phone.", reading(
            "nothing", updates=[update(refs["lunch"], what=["checked my phone"])]))
        memory = self.agent.memory("s")
        self.assertEqual(memory["events"][refs["lunch"]]["what"], [])
        self.assertIn("nothing in particular  (I just checked my phone)", timeline_summary(memory))

    def test_two_relaxing_moments_read_as_new(self):
        self._morning_with_relaxing()
        self.say("From 6 to 7 in the evening I was relaxing on the sofa", reading(new=[activity(
            "relaxing", kind="leisure", start="18:00", end="19:00", duration=60, where=["sofa"])]))
        self.assertEqual(self._relaxings(), [("09:30", 15), ("18:00", 60)])

    def test_two_relaxing_moments_read_as_an_update_of_the_first(self):
        # Qwen put the evening's times on the morning relaxing (twice): that is a new relaxing, not lost
        morning = self._morning_with_relaxing()
        wrong = update(morning, start="18:00", end="19:00", duration=60, where=["sofa"])
        self.llm.readings.append(reading(updates=[wrong]))
        self.say("From 6 to 7 in the evening I was relaxing on the sofa", reading(updates=[dict(wrong)]))
        self.assertEqual(self._relaxings(), [("09:30", 15), ("18:00", 60)])

    def test_two_relaxing_moments_found_by_the_listing(self):
        listed = {"activities": [activity("relaxing", kind="leisure", start="18:00", end="19:00", duration=60)]}
        original = self.llm.extract_json
        self.llm.extract_json = lambda s, i, schema: listed if i == LIST_INSTRUCTION else original(s, i, schema)
        self._morning_with_relaxing()
        self.say("After studying, from 6 to 7 in the evening, I was relaxing on the sofa", reading())
        self.assertEqual(self._relaxings(), [("09:30", 15), ("18:00", 60)])

    def test_from_6_to_7_relaxing_is_not_asked_again(self):
        # Live test 3 December: "After the gym I went home and from 6 to 7 I was relaxing on the sofa." Qwen left
        # the relaxing without times (and once put them on the gym); Leolani asked "How long did the evening
        # relaxing take?". The program now reads "from 6 to 7" itself: 18:00-19:00, for the relaxing.
        self._morning_with_relaxing()
        self.say("At 18:00 I was done.", reading("answer"))
        reply = self.say("After the gym I went home and from 6 to 7 I was relaxing on the sofa.", reading(new=[
            activity("going home", kind="travel", description="went home"),
            activity("relaxing", kind="leisure", description="was relaxing on the sofa", where=["sofa"])]))
        self.assertEqual(self._relaxings(), [("09:30", 15), ("18:00", 60)])
        self.assertNotIn("How long", reply)

    def test_two_relaxing_moments_without_time_yet(self):
        # The second one is told without a time: it is still a new activity, and questions tell them apart
        self._morning_with_relaxing()
        reply = self.say("After studying I relaxed again on the sofa", reading(new=[activity(
            "relaxing", kind="leisure", where=["sofa"])]))
        self.assertEqual(len(self._relaxings()), 2)
        from cltl.llm.day_agent import refer
        state = self.agent.memory("s")
        names = [refer(state, ref) for ref, e in state["events"].items() if e["event_label"] == "relaxing"]
        self.assertEqual(names, ["the morning relaxing", "the evening relaxing"])

    def test_bare_times_do_not_become_activities(self):
        """Round r3: '06:45 to 07:00, 15 minutes' went to the context-free listing, which invented 'sleeping'."""
        listed = {"activities": [activity("sleeping", kind="personal_care", start="06:45", end="07:00")]}
        original = self.llm.extract_json
        self.llm.extract_json = lambda s, i, schema: listed if i == LIST_INSTRUCTION else original(s, i, schema)
        self.agent.start("s")
        self.say("Henk.", reading("answer", name="Henk"))
        self.say("06:45.", reading(new=[activity("waking up", kind="personal_care", start="06:45")]))
        self.say("Listened to the radio.", reading(new=[activity("listening to the radio", kind="leisure")]))
        self.say("06:45 to 07:00, 15 minutes.", reading("answer", updates=[
            update("event2", start="06:45", end="07:00", duration=15)]))
        labels = [e["event_label"] for e in self.agent.memory("s")["events"].values()]
        self.assertNotIn("sleeping", labels)
        self.assertEqual(self.agent.memory("s")["events"]["event2"]["how_long"], 15)

    def test_going_home_label_only_for_home(self):
        self.agent.start("s")
        self.say("Daan", reading("answer", name="Daan"))
        self.say("I woke up at 5:45", reading(new=[activity("waking up", kind="personal_care", start="05:45")]))
        self.say("Then off to the hospital on my e-bike", reading(new=[activity(
            "going home", kind="travel", description="rode an e-bike to the hospital")]))
        label = self.agent.memory("s")["events"]["event2"]["event_label"]
        self.assertNotEqual(label, "going home")
        self.assertIn("hospital", label)

    def test_next_activity_follows_the_one_asked_about(self):
        """'What came next after preparing the dough?' -> baking follows the dough, not the 12:00 delivery."""
        self.agent.start("s")
        self.say("Youssef", reading("answer", name="Youssef"))
        self.say("03:30.", reading(new=[activity("waking up", kind="personal_care", start="03:30")]))
        self.say("Prepared dough at 04:05, 75 minutes.", reading(new=[
            activity("preparing dough", kind="work", start="04:05", duration=75)]))
        self.say("Delivered bread, 12:00 to 13:00.", reading(new=[
            activity("delivering bread", kind="work", start="12:00", end="13:00", duration=60)]))
        memory = self.agent.memory("s")
        memory["agenda"]["goal"] = {"kind": "continue", "event_id": "event2"}
        self.agent.save("s", memory)
        self.say("Baked bread.", reading(new=[activity("baking bread", kind="work")]))
        bread = next(e for e in self.agent.memory("s")["events"].values() if e["event_label"] == "baking bread")
        self.assertEqual((bread["after"], bread["start"]), ("event2", "05:20"))

    def test_clumsy_it_is_rejected(self):
        state = new_state("s")
        with self.assertRaises(ValueError):
            check_reply("Who did you walk it with?", "I walked my dog", {"kind": "fields"}, state, False)

    def test_form_like_openers_are_rejected(self):
        # Bench r4, 3 December: questions that start with a time, a fragment, or "And after" again
        state = new_state("s")
        goal = {"kind": "fields"}
        for bad in ("And after 05:45, what did you do?", "Lunch at 12:15, how long did it take?",
                    "That done, what did you do next?", "Got ready, what time did that start?",
                    "Cycling home alone, what happened next?"):
            with self.assertRaises(ValueError, msg=bad):
                check_reply(bad, "ok", goal, state, False)
        state["turns"].append({"speaker": "agent", "utterance": "And after breakfast, what came next?"})
        with self.assertRaises(ValueError):
            check_reply("And after the gym, what did you do?", "ok", {"kind": "continue"}, state, False)
        self.assertEqual(check_reply("So after lunch, where did you go?", "ok", goal, state, False),
                         "So after lunch, where did you go?")
        self.assertTrue(check_reply("What did you do between 14:15 and 15:00?", "ok", {"kind": "gap"}, state, False))

    def test_same_activity_at_the_same_time_is_not_saved_twice(self):
        # Bench r4: 'doing the dishes 19:00' and 'going to bed 22:05' were saved two and three times
        from cltl.llm.day_agent import duplicate_of, same_activity
        state = {"events": {"event1": {"event_label": "doing the dishes", "start": "19:00", "how_long": 20},
                            "event2": {"event_label": "going to bed", "start": "22:05", "how_long": None}}}
        self.assertEqual(duplicate_of(state, {"label": "doing dishes", "start": "19:00"}), "event1")
        self.assertEqual(duplicate_of(state, {"label": "going to bed", "start": "22:05"}), "event2")
        self.assertIsNone(duplicate_of(state, {"label": "doing the dishes", "start": "21:30"}))
        self.assertIsNone(duplicate_of(state, {"label": "going to bed", "start": None}))
        self.assertFalse(same_activity("cooking dinner", "dinner"))

    def test_retold_story_updates_known_activities(self):
        # Bench r5: asked about a gap, a terse nurse told her afternoon again; it was saved twice
        from cltl.llm.day_agent import retold
        state = {"events": {
            "event1": {"event_label": "lunch", "start": "11:30", "how_long": 30, "after": None},
            "event2": {"event_label": "paperwork", "start": "12:00", "how_long": 60, "after": "event1"},
            "event3": {"event_label": "discharging a patient", "start": "13:00", "how_long": 30, "after": "event2"}}}
        act = lambda label, start=None: {"label": label, "start": start}  # noqa: E731
        reading = {"new_activities": [act("lunch"), act("paperwork"), act("discharging a patient"),
                                      act("first aid")], "updates": []}
        retold(state, reading, "event3")
        self.assertEqual([a["label"] for a in reading["new_activities"]], ["first aid"])
        self.assertEqual([u["event_id"] for u in reading["updates"]], ["event1", "event2", "event3"])
        # A second shower later in the day is new
        state = {"events": {"event1": {"event_label": "shower", "start": "07:00", "how_long": 10, "after": None},
                            "event2": {"event_label": "gym", "start": "18:00", "how_long": 60, "after": "event1"}}}
        reading = {"new_activities": [act("shower")], "updates": []}
        retold(state, reading, "event2")
        self.assertEqual(len(reading["new_activities"]), 1)

    def test_terse_answer_is_the_label(self):
        # Bench r6: "Drove to bakery." was saved as 'driving', "TV crew visiting." as 'visiting'
        from cltl.llm.day_agent import THEN, fuller_label, tidy_label
        cases = [("driving", "Drove to bakery.", "driving to bakery"), ("visiting", "TV crew visiting.", "TV crew visiting"),
                 ("breakfast", "Late breakfast.", "late breakfast"), ("shower", "I had a shower", "shower"),
                 ("lecture", "Lecture, 9 to 10:45.", "lecture")]
        for label, text, expected in cases:
            activity = {"label": label, "refer_as": label, "description": "", "what": [], "type": "other"}
            fuller_label(activity, text)
            self.assertEqual(tidy_label(activity, 700)[0], expected)
        # Regexes must hold word boundaries, not control characters written by a shell edit
        self.assertTrue(THEN.search("and then I went home"))
        self.assertNotIn("\x08", open(__import__("cltl.llm.day_agent", fromlist=["x"]).__file__, encoding="utf-8").read())

    def test_reaction_kept_when_question_is_rejected(self):
        # Bench r7: most rejected replies had a fine reaction and a badly started question
        from cltl.llm.day_agent import good_reaction
        self.assertEqual(good_reaction("Pizza night, yum! And after 19:00, what did you do?", "We had pizza"),
                         "Pizza night, yum!")
        self.assertIsNone(good_reaction("Oh nice, at 10:00! What next?", "at 10"))
        self.assertIsNone(good_reaction("Cycled to the bakery. What next?", "Cycled to the bakery"))
        self.assertIsNone(good_reaction("What did you do next?", "Cycled home"))

    def test_live_3_december_relaxing_and_bike_ride(self):
        # Live test 3 December: "until 9:30" with a guessed start of 12:00 became 12:00-21:30, and
        # 'the bike ride' was saved next to 'cycling to university'
        from cltl.llm.day_agent import apply_details, new_event, same_trip
        state = new_state("s")
        base = {"refer_as": "", "importance": "minor", "description": ""}
        breakfast = new_event(state, {**base, "label": "breakfast", "type": "meal"}, 1, "")
        trip = new_event(state, {**base, "label": "cycling to university", "type": "travel"}, 1, "")
        state["events"][trip]["after"] = breakfast
        relax = new_event(state, {**base, "label": "relaxing", "type": "leisure"}, 2, "")
        state["events"][relax].update(start="12:00", start_inferred="event2")
        apply_details(state, relax, {"start": None, "end": "09:30", "duration": None, "time_words": "until 9:30",
                                     "approximate": False, "where": [], "what": [], "with_what": [],
                                     "with_whom": [], "alone": False}, 3, correction=False)
        self.assertIsNone(state["events"][relax]["how_long"])
        self.assertNotEqual(state["events"][relax]["start"], "12:00")
        reading = {"new_activities": [{"label": "bike ride", "refer_as": "the bike ride", "type": "travel",
                                       "start": None, "duration": 20}], "updates": []}
        same_trip(state, reading, {breakfast})
        self.assertEqual(reading["new_activities"], [])
        self.assertEqual(reading["updates"][0]["event_id"], trip)

    def test_until_time_is_an_end(self):
        # Live test 3 December: Qwen gave "until 9:30" as the start of relaxing
        from cltl.llm.day_agent import until_is_end
        text = "I relaxed at home until 9:30, then the bike ride took about 20 minutes."
        item = {"label": "relaxing", "start": "09:30", "end": None}
        until_is_end(item, text)
        self.assertEqual((item["start"], item["end"]), (None, "09:30"))
        ride = {"label": "cycling to university", "start": "09:30", "end": None}
        until_is_end(ride, "I relaxed at home until 9:30, and then the ride took 20 minutes.")
        self.assertEqual(ride["start"], "09:30")

    def test_until_ends_without_a_from_to_range(self):
        # Live test 3 December: "until 10:15" went to waking up and "until 1" was lost
        from cltl.llm.day_agent import times_from_ranges
        state = new_state("s")
        blank = {"start": None, "end": None, "duration": None, "time_words": None, "approximate": False,
                 "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False, "refer_as": "",
                 "type": "meal", "importance": "major"}
        reading = {"intent": "story", "name": None, "updates": [], "new_activities": [
            {**blank, "label": "breakfast", "description": "had breakfast with Ines"},
            {**blank, "label": "studying", "description": "studied at home", "type": "study"}]}
        times_from_ranges(state, reading, "I had breakfast with Ines until 10:15 and then studied at home until 1.")
        self.assertEqual([a["end"] for a in reading["new_activities"]], ["10:15", "13:00"])

    def test_at_hour_read_when_qwen_left_it_out(self):
        # Live test 3 December: "At 8 I cooked pasta..." read without a start, then guessed 19:00
        from cltl.llm.day_agent import times_from_ranges
        state = new_state("s")
        blank = {"start": None, "end": None, "duration": None, "time_words": None, "approximate": False,
                 "where": [], "what": [], "with_what": [], "with_whom": [], "alone": False, "refer_as": "",
                 "type": "household", "importance": "major"}
        reading = {"intent": "story", "name": None, "updates": [], "new_activities": [
            {**blank, "label": "cooking pasta", "description": "cooked pasta with Ines", "duration": 30}]}
        times_from_ranges(state, reading, "At 8 I cooked pasta with Ines and we ate together for half an hour.")
        self.assertEqual(reading["new_activities"][0]["start"], "08:00")   # p.m. is decided later, from the story
        reading["new_activities"][0]["start"] = None
        times_from_ranges(state, reading, "I cooked pasta, it took about 20 minutes.")
        self.assertIsNone(reading["new_activities"][0]["start"])

    def test_alone_only_when_said_and_for_its_own_activity(self):
        # Live test 3 December: relaxing, studying and the ride home were saved as "alone"; only the gym was
        from cltl.llm.day_agent import keep_what_was_said
        state = new_state("s")
        blank = {"start": None, "end": None, "duration": None, "time_words": None, "approximate": False,
                 "where": [], "what": [], "with_what": [], "with_whom": [], "alone": True, "refer_as": "",
                 "type": "leisure", "importance": "major"}
        reading = {"intent": "story", "name": None, "updates": [], "new_activities": [
            {**blank, "label": "relaxing", "description": "relaxed on the sofa"}]}
        keep_what_was_said(state, reading, "I went home and from 6 to 7 I was relaxing on the sofa.")
        self.assertFalse(reading["new_activities"][0]["alone"])
        reading = {"intent": "story", "name": None, "updates": [], "new_activities": [
            {**blank, "label": "studying", "description": "studied at home"},
            {**blank, "label": "gym", "description": "went to the gym"}]}
        keep_what_was_said(state, reading, "I studied at home, and then I went to the gym, alone.")
        self.assertEqual([a["alone"] for a in reading["new_activities"]], [False, True])

    def test_spoken_hour_goes_to_the_activity_next_to_it(self):
        # Live test 3 December: "and at 5 I went to the gym" -> 17:00 was kept for the studying
        from cltl.llm.day_agent import keep_what_was_said
        state = new_state("s")
        text = "I studied in the library for two hours, alone, and at 5 I went to the gym."
        blank = {"end": None, "duration": None, "time_words": None, "approximate": False, "where": [],
                 "what": [], "with_what": [], "with_whom": [], "alone": False, "refer_as": "", "type": "study",
                 "importance": "major"}
        reading = {"intent": "story", "name": None, "updates": [], "new_activities": [
            {**blank, "label": "studying", "description": "studied in the library", "start": "17:00"},
            {**blank, "label": "gym", "description": "went to the gym", "start": "17:00", "type": "sport"}]}
        keep_what_was_said(state, reading, text)
        self.assertEqual([a["start"] for a in reading["new_activities"]], [None, "17:00"])
        # "from 10 to 12" given to both the bike ride and the lecture: time and duration go to the lecture
        text = "I cycled to university and had a lecture from 10 to 12 with my friend Lotte."
        reading = {"intent": "story", "name": None, "updates": [], "new_activities": [
            {**blank, "label": "cycling to university", "description": "cycled to university", "start": "10:00",
             "end": "12:00", "duration": 120, "type": "travel"},
            {**blank, "label": "lecture", "description": "had a lecture", "start": "10:00", "end": "12:00",
             "duration": 120}]}
        keep_what_was_said(state, reading, text)
        self.assertEqual([(a["start"], a["duration"]) for a in reading["new_activities"]],
                         [(None, None), ("10:00", 120)])

    def test_gaps_skip_idle_and_unknown_durations(self):
        state = {"events": {
            "e1": {"event_label": "waking up", "start": "07:00", "how_long": None},
            "e2": {"event_label": "breakfast", "start": "07:45", "how_long": None},
            "e3": {"event_label": "work", "start": "09:00", "how_long": 60}},
            "idle": [], "skipped_gaps": []}
        # breakfast has no duration yet, so no gap is computed after it
        self.assertEqual([g[0] for g in open_gaps(state)], [[420, 465]])
        state["idle"].append([420, 465])
        self.assertEqual(open_gaps(state), [])


if __name__ == "__main__":
    unittest.main()
