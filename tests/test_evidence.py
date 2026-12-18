# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Evidence records: dataset loaders, record syntax, budgets, platforms, eligibility and privacy."""

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from biollm import curriculum, data
from biollm.data import ACTIVITY, CREATORS, NEGATIVE, PROFILE, REQUESTED
from biollm.files import write_jsonl
from biollm.spec import MAIN_TASK, NEXT_TASK, SPEC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from helpers import activity, evidence, negative  # noqa: E402

MARKER = "ANSWER_ANNOTATION"


def persona_item(action, kind="explicit_positive", *, app="Instagram", tags=("#Cats",), hours=0, handle="", **extra):
    return {
        "source_object_id": 1000 + hours,
        "source_interaction_type": kind,
        "source_timestamp": 1775184701 - 3600 * hours,
        "source_hashtags": list(tags),
        "interaction_format": {"app": app, "action": action, "user_message": extra.pop("message", MARKER)},
        "relationship": extra.pop("relationship", "public"),
        "content_type": "short_video",
        "content": {"title": "Cat nap", "overall_description": "A cat sleeps.",
                    "metadata": {"creator_handle": handle, "annotations": MARKER}},
        "event_location": {"city": "Austin", "region": "TX", "country": "USA", "coordinates": MARKER},
        "preferences": MARKER,
        "_feed_react_meta": MARKER,
        **extra,
    }


def write_persona(folder: Path, apps: dict[str, list[dict]], profile: dict | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "profile.json").write_text(json.dumps(profile or {"gender": "cisgender female, heterosexual"}))
    for app in ("instagram", "facebook", "threads"):
        (folder / f"{app}.json").write_text(json.dumps(apps.get(app, [])))


class TopicsTest(unittest.TestCase):
    def test_hashtags_are_stripped_deduplicated_and_kept_in_source_order(self):
        self.assertEqual(data.topics(["#Hockey", "#hockey", "KidsSports", "#宠物", "#Hockey"]), ["Hockey", "KidsSports", "宠物"])

    def test_tags_naming_a_platform_are_dropped_but_ordinary_words_kept(self):
        dropped = ["#dogsofinstagram", "#InstagramReels", "#FacebookLive", "#threads", "#Threads", "#insta", "#IG", "#fb",
                   "#Meta", "#instagram", "#facebook"]
        kept = ["#instantpot", "#sewingthreads", "#fishingreels", "#FBF", "#MetaQuest", "#bigfoot", "#Dogs"]
        self.assertEqual(data.topics(dropped + kept), [t.lstrip("#") for t in kept])
        self.assertEqual(set(data.PLATFORM_NAMES), {"instagram", "facebook", "threads", "kuaishou", "快手"})

    def test_records_show_at_most_five_topics(self):
        records = activity(1)
        records[0]["topics"] = [f"t{i}" for i in range(8)]
        blocks, _ = data.view(evidence(records), [ACTIVITY])
        self.assertTrue(blocks[ACTIVITY][0].endswith("topics=t0, t1, t2, t3, t4"))


class RecordTest(unittest.TestCase):
    def test_record_syntax(self):
        line = data.record_line(NEGATIVE, 3, {"days_ago": 0, "platform": "", "signal": "explicit", "did": "asked to stop",
                                             "topic": "crime drama", "item": "video", "topics": ["a|b", "c,d", "e"]})
        self.assertEqual(line, "N3 | days_ago=0 | signal=explicit | did=asked to stop | topic=crime drama "
                               "| item=video | topics=a/b, c d, e")

    def test_days_ago_and_identical_records_collapse(self):
        records = activity(3)
        records.append({**records[-1], "id": 99, "time": records[-1]["time"] + dt.timedelta(hours=1)})
        blocks, _ = data.view(evidence(records), [ACTIVITY])
        self.assertEqual(len(blocks[ACTIVITY]), 3)
        self.assertEqual([line.split(" | ")[1] for line in blocks[ACTIVITY]], ["days_ago=0", "days_ago=1", "days_ago=2"])

    def test_budgets(self):
        budgets = data.BUDGETS
        records = activity(budgets["activity"] + 30)
        records += negative(budgets["negative_explicit"] + 5, "explicit") + negative(budgets["negative_passive"] + 5, "passive")
        blocks, _ = data.view(evidence(records), [ACTIVITY, NEGATIVE])
        self.assertEqual(len(blocks[ACTIVITY]), budgets["activity"])
        signals = [line.split("signal=")[1].split(" ")[0] for line in blocks[NEGATIVE]]
        self.assertEqual(signals, ["explicit"] * budgets["negative_explicit"] + ["passive"] * budgets["negative_passive"])
        self.assertEqual(blocks[NEGATIVE][0].split(" | ")[0], "N1")

    def test_platform_letters_are_seeded_and_shown_only_across_platforms(self):
        records = [{**r, "platform": "instagram" if i % 2 else "facebook"} for i, r in enumerate(activity(10))]
        first = evidence(records, "personamem", 7)["letters"]
        self.assertEqual(first, evidence(records, "personamem", 7)["letters"])
        letters = {tuple(sorted(evidence(records, "personamem", u)["letters"].items())) for u in range(1, 30)}
        self.assertGreater(len(letters), 1)
        blocks, platforms = data.view(evidence(records, "personamem", 7), [ACTIVITY])
        self.assertEqual(platforms, ["A", "B"])
        self.assertIn(" | platform=", blocks[ACTIVITY][0])
        single = [{**r, "platform": "instagram"} for r in activity(10)]
        blocks, platforms = data.view(evidence(single, "personamem", 7), [ACTIVITY])
        self.assertEqual(platforms, [])
        self.assertNotIn("platform=", "\n".join(blocks[ACTIVITY]))

    def test_platform_comparison_takes_a_budget_per_platform(self):
        records = [{**r, "platform": "instagram"} for r in activity(60)]
        records += [{**r, "id": 1000 + i, "platform": "facebook"} for i, r in enumerate(activity(10))]
        blocks, _ = data.view(evidence(records, "personamem"), [ACTIVITY], "platform_comparison")
        per = data.BUDGETS["activity_per_platform"]
        self.assertEqual(len(blocks[ACTIVITY]), per + 10)


class GistbenchTest(unittest.TestCase):
    def test_positive_and_negative_records(self):
        import pandas as pd

        rows = [
            {"user_id": 1, "object_id": i, "interaction_type": kind, "interaction_time": f"2026-04-0{i + 1}T12:00:00",
             "object_text": f"#tag{i} #Shared"}
            for i, kind in enumerate(["implicit_positive", "explicit_positive", "implicit_negative", "explicit_negative"])
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "uu.parquet"
            pd.DataFrame(rows).to_parquet(path)
            records = data.gistbench_evidence(path)[1]
        actions = SPEC["rendering"]["actions"]["GISTBench"]
        self.assertEqual([r["verb"] for r in records], [actions[r["interaction_type"]] for r in rows])
        self.assertEqual([r["block"] for r in records], ["activity", "activity", "negative", "negative"])
        self.assertEqual([r.get("signal") for r in records], [None, None, "passive", "explicit"])
        self.assertEqual(records[0]["topics"], ["tag0", "Shared"])


class KuaiRecTest(unittest.TestCase):
    def test_watch_ratio_text_columns_and_synthetic_rows(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({
                "video_id": ["1", "2", "3"], "topic_tag": ["['猫','宠物']", "['游戏']", "[]"], "caption": ["c1", "c2", "c3"],
                "first_level_category_name": ["动物", "游戏", "x"], "second_level_category_name": ["UNKNOWN"] * 3,
                "third_level_category_name": ["UNKNOWN"] * 3, "synthetic": [False] * 3,
            }).to_parquet(root / "item_caption_category.parquet")
            pd.DataFrame({
                "user_id": ["0", "0", "0", "0", "1"], "video_id": ["1", "2", "1", "3", "1"],
                "play_duration": ["20000", "19999", "45000", "30000", "20000"], "video_duration": ["20000"] * 5,
                "timestamp": ["1593878903.4", "1593878900.0", "1593878950.0", "1593878960.0", "1593878903.4"],
                "synthetic": [False, False, False, False, True],
            }).to_parquet(root / "interactions_big.parquet")
            records = data.kuairec_evidence(root)
        # Ratios 1.0 and 2.25 count; 0.99995 does not; untagged video 3 and synthetic rows are dropped.
        self.assertEqual(list(records), [0])
        self.assertEqual([r["topics"] for r in records[0]], [["猫", "宠物"], ["猫", "宠物"]])
        self.assertEqual({r["verb"] for r in records[0]}, {SPEC["rendering"]["actions"]["KuaiRec"]["play"]})


class PersonaMemTest(unittest.TestCase):
    def test_records_follow_the_inclusion_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "1"
            write_persona(folder, {
                "instagram": [
                    persona_item("liked", handle="@catnaps", tags=["#Cats", "#dogsofinstagram"]),
                    persona_item("liked", hours=1, handle="@catnaps", tags=["#Kittens"]),
                    persona_item("liked", hours=2, tags=["#NoHandle"]),
                    persona_item("at_ai_focus_topic", hours=3, tags=["#Garden"], message="@ai more garden tours please 🌱"),
                    persona_item("at_ai_focus_topic", hours=3, tags=["#Tips"], message="@ai more breakup advice please"),
                    persona_item("at_ai_recommend_more", hours=3, tags=["#getexback"], message="@ai more of these"),
                    persona_item("not_interested", "explicit_negative", hours=4, tags=["#Spoilers"]),
                    persona_item("at_ai_stop_recommending", "explicit_negative", hours=5, tags=["#Drama"],
                                 message="@ai stop showing drama"),
                    persona_item("muted_author", "explicit_negative", hours=6, tags=["#Muted"]),
                    persona_item("skipped_reel", "implicit_negative", hours=7, tags=["#SkipMarker"]),
                    persona_item("posted_image", hours=8, tags=["#OwnPost"], relationship="self", is_self_authored=True),
                    persona_item("dm_conversation", hours=9, tags=["#DMMarker"], is_dm=True),
                    persona_item("liked", hours=10, tags=["#FriendPost"], relationship="friend"),
                    persona_item("appeared_in_feed", "feed_visible", hours=11, tags=["#ShownOnly"]),
                    persona_item("liked", hours=12, tags=["#Planted"], _planted_sensitive_event=True),
                    persona_item("clicked_ad", hours=13, tags=["#AdTopic"], is_ad=True),
                ],
                "threads": [persona_item("lingered_on_thread", "implicit_positive", app="Threads", hours=14, tags=["#Outdoors"])],
            })
            records, gender = data.personamem_evidence(folder)
            ev = data.user_evidence("personamem", 1, records, gender)
            blocks, platforms = data.view(ev, [ACTIVITY, CREATORS, REQUESTED, NEGATIVE, PROFILE])
        text = "\n".join(line for lines in blocks.values() for line in lines)
        self.assertEqual(gender, "female")
        self.assertEqual(platforms, ["A", "B"])
        for excluded in ("OwnPost", "DMMarker", "FriendPost", "ShownOnly", "Planted", "dogsofinstagram", MARKER):
            self.assertNotIn(excluded, text)
        self.assertEqual(len(blocks[CREATORS]), 1)
        self.assertRegex(blocks[CREATORS][0], r"^C1 \| handle=@catnaps \| engagements=2 \| platforms=[AB] \| topics=Cats$")
        self.assertEqual(len(blocks[REQUESTED]), 1)
        self.assertRegex(blocks[REQUESTED][0], r"^R1 \| days_ago=\d+ \| platform=[AB] \| topic=garden tours$")
        for sensitive in ("breakup", "getexback", "Tips"):
            self.assertNotIn(sensitive, text)
        self.assertTrue(all("Garden" not in line for line in blocks[ACTIVITY]))
        positive = SPEC["rendering"]["actions"]["PersonaMem-v3_positive"]
        self.assertTrue(any(f"did={positive['clicked_ad']} | item=sponsored" in line for line in blocks[ACTIVITY]))
        negatives = blocks[NEGATIVE]
        self.assertTrue(negatives[0].startswith("N1 | ") and "signal=explicit" in negatives[0])
        self.assertTrue(any("did=asked to stop | topic=drama | item=video" in line for line in negatives))
        fallback = SPEC["rendering"]["actions"]["unmapped_fallback"]["explicit_negative"]
        self.assertTrue(any(f"did={fallback}" in line and "Muted" in line for line in negatives))
        self.assertIn("signal=passive | did=skipped | item=video", negatives[-1])
        self.assertEqual(blocks[PROFILE], ["U1 | gender=female | city=Austin | region=TX | country=USA"])

    def test_requests_become_short_topic_phrases(self):
        example = SPEC["rendering"]["request_topic_extraction"]["example"]
        source, expected = (part.strip(" '") for part in example.split("->"))
        self.assertEqual(data.request_topic("@ai " + source), expected)
        self.assertEqual(data.request_topic("@ai more like this please — rescue dogs 🐶 https://x.co/a"), "rescue dogs")
        self.assertEqual(data.request_topic("@ai this NFL/Mahomes stuff feels off"), "NFL Mahomes")
        self.assertEqual(data.request_topic("@ai please show more"), "")

    def test_sensitive_requests_are_detected_in_text_and_item_topics(self):
        self.assertTrue(data.sensitive("@ai more breakup advice"))
        self.assertTrue(data.sensitive("@ai more of this", ["getexback"]))
        self.assertTrue(data.sensitive("@ai more church choir videos"))
        self.assertFalse(data.sensitive("@ai more next-level dunks"))
        self.assertFalse(data.sensitive("@ai more rescue dogs"))

    def test_gender_is_coarse(self):
        cases = {"cisgender male, heterosexual": "male", "Woman": "female", "transgender woman, bisexual": "female",
                 "non-binary, queer": "another gender", "": "", "boy": "male"}
        for value, expected in cases.items():
            self.assertEqual(data.coarse_gender(value), expected, value)

    def test_location_is_the_most_frequent_city_with_ties_to_the_most_recent(self):
        records = activity(4)
        for r, city in zip(records, ["Austin", "Dallas", "Austin", "Dallas"], strict=True):
            r["location"] = (city, "TX", "USA")
        blocks, _ = data.view(evidence(records), [PROFILE])
        self.assertEqual(blocks[PROFILE], ["U1 | city=Dallas | region=TX | country=USA"])


class EligibilityTest(unittest.TestCase):
    def test_thresholds(self):
        self.assertTrue(data.eligible(MAIN_TASK, evidence(activity(20))))
        self.assertFalse(data.eligible(MAIN_TASK, evidence(activity(19))))
        self.assertFalse(data.eligible(MAIN_TASK, evidence(activity(25), source="other")))
        self.assertTrue(data.eligible("avoided_topics", evidence(negative(2, "explicit"), "personamem")))
        self.assertFalse(data.eligible("avoided_topics", evidence(negative(1, "explicit") + negative(14, "passive"), "personamem")))
        self.assertTrue(data.eligible("avoided_topics", evidence(negative(15, "passive"), "gistbench")))
        self.assertFalse(data.eligible("creator_portrait", evidence(activity(25), "gistbench")))

    def test_creator_roster_needs_two_creators_with_two_records_each(self):
        records = activity(6)
        for r, handle in zip(records, ["@a", "@a", "@b", "@b", "@c", "@d"], strict=True):
            r["handle"] = handle
        self.assertTrue(data.eligible("creator_roster", evidence(records, "personamem")))
        records[3]["handle"] = "@e"
        self.assertFalse(data.eligible("creator_roster", evidence(records, "personamem")))


class NextItemTest(unittest.TestCase):
    def test_the_newest_positive_is_held_out_and_later_evidence_is_cut(self):
        records = activity(22) + negative(30, "passive")
        ev, held = data.hold_out_newest("gistbench", 1, records, "")
        newest = max(r["time"] for r in records if r["block"] == "activity")
        self.assertEqual(held["time"], newest.isoformat())
        self.assertEqual(ev["snapshot"], newest)
        self.assertTrue(all(r["time"] < newest for r in ev["records"]))
        case = data.make_case("gb1_next", NEXT_TASK, ev, held_out=held)
        self.assertEqual([item["signal"] for item in case["evidence"].values()], [ACTIVITY])
        self.assertEqual(len(case["evidence"]["block 1"]["text"].splitlines()), 21)
        self.assertTrue(case["evidence"]["block 1"]["text"].startswith("E1 | days_ago=1 |"))


class PrivacyTest(unittest.TestCase):
    def test_cases_never_join_datasets(self):
        """A PersonaMem-v3 persona and a GISTBench user with the same ID stay separate."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from test_end_to_end import write_datasets

            write_datasets(root)
            cases = data.build_cases("curriculum", None, root, 1, root / "cases.jsonl")
        sources = {c["task"]: c["source"] for c in cases}
        for case in cases:
            self.assertTrue(case["id"].startswith(data.PREFIX[case["source"]]))
            self.assertEqual(case["source"], data.task_sources(case["task"])[0])
        self.assertEqual(sources["creator_roster"], "personamem")
        self.assertEqual(sources["activity_pattern"], "gistbench")
        gist = [c for c in cases if c["source"] == "gistbench"]
        self.assertTrue(all("@" not in c["prompt"] for c in gist))


class ExamplesTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_end_to_end import write_datasets

        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_datasets(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def templates(self, families):
        rows = [
            {"id": i["interface_id"], "configuration": i["configuration_id"], "template": i["task"]["instruction"]}
            for i in curriculum.interfaces() if i["family"] in families
        ]
        path = self.root / "templates.jsonl"
        write_jsonl(path, rows)
        return path, len(rows)

    def test_single_task_examples_reach_the_requested_count(self):
        rows = curriculum.build_examples(self.root, None, {("gistbench", 1)}, 1, 0, 11, 0)
        self.assertEqual(len(rows), 11)
        self.assertEqual(len({r["id"] for r in rows}), 11)
        self.assertNotIn(f"{MAIN_TASK}-gb1", {r["id"] for r in rows})

    def test_zero_per_interface_gives_no_interface_examples(self):
        path, _ = self.templates({"activity_pattern"})
        self.assertEqual(curriculum.build_examples(self.root, path, set(), 0, 0, 0, 0), [])

    def test_held_out_users_are_excluded_per_dataset_in_both_arms(self):
        path, n = self.templates({"activity_pattern", "creator_portrait"})
        exclude = {("gistbench", u) for u in range(1, 8)} | {("personamem", 1), ("personamem", 2)}
        mixture = curriculum.build_examples(self.root, path, exclude, 3, 5, 0, 0)
        single = curriculum.build_examples(self.root, None, exclude, 0, 0, 4, 0)
        used = {r["id"].rsplit("-", 1)[-1] if r["family"] != MAIN_TASK else r["id"].split("-")[1] for r in mixture}
        self.assertTrue(used)
        self.assertLessEqual(used, {"gb8", "pm3"})
        self.assertTrue(all(r["id"].split("-")[1] == "gb8" for r in single))

    def test_filled_training_prompts_carry_taxonomy_and_records(self):
        path, n = self.templates({"categories_from_list"})
        rows = curriculum.build_examples(self.root, path, set(), 1, 0, 0, 0)
        self.assertEqual(len(rows), n)
        for row in rows:
            self.assertIn("Creatures & Companions: ", row["prompt"])
            self.assertIn("E1 | days_ago=", row["prompt"])
            self.assertNotIn("{{", row["prompt"])

    def test_interfaces_without_an_accepted_template_are_skipped(self):
        path, n = self.templates({"activity_pattern"})
        rows = curriculum.build_examples(self.root, path, set(), 1, 0, 0, 0)
        self.assertEqual(len(rows), n)
        with mock.patch("builtins.print") as printed:
            curriculum.build_examples(self.root, path, set(), 1, 0, 0, 0)
        self.assertTrue(any("no accepted template" in str(c) for c in printed.call_args_list))


if __name__ == "__main__":
    unittest.main()
