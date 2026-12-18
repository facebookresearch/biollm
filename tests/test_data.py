# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset loaders, rendered evidence records, eligibility, hold-outs and privacy rules."""

import datetime as dt
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import pandas as pd

from biollm import curriculum, data
from biollm.data import ACTIVITY, CREATORS, NEGATIVE, PROFILE, REQUESTED
from biollm.files import write_jsonl
from biollm.spec import MAIN_TASK, NEXT_TASK, SPEC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import write_datasets
from helpers import MARKER, activity, case, evidence, negative, persona_item, write_persona


class TopicTest(unittest.TestCase):
    def test_hashtags_are_stripped_deduplicated_and_kept_in_source_order(self):
        self.assertEqual(
            data.topics(["#Hockey", "#hockey", "KidsSports", "#宠物", "#Hockey"]), ["Hockey", "KidsSports", "宠物"]
        )

    def test_tags_naming_a_platform_are_dropped_but_ordinary_words_kept(self):
        dropped = [
            "#dogsofinstagram",
            "#InstagramReels",
            "#FacebookLive",
            "#threads",
            "#Threads",
            "#insta",
            "#IG",
            "#fb",
            "#Meta",
            "#instagram",
            "#facebook",
        ]
        kept = ["#instantpot", "#sewingthreads", "#fishingreels", "#FBF", "#MetaQuest", "#bigfoot", "#Dogs"]
        self.assertEqual(data.topics(dropped + kept), [t.lstrip("#") for t in kept])
        self.assertEqual(set(data.PLATFORM_NAMES), {"instagram", "facebook", "threads", "kuaishou", "快手"})

    def test_kuairec_platform_names_and_platform_named_handles_are_dropped(self):
        self.assertEqual(data.topics(["#快手热门", "#KuaishouLive", "#猫", "#fblifestyle"]), ["猫", "fblifestyle"])
        self.assertTrue(data.handle_names_platform("@instagram.daily"))
        self.assertTrue(data.handle_names_platform("@threadsofhope"))
        self.assertFalse(data.handle_names_platform("@catnaps"))

    def test_records_show_at_most_five_topics(self):
        records = activity(1)
        records[0]["topics"] = [f"t{i}" for i in range(8)]
        blocks, _ = data.view(evidence(records), [ACTIVITY])
        self.assertTrue(blocks[ACTIVITY][0].endswith("topics=t0, t1, t2, t3, t4"))


class RecordTest(unittest.TestCase):
    def test_record_syntax(self):
        line = data.record_line(
            NEGATIVE,
            3,
            {
                "days_ago": 0,
                "platform": "",
                "signal": "explicit",
                "did": "asked to stop",
                "topic": "crime drama",
                "item": "video",
                "topics": ["a|b", "c,d", "e"],
            },
        )
        self.assertEqual(
            line,
            "N3 | days_ago=0 | signal=explicit | did=asked to stop | topic=crime drama | item=video | topics=a/b, c d, e",
        )

    def test_activity_is_listed_newest_first_with_days_ago(self):
        records = activity(3)
        blocks, platforms = data.view(data.user_evidence("gistbench", 1, records), [ACTIVITY])
        self.assertEqual(
            blocks[ACTIVITY],
            [
                "E1 | days_ago=0 | did=liked | item=video | topics=garden, plants",
                "E2 | days_ago=1 | did=liked | item=video | topics=pasta, cooking",
                "E3 | days_ago=2 | did=liked | item=video | topics=nfl, football",
            ],
        )
        self.assertEqual(platforms, [])

    def test_days_ago_and_identical_records_collapse(self):
        records = activity(3)
        records.append({**records[-1], "id": 99, "time": records[-1]["time"] + dt.timedelta(hours=1)})
        blocks, _ = data.view(evidence(records), [ACTIVITY])
        self.assertEqual(len(blocks[ACTIVITY]), 3)
        self.assertEqual(
            [line.split(" | ")[1] for line in blocks[ACTIVITY]], ["days_ago=0", "days_ago=1", "days_ago=2"]
        )

    def test_blocks_keep_to_their_budgets(self):
        budgets = data.BUDGETS
        records = activity(budgets["activity"] + 30)
        records += negative(budgets["negative_explicit"] + 5, "explicit") + negative(
            budgets["negative_passive"] + 5, "passive"
        )
        blocks, _ = data.view(evidence(records), [ACTIVITY, NEGATIVE])
        self.assertEqual(len(blocks[ACTIVITY]), budgets["activity"])
        signals = [line.split("signal=")[1].split(" ")[0] for line in blocks[NEGATIVE]]
        self.assertEqual(
            signals, ["explicit"] * budgets["negative_explicit"] + ["passive"] * budgets["negative_passive"]
        )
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

    def test_creator_engagement_counts_cover_the_records_shown(self):
        records = activity(130)
        for r in records:
            r["handle"] = "@old" if r["id"] < 30 else "@new"
        blocks, _ = data.view(evidence(records, "personamem"), ["creators"])
        counts = {
            data.record_fields(line)["handle"]: int(data.record_fields(line)["engagements"])
            for line in blocks["creators"]
        }
        # Only the newest 120 activity records are shown: 100 by @new and 20 by @old.
        self.assertEqual(counts, {"@new": 100, "@old": 20})


class LoaderTest(unittest.TestCase):
    def test_gistbench_positive_and_negative_records(self):
        rows = [
            {
                "user_id": 1,
                "object_id": i,
                "interaction_type": kind,
                "interaction_time": f"2026-04-0{i + 1}T12:00:00",
                "object_text": f"#tag{i} #Shared",
            }
            for i, kind in enumerate(
                ["implicit_positive", "explicit_positive", "implicit_negative", "explicit_negative"]
            )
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

    def test_kuairec_watch_ratio_text_columns_and_synthetic_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame(
                {
                    "video_id": ["1", "2", "3"],
                    "topic_tag": ["['猫','宠物']", "['游戏']", "[]"],
                    "caption": ["c1", "c2", "c3"],
                    "first_level_category_name": ["动物", "游戏", "x"],
                    "second_level_category_name": ["UNKNOWN"] * 3,
                    "third_level_category_name": ["UNKNOWN"] * 3,
                    "synthetic": [False] * 3,
                }
            ).to_parquet(root / "item_caption_category.parquet")
            pd.DataFrame(
                {
                    "user_id": ["0", "0", "0", "0", "1"],
                    "video_id": ["1", "2", "1", "3", "1"],
                    "play_duration": ["20000", "19999", "45000", "30000", "20000"],
                    "video_duration": ["20000"] * 5,
                    "timestamp": ["1593878903.4", "1593878900.0", "1593878950.0", "1593878960.0", "1593878903.4"],
                    "synthetic": [False, False, False, False, True],
                }
            ).to_parquet(root / "interactions_big.parquet")
            records = data.kuairec_evidence(root)
        # Ratios 1.0 and 2.25 count; 0.99995 does not; untagged video 3 and synthetic rows are dropped.
        self.assertEqual(list(records), [0])
        self.assertEqual([r["topics"] for r in records[0]], [["猫", "宠物"], ["猫", "宠物"]])
        self.assertEqual({r["verb"] for r in records[0]}, {SPEC["rendering"]["actions"]["KuaiRec"]["play"]})

    def test_personamem_records_follow_the_inclusion_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "1"
            write_persona(
                folder,
                {
                    "instagram": [
                        persona_item("liked", handle="@catnaps", tags=["#Cats", "#dogsofinstagram"]),
                        persona_item("liked", hours=1, handle="@catnaps", tags=["#Kittens"]),
                        persona_item("liked", hours=2, tags=["#NoHandle"]),
                        persona_item(
                            "at_ai_focus_topic", hours=3, tags=["#Garden"], message="@ai more garden tours please 🌱"
                        ),
                        persona_item(
                            "at_ai_focus_topic", hours=3, tags=["#Tips"], message="@ai more breakup advice please"
                        ),
                        persona_item("at_ai_recommend_more", hours=3, tags=["#getexback"], message="@ai more of these"),
                        persona_item("not_interested", "explicit_negative", hours=4, tags=["#Spoilers"]),
                        persona_item(
                            "at_ai_stop_recommending",
                            "explicit_negative",
                            hours=5,
                            tags=["#Drama"],
                            message="@ai stop showing drama",
                        ),
                        persona_item("muted_author", "explicit_negative", hours=6, tags=["#Muted"]),
                        persona_item("skipped_reel", "implicit_negative", hours=7, tags=["#SkipMarker"]),
                        persona_item(
                            "posted_image", hours=8, tags=["#OwnPost"], relationship="self", is_self_authored=True
                        ),
                        persona_item("dm_conversation", hours=9, tags=["#DMMarker"], is_dm=True),
                        persona_item("liked", hours=10, tags=["#FriendPost"], relationship="friend"),
                        persona_item("appeared_in_feed", "feed_visible", hours=11, tags=["#ShownOnly"]),
                        persona_item("liked", hours=12, tags=["#Planted"], _planted_sensitive_event=True),
                        persona_item("clicked_ad", hours=13, tags=["#AdTopic"], is_ad=True),
                    ],
                    "threads": [
                        persona_item(
                            "lingered_on_thread", "implicit_positive", app="Threads", hours=14, tags=["#Outdoors"]
                        )
                    ],
                },
            )
            records, gender = data.personamem_evidence(folder)
            ev = data.user_evidence("personamem", 1, records, gender)
            blocks, platforms = data.view(ev, [ACTIVITY, CREATORS, REQUESTED, NEGATIVE, PROFILE])
        text = "\n".join(line for lines in blocks.values() for line in lines)
        self.assertEqual(gender, "female")
        self.assertEqual(platforms, ["A", "B"])
        for excluded in ("OwnPost", "DMMarker", "FriendPost", "ShownOnly", "Planted", "dogsofinstagram", MARKER):
            self.assertNotIn(excluded, text)
        self.assertEqual(len(blocks[CREATORS]), 1)
        self.assertRegex(
            blocks[CREATORS][0], r"^C1 \| handle=@catnaps \| engagements=2 \| platforms=[AB] \| topics=Cats$"
        )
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

    def test_downloads_retry_rate_limits_and_server_errors_only(self):
        responses = [
            urllib.error.HTTPError("u", 503, "busy", {}, None),
            urllib.error.HTTPError("u", 429, "slow", {}, None),
            io.BytesIO(b"data"),
        ]

        def opener(url, timeout):
            item = responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch("urllib.request.urlopen", side_effect=opener),
            mock.patch.object(data.time, "sleep") as slept,
        ):
            path = data._fetch("https://example.invalid/f", Path(tmp) / "f")
            self.assertEqual(path.read_bytes(), b"data")
        self.assertEqual([c.args[0] for c in slept.call_args_list], [5, 10])
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError("u", 404, "gone", {}, None)),
            mock.patch.object(data.time, "sleep") as slept,
            self.assertRaises(urllib.error.HTTPError),
        ):
            data._fetch("https://example.invalid/f", Path(tmp) / "f")
        slept.assert_not_called()


class RequestTest(unittest.TestCase):
    """Requests become short topic phrases; requests on sensitive subjects are skipped."""

    def test_requests_become_short_topic_phrases(self):
        example = SPEC["rendering"]["request_topic_extraction"]["example"]
        source, expected = (part.strip(" '") for part in example.split("->"))
        self.assertEqual(data.request_topic("@ai " + source), expected)
        self.assertEqual(
            data.request_topic("@ai more like this please \u2014 rescue dogs 🐶 https://x.co/a"), "rescue dogs"
        )
        self.assertEqual(data.request_topic("@ai this NFL/Mahomes stuff feels off"), "NFL Mahomes")
        self.assertEqual(data.request_topic("@ai please show more"), "")

    def test_sensitive_requests_are_detected_in_text_and_item_topics(self):
        self.assertTrue(data.sensitive("@ai more breakup advice"))
        self.assertTrue(data.sensitive("@ai more of this", ["getexback"]))
        self.assertTrue(data.sensitive("@ai more church choir videos"))
        self.assertFalse(data.sensitive("@ai more next-level dunks"))
        self.assertFalse(data.sensitive("@ai more rescue dogs"))

    def test_sensitive_terms_match_ignoring_case_hyphens_and_plurals(self):
        for text in ("@ai more break-up advice", "@ai more breakups", "@ai Break Up stories", "@ai more BREAKUP!!"):
            self.assertTrue(data.sensitive(text), text)
        self.assertTrue(data.sensitive("@ai more of these", ["#GetExBack"]))
        self.assertFalse(data.sensitive("@ai more next-level dunks"))

    def test_identity_politics_health_and_immigration_requests_are_sensitive(self):
        for text in (
            "@ai more trans rights content",
            "@ai more election coverage",
            "@ai stop political content",
            "@ai more abortion debate",
            "@ai more suicide prevention",
            "@ai more eating disorder recovery",
            "@ai more immigration news",
            "@ai more nonbinary fashion",
            "@ai more ADHD tips",
            "@ai more wheelchair life",
        ):
            self.assertTrue(data.sensitive(text), text)
        self.assertFalse(data.sensitive("@ai more rescue dogs and shelter adoption"))

    def test_paternity_weight_race_and_sexual_content_requests_are_sensitive(self):
        for text in (
            "@ai more paternity test reveals",
            "@ai more weight-loss journeys",
            "@ai more race and ethnicity talk",
            "@ai more thirst traps",
            "@ai family secrets please",
        ):
            self.assertTrue(data.sensitive(text), text)
        self.assertFalse(data.sensitive("@ai more weightlifting form tips"))

    def test_stop_requests_are_recognized_by_action_id_not_display_value(self):
        actions = json.loads(json.dumps(data.ACTIONS))
        actions["PersonaMem-v3_negative"]["at_ai_stop_recommending"] = "asked to halt"
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(data, "ACTIONS", actions):
            folder = Path(tmp) / "1"
            write_persona(
                folder,
                {
                    "instagram": [
                        persona_item(
                            "at_ai_stop_recommending",
                            "explicit_negative",
                            tags=["#Drama"],
                            message="@ai stop crime drama",
                        ),
                        persona_item(
                            "at_ai_stop_recommending",
                            "explicit_negative",
                            hours=1,
                            tags=["#Tips"],
                            message="@ai stop the break-up content",
                        ),
                    ]
                },
            )
            records, _ = data.personamem_evidence(folder)
        self.assertEqual([(r["verb"], r.get("topic")) for r in records], [("asked to halt", "crime drama")])


class ProfileTest(unittest.TestCase):
    def test_gender_is_coarse(self):
        cases = {
            "cisgender male, heterosexual": "male",
            "Woman": "female",
            "transgender woman, bisexual": "female",
            "non-binary, queer": "another gender",
            "": "",
            "boy": "male",
        }
        for value, expected in cases.items():
            self.assertEqual(data.coarse_gender(value), expected, value)

    def test_gender_non_answers_are_left_out(self):
        for value in ("Prefer not to say", "unknown", "N/A", "not specified"):
            self.assertEqual(data.coarse_gender(value), "", value)
        self.assertEqual(data.coarse_gender("transgender woman, lesbian"), "female")
        self.assertEqual(data.coarse_gender("genderfluid"), "another gender")

    def test_location_is_the_most_frequent_city_with_ties_to_the_most_recent(self):
        records = activity(4)
        for r, city in zip(records, ["Austin", "Dallas", "Austin", "Dallas"], strict=True):
            r["location"] = (city, "TX", "USA")
        blocks, _ = data.view(evidence(records), [PROFILE])
        self.assertEqual(blocks[PROFILE], ["U1 | city=Dallas | region=TX | country=USA"])


class EligibilityTest(unittest.TestCase):
    def test_task_thresholds(self):
        self.assertTrue(data.eligible(MAIN_TASK, evidence(activity(20))))
        self.assertFalse(data.eligible(MAIN_TASK, evidence(activity(19))))
        self.assertFalse(data.eligible(MAIN_TASK, evidence(activity(25), source="other")))
        self.assertTrue(data.eligible("avoided_topics", evidence(negative(2, "explicit"), "personamem")))
        self.assertFalse(
            data.eligible("avoided_topics", evidence(negative(1, "explicit") + negative(14, "passive"), "personamem"))
        )
        self.assertTrue(data.eligible("avoided_topics", evidence(negative(15, "passive"), "gistbench")))
        self.assertFalse(data.eligible("creator_portrait", evidence(activity(25), "gistbench")))

    def test_creator_roster_needs_two_creators_with_two_records_each(self):
        records = activity(6)
        for r, handle in zip(records, ["@a", "@a", "@b", "@b", "@c", "@d"], strict=True):
            r["handle"] = handle
        self.assertTrue(data.eligible("creator_roster", evidence(records, "personamem")))
        records[3]["handle"] = "@e"
        self.assertFalse(data.eligible("creator_roster", evidence(records, "personamem")))

    def test_platform_comparison_counts_records_shown(self):
        records = [{**r, "platform": "instagram"} for r in activity(10)]
        extra = [{**r, "id": 900 + i, "platform": "facebook", "topics": []} for i, r in enumerate(activity(9))]
        extra.append({**activity(1)[0], "id": 999, "platform": "facebook"})
        self.assertFalse(data.eligible("platform_comparison", evidence(records + extra, "personamem")))
        shown = [{**r, "id": 700 + i, "platform": "facebook"} for i, r in enumerate(activity(8))]
        self.assertTrue(data.eligible("platform_comparison", evidence(records + shown, "personamem")))


class CaseTest(unittest.TestCase):
    def test_case_prompt_shows_only_populated_blocks_the_task_uses(self):
        made = case()
        self.assertIn(f"<{ACTIVITY}>\n{data.SPEC['tags'][ACTIVITY]['description']}\nE1 | ", made["prompt"])
        self.assertNotIn("<profile_context>", made["prompt"])
        self.assertNotIn("<negative_signals>", made["prompt"])
        self.assertTrue(next(iter(made["evidence"].values()))["text"].startswith("E1 | days_ago=0"))
        self.assertTrue(made["prompt"].startswith(made["instruction"]))

    def test_the_newest_positive_is_held_out_and_later_evidence_is_cut(self):
        records = activity(22) + negative(30, "passive")
        ev, held = data.hold_out_newest("gistbench", 1, records, "")
        newest = max(r["time"] for r in records if r["block"] == "activity")
        self.assertEqual(held["time"], newest.isoformat())
        self.assertEqual(ev["snapshot"], newest)
        self.assertTrue(all(r["time"] < newest for r in ev["records"]))
        made = data.make_case("gb1_next", NEXT_TASK, ev, held_out=held)
        self.assertEqual([item["signal"] for item in made["evidence"].values()], [ACTIVITY])
        self.assertEqual(len(made["evidence"]["block 1"]["text"].splitlines()), 21)
        self.assertTrue(made["evidence"]["block 1"]["text"].startswith("E1 | days_ago=1 |"))

    def test_next_item_records_tied_with_the_cutoff_count_as_earlier(self):
        records = activity(25)
        tied = records[-1]["time"]
        for r in records[-5:]:
            r["time"] = tied
        cut, _ = data.hold_out_newest("gistbench", 1, records, "")
        self.assertEqual(len(cut["records"]), 24)
        self.assertTrue(data.eligible("next_item_caption", cut))
        lines = data.view(cut, ["activity"])[0]["activity"]
        self.assertTrue(lines[0].startswith("E1 | days_ago=0"))

    def test_eligibility_is_applied_before_the_lowest_user_ids_are_taken(self):
        start = dt.datetime(2026, 4, 1, 12)
        rows = [
            {
                "user_id": u,
                "object_id": 100 * u + i,
                "interaction_type": "explicit_positive",
                "interaction_time": (start + dt.timedelta(days=i)).isoformat(),
                "object_text": "#one",
            }
            for u in range(1, 80)
            for i in range(20)
        ]
        rows += [
            {
                "user_id": 100,
                "object_id": 100000 + i,
                "interaction_type": "explicit_positive",
                "interaction_time": (start + dt.timedelta(days=i)).isoformat(),
                "object_text": "#two",
            }
            for i in range(21)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gistbench").mkdir()
            pd.DataFrame(rows).to_parquet(root / "gistbench" / "uu_dataset.parquet")
            cases = data.build_cases(NEXT_TASK, "gistbench", root, 1, root / "cases.jsonl")
        self.assertEqual([c["user"] for c in cases], [100])


class HoldoutTest(unittest.TestCase):
    """Datasets are never joined by user ID; held-out users and users drawn from them stay out."""

    def test_cases_never_join_datasets(self):
        """A PersonaMem-v3 persona and a GISTBench user with the same ID stay separate."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_datasets(root)
            cases = data.build_cases("curriculum", None, root, 1, root / "cases.jsonl")
        sources = {c["task"]: c["source"] for c in cases}
        for made in cases:
            self.assertTrue(made["id"].startswith(data.PREFIX[made["source"]]))
            self.assertEqual(made["source"], data.task_sources(made["task"])[0])
        self.assertEqual(sources["creator_roster"], "personamem")
        self.assertEqual(sources["activity_pattern"], "gistbench")
        gist = [c for c in cases if c["source"] == "gistbench"]
        self.assertTrue(all("@" not in c["prompt"] for c in gist))

    def test_users_of_the_same_dataset_sharing_popular_items_still_train(self):
        held = [{"id": str(i)} for i in range(10)]
        loaded = {
            "gistbench": {1: (held, None), 2: ([{"id": "3"}, {"id": "99"}, {"id": "98"}, {"id": "97"}], None)},
            "personamem": {
                7: ([{"id": "1"}, {"id": "2"}, {"id": "50"}], None),
                8: ([{"id": "1"}, {"id": "60"}, {"id": "61"}], None),
            },
        }
        blocked = data.users_sharing_items(loaded, {("gistbench", 1)})
        self.assertEqual(blocked, {("gistbench", 1), ("personamem", 7)})

    def test_item_overlap_is_compared_within_an_item_namespace(self):
        shared = [{"id": "777"}]
        self.assertEqual(data.interacted_items(shared, "gistbench"), data.interacted_items(shared, "personamem"))
        self.assertFalse(data.interacted_items(shared, "kuairec") & data.interacted_items(shared, "gistbench"))

    def test_users_whose_history_is_drawn_from_a_held_out_user_never_train(self):
        """A persona built from a subset of a held-out GISTBench user's items is excluded, without
        any assumption that the two datasets' user IDs correspond."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_datasets(root)
            loaded = {"gistbench": data.load("gistbench", root)}
            borrowed = sorted(data.interacted_items(loaded["gistbench"][5][0]))
            folder = root / "personamem" / "2"
            for app in ("instagram", "facebook", "threads"):
                items = json.loads((folder / f"{app}.json").read_text())
                for n, item in enumerate(items):  # the persona's history is drawn from user 5's
                    item["source_object_id"] = borrowed[n % len(borrowed)]
                (folder / f"{app}.json").write_text(json.dumps(items))
            rows = [
                {"id": i["interface_id"], "configuration": i["configuration_id"], "template": i["task"]["instruction"]}
                for i in curriculum.interfaces()
                if i["configuration_id"] == "creator_portrait.json.required"
            ]
            write_jsonl(root / "templates.jsonl", rows)
            examples = curriculum.build_examples(root, root / "templates.jsonl", {("gistbench", 5)}, 10, 0, 0, 0)
            users = {r["id"].rsplit("-", 1)[-1] for r in examples}
            self.assertNotIn("pm2", users)
            self.assertIn("pm1", users)
            blocked = data.users_sharing_items({"personamem": data.load("personamem", root)}, {("gistbench", 5)}, root)
            self.assertEqual(blocked, {("personamem", 2)})
            cases = data.build_cases(
                "creator_portrait", None, root, 5, root / "cases.jsonl", exclude={("gistbench", 5)}
            )
            self.assertNotIn(2, [c["user"] for c in cases])

    def test_a_held_out_id_in_one_dataset_does_not_exclude_the_same_id_in_another(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_datasets(root)
            rows = [
                {"id": i["interface_id"], "configuration": i["configuration_id"], "template": i["task"]["instruction"]}
                for i in curriculum.interfaces()
                if i["configuration_id"] == "activity_pattern.json.required"
            ]
            write_jsonl(root / "templates.jsonl", rows)
            examples = curriculum.build_examples(root, root / "templates.jsonl", {("gistbench", 3)}, 50, 0, 0, 0)
        users = {r["id"].rsplit("-", 1)[-1] for r in examples}
        self.assertIn("pm3", users)
        self.assertNotIn("gb3", users)
        self.assertIn("gb4", users)


if __name__ == "__main__":
    unittest.main()
