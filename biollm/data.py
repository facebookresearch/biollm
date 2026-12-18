# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Download public datasets, turn their records into evidence lines and build evaluation cases.

Evidence follows ``rendering`` in ``biollm/resources/tasks.json`` (record formats, time, topic
normalization, item nouns, verbs) with the budgets and eligibility thresholds in ``runtime``. Each
dataset is read on its own and records are never joined by user ID; users whose history is drawn
from a held-out user's history in another dataset are excluded (``users_sharing_items``).
"""

from __future__ import annotations

import collections
import datetime as dt
import hashlib
import math
import random
import re
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

from . import spec
from .files import read_json, write_jsonl
from .spec import MAIN_TASK, NEXT_TASK, RUNTIME, SPEC, TAG_ORDER, TASKS

RENDER = SPEC["rendering"]
BUDGETS = RUNTIME["budgets"]
ROLES = RUNTIME["roles"]
ACTIVITY, CREATORS, REQUESTED, NEGATIVE, PROFILE = (
    ROLES[r] for r in ("activity", "creators", "requested_topics", "negative", "profile")
)
ACTIONS = RENDER["actions"]
KINDS = RENDER["item_kinds"]
TOPIC_CAP = RENDER["topics_per_item"]["cap"]
PLATFORM_LETTERS = [label.strip() for label in RENDER["platforms"]["labels"].split("(")[0].split(",")]
# Record formats: the ID prefix comes from tags[tag].record_prefix, the field order from the
# format string ("E{n} | days_ago={d} | ..."); a field written in quotes holds free text.
FORMATS = {
    ACTIVITY: RENDER["activity_line"]["format"],
    CREATORS: RENDER["creator_line"]["format"],
    REQUESTED: RENDER["requested_topic_line"]["format"],
    NEGATIVE: RENDER["negative_line"]["format"],
    PROFILE: RENDER["profile_context_line"]["format"],
}
FIELDS = {tag: re.findall(r"\| (\w+)=", fmt) for tag, fmt in FORMATS.items()}
FREE_TEXT = {tag: set(re.findall(r'\| (\w+)="', fmt)) for tag, fmt in FORMATS.items()}

HF = "https://huggingface.co/datasets"
GISTBENCH = (
    f"{HF}/facebook/gistbench/resolve/efb5cbf74c172d6fdda83492737594662f503a24/uu_dataset.parquet",
    "c94d8164b1e6b7f2eac76cef1d664929484c1e32692c86dd697f6fd6721ddc97",
)
KUAIREC = f"{HF}/valeriol29/KuaiRec/resolve/dc658a7928af7eec258ab3ba12ee0280513db238"
KUAIREC_FILES = {
    "interactions_big": "a289fec6b32f67ecbc05193343ca1f8c7af6ddb973ac1ae7983ca34b58cf0069",
    "item_caption_category": "9488b5d145f5988bd97b77c3542bf64792d87297fbec382753ea0989910bf8bc",
}
PERSONAMEM = f"{HF}/bowen-upenn/PersonaMem-v3/resolve/7b00a090b35b7293e6efeeb19494207f32b5a9ee/backend"
PERSONAMEM_FILES = ("profile", "instagram", "facebook", "threads")
# Platform names for the hashtag filter: the datasets' own platform values.
PLATFORM_NAMES = (*PERSONAMEM_FILES[1:], *(n for names in RUNTIME["dataset_platform_names"].values() for n in names))
_FILTER = RENDER["topics_per_item"]["platform_name_filter"]
_INSIDE = [n for n in PLATFORM_NAMES if n not in _FILTER["whole_tag_only"]]
_WHOLE = {n.casefold() for n in (*PLATFORM_NAMES, *_FILTER["short_forms"])}


DOWNLOAD_ATTEMPTS = 4


def _open(url: str):
    """Open a download, retrying rate limits (429), server errors (5xx) and connection failures
    with exponential backoff; other HTTP errors (such as 404) are raised at once."""
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            return urllib.request.urlopen(url, timeout=300)
        except urllib.error.HTTPError as error:
            if (error.code != 429 and error.code < 500) or attempt == DOWNLOAD_ATTEMPTS - 1:
                raise
        except urllib.error.URLError:
            if attempt == DOWNLOAD_ATTEMPTS - 1:
                raise
        time.sleep(2**attempt * 5)
    raise AssertionError("unreachable")


def _fetch(url: str, path: Path, sha256: str | None = None) -> Path:
    """Download ``url`` to ``path`` unless it exists, checking the digest when one is given."""
    if path.exists():
        return path
    digest = hashlib.sha256()
    partial = path.with_name(path.name + ".part")
    with _open(url) as source:
        path.parent.mkdir(parents=True, exist_ok=True)
        with partial.open("wb") as target:
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
                target.write(chunk)
    if sha256 and digest.hexdigest() != sha256:
        partial.unlink()
        raise ValueError(f"checksum mismatch for {url}")
    partial.replace(path)
    return path


def download(dataset: str, root: Path, users: int = 1000) -> None:
    """Download one public dataset into ``root/<dataset>``; existing files are kept."""
    if dataset == "gistbench":
        _fetch(GISTBENCH[0], root / "gistbench" / "uu_dataset.parquet", GISTBENCH[1])
    elif dataset == "kuairec":
        for name, sha256 in KUAIREC_FILES.items():
            _fetch(f"{KUAIREC}/{name}/train/0000.parquet", root / "kuairec" / f"{name}.parquet", sha256)
    elif dataset == "personamem":
        # Persona IDs run from 1; IDs without a persona are remembered and skipped.
        missing_file = root / "personamem" / "missing.txt"
        missing = set(missing_file.read_text().split()) if missing_file.exists() else set()
        for user in map(str, range(1, users + 1)):
            if user in missing:
                continue
            try:
                for name in PERSONAMEM_FILES:
                    _fetch(f"{PERSONAMEM}/{user}/{name}.json", root / "personamem" / user / f"{name}.json")
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                missing.add(user)
                missing_file.parent.mkdir(parents=True, exist_ok=True)
                missing_file.write_text("\n".join(sorted(missing, key=int)) + "\n")
    else:
        raise ValueError(f"unknown dataset {dataset}")


# --- text normalization ----------------------------------------------------------------------------


def _clean(value) -> str:
    """A string with runs of whitespace collapsed; "" for anything that is not a string."""
    return " ".join(value.split()) if isinstance(value, str) else ""


def handle_names_platform(handle: str) -> bool:
    """Whether a creator handle contains a platform name; such creators are not listed."""
    low = handle.casefold()
    return any(name.casefold() in low for name in PLATFORM_NAMES)


def names_platform(tag: str) -> bool:
    """Whether a tag names a platform (rendering.topics_per_item.platform_name_filter)."""
    low = tag.casefold()
    return low in _WHOLE or any(name in low for name in _INSIDE)


def topics(tags) -> list[str]:
    """Topics of an item (rendering.topics_per_item): hashtags in source order without the leading
    '#', duplicates removed ignoring case (first spelling kept) and tags that name a platform
    dropped; no cap is applied here."""
    out, seen = [], set()
    for tag in tags:
        text = str(tag).strip().removeprefix("#").strip()
        if not text or text.casefold() in seen or names_platform(text):
            continue
        seen.add(text.casefold())
        out.append(text)
    return out


def _hashtags(text) -> list[str]:
    """The hashtags in a text, without '#'."""
    return [t for t in re.split(r"[#\s]+", str(text or "")) if t]


_EXTRACTION = RENDER["request_topic_extraction"]
_STOPWORDS = {w.casefold() for w in _EXTRACTION["stopwords"]}
_SENSITIVE = [t for terms in RENDER["sensitive_request_filter"]["terms"].values() for t in terms]
_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*(?:-[^\W_]+)*")


def _strip_request(message) -> str:
    """A request without its leading @ai, links, emoji and joiners, with curly apostrophes straightened."""
    text = re.sub(r"^\s*@ai\b", "", str(message or ""), flags=re.I)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = "".join(
        c for c in text if unicodedata.category(c) not in ("So", "Sk", "Cs", "Co") and c not in "\u200d\ufe0f"
    )
    return text.replace("\u2019", "'")


def _tokens(text: str) -> list[str]:
    """Lower-case word tokens; hyphens and punctuation separate words."""
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.casefold().replace("\u2019", "'"))


def _singular(word: str) -> str:
    """A word with a plural ending removed ("-ies" becomes "-y"; "-es" and "-s" are dropped) when
    at least three letters remain."""
    for suffix in ("ies", "es", "s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


_TERMS = [[_singular(t) for t in _tokens(term)] for term in _SENSITIVE]


def _matches(tokens: list[str]) -> bool:
    """Whether any sensitive term occurs as whole words, ignoring case, hyphens, punctuation and
    plural endings; a one-word term also matches two or three adjacent words written apart
    ("break-up" matches "breakup")."""
    words = [_singular(t) for t in tokens]
    joined = {_singular("".join(tokens[i : i + k])) for k in (2, 3) for i in range(len(tokens) - k + 1)}
    for term in _TERMS:
        n = len(term)
        if any(words[i : i + n] == term for i in range(len(words) - n + 1)):
            return True
        if n == 1 and term[0] in joined:
            return True
    return False


def sensitive(message, tags=()) -> bool:
    """Whether a request matches rendering.sensitive_request_filter, in its text or in the topics
    of the item it was left on (each topic is also split at case changes: "GetExBack")."""
    if _matches(_tokens(_strip_request(message))):
        return True
    for tag in tags:
        text = str(tag).lstrip("#")
        if _matches(_tokens(text)) or _matches(_tokens(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text))):
            return True
    return False


def request_topic(message) -> str:
    """A short topic phrase extracted from a request (rendering.request_topic_extraction); empty
    when no content word remains."""
    text = _strip_request(message)
    # Clauses end at an ellipsis, sentence punctuation or a dash (U+2013, U+2014).
    for clause in re.split(r"\.\.\.|\u2026|[.!?,;:]|\s[-\u2013\u2014]+\s|[\u2013\u2014]", text):
        words, seen = [], set()
        for word in _WORD.findall(clause.replace("/", " ")):
            if word.casefold() in _STOPWORDS or word.casefold() in seen:
                continue
            seen.add(word.casefold())
            words.append(word)
        if words:
            return " ".join(words[:4])
    return ""


_NON_ANSWER = re.compile(
    r"(?i)(prefer not to (say|answer)|unknown|n/?a|none|not (specified|stated|disclosed)|undisclosed"
    r"|decline(d)? to (say|state|answer))\.?"
)


def coarse_gender(value) -> str:
    """Gender mapped to the coarse set of rendering.profile_context_line.gender."""
    identity = _clean(value).split(",")[0].strip()
    if not identity or _NON_ANSWER.fullmatch(identity):
        return ""
    if re.search(r"\b(female|woman|girl)\b", identity, re.I):
        return "female"
    if re.search(r"\b(male|man|boy)\b", identity, re.I):
        return "male"
    return "another gender"


def days_ago(time: dt.datetime | None, snapshot: dt.datetime | None) -> int | None:
    """Whole days between an event and the snapshot (rendering.time); None without a time."""
    if time is None or snapshot is None:
        return None
    return max(math.floor((snapshot - time).total_seconds() / 86400), 0)


def _value(value) -> str:
    """A field value: lists joined with ', ' (a comma inside one value becomes a space), '|'
    replaced by '/'."""
    if isinstance(value, (list, tuple)):
        value = ", ".join(" ".join(str(v).replace(",", " ").split()) for v in value)
    return str(value).replace("|", "/")


def record_line(tag: str, n: int, fields: dict) -> str:
    """One record: its ID, then 'field=value' in the format's field order; empty fields are left out
    and free text is wrapped in double quotes (inner double quotes become single quotes)."""
    parts = [f"{SPEC['tags'][tag]['record_prefix']}{n}"]
    for name in FIELDS[tag]:
        value = fields.get(name)
        if value is None or value == "" or value == [] or value == ():
            continue
        text = _value(value)
        if name in FREE_TEXT[tag]:
            text = '"' + text.replace('"', "'") + '"'
        parts.append(f"{name}={text}")
    return " | ".join(parts)


# --- records ---------------------------------------------------------------------------------------
# A record is one source event: block (activity, negative or requested), time, platform (the real
# service, or None for single-platform sources), verb, item noun, topics, an optional title, and
# for PersonaMem-v3 the public creator handle and the location recorded for the event.


def user_evidence(source: str, user: int, records: list[dict], gender: str = "", snapshot=None) -> dict:
    """Evidence of one user: records strictly before ``snapshot`` (all when None) and the profile
    gender. The snapshot is the moment relative times are measured from: given, or the newest
    included record."""
    if snapshot is not None:
        records = [r for r in records if r["time"] is None or r["time"] < snapshot]
    times = [r["time"] for r in records if r["time"] is not None]
    platforms = sorted({r["platform"] for r in records if r.get("platform")})
    rng = random.Random(f"platforms:{source}:{user}")
    letters = PLATFORM_LETTERS[: len(platforms)]
    rng.shuffle(letters)
    return {
        "source": source,
        "user": user,
        "records": records,
        "gender": gender,
        "snapshot": snapshot or (max(times) if times else None),
        "letters": dict(zip(platforms, letters, strict=False)),
    }


def _newest(records: list[dict]) -> list[dict]:
    """Records newest first; records with the same time by descending item ID."""
    return sorted(
        records,
        key=lambda r: (r["time"] or dt.datetime.min.replace(tzinfo=dt.timezone.utc), r.get("id", 0)),
        reverse=True,
    )


def _activity(records: list[dict], task: str | None) -> list[dict]:
    """The newest activity records within the task's budget (overall, or per platform)."""
    positive = _newest([r for r in records if r["block"] == "activity"])
    if task in RUNTIME["per_platform_budget_tasks"]:
        by_platform = collections.defaultdict(list)
        for r in positive:
            by_platform[r.get("platform")].append(r)
        kept = [r for rows in by_platform.values() for r in rows[: BUDGETS["activity_per_platform"]]]
        return _newest(kept)
    return positive[: BUDGETS["activity"]]


def _shown_activity(records: list[dict], task: str | None, snapshot) -> list[dict]:
    """The activity records a task shows: within the budget, with topics, identical records once."""
    shown, seen = [], set()
    for r in _activity(records, task):
        key = (
            days_ago(r["time"], snapshot),
            r.get("platform"),
            r["verb"],
            r["item"],
            r.get("handle"),
            tuple(r["topics"][:TOPIC_CAP]),
        )
        if r["topics"] and key not in seen:
            seen.add(key)
            shown.append(r)
    return shown


def _creators(activity: list[dict]) -> list[dict]:
    """Public creators of the activity records shown: engagement count, platforms and the topics of
    the newest engaged item, ordered by count and then recency."""
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in _newest([r for r in activity if r.get("handle")]):
        groups[r["handle"]].append(r)
    rows = [
        {
            "handle": handle,
            "k": len(rows),
            "platforms": sorted({r["platform"] for r in rows if r.get("platform")}),
            "topics": rows[0]["topics"],
            "newest": rows[0]["time"],
        }
        for handle, rows in groups.items()
    ]
    rows.sort(key=lambda c: (-c["k"], -(c["newest"].timestamp() if c["newest"] else 0)))
    return rows[: BUDGETS["creators"]]


def _location(records: list[dict]) -> tuple[str, str, str]:
    """The city recorded for the user's activity (the most frequent one; ties: the most recent),
    with its region and country."""
    counts, latest = collections.Counter(), {}
    for r in _newest([r for r in records if r.get("location")]):
        counts[r["location"]] += 1
        latest.setdefault(r["location"], len(latest))
    if not counts:
        return ("", "", "")
    return min(counts, key=lambda place: (-counts[place], latest[place]))


def view(evidence: dict, tags: list[str], task: str | None = None) -> tuple[dict[str, list[str]], list[str]]:
    """Records for the requested blocks, within the budgets, and the platform letters they show.

    IDs are the block prefix plus a 1-based index within the block; records identical in every
    field except the ID are collapsed. Platform letters appear only when the shown records span two
    or more platforms.
    """
    records, snapshot, letters = evidence["records"], evidence["snapshot"], evidence["letters"]
    chosen: dict[str, list] = {}
    activity = _shown_activity(records, task, snapshot)
    if ACTIVITY in tags:
        chosen[ACTIVITY] = activity
    if CREATORS in tags:
        chosen[CREATORS] = _creators(activity)
    if REQUESTED in tags:
        chosen[REQUESTED] = _newest([r for r in records if r["block"] == "requested"])[: BUDGETS["requested_topics"]]
    if NEGATIVE in tags:
        negative = [r for r in records if r["block"] == "negative"]
        explicit = _newest([r for r in negative if r["signal"] == "explicit"])[: BUDGETS["negative_explicit"]]
        chosen[NEGATIVE] = (
            explicit + _newest([r for r in negative if r["signal"] == "passive"])[: BUDGETS["negative_passive"]]
        )
    if PROFILE in tags:
        city, region, country = _location(records)
        profile = {"gender": evidence.get("gender", ""), "city": city, "region": region, "country": country}
        if any(profile.values()):
            chosen[PROFILE] = [profile]
    shown = set()
    for rows in chosen.values():
        for r in rows:
            shown.update(r.get("platforms") or ([r["platform"]] if r.get("platform") else []))
    multi = len(shown) >= 2
    labels = sorted(letters[p] for p in shown) if multi else []

    blocks = {}
    for tag in TAG_ORDER:
        lines, seen = [], set()
        for r in chosen.get(tag, []):
            fields = _fields(tag, r, snapshot, letters if multi else {})
            key = record_line(tag, 0, fields)
            if key not in seen:
                seen.add(key)
                lines.append(record_line(tag, len(lines) + 1, fields))
        if lines:
            blocks[tag] = lines
    return blocks, labels


def _fields(tag: str, r: dict, snapshot, letters: dict) -> dict:
    """Field values of one record (letters is empty unless platform letters are shown)."""
    if tag == PROFILE:
        return r
    if tag == CREATORS:
        return {
            "handle": r["handle"],
            "engagements": r["k"],
            "platforms": sorted(letters[p] for p in r["platforms"] if p in letters),
            "topics": r["topics"][:TOPIC_CAP],
        }
    common = {"days_ago": days_ago(r["time"], snapshot), "platform": letters.get(r.get("platform"), "")}
    if tag == REQUESTED:
        return {**common, "topic": r["topic"]}
    fields = {
        **common,
        "did": r["verb"],
        "item": r["item"],
        "by": r.get("handle", ""),
        "topics": r["topics"][:TOPIC_CAP],
    }
    if tag == NEGATIVE:
        fields.update(signal=r["signal"], topic=r.get("topic", ""))
    return fields


# --- datasets ---------------------------------------------------------------------------------------


def gistbench_evidence(path: Path, users: int | None = None) -> dict[int, list[dict]]:
    """GISTBench records by user: positives (activity) and negatives (explicit rejections and passive
    skips), with the dataset's action values. Only the lowest ``users`` user IDs are kept, or all."""
    import pandas as pd

    actions = ACTIONS["GISTBench"]
    frame = pd.read_parquet(path)
    frame = frame[frame.interaction_type.isin(list(actions))]
    if users is not None:
        frame = frame[frame.user_id.isin(sorted(frame.user_id.unique())[:users])]
    grouped: dict[int, list[dict]] = collections.defaultdict(list)
    columns = (frame.user_id, frame.object_id, frame.interaction_type, frame.interaction_time, frame.object_text)
    for user, item, kind, stamp, text in zip(*columns, strict=True):
        record = {
            "time": dt.datetime.fromisoformat(stamp),
            "id": int(item),
            "verb": actions[kind],
            "item": KINDS["GISTBench"],
            "topics": topics(_hashtags(text)),
        }
        if kind.endswith("positive"):
            record["block"] = "activity"
        else:
            record.update(block="negative", signal="passive" if kind.startswith("implicit") else "explicit")
        grouped[int(user)].append(record)
    return grouped


BEIJING = dt.timezone(dt.timedelta(hours=8))


def kuairec_evidence(root: Path, users: int | None = None) -> dict[int, list[dict]]:
    """KuaiRec plays with a watch ratio (play duration / video duration) of at least the runtime
    minimum, by user; items are described by their topic tags in the original script, and untagged
    items are dropped. Times follow the dataset's local time (UTC+8)."""
    import pandas as pd

    items = pd.read_parquet(root / "item_caption_category.parquet")
    items = items[~items.synthetic.astype(bool)]
    described = {}
    for row in items.itertuples(index=False):
        tags = topics(t.strip() for t in str(row.topic_tag).strip("[]").replace("'", "").split(",") if t.strip())
        if tags:
            described[int(row.video_id)] = tags
    # The mirror stores every column as text.
    numeric = ["user_id", "video_id", "play_duration", "video_duration", "timestamp"]
    frame = pd.read_parquet(root / "interactions_big.parquet", columns=[*numeric, "synthetic"])
    frame = frame[~frame.synthetic.astype(bool)]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna().drop_duplicates(["user_id", "video_id", "timestamp"])
    frame = frame[frame.video_duration > 0]
    ratio = frame.play_duration / frame.video_duration
    frame = frame[(ratio >= RUNTIME["kuairec_min_watch_ratio"]) & frame.video_id.isin(list(described))]
    if users is not None:
        frame = frame[frame.user_id.isin(sorted(frame.user_id.unique())[:users])]
    grouped: dict[int, list[dict]] = collections.defaultdict(list)
    verb = ACTIONS["KuaiRec"]["play"]
    for user, video, stamp in zip(frame.user_id, frame.video_id, frame.timestamp, strict=True):
        grouped[int(user)].append(
            {
                "block": "activity",
                "time": dt.datetime.fromtimestamp(float(stamp), BEIJING),
                "id": int(video),
                "verb": verb,
                "item": KINDS["KuaiRec"],
                "topics": described[int(video)],
            }
        )
    return grouped


def _flag(value) -> bool:
    """Whether a PersonaMem-v3 flag is set (stored as a boolean or as text)."""
    return str(value).lower() == "true"


# Items PersonaMem-v3 marks as self-authored, direct messages or planted sensitive events never
# enter the evidence.
EXCLUDED_FLAGS = ("is_self_authored", "is_dm", "is_group_dm", "_planted_sensitive_event")
# Content type of an item without content, from the noun at the end of its action name.
_ACTION_CONTENT = {"reel": "short_video", "video": "short_video", "image": "image"}
STOP_ACTIONS = set(RUNTIME["stop_request_actions"])


def _kind(item: dict, action: str) -> str:
    """The item noun of a PersonaMem-v3 item (rendering.item_kinds)."""
    if _flag(item.get("is_ad")):
        return KINDS["sponsored"]
    content_type = item.get("content_type") or _ACTION_CONTENT.get(action.rsplit("_", 1)[-1])
    return KINDS.get(content_type, KINDS["default"]) if content_type else KINDS["default"]


def personamem_evidence(folder: Path) -> tuple[list[dict], str]:
    """PersonaMem-v3 records of one persona, and its coarse gender.

    Activity holds positive engagements with public creators' items and sponsored items; requests
    for more go to the requested topics and requests to stop to the negative signals, each as a
    short topic phrase (requests on sensitive matters are skipped); the user's own posts, direct
    messages, items that were only shown and items of friends or other private accounts are left
    out. PersonaMem-v3's inferred-preference annotations are never used.
    """
    profile = read_json(folder / "profile.json")
    positive, negative = ACTIONS["PersonaMem-v3_positive"], ACTIONS["PersonaMem-v3_negative"]
    requested, fallback = set(ACTIONS["PersonaMem-v3_requested"]), ACTIONS["unmapped_fallback"]
    records = []
    for app in PERSONAMEM_FILES[1:]:
        for item in read_json(folder / f"{app}.json"):
            interaction = item.get("interaction_format") or {}
            action = str(interaction.get("action") or "")
            kind = item.get("source_interaction_type")
            public = item.get("relationship") == "public" or _flag(item.get("is_ad"))
            if kind not in fallback or not public or any(_flag(item.get(k)) for k in EXCLUDED_FLAGS):
                continue
            content = item.get("content") or {}
            metadata = content.get("metadata") or {}
            location = item.get("event_location") or {}
            place = tuple(_clean(location.get(k)) for k in ("city", "region", "country"))
            handle = _clean(metadata.get("creator_handle"))
            record = {
                "time": dt.datetime.fromtimestamp(int(item["source_timestamp"]), dt.timezone.utc),
                "id": int(item["source_object_id"]) if str(item.get("source_object_id", "")).isdigit() else 0,
                "platform": str(interaction.get("app") or app).lower(),
                "item": _kind(item, action),
                "topics": topics(item.get("source_hashtags") or []),
                "location": place if place[0] else None,
            }
            if handle.startswith("@") and not _flag(item.get("is_ad")) and not handle_names_platform(handle):
                record["handle"] = handle
            message = interaction.get("user_message")
            if kind == "explicit_positive" and action in requested:
                topic = request_topic(message)
                if topic and not sensitive(message, item.get("source_hashtags") or []):
                    records.append({**record, "block": "requested", "topic": topic})
            elif kind.endswith("positive"):
                records.append({**record, "block": "activity", "verb": positive.get(action, fallback[kind])})
            else:
                verb = negative.get(action, fallback[kind])
                signal = "passive" if kind == "implicit_negative" else "explicit"
                extra = {}
                if action in STOP_ACTIONS:
                    extra["topic"] = request_topic(message)
                    if not extra["topic"] or sensitive(message, item.get("source_hashtags") or []):
                        continue
                records.append({**record, "block": "negative", "verb": verb, "signal": signal, **extra})
    return records, coarse_gender(profile.get("gender"))


# --- eligibility -------------------------------------------------------------------------------------


def record_fields(line: str) -> dict[str, str]:
    """The fields of a rendered record ("E4 | days_ago=2 | ..." -> {"days_ago": "2", ...})."""
    return dict(part.split("=", 1) for part in line.split(" | ")[1:] if "=" in part)


def eligible(task: str, evidence: dict) -> bool:
    """Whether a user meets the task's eligibility rule (runtime.eligibility), counted on the
    records the task would actually show: after budgets, de-duplication, topic filtering and any
    time cutoff."""
    rule = RUNTIME["eligibility"][task]
    if evidence["source"] not in rule["sources"]:
        return False
    shown = TASKS[task]["evidence"]["required"] + TASKS[task]["evidence"]["optional"]
    blocks, _ = view(evidence, shown, task)
    count = {tag: len(lines) for tag, lines in blocks.items()}
    if any(count.get(tag, 0) < least for tag, least in rule.get("min_records", {}).items()):
        return False
    activity = [record_fields(line) for line in blocks.get(ACTIVITY, [])]
    if "any_of" in rule:
        signals = collections.Counter(record_fields(line).get("signal") for line in blocks.get(NEGATIVE, []))
        if not any(all(signals[k] >= v for k, v in option.items()) for option in rule["any_of"]):
            return False
    if "min_profile_fields" in rule and len(record_fields(blocks.get(PROFILE, [""])[0])) < rule["min_profile_fields"]:
        return False
    if "creators_with_activity" in rule:
        need = rule["creators_with_activity"]
        per = collections.Counter(f["by"] for f in activity if f.get("by"))
        if sum(1 for n in per.values() if n >= need["records"]) < need["creators"]:
            return False
    if "recurring_topic" in rule:
        per = collections.Counter(
            t.casefold() for f in activity for t in dict.fromkeys(f.get("topics", "").split(", ")) if t
        )
        if not per or max(per.values()) < rule["recurring_topic"]:
            return False
    if "other_block" in rule:
        other = rule["other_block"]
        if not any(count.get(tag, 0) >= other["min_records"] for tag in other["blocks"] if tag in shown):
            return False
    if "min_platforms" in rule:
        per = collections.Counter(f.get("platform") for f in activity)
        if (
            sum(1 for platform, n in per.items() if platform and n >= rule["min_records_per_platform"])
            < rule["min_platforms"]
        ):
            return False
    return True


def history_length(evidence: dict) -> int:
    """Number of activity records in a user's evidence."""
    return sum(1 for r in evidence["records"] if r["block"] == "activity")


# --- cases --------------------------------------------------------------------------------------------


def signal_text(case: dict, signal: str) -> str:
    """Text of one evidence block in a case."""
    return next((item["text"] for item in case["evidence"].values() if item["signal"] == signal), "")


def task_instruction(case: dict) -> str:
    """The per-case instruction, used for references, extraction and judging."""
    return case["instruction"]


def require(path: Path, dataset: str) -> Path:
    """``path``, or stop with a hint to download ``dataset`` when it is missing."""
    if not path.exists():
        raise SystemExit(f"{path} not found; run `biollm download {dataset}` first")
    return path


def personas(root: Path) -> dict[int, Path]:
    """Downloaded PersonaMem-v3 persona folders by user ID, in ID order."""
    folder = require(root / "personamem", "personamem")
    return {
        int(p.name): p
        for p in sorted(folder.iterdir(), key=lambda p: (len(p.name), p.name))
        if (p / "threads.json").exists()
    }


def fill_prompt(
    instruction: str, task: str, evidence: dict, configuration: dict, rendering: str
) -> tuple[str, str, dict]:
    """Fill an instruction for one user's evidence and assemble the prompt. Returns the filled
    instruction, the prompt and the numbered blocks shown."""
    shown = TASKS[task]["evidence"]["required"] + TASKS[task]["evidence"]["optional"]
    blocks, platforms = view(evidence, shown, task)
    present = [t for t in TAG_ORDER if blocks.get(t)]
    filled = spec.fill(instruction, configuration, rendering, present, platforms)
    return filled, spec.assemble(filled, TASKS[task], blocks, rendering, platforms), blocks


def make_case(case_id: str, task: str, evidence: dict, **extra) -> dict:
    """An evaluation case: the task's instruction in its evaluation configuration, the prompt and
    the numbered evidence shown to every model, plus ``extra`` fields models never see."""
    configuration = spec.evaluation_configuration(task)
    rendering = RUNTIME["evaluation"]["rendering"]
    instruction, prompt, blocks = fill_prompt(TASKS[task]["instruction"], task, evidence, configuration, rendering)
    ids = {f"block {TAG_ORDER.index(t) + 1}": {"signal": t, "text": "\n".join(lines)} for t, lines in blocks.items()}
    return {
        "id": case_id,
        "task": task,
        "source": evidence["source"],
        "user": evidence["user"],
        "configuration": configuration["id"],
        "answer_format": configuration["answer_format"],
        "citation_mode": configuration["citation_mode"],
        "count": configuration["count"],
        "prompt": prompt,
        "instruction": instruction,
        "evidence": ids,
        **extra,
    }


PREFIX = {"gistbench": "gb", "kuairec": "kr", "personamem": "pm"}


def load(source: str, root: Path) -> dict[int, tuple[list[dict], str]]:
    """Records (and profile gender) by user for one dataset."""
    if source == "gistbench":
        rows = gistbench_evidence(require(root / "gistbench" / "uu_dataset.parquet", "gistbench"))
        return {u: (r, "") for u, r in rows.items()}
    if source == "kuairec":
        rows = kuairec_evidence(require(root / "kuairec", "kuairec"))
        return {u: (r, "") for u, r in rows.items()}
    return {user: personamem_evidence(folder) for user, folder in personas(root).items()}


def hold_out_newest(source: str, user: int, records: list[dict], gender: str) -> tuple[dict, dict] | None:
    """Next-item view: the newest positive interaction is the cutoff, and only records before it
    (by time, then item ID for records with the same time) are visible."""
    positive = _newest([r for r in records if r["block"] == "activity"])
    if not positive:
        return None
    held = positive[0]
    key = (held["time"], held.get("id", 0))
    rest = [r for r in records if r is not held and (r["time"], r.get("id", 0)) < key]
    evidence = user_evidence(source, user, rest, gender)
    evidence["snapshot"] = held["time"]
    return evidence, {"time": held["time"].isoformat(), "tags": held["topics"][:TOPIC_CAP]}


def task_sources(task: str) -> tuple[str, ...]:
    """Datasets a task's cases can come from (the first is the default)."""
    if task == "curriculum":
        return ()
    return tuple(RUNTIME["eligibility"][task]["sources"])


# Item ID namespaces: PersonaMem-v3 items are drawn from GISTBench (per the PersonaMem-v3 paper), so
# their IDs are comparable; KuaiRec video IDs are a separate namespace.
ITEM_NAMESPACE = {"gistbench": "gistbench", "personamem": "gistbench", "kuairec": "kuairec"}


def interacted_items(records: list[dict], source: str | None = None) -> set:
    """IDs of the items a user interacted with; with ``source``, keyed by the dataset's item namespace."""
    ids = {str(r["id"]) for r in records if r.get("id")}
    return ids if source is None else {(ITEM_NAMESPACE.get(source, source), i) for i in ids}


DERIVED_SHARE = 0.5


def users_sharing_items(
    loaded: dict[str, dict], held: set[tuple[str, int]], root: Path | None = None
) -> set[tuple[str, int]]:
    """Users, in any loaded dataset, who are held out, or whose history is drawn from a held-out
    user's history in another dataset: at least ``DERIVED_SHARE`` of the user's interaction items
    appear in that held-out user's items, compared within an item-ID namespace (``ITEM_NAMESPACE``).
    Within one dataset only the held-out users themselves are excluded, since users of the same
    dataset legitimately share popular items. Datasets of held-out users that are not loaded are
    read from ``root`` when present. Users are compared by the items they interacted with, never by
    user ID."""
    sources = {s for s, _ in held}
    extra = {s: load(s, root) for s in sources - set(loaded) if root is not None and (root / s).exists()}
    everything = {**loaded, **extra}
    held_sets = [
        (source, interacted_items(everything[source][user][0], source))
        for source, user in held
        if user in everything.get(source, {})
    ]
    excluded = set()
    for source, users in loaded.items():
        others = [items for held_source, items in held_sets if held_source != source and items]
        for user, (records, _) in users.items():
            if (source, user) in held:
                excluded.add((source, user))
                continue
            items = interacted_items(records, source)
            if items and any(len(items & other) >= DERIVED_SHARE * len(items) for other in others):
                excluded.add((source, user))
    return excluded


def build_cases(
    task: str,
    source: str | None,
    root: Path,
    users: int,
    out: Path,
    skip: int = 0,
    exclude: set[tuple[str, int]] | None = None,
) -> list[dict]:
    """Build cases for ``task`` and write them to ``out``.

    Each task takes the lowest user IDs of ``source`` (by default the task's first listed source)
    that meet its eligibility rule, after skipping the first ``skip`` eligible users (use a skip
    to build held-out validation users). Users in ``exclude`` (dataset, user) and users in another
    dataset whose history is drawn from theirs are left out. Next-item cases hold out each
    user's newest positive interaction. ``task`` "curriculum" builds every family except the main
    and next-item tasks, each from its default source.
    """
    if task == "curriculum":
        if source is not None:
            raise SystemExit("--task curriculum takes each family from its default dataset; leave out --source")
        families = [t for t in TASKS if t not in (MAIN_TASK, NEXT_TASK)]
        plan = [(family, task_sources(family)[0]) for family in families]
    else:
        allowed = task_sources(task)
        source = source or allowed[0]
        if source not in allowed:
            raise SystemExit(f"--task {task} needs --source {' or '.join(allowed)}")
        plan = [(task, source)]
    loaded: dict[str, dict] = {}
    cases = []
    for family, dataset in plan:
        if dataset not in loaded:
            loaded[dataset] = load(dataset, root)
        blocked = users_sharing_items({dataset: loaded[dataset]}, exclude, root) if exclude else set()
        found = []
        for user in sorted(loaded[dataset]):
            if (dataset, user) in blocked:
                continue
            records, gender = loaded[dataset][user]
            extra = {}
            if family == NEXT_TASK:
                cut = hold_out_newest(dataset, user, records, gender)
                if cut is None or not eligible(family, cut[0]):
                    continue
                evidence, extra["held_out"] = cut
            else:
                evidence = user_evidence(dataset, user, records, gender)
                if not eligible(family, evidence):
                    continue
            found.append((user, evidence, extra))
            if len(found) >= skip + users:
                break
        for user, evidence, extra in found[skip:]:
            cases.append(make_case(f"{PREFIX[dataset]}{user}_{family}", family, evidence, **extra))
    write_jsonl(out, cases)
    return cases


def sample_users(weights: dict, exclude: set, count: int, seed: int) -> list:
    """Sample up to ``count`` keys without replacement, with probability proportional to weight."""
    rng = random.Random(seed)
    # Weighted sampling without replacement: order keys by u ** (1 / weight) for uniform u.
    keys = {u: rng.random() ** (1 / w) for u, w in sorted(weights.items()) if u not in exclude and w > 0}
    return sorted(keys, key=keys.get, reverse=True)[:count]
