# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reproduce the 15-domain grouping of the 325 GISTBench interest categories.

Usage: python group_domains.py path/to/categories.csv > domains.json
Rule: try the cues in order; the first domain whose cue (case-insensitive regex over the
label text) matches wins; the EXCEPTIONS table overrides the cue result.
"""

import csv
import json
import re
import sys

# One row per domain, in the order the cues are tried (mirrors taxonomy.grouping_procedure).
# fmt: off
CUES = [
    ("creatures", "Creatures & Companions", r"animal|\bpets?\b|cats\b|dogs\b|birds|insect|marine life|veterinar"),
    ("laughs", "Laughs & Feed Culture", r"comedy|humor|jokes|pranks|fails|memes|parod|satire|spoof|sketch|stand up|asmr|filters|daily life|digital commentary|hot takes|live streaming|look at me|lip-sync|podcast|challenges|storytime|street interview|unboxing|vlogs"),
    ("screen", "Screen, Stage & Stardom", r"movie|\btv\b|film|cartoon|animation|documentar|web series|scripted|shows\b|theater|stage|musicals|opera|backstage|behind the scenes|celebrit|stars\b|entertainment news"),
    ("rhythm", "Rhythm & Movement", r"music|song|band|concert|dance"),
    ("play", "Games, Lore & Fandom", r"game|gaming|esports|toys|puzzle|anime|comics|manga|cosplay|fandom|collectible|fantasy|mytholog|kawaii|alien|ufo|cryptid|ghost|unexplained|astrolog|occult"),
    ("machines", "Engines & Machines", r"automo|cars\b|vehicle|motorcycle|truck|trains|aircraft|watercraft|heavy machinery"),
    ("athletics", "Athletics & Competition", r"sport|football|baseball|basketball|hockey|golf|gymnastic|wrestling|tennis|running|diving|trick shots|competitions"),
    ("public", "Work, Money & Public Life", r"business|financ|money|investment|entrepreneur|professional|success|shopping|real estate|buying a home|leasing|politic|government|journalism|newspaper|military|law enforcement|firefight|emts|search and rescue|accident|traffic|weather|safety cam|altruism|public health|health reports"),
    ("image_word", "Image, Word & Design", r"(?<!nail )(?<!body )\bart\b|painting|drawing|graphic design|photograph|videograph|sculpture|architecture|books|literature|poetry|writ|storytelling"),
    ("discovery", "Discovery & Know-How", r"scien|sci-tech|technolog|artificial intelligence|astronom|ecology|engineering|computer|software|tech builds|history|archaeolog|classroom|education|school|teach|course|lecture|language learning|skills building|knowledge"),
    ("kin", "Kin, Love & Traditions", r"bab|child|parent|newborn|pregnan|marriage|romantic|sibling|teenager|friendship|birthday|christmas|halloween|holiday|festival|wedding|occasion|event|seasonal|spiritual"),
    ("table", "Kitchen & Table", r"food|baked|dessert|beverage|cooking|cuisine|restaurant|kitchenware|mukbang|vegetarian|vegan"),
    ("selfcare", "Body, Mind & Style", r"health|fitness|workout|muscle|weight|yoga|sleep|medita|mental|personal growth|inspiring|nutrition|medical|beauty|skincare|makeup|hair|nail|fashion|outfit|jewelry|leather|tattoo|get ready|disabilit|neurodivers"),
    ("dwelling", "Hearth, Garden & Workshop", r"home|house|apartment|furniture|interior|renovation|organization|garden|landscap|floral|playground|diy|crafts|knitting|sewing|woodworking|metalworking|slime|soap|power tools|hacks|hobbies"),
    ("open_air", "Trails, Trips & Open Air", r"outdoor|camping|hiking|fishing|hunting|bushcraft|wilderness|beachcombing|scenic|farms|travel|trips|sight-seeing|cities|theme parks"),
]
# fmt: on

EXCEPTIONS = {
    "Food Cultivation": "dwelling",
}


def assign(label):
    """The domain ID of a category label."""
    if label in EXCEPTIONS:
        return EXCEPTIONS[label]
    for domain_id, _name, cue in CUES:
        if re.search(cue, label, re.IGNORECASE):
            return domain_id
    raise ValueError(f"no domain for {label!r}")


def main(path):
    """Print the domains, with their categories in CSV order, as JSON."""
    with open(path, newline="") as f:
        labels = [row["category_name"] for row in csv.DictReader(f)]
    domains = [
        {"id": domain_id, "name": name, "categories": [label for label in labels if assign(label) == domain_id]}
        for domain_id, name, _cue in CUES
    ]
    assert sum(len(d["categories"]) for d in domains) == len(labels)
    json.dump(domains, sys.stdout, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
