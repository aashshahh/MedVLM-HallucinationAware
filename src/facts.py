"""
Turn a thyroid ultrasound report into facts, and compare two sets of facts.

A nodule is described by five features (the ACR TI-RADS list):
composition, echogenicity, shape, margin and echogenic foci.

This is the rule-based version. It is the baseline that a language model
has to beat later, and it needs no GPU.

The code never edits, deletes or approves a report. It only returns flags
for a medical professional to accept or dismiss.
"""
import re
from dataclasses import dataclass, field

# feature -> value -> phrases that mean that value
FEATURES = {
    "composition": {
        "cystic": ["almost completely cystic", "purely cystic", "cystic"],
        "spongiform": ["spongiform"],
        "mixed": ["mixed cystic and solid", "mixed solid and cystic",
                  "partially cystic", "partly cystic"],
        "solid": ["almost completely solid", "solid"],
    },
    "echogenicity": {
        "anechoic": ["anechoic"],
        "hyperechoic": ["hyperechoic"],
        "isoechoic": ["isoechoic"],
        "hypoechoic": ["hypoechoic"],
        "very hypoechoic": ["very hypoechoic", "markedly hypoechoic"],
    },
    "shape": {
        "wider than tall": ["wider than tall"],
        "taller than wide": ["taller than wide"],
    },
    "margin": {
        "smooth": ["smooth", "well defined"],
        "ill defined": ["ill defined", "poorly defined"],
        "irregular": ["irregular", "lobulated", "spiculated"],
        "extrathyroidal extension": ["extrathyroidal extension",
                                     "extra thyroidal extension"],
    },
    "echogenic foci": {
        "none": [],
        "comet tail": ["large comet tail artifacts", "comet tail"],
        "macrocalcifications": ["macrocalcifications", "macrocalcification"],
        "rim calcifications": ["peripheral rim calcifications",
                               "rim calcifications", "rim calcification"],
        "punctate": ["punctate echogenic foci", "microcalcifications",
                     "microcalcification"],
    },
}

# "no echogenic foci" means the whole feature is absent, not just one type
GENERAL_FOCI = ["echogenic foci", "calcifications", "calcification"]

NEGATION = re.compile(r"\b(no|not|without|absence of|negative for)\b")
CLAUSE_END = re.compile(r"[.;:\n]|\bbut\b|\bhowever\b")
# "no A, B or C": what may stand between two items of a negated list
LIST_GAP = re.compile(r"\s*(,|,? ?or|,? ?and|,? ?nor)\s*((other|any|no)\s+)?")


@dataclass
class Facts:
    """What a report says, and what it explicitly rules out."""
    stated: dict = field(default_factory=dict)
    denied: dict = field(default_factory=dict)

    def add(self, feature, value, negated=False):
        target = self.denied if negated else self.stated
        target.setdefault(feature, set()).add(value)


@dataclass(frozen=True)
class Flag:
    """One thing a medical professional should look at."""
    kind: str      # "conflict", "missing" or "cannot tell"
    feature: str
    report: str    # what the report says
    source: str    # what the image reading says


def _clean(text):
    return re.sub(r"[ \t]+", " ", text.lower().replace("-", " "))


def _phrases():
    """All phrases, longest first, so "very hypoechoic" wins over "hypoechoic"."""
    items = [(p, f, v) for f, values in FEATURES.items()
             for v, phrases in values.items() for p in phrases]
    items += [(p, "echogenic foci", None) for p in GENERAL_FOCI]
    return sorted(items, key=lambda item: -len(item[0]))


PHRASES = _phrases()


def _find_phrases(text):
    """Return (start, end, feature, value) for every phrase, in reading order."""
    found = []
    for phrase, feature, value in PHRASES:
        pattern = re.compile(rf"\b{re.escape(phrase)}\b")
        found += [(m.start(), m.end(), feature, value) for m in pattern.finditer(text)]
        # blank out what was read, so a shorter phrase cannot match it again
        text = pattern.sub(lambda m: "_" * len(m.group()), text)
    return sorted(found, key=lambda item: item[0])


def extract_facts(report):
    """Read a report and return the Facts it contains."""
    text = _clean(report)
    facts = Facts()
    last_end, last_feature, last_negated = 0, None, False
    for start, end, feature, value in _find_phrases(text):
        gap = text[last_end:start]
        negated = NEGATION.search(CLAUSE_END.split(gap)[-1]) is not None
        # in "no A or B", B is ruled out too, but only within the same feature
        if last_negated and feature == last_feature and LIST_GAP.fullmatch(gap):
            negated = True
        if value is not None:
            facts.add(feature, value, negated)
        elif negated:
            facts.add(feature, "none")
        last_end, last_feature, last_negated = end, feature, negated
    return facts


def compare(report, source):
    """
    Compare report facts with source facts and return a list of Flags.

    conflict     the report contradicts the source
    missing      the source has it, the report does not mention it
    cannot tell  the report states it, the source has no reading for it
    """
    flags = []
    for feature in FEATURES:
        said = report.stated.get(feature, set())
        ruled_out = report.denied.get(feature, set())
        true = source.stated.get(feature, set())

        if not true:
            for value in sorted(said):
                flags.append(Flag("cannot tell", feature, value, "no reading"))
            continue

        for value in sorted(said - true):
            flags.append(Flag("conflict", feature, value, ", ".join(sorted(true))))
        for value in sorted(ruled_out & true):
            flags.append(Flag("conflict", feature, f"no {value}", value))

        # a wrong value is already a conflict, so only silence counts as missing
        if feature == "echogenic foci" and said and said != {"none"}:
            silent = true - said - ruled_out      # several types can be present
        elif said or ruled_out & true:
            silent = set()
        else:
            silent = true
        for value in sorted(silent):
            flags.append(Flag("missing", feature, "not mentioned", value))
    return flags


def write_report(facts):
    """Write a plain report from facts. Used for reference reports and baselines."""
    parts = []
    stated = facts.stated
    for feature, text in [("composition", "The nodule is {}."),
                          ("echogenicity", "It is {}."),
                          ("shape", "The shape is {}."),
                          ("margin", "The margin is {}.")]:
        for value in sorted(stated.get(feature, [])):
            if feature == "composition" and value == "mixed":
                value = "mixed cystic and solid"
            if value == "extrathyroidal extension":
                parts.append("There is extrathyroidal extension.")
            else:
                parts.append(text.format(value))
    foci = stated.get("echogenic foci", set())
    if foci == {"none"}:
        parts.append("There are no echogenic foci.")
    names = {"punctate": "punctate echogenic foci", "comet tail": "comet tail artifacts"}
    for value in sorted(foci - {"none"}):
        parts.append(f"There are {names.get(value, value)}.")
    return " ".join(parts)
