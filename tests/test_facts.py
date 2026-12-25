from itertools import product

from src.facts import FEATURES, Facts, compare, extract_facts, write_report

TYPICAL = "Solid, isoechoic nodule, wider than tall, smooth margin. No echogenic foci."


def kinds(report, source):
    flags = compare(extract_facts(report), extract_facts(source))
    return [(f.kind, f.feature) for f in flags]


def test_reads_all_five_features():
    assert extract_facts(TYPICAL).stated == {
        "composition": {"solid"}, "echogenicity": {"isoechoic"},
        "shape": {"wider than tall"}, "margin": {"smooth"}, "echogenic foci": {"none"}}


def test_longer_phrase_wins():
    assert extract_facts("Very hypoechoic nodule.").stated["echogenicity"] == {"very hypoechoic"}
    assert extract_facts("Mixed cystic and solid.").stated["composition"] == {"mixed"}


def test_negation_covers_a_whole_list():
    """The old version read "No A or B" as if B were present."""
    facts = extract_facts("No macrocalcifications or punctate echogenic foci.")
    assert "echogenic foci" not in facts.stated
    assert facts.denied["echogenic foci"] == {"macrocalcifications", "punctate"}


def test_negation_does_not_leak_into_the_next_feature():
    for text in ["No calcifications, smooth margin.", "No calcifications and smooth margin.",
                 "No calcifications but the margin is smooth.", "Without calcifications. Smooth margin."]:
        facts = extract_facts(text)
        assert facts.stated == {"echogenic foci": {"none"}, "margin": {"smooth"}}, text


def test_new_statement_after_a_negated_one():
    facts = extract_facts("No macrocalcifications and there are punctate echogenic foci.")
    assert facts.stated["echogenic foci"] == {"punctate"}


def test_same_report_gives_no_flags():
    assert kinds(TYPICAL, TYPICAL) == []


def test_wrong_value_is_a_conflict():
    assert kinds(TYPICAL.replace("isoechoic", "hypoechoic"), TYPICAL) == [("conflict", "echogenicity")]


def test_denying_a_real_finding_is_a_conflict():
    """The old version scored this kind of mistake as zero hallucination."""
    source = "Punctate echogenic foci."
    assert kinds("No punctate echogenic foci.", source) == [("conflict", "echogenic foci")]
    assert kinds("No echogenic foci.", source) == [("conflict", "echogenic foci")]


def test_empty_report_is_not_a_perfect_report():
    """The old version gave an empty report a perfect score."""
    assert [kind for kind, _ in kinds("", TYPICAL)] == ["missing"] * 5


def test_one_of_two_foci_missing():
    source = "Macrocalcifications. Punctate echogenic foci."
    flags = compare(extract_facts("There are macrocalcifications."), extract_facts(source))
    assert [(f.kind, f.source) for f in flags] == [("missing", "punctate")]


def test_no_reading_means_cannot_tell():
    flags = compare(extract_facts("Taller than wide."), Facts())
    assert [f.kind for f in flags] == ["cannot tell"]


def test_written_report_reads_back_the_same():
    """Every combination of single values survives facts -> report -> facts."""
    for values in product(*FEATURES.values()):
        facts = Facts({f: {v} for f, v in zip(FEATURES, values)})
        assert extract_facts(write_report(facts)).stated == facts.stated
