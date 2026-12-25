import pytest

from rag.retrieval import Hit
from rag.store import Chunk
from rag.text import sentences
from rag.verify import cited_numbers, could_be_refusal, is_refusal, refusal_reason, verify


def hits(*texts):
    return [Hit(Chunk(i, "a.md", 1, "", t, str(i)), i, 0.0, 1, 1) for i, t in enumerate(texts, 1)]


SCHEDULE = "Gates open at 15:45. The evening shift starts at 17:00 in the main hall."


def test_supported_answer_points_at_the_exact_evidence():
    result = verify("The evening shift starts at 17:00 [1].", hits(SCHEDULE))
    assert result["support"] == "supported"
    evidence = result["claims"][0]["evidence"][0]
    assert SCHEDULE[evidence["start"] : evidence["end"]] == (
        "The evening shift starts at 17:00 in the main hall."
    )


def test_wrong_number_is_caught():
    result = verify("The evening shift starts at 18:00 [1].", hits(SCHEDULE))
    assert result["support"] == "partial"
    assert "18:00" in result["claims"][0]["note"]


def test_uncited_sentence_is_caught():
    result = verify("The evening shift starts at 17:00 [1]. Tickets cost ninety.", hits(SCHEDULE))
    assert [c["status"] for c in result["claims"]] == ["supported", "uncited"]


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        ("Penguins migrate across frozen oceans [1].", "weak"),
        ("The evening shift starts at 17:00 [7].", "weak"),
        ("The evening shift starts at 17:00 [1, 7].", "weak"),
        ("There are two shifts in the main hall [1].", "supported"),
    ],
)
def test_claim_status(answer, status):
    assert verify(answer, hits(SCHEDULE))["claims"][0]["status"] == status


def test_no_citations_at_all():
    assert verify("The evening shift starts at 17:00.", hits(SCHEDULE))["support"] == "uncited"


def test_grouped_citations_are_read():
    assert cited_numbers("a [1, 2] b [3][1]") == [1, 2, 3]


@pytest.mark.parametrize("text", ["NOT_IN_DOCS: no price", "**NOT_IN_DOCS:** no price"])
def test_refusal_marker_variants(text):
    assert is_refusal(text)
    assert refusal_reason(text) == "no price"


def test_partial_marker_is_held_back_but_ordinary_text_is_not():
    assert could_be_refusal("NOT_")
    assert could_be_refusal("**NOT_IN_DOCS: x")
    assert not could_be_refusal("Nothing")
    assert not could_be_refusal("The gates")


def test_sentences_survive_abbreviations_and_trailing_citations():
    text = "Meet at Hafner Str. 12, e.g. by tram. [1] Gates open at 15:45 [2]. Done."
    assert sentences(text) == [
        "Meet at Hafner Str. 12, e.g. by tram. [1]",
        "Gates open at 15:45 [2].",
        "Done.",
    ]
