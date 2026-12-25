import pytest

from rag.config import ROOT
from rag.documents import DocumentError, parse, scan, split, split_text


def write(folder, name, content):
    path = folder / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def test_markdown_sections_carry_their_heading_path(data):
    path = write(data, "a.md", "# FAQ\n\n## Prizes\n\nNone are\nawarded.\n\n## Cost\n\nIt is free.")
    assert [(s.section, s.text) for s in parse(path)] == [
        ("FAQ > Prizes", "None are awarded."),
        ("FAQ > Cost", "It is free."),
    ]


def test_comments_in_code_blocks_are_not_headings(data):
    path = write(data, "a.md", "# Setup\n\n```\n# install\npip install x\n```\n")
    assert [s.section for s in parse(path)] == ["Setup"]


def test_lists_keep_their_line_breaks(data):
    path = write(data, "a.md", "- one\n- two\n")
    assert parse(path)[0].text == "- one\n- two"


def test_sample_pdf_has_pages_sections_and_whole_paragraphs():
    segments = parse(ROOT / "data" / "operator_handbook.pdf")
    assert {s.page for s in segments} == {1, 2}
    sections = {s.section: s.text for s in segments}
    assert {"Control room", "Alarm levels", "If there is a fire"} <= sections.keys()
    # This phrase is wrapped across two lines in the PDF.
    assert "alarms go to the on-call engineer, who must answer" in sections["Control room"]


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("bad.pdf", b"not a pdf", "not a readable PDF"),
        ("empty.txt", b"  \n", "No text found"),
        ("binary.txt", b"\x00\x01\x02", "not plain text"),
    ],
)
def test_unusable_files_explain_themselves(data, name, content, message):
    with pytest.raises(DocumentError, match=message):
        parse(write(data, name, content))


def test_legacy_encoding_is_read_correctly(data):
    assert parse(write(data, "a.txt", "Öffnungszeiten für Gäste".encode("cp1252")))[0].text == (
        "Öffnungszeiten für Gäste"
    )


def test_scan_skips_hidden_and_temporary_files(data):
    for name in ("a.md", ".hidden.md", "~$b.md", "c.exe"):
        write(data, name, "x")
    assert [p.name for p in scan(data)] == ["a.md"]


def test_splitting_never_drops_text_and_overlaps_long_paragraphs():
    text = " ".join(f"w{i}" for i in range(900)) + "\n\nKey 42."
    pieces = split_text(text, max_chars=500, overlap=100)
    assert all(len(p) <= 500 for p in pieces)
    assert set(" ".join(pieces).split()) == set(text.split())
    assert set(pieces[0].split()) & set(pieces[1].split())


def test_same_text_under_different_headings_stays_distinct(data):
    path = write(data, "a.md", "# A\n\nSee below.\n\n# B\n\nSee below.")
    passages = split(parse(path), max_chars=500, overlap=50)
    assert len({p.hash for p in passages}) == 2
