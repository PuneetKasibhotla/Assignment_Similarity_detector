from io import BytesIO
import unittest
from zipfile import ZipFile

from pypdf import PdfWriter
from pathlib import Path

from detector import Document, analyze, evidence, template_phrases
from file_readers import read_submission

EXAMPLES = Path(__file__).resolve().parent / "examples"


class DetectorTests(unittest.TestCase):
    def test_demo_ranking(self):
        files = [read_submission(p.name, p.read_bytes()) for p in EXAMPLES.iterdir()]
        result = analyze(files)
        pairs = result["pairs"]
        self.assertEqual(len(result["documents"]), 4)
        self.assertEqual(len(result["skipped"]), 2)
        self.assertEqual([(p["left"], p["right"]) for p in pairs[:1]], [(0, 1)])
        self.assertEqual(pairs[0]["score"], 1)
        self.assertEqual(len({(p["left"], p["right"]) for p in pairs if p["left"] < p["right"]}), 6)
        self.assertEqual([p["score"] for p in pairs], sorted((p["score"] for p in pairs), reverse=True))

    def test_partial_copy_and_independent_answer(self):
        docs = [Document.parse(p.name, read_submission(p.name, p.read_bytes())["text"])
                for p in sorted(EXAMPLES.iterdir())]
        match = evidence(docs[0], docs[2])
        self.assertEqual(match["longest"], 20)
        for side in ("left", "right"):
            self.assertEqual([t for marked, t in match[side] if marked],
                             [docs[0].text.split("\n\n")[1].rstrip(".")])
        self.assertEqual(evidence(docs[0], docs[3])["longest"], 0)

    def test_pdf_extraction_failures_are_per_file(self):
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        blank = BytesIO()
        writer.write(blank)
        self.assertIn("OCR", read_submission("scan.PDF", blank.getvalue())["error"])
        writer.append(EXAMPLES / "02-field-notes-copy.pdf")
        mixed = BytesIO()
        writer.write(mixed)
        item = read_submission("partial.pdf", mixed.getvalue())
        self.assertIn("1 of 2 pages", analyze([item])["documents"][0]["note"])
        writer.encrypt("student")
        locked = BytesIO()
        writer.write(locked)
        self.assertIn("unlocked", read_submission("locked.pdf", locked.getvalue())["error"])
        for name in ["broken.pdf", "broken.docx"]:
            self.assertIn("error", read_submission(name, b"broken"))

    def test_word_runs_and_table_cells(self):
        file = BytesIO()
        body = """
        <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>
          <w:p><w:r><w:t>Class</w:t></w:r><w:r><w:t>room</w:t></w:r></w:p>
          <w:tbl><w:tr><w:tc><w:p><w:r><w:t>First cell</w:t></w:r></w:p></w:tc>
          <w:tc><w:p><w:r><w:t>Second cell</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
          <w:p><w:r><w:t>Summary</w:t></w:r></w:p></w:body></w:document>"""
        with ZipFile(file, "w") as archive:
            archive.writestr("word/document.xml", body)
        item = read_submission("table.DOCX", file.getvalue())
        self.assertEqual(item["text"], "Classroom\n\nFirst cell\n\nSecond cell\n\nSummary")

    def test_template_changes_ranking_and_eligibility(self):
        prompt = "Explain how different materials affect the speed of cooling."
        files = [
            dict(name="one.txt", text=prompt + " " + "copper " * 10),
            dict(name="two.txt", text=prompt.upper() + " " + "glass " * 10),
            dict(name="three.txt", text=prompt + " brief answer"),
        ]
        self.assertGreater(analyze(files)["pairs"][0]["score"], 0)
        batch = analyze(files, prompt)
        self.assertEqual([p["score"] for p in batch["pairs"]], [0])
        self.assertEqual([d["excluded"] for d in batch["documents"]], [9, 9])
        self.assertIn("2 words", batch["skipped"][0]["reason"])

    def test_matches_cannot_bridge_excluded_blocks(self):
        phrases = template_phrases("shared heading\n\nfinal instruction")
        text = "One two three SHARED,\nHEADING four five six. Final instruction."
        a = Document.parse("a", text, phrases)
        self.assertEqual(a.answer_count, 6)
        self.assertEqual(evidence(a, a)["longest"], 0)
        a = Document.parse("a", text + " One two three four five six.", phrases)
        match = evidence(a, a)
        self.assertEqual(match["longest"], 6)
        self.assertEqual([piece for flag, piece in match["left"] if flag], ["One two three four five six"])
        self.assertEqual("".join(piece for _, piece in match["left"]), a.text)

    def test_original_spelling_and_repeated_matches(self):
        a = Document.parse("a", "🪴 One, two THREE four five SIX.\nAside. One two three four five six!")
        b = Document.parse("b", "Intro: one two three four five six.")
        match = evidence(a, b)
        self.assertEqual(match["longest"], 6)
        self.assertEqual("".join(text for _, text in match["left"]), a.text)
        self.assertEqual(sum(mark for mark, _ in match["left"]), 2)
        self.assertEqual(evidence(a, Document.parse("", "one two three four five"))["longest"], 0)

    def test_skips_and_insufficient_batch(self):
        files = [dict(name="a.txt", text=" \n"), dict(name="b.txt", text="nine " * 9),
                 dict(name="c.txt", text="ten " * 10), dict(name="d.png", text="ten " * 20),
                 dict(name="bad.txt", error="Could not read as UTF-8 text")]
        result = analyze(files)
        self.assertEqual(len(result["documents"]), 1)
        self.assertEqual(len(result["skipped"]), 4)
        self.assertEqual(result["pairs"], [])
        self.assertEqual(analyze([])["pairs"], [])


if __name__ == "__main__":
    unittest.main()
