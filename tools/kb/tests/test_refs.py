import unittest

from kb.refs import check_assumption_source, check_reference


class ReferenceTest(unittest.TestCase):
    def test_valid(self):
        for ref in ("Sec. 3, p. 3", "p. 16, p. 19", "Fig. 3a, Fig. 3b, p. 2", "Sec. 3, Sec. 4", "p. 7",
                    "pp. 6-7", "pp. 6–7", "Sec. 3.2.1", "Sec. VI-E", "Sec. III-C7", "Table III, p. 2",
                    "Table 1c, p. 4", "Fig. 9a, p. 1", "App. A.2, p. 9", "Sec. 5.1.3-5.1.4",
                    "Eq. 16-18, p. 3", "Alg. 1, p. 2", "Table 3-4, p. 5", "Fig. 3A, p. 7",
                    "Prop. 1, p. 4", "Thm. 3.3, Eq. 3.7, pp. 7-8", "Lemma 2, p. 3", "footnote 2, p. 7",
                    "Abstract, p. 1", "Abstract"):
            self.assertEqual(check_reference(ref), [], ref)

    def test_docs_rejections(self):
        # The right-hand column of docs/knowledge-base.md's reference examples, and more.
        for ref in ("Sec. 3; p. 3", "pp. 16, 19", "Figs. 3a-b, p. 1", "Fig. 3a-b, p. 1", "Secs. 3-4",
                    "Theorem 2, p. 1", "Prop 1, p. 1", "Lemma. 1, p. 1", "Sec. Related Work",
                    "Table. 1, p. 4", "Fig. 3", "Table 1", "pp. 7-7", "p. 0", "p. 5-6", "Sec. 3,, p. 1",
                    "App. A.2–A.3, p. 1", "Footnote 1, p. 2", "Fig. 6 caption, p. 5", "Fig. 3A-B, p. 7",
                    "Abstract 1, p. 1"):
            self.assertNotEqual(check_reference(ref), [], ref)

    def test_needs_page_or_section(self):
        self.assertIn("no page or section", check_reference("Table 1")[0])
        self.assertEqual(check_reference("Table 1, Sec. 2"), [])
        self.assertIn("no page or section", check_reference("Thm. 2, footnote 1")[0])

    def test_assumption_sources(self):
        self.assertEqual(check_assumption_source("reader's inference"), [])
        self.assertEqual(check_assumption_source("reader's inference, Alg. 1, p. 2"), [])
        self.assertNotEqual(check_assumption_source("reader's inference; App. E.3, p. 21"), [])
        self.assertNotEqual(check_assumption_source("reader's inference that it is simple"), [])


if __name__ == "__main__":
    unittest.main()
