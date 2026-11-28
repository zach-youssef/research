import unittest

from kb.frontmatter import FrontmatterError, parse, parse_value


class ParseValueTest(unittest.TestCase):
    def test_scalars(self):
        self.assertEqual(parse_value("plain text"), "plain text")
        self.assertEqual(parse_value(""), "")
        self.assertEqual(parse_value('"Jittered Grids: Fast"'), "Jittered Grids: Fast")
        self.assertEqual(parse_value('"say \\"hi\\""'), 'say "hi"')
        self.assertEqual(parse_value("example2000jittered#C1"), "example2000jittered#C1")

    def test_lists(self):
        self.assertEqual(parse_value("[]"), [])
        self.assertEqual(parse_value("[a, b ,c]"), ["a", "b", "c"])
        self.assertEqual(parse_value('[Ada Example, "Ben Sample, Jr."]'), ["Ada Example", "Ben Sample, Jr."])
        # A quote inside an unquoted item is an ordinary character.
        self.assertEqual(parse_value('[Linxi "Jim" Fan, B]'), ['Linxi "Jim" Fan', "B"])

    def test_rejections(self):
        for bad in ('"unterminated', "[not a list", '["open, b]', "[a, , b]", '"a"b"'):
            with self.assertRaises(FrontmatterError, msg=bad):
                parse_value(bad)


class ParseTest(unittest.TestCase):
    def test_block(self):
        fm, errors = parse(["---", "id: x", "tags: [a]", "doi:", "---", "body"])
        self.assertEqual(errors, [])
        self.assertEqual(fm.keys, ["id", "tags", "doi"])
        self.assertEqual(fm.values["doi"], "")
        self.assertEqual(fm.lines["tags"], 3)
        self.assertEqual(fm.end, 5)

    def test_bad_lines(self):
        fm, errors = parse(["---", "Key: x", "id: a", "id: b", "  indented: x", "---"])
        self.assertEqual(len(errors), 3)
        self.assertEqual(fm.values, {"id": "a"})

    def test_missing_block(self):
        with self.assertRaises(FrontmatterError):
            parse(["# no frontmatter"])
        with self.assertRaises(FrontmatterError):
            parse(["---", "id: x"])


if __name__ == "__main__":
    unittest.main()
