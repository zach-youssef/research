"""The restricted YAML subset used by note, topic and plan frontmatter.

See docs/knowledge-base.md, "Frontmatter": one `key: value` per line, no nesting, no
comments; double quotes are stripped (with `\\"` as a literal quote); `[a, b]` is a list
whose items may be double-quoted to hold a comma (a quote opens a quoted item only at the
item's start).
"""

import re

KEY_RE = re.compile(r"^([a-z0-9_]+):(.*)$")


class FrontmatterError(Exception):
    """A malformed frontmatter line; `line` is 1-based within the file."""

    def __init__(self, line, message):
        super().__init__(message)
        self.line = line
        self.message = message


def _unquote(text, line):
    """Strips the quotes of a double-quoted scalar and unescapes `\\"`."""
    inner = text[1:-1]
    out = []
    i = 0
    while i < len(inner):
        c = inner[i]
        if c == "\\" and i + 1 < len(inner) and inner[i + 1] == '"':
            out.append('"')
            i += 2
            continue
        if c == '"':
            raise FrontmatterError(line, 'unescaped " inside a quoted value: %s' % text)
        out.append(c)
        i += 1
    return "".join(out)


def _is_quoted(text):
    return len(text) >= 2 and text.startswith('"') and text.endswith('"') and not text.endswith('\\"')


def parse_value(text, line=0):
    """Parses one value (already trimmed) into a str or a list of str."""
    if text.startswith("[") and text.endswith("]"):
        return _parse_list(text[1:-1], line)
    if text.startswith('"'):
        if not _is_quoted(text):
            raise FrontmatterError(line, "unterminated quoted value: %s" % text)
        return _unquote(text, line)
    if text.startswith("["):
        raise FrontmatterError(line, "value starts with [ but is not a list; quote it: %s" % text)
    return text


def _parse_list(body, line):
    if body.strip() == "":
        return []
    items = []
    current = []
    in_quotes = False
    i = 0
    while i < len(body):
        c = body[i]
        if in_quotes:
            if c == "\\" and i + 1 < len(body) and body[i + 1] == '"':
                current.append('\\"')
                i += 2
                continue
            if c == '"':
                in_quotes = False
            current.append(c)
        elif c == '"' and "".join(current).strip() == "":
            # A quote opens a quoted item only at the item's start; elsewhere it is an
            # ordinary character (`Linxi "Jim" Fan`).
            in_quotes = True
            current.append(c)
        elif c == ",":
            items.append("".join(current))
            current = []
        else:
            current.append(c)
        i += 1
    if in_quotes:
        raise FrontmatterError(line, "unterminated quote in list")
    items.append("".join(current))
    out = []
    for raw in items:
        item = raw.strip()
        if item == "":
            raise FrontmatterError(line, "empty list item")
        if item.startswith('"'):
            if not _is_quoted(item):
                raise FrontmatterError(line, "malformed quoted list item: %s" % item)
            item = _unquote(item, line)
        out.append(item)
    return out


class Frontmatter:
    """Parsed frontmatter: `values` by key, `keys` in file order, `lines` (1-based) by key,
    and `end`, the 1-based line number of the closing `---`."""

    def __init__(self):
        self.values = {}
        self.keys = []
        self.lines = {}
        self.end = 0

    def get(self, key, default=None):
        return self.values.get(key, default)


def parse(lines):
    """Parses the frontmatter at the top of `lines` (a file's lines without newlines).

    Returns (Frontmatter, errors), errors as FrontmatterError; the Frontmatter holds every
    line that parsed. Raises FrontmatterError when there is no frontmatter block at all.
    """
    if not lines or lines[0] != "---":
        raise FrontmatterError(1, "file does not start with a --- frontmatter line")
    fm = Frontmatter()
    errors = []
    for i in range(1, len(lines)):
        text = lines[i]
        n = i + 1
        if text == "---":
            fm.end = n
            return fm, errors
        m = KEY_RE.match(text)
        if not m:
            errors.append(FrontmatterError(n, "not a `key: value` line: %r" % text))
            continue
        key = m.group(1)
        if key in fm.values:
            errors.append(FrontmatterError(n, "duplicate key %s" % key))
            continue
        try:
            value = parse_value(m.group(2).strip(), n)
        except FrontmatterError as e:
            errors.append(e)
            continue
        fm.values[key] = value
        fm.keys.append(key)
        fm.lines[key] = n
    raise FrontmatterError(1, "frontmatter is not closed by a --- line")
