"""Loading the whole repository (notes, topics, primers, experiments) and the git helpers."""

import json
import os
import subprocess

from .model import EXPERIMENT_ID_RE, Note, Plan, Primer, Topic

PAPERS_DIR = os.path.join("kb", "papers")
TOPICS_DIR = os.path.join("kb", "topics")
INDEX_PATH = os.path.join("kb", "INDEX.md")
AREAS_DIR = os.path.join("kb", "areas")
PRIMERS_DIR = os.path.join("kb", "primers")
EXPERIMENTS_DIR = "experiments"
TEMPLATES_DIR = "templates"
REFERENCE_CSV = os.path.join("experiments", "_reference", "published-atari.csv")


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class Experiment:
    """experiments/<id>/: its plan (or None when plan.md is missing) and results.json, parsed
    (`results` is None when absent; `results_error` holds a JSON parse error)."""

    def __init__(self, root, dir_id):
        self.id = dir_id
        self.dir = os.path.join(EXPERIMENTS_DIR, dir_id)
        self.plan = None
        self.results = None
        self.results_error = None
        self.has_results = False
        plan_path = os.path.join(root, self.dir, "plan.md")
        if os.path.isfile(plan_path):
            self.plan = Plan(os.path.join(self.dir, "plan.md"), read_text(plan_path), dir_id)
        results_path = os.path.join(root, self.dir, "results.json")
        if os.path.isfile(results_path):
            self.has_results = True
            try:
                self.results = json.loads(read_text(results_path))
            except ValueError as e:
                self.results_error = str(e)

    @property
    def results_path(self):
        return os.path.join(self.dir, "results.json")

    @property
    def status(self):
        return self.plan.status if self.plan is not None else None


class Repo:
    """Everything `kb.py` reads, loaded once."""

    def __init__(self, root):
        self.root = root
        self.notes = {}  # file id -> Note, examples included
        self.topics = {}
        self.primers = {}  # file id (an area slug, when valid) -> Primer
        self.experiments = {}
        self.experiment_dirs_bad = []  # directory names that aren't experiment ids
        self._load_notes()
        self._load_topics()
        self._load_primers()
        self._load_experiments()

    def abspath(self, rel):
        return os.path.join(self.root, rel)

    def _md_files(self, rel_dir):
        d = self.abspath(rel_dir)
        if not os.path.isdir(d):
            return []
        return sorted(f for f in os.listdir(d) if f.endswith(".md"))

    def _load_notes(self):
        for f in self._md_files(PAPERS_DIR):
            rel = os.path.join(PAPERS_DIR, f)
            self.notes[f[:-3]] = Note(rel, read_text(self.abspath(rel)), f[:-3])

    def _load_topics(self):
        for f in self._md_files(TOPICS_DIR):
            rel = os.path.join(TOPICS_DIR, f)
            self.topics[f[:-3]] = Topic(rel, read_text(self.abspath(rel)), f[:-3])

    def _load_primers(self):
        for f in self._md_files(PRIMERS_DIR):
            rel = os.path.join(PRIMERS_DIR, f)
            self.primers[f[:-3]] = Primer(rel, read_text(self.abspath(rel)), f[:-3])

    def _load_experiments(self):
        d = self.abspath(EXPERIMENTS_DIR)
        if not os.path.isdir(d):
            return
        for name in sorted(os.listdir(d)):
            if name.startswith("_") or name.startswith("."):
                continue
            if not os.path.isdir(os.path.join(d, name)):
                continue
            if not EXPERIMENT_ID_RE.match(name):
                self.experiment_dirs_bad.append(name)
                continue
            self.experiments[name] = Experiment(self.root, name)

    def papers(self):
        """The real paper notes (no `_` examples), sorted by id."""
        return [self.notes[k] for k in sorted(self.notes) if not self.notes[k].is_example]

    def note(self, paper_id):
        n = self.notes.get(paper_id)
        if n is None or n.is_example:
            return None
        return n


def git(root, *args, check=True, input_text=None):
    """Runs git in `root` and returns stdout (str); raises GitError when check fails."""
    proc = subprocess.run(
        ("git",) + args, cwd=root, input=input_text, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, encoding="utf-8")
    if check and proc.returncode != 0:
        raise GitError("git %s: %s" % (" ".join(args), proc.stderr.strip()))
    return proc.stdout


class GitError(Exception):
    pass


def rev_parse(root, spec):
    """`git rev-parse <spec>`, or None when it doesn't resolve."""
    proc = subprocess.run(
        ("git", "rev-parse", "--verify", "--quiet", spec), cwd=root, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, encoding="utf-8")
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def object_type(root, oid):
    """`git cat-file -t <oid>` (commit, tree, blob, tag), or None when the object isn't there."""
    proc = subprocess.run(("git", "cat-file", "-t", oid), cwd=root, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, encoding="utf-8")
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def merge_base(root, a, b):
    """`git merge-base a b`, or None (no common ancestor, or no HEAD)."""
    proc = subprocess.run(("git", "merge-base", a, b), cwd=root, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, encoding="utf-8")
    return proc.stdout.strip() if proc.returncode == 0 else None


def files_at(root, ref, rel_dir):
    """{path: text} of the .md files directly under `rel_dir` at `ref`."""
    listing = git(root, "ls-tree", "--name-only", "%s:%s" % (ref, rel_dir), check=False)
    names = [n for n in listing.split("\n") if n.endswith(".md")]
    if not names:
        return {}
    paths = ["%s/%s" % (rel_dir.replace(os.sep, "/"), n) for n in names]
    proc = subprocess.run(
        ("git", "cat-file", "--batch"), cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        input="".join("%s:%s\n" % (ref, p) for p in paths).encode("utf-8"))
    if proc.returncode != 0:
        raise GitError("git cat-file --batch: %s" % proc.stderr.decode("utf-8", "replace").strip())
    result = {}
    pos = 0
    data = proc.stdout
    for p in paths:
        nl = data.index(b"\n", pos)
        header = data[pos:nl].decode("utf-8").split()
        pos = nl + 1
        if len(header) < 3 or header[1] != "blob":
            continue
        size = int(header[2])
        result[p] = data[pos:pos + size].decode("utf-8")
        pos += size + 1
    return result
