import base64
import datetime
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout

from pc import launch


class FakeRemote:
    """Records calls; scp snapshots what it would copy, since the temp dir is gone after."""

    def __init__(self, stdout="", ps_codes=(), launcher_code=0):
        self.calls = []
        self.copied = {}
        self.stdout = stdout
        self.ps_codes = list(ps_codes)  # return codes of the first ps calls, then 0
        self.launcher_code = launcher_code
        self.scp_from_fails = False

    def ps(self, script, check=True, capture=True):
        self.calls.append(("ps", script))
        code = self.ps_codes.pop(0) if self.ps_codes else 0
        return subprocess.CompletedProcess([], code, stdout=self.stdout)

    def launcher(self, *args, check=True, capture=True):
        self.calls.append(("launcher",) + args)
        return subprocess.CompletedProcess([], self.launcher_code, stdout=self.stdout)

    def scp_from(self, src, dest, recursive=False):
        self.calls.append(("scp_from", src, dest, recursive))
        if self.scp_from_fails:
            raise subprocess.CalledProcessError(1, ["scp"])

    def scp(self, src, dest, recursive=False):
        self.calls.append(("scp", os.path.basename(src), dest, recursive))
        if os.path.isdir(src):
            for name in os.listdir(src):
                with open(os.path.join(src, name), "rb") as f:
                    self.copied[name] = f.read()
        else:
            with open(src, "rb") as f:
                self.copied[os.path.basename(src)] = f.read()


class HelpersTest(unittest.TestCase):
    def test_encode_ps_is_utf16le_base64(self):
        self.assertEqual(base64.b64decode(launch.encode_ps("é 'x'")).decode("utf-16-le"), "é 'x'")

    def test_ps_quote_doubles_single_quotes(self):
        self.assertEqual(launch.ps_quote(r"D:\a'b"), r"'D:\a''b'")

    def test_job_id_sorts_by_submit_time(self):
        t = datetime.datetime(2026, 11, 30, 9, 5, 7, tzinfo=datetime.timezone.utc)
        self.assertEqual(launch.job_id("x", t), "20261130T090507Z-x")

    def test_remote_path(self):
        self.assertEqual(launch.remote_path(r"D:\research\launch\q"), "D:/research/launch/q")


class MakeJobTest(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(launch.make_job(["bash", "run.sh"]),
                         {"command": ["bash", "run.sh"], "resume": False})

    def test_resumable_with_cwd(self):
        job = launch.make_job(["a"], r"D:\x", ["a", "--resume"], 3)
        self.assertEqual(job, {"command": ["a"], "resume": True, "cwd": r"D:\x",
                               "resume_command": ["a", "--resume"], "max_resumes": 3})

    def test_errors(self):
        for args in ([[]], [["a"], None, ["r"], None], [["a"], None, None, 2],
                     [["a"], None, [], 2], [["a"], None, ["r"], 0]):
            with self.assertRaises(ValueError, msg=args):
                launch.make_job(*args)

    def test_split_resume(self):
        rest, resume = launch.split_resume(
            ["submit", "--resume-cmd", "bash", "--x", "--end-resume", "--name", "n"])
        self.assertEqual(rest, ["submit", "--name", "n"])
        self.assertEqual(resume, ["bash", "--x"])
        self.assertEqual(launch.split_resume(["status"]), (["status"], None))
        with self.assertRaises(SystemExit):
            launch.split_resume(["submit", "--resume-cmd", "bash"])


class CommandsTest(unittest.TestCase):
    def run_main(self, argv, remote):
        out = io.StringIO()
        with redirect_stdout(out):
            code = launch.main(argv, remote=remote)
        return code, out.getvalue()

    def test_submit_copies_to_incoming_then_moves_to_queue(self):
        r = FakeRemote()
        code, out = self.run_main(
            ["submit", "--name", "smoke", "--resume-cmd", "bash", "run.sh", "--resume",
             "--end-resume", "--max-resumes", "2", "--", "bash", "run.sh", "--steps", "5"], r)
        self.assertEqual(code, 0)
        jid = out.strip()
        self.assertRegex(jid, r"^\d{8}T\d{6}Z-smoke$")
        kind, script = r.calls[0]
        self.assertEqual(kind, "ps")
        self.assertIn("exit 3", script)
        self.assertIn("'%s'" % jid, script)
        self.assertEqual(r.calls[1], ("scp", jid, "D:/research/launch/incoming", True))
        kind, script = r.calls[2]
        self.assertEqual(kind, "ps")
        self.assertIn(r"'D:\research\launch\incoming\%s'" % jid, script)
        self.assertIn(r"'D:\research\launch\queue\%s'" % jid, script)
        self.assertEqual(json.loads(r.copied["job.json"]), {
            "command": ["bash", "run.sh", "--steps", "5"], "resume": True,
            "resume_command": ["bash", "run.sh", "--resume"], "max_resumes": 2})

    def test_submit_refuses_a_taken_id(self):
        r = FakeRemote(ps_codes=[3])
        with self.assertRaises(SystemExit) as cm:
            self.run_main(["submit", "--name", "smoke", "--", "x"], r)
        self.assertIn("exists", str(cm.exception))
        self.assertEqual([c[0] for c in r.calls], ["ps"])  # nothing copied

    def test_log_attempt(self):
        r = FakeRemote()
        launch.log(r, "20261130T090507Z-x", attempt=2)
        self.assertIn("$n = 2\n", r.calls[0][1])
        launch.log(r, "20261130T090507Z-x")
        self.assertIn("$n = $null\n", r.calls[1][1])
        with self.assertRaises(SystemExit):
            self.run_main(["log", "20261130T090507Z-x", "--attempt", "0"], FakeRemote())

    def test_submit_rejects_bad_name_and_lone_resume_flag(self):
        with self.assertRaises(SystemExit):
            self.run_main(["submit", "--name", "a b", "--", "x"], FakeRemote())
        with self.assertRaises(SystemExit):
            self.run_main(["submit", "--name", "a", "--max-resumes", "2", "--", "x"], FakeRemote())

    def test_install_writes_task_xml_as_utf16_with_bom(self):
        r = FakeRemote()
        self.assertEqual(self.run_main(["install"], r)[0], 0)
        xml = r.copied["task.xml"]
        self.assertTrue(xml.startswith(b"\xff\xfe"))
        text = xml.decode("utf-16")
        self.assertIn("launcher.ps1", text)
        self.assertIn("\r\n", text)
        self.assertIn("launcher.ps1", r.copied)

    def test_status_formats_jobs(self):
        data = {"launcher_running": True, "jobs": {
            "id": "20261130T090507Z-x", "folder": "done", "status": "failed", "attempts": 2,
            "resumes": 1, "exit_code": 3, "ended": "2026-11-30T09:06:00Z", "error": None}}
        r = FakeRemote(json.dumps(data))
        code, out = self.run_main(["status"], r)
        self.assertEqual(code, 0)
        self.assertEqual(r.calls, [("launcher", "-Status")])
        self.assertTrue(out.startswith("launcher: running\n"))
        self.assertRegex(out, r"20261130T090507Z-x +failed +attempts 2  resumes 1  exit 3  "
                              r"ended 2026-11-30T09:06:00Z")

    def test_log_rejects_bad_id(self):
        with self.assertRaises(SystemExit):
            launch.log(FakeRemote(), "x'; rm")

    def test_status_shows_pending_requests_and_cancelling(self):
        data = {"launcher_running": False, "requests": "20261201T000000000Z-1-cancel.json",
                "jobs": [{"id": "a", "status": "running", "cancel_requested": "2026-12-01T00:00:00Z"}]}
        code, out = self.run_main(["status"], FakeRemote(json.dumps(data)))
        self.assertTrue(out.startswith("launcher: idle  (1 request pending)\n"), out)
        self.assertRegex(out, r"a +running +cancelling")

    def test_submit_output(self):
        r = FakeRemote()
        self.run_main(["submit", "--name", "a", "--cwd", r"D:\x", "--output", r"D:\x\out", "--", "x"], r)
        self.assertEqual(json.loads(r.copied["job.json"])["output"], r"D:\x\out")

    def test_log_takes_long_ids(self):
        r = FakeRemote()
        launch.log(r, "20261130T090507Z-" + "n" * 64 + "-dup1")
        self.assertEqual(len(r.calls), 1)

    # -- cancel and prune: launcher.ps1 request modes -------------------------------------------

    def test_cancel_runs_the_request_mode(self):
        jid = "20261130T090507Z-x"
        r = FakeRemote(json.dumps({"request": "req.json", "folder": "running"}))
        code, out = self.run_main(["cancel", jid], r)
        self.assertEqual(code, 0)
        self.assertEqual(r.calls, [("launcher", "-Cancel", jid)])
        self.assertIn("req.json", out)

    def test_cancel_rejects_bad_id_and_passes_launcher_errors(self):
        r = FakeRemote()
        with self.assertRaises(SystemExit):
            self.run_main(["cancel", "x y"], r)
        self.assertEqual(r.calls, [])
        with self.assertRaises(SystemExit) as cm:
            self.run_main(["cancel", "x"], FakeRemote(launcher_code=2))
        self.assertEqual(cm.exception.code, 2)

    def test_prune(self):
        data = {"request": None, "dry_run": True,
                "candidates": {"id": "20261101T000000Z-a", "ended": "2026-11-01T00:01:00Z"}}
        r = FakeRemote(json.dumps(data))
        code, out = self.run_main(["prune", "--older-than", "7", "--dry-run"], r)
        self.assertEqual(code, 0)
        self.assertEqual(r.calls, [("launcher", "-Prune", "7", "-DryRun")])
        self.assertIn("would prune 1 job", out)
        self.assertRegex(out, r"20261101T000000Z-a +ended 2026-11-01T00:01:00Z")
        r = FakeRemote(json.dumps({"request": "req.json", "dry_run": False, "candidates": []}))
        code, out = self.run_main(["prune", "--older-than", "30"], r)
        self.assertEqual(r.calls, [("launcher", "-Prune", "30")])
        self.assertIn("pruning (request req.json) 0 jobs", out)

    def test_prune_needs_a_day(self):
        for argv in (["prune", "--older-than", "0"], ["prune"]):
            r = FakeRemote()
            with self.assertRaises(SystemExit, msg=argv):
                self.run_main(argv, r)
            self.assertEqual(r.calls, [])

    # -- fetch ------------------------------------------------------------------------------------

    def fetch(self, where, *flags, ps_codes=()):
        self.dest = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dest)
        r = FakeRemote(json.dumps(where), ps_codes=ps_codes)
        code, out = self.run_main(["fetch", "20261130T090507Z-x", "--dest", self.dest] + list(flags), r)
        return r, code, out

    def test_fetch_done_job_and_its_output(self):
        r, code, out = self.fetch({"folder": "done", "status": "succeeded", "cwd": r"D:\run",
                                   "output": r"D:\run\out"})
        self.assertEqual(code, 0)
        target = os.path.join(self.dest, "20261130T090507Z-x")
        self.assertEqual(r.calls[1:], [
            ("scp_from", "D:/research/launch/done/20261130T090507Z-x", target, True),
            ("scp_from", "D:/run/out", os.path.join(target, "output"), True)])
        self.assertEqual(out.strip(), target)
        self.assertIn("'20261130T090507Z-x'", r.calls[0][1])

    def test_fetch_output_defaults_to_cwd_and_logs_only_skips_it(self):
        r, _, _ = self.fetch({"folder": "done", "status": "failed", "cwd": r"D:\run"})
        self.assertEqual(r.calls[2][1], "D:/run")
        r, _, _ = self.fetch({"folder": "done", "status": "failed", "cwd": r"D:\run"}, "--logs-only")
        self.assertEqual([c[0] for c in r.calls], ["ps", "scp_from"])
        r, _, _ = self.fetch({"folder": "done", "status": "failed"})  # no cwd: the job folder only
        self.assertEqual([c[0] for c in r.calls], ["ps", "scp_from"])

    def test_fetch_refuses_running_unless_partial(self):
        with self.assertRaises(SystemExit) as cm:
            self.fetch({"folder": "running", "status": "running"})
        self.assertIn("--partial", str(cm.exception))
        r, code, _ = self.fetch({"folder": "running", "status": "running"}, "--partial")
        self.assertEqual(r.calls[1][1], "D:/research/launch/running/20261130T090507Z-x")
        with self.assertRaises(SystemExit):
            self.fetch({"folder": "queue", "status": "queued"}, "--partial")

    def test_fetch_missing_job_or_existing_target(self):
        with self.assertRaises(SystemExit) as cm:
            self.fetch({}, ps_codes=[2])
        self.assertIn("no job", str(cm.exception))
        dest = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, dest)
        os.mkdir(os.path.join(dest, "20261130T090507Z-x"))
        r = FakeRemote()
        with self.assertRaises(SystemExit):
            self.run_main(["fetch", "20261130T090507Z-x", "--dest", dest], r)
        self.assertEqual(r.calls, [])

    def test_fetch_reports_a_failed_copy(self):
        dest = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, dest)
        r = FakeRemote(json.dumps({"folder": "done", "status": "succeeded"}))
        r.scp_from_fails = True
        with self.assertRaises(SystemExit) as cm:
            self.run_main(["fetch", "20261130T090507Z-x", "--dest", dest], r)
        self.assertIn("may be incomplete", str(cm.exception))

    def test_ids_with_a_trailing_newline_are_refused(self):
        r = FakeRemote()
        with self.assertRaises(SystemExit):
            self.run_main(["cancel", "20261130T090507Z-x\n"], r)
        self.assertEqual(r.calls, [])

    def test_setup_prints_the_schtasks_line(self):
        code, out = self.run_main(["setup"], FakeRemote())
        self.assertEqual(code, 0)
        self.assertIn(r'schtasks /Create /TN "research-launcher" /XML D:\research\launch\task.xml '
                      r"/RU TheaterPC\claude /RP *", out)


if __name__ == "__main__":
    unittest.main()
