"""The local labeller (plan.md, "The user's labelling"): a standard-library HTTP server on
127.0.0.1 that renders frames from the shards in memory. Work in progress is saved per frame
under runs/<experiment>/labelling/; --export writes src/labels/labels.json and
src/labels/roles_<game>.json."""

import json
import os
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import roles as rolesmod  # noqa: E402
import view  # noqa: E402
from labels import GALLERY_SOURCES, LABELS_VERSION, ROLES, dump_json, frame_key, load_json, validate_frame_label, validate_roles  # noqa: E402
from pngio import encode_png  # noqa: E402
from shard_io import FLAG_VISIBLE, Shard  # noqa: E402

PORT = 8765


class Store:
    """Shards, frames.json and the work directory, behind one lock."""

    def __init__(self, shard_dir, frames_json, work_dir, check_hashes=True):
        self.lock = threading.Lock()
        self.fj = load_json(frames_json)
        self.work = work_dir
        os.makedirs(os.path.join(work_dir, "frames"), exist_ok=True)
        self.shards = {}
        self.sha = {}
        from shard_io import sha256_file

        for info in self.fj["shards"]:
            p = os.path.join(shard_dir, info["file"])
            if check_hashes and info["sha256"] is not None:
                h = sha256_file(p)
                if h != info["sha256"]:
                    raise SystemExit("shard %s: sha256 %s differs from frames.json's %s" % (p, h, info["sha256"]))
            self.shards[info["source_id"]] = Shard(p)
            self.sha[info["source_id"]] = info["sha256"]
        self.info = {i["source_id"]: i for i in self.fj["shards"]}
        self.screen = tuple(next(iter(self.shards.values())).screen)
        self._tables = {}

    # frames ---------------------------------------------------------------
    def item(self, n):
        return self.fj["order"][n]

    def work_path(self, n):
        it = self.item(n)
        tag = "repeat-" if it["repeat"] else ("practice-" if it["practice"] else "")
        return os.path.join(self.work, "frames", "%03d-%s%s.json" % (n, tag, frame_key(it["capture"], it["list_index"]).replace("/", "_")))

    def saved(self, n):
        p = self.work_path(n)
        return load_json(p) if os.path.exists(p) else None

    def visible(self, n):
        it = self.item(n)
        recs = self.shards[it["capture"]].sprites(int(it["list_index"]))
        ids = np.nonzero((recs["flags"] & FLAG_VISIBLE) != 0)[0]
        return recs, ids

    def frame_png(self, n, prev, mode):
        it = self.item(n)
        img = self.shards[it["capture"]].frame_of_list(int(it["list_index"]) - prev)
        if img is None:
            img = np.zeros((self.screen[1], self.screen[0], 3), np.uint8)
        return encode_png(view.rotate_image(img, mode), level=1)

    # gallery --------------------------------------------------------------
    def games(self):
        return sorted({i["game"] for i in self.fj["shards"]})

    def gallery_shard(self, game):
        for i in self.fj["shards"]:
            if i["game"] == game and i["capture"] == "random-play":
                return self.shards[i["source_id"]], i
        raise KeyError(game)

    def table(self, game):
        if game not in self._tables:
            sh, _ = self.gallery_shard(game)
            self._tables[game] = rolesmod.pair_table(sh)
        return self._tables[game]

    def gallery_path(self, game):
        return os.path.join(self.work, "gallery_%s.json" % game)

    def gallery_state(self, game):
        p = self.gallery_path(game)
        return load_json(p) if os.path.exists(p) else {}

    def frame_labels(self):
        out = []
        for n in range(len(self.fj["order"])):
            s = self.saved(n)
            if s is not None:
                out.append(s)
        return out

    def game_frames(self, game, skip=None):
        """The game's saved frame labels, without the blind repeats (and without order position skip)."""
        out = []
        for k in range(len(self.fj["order"])):
            if k == skip:
                continue
            f = self.saved(k)
            if f is not None and self.info[f["capture"]]["game"] == game and not f.get("repeat"):
                out.append(f)
        return out

    def prefill(self, game):
        return rolesmod.prefill_from_frames(self.game_frames(game), self.shards)

    def suggestions(self, n, recs, ids):
        """Suggested roles for frame n's visible sprites from the user's other labels of the same
        game; none on the blind repeats, which measure relabel consistency."""
        it = self.item(n)
        if it["repeat"]:
            return {}
        game = self.info[it["capture"]]["game"]
        gal = {tuple(int(v) for v in k.split(",")): e["role"] for k, e in self.gallery_state(game).items()}
        sug = rolesmod.sprite_suggestions(self.game_frames(game, skip=n), self.shards, gal)
        out = {}
        for i in ids.tolist():
            r = sug.get((int(recs[i]["code"]), int(recs[i]["palette"])))
            if r is not None:
                out[i] = r
        return out

    def crop_png(self, game, code, pal, k, context):
        sh, _ = self.gallery_shard(game)
        row = next(r for r in self.table(game)["rows"] if r["code"] == code and r["palette"] == pal)
        li, ri = row["examples"][k]
        rec = sh.sprites(li)[ri]
        img = sh.frame_of_list(li)
        w, h = self.screen
        x0, y0 = int(rec["x"]), int(rec["y"])
        x1, y1 = x0 + int(rec["width"]), y0 + int(rec["height"])
        if context:
            img = img.copy()
            _outline(img, max(x0 - 1, 0), max(y0 - 1, 0), min(x1, w - 1), min(y1, h - 1), (255, 0, 255))
            return encode_png(view.rotate_image(img, "up"), level=1)
        pad = 8
        cx0, cy0, cx1, cy1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, w), min(y1 + pad, h)
        if cx1 <= cx0 or cy1 <= cy0:
            crop = np.zeros((8, 8, 3), np.uint8)
        else:
            crop = img[cy0:cy1, cx0:cx1].copy()
            _outline(crop, max(x0 - cx0 - 1, 0), max(y0 - cy0 - 1, 0), min(x1 - cx0, crop.shape[1] - 1), min(y1 - cy0, crop.shape[0] - 1), (255, 0, 255))
        return encode_png(view.rotate_image(crop, "up"), level=1)


def _outline(img, x0, y0, x1, y1, color):
    if x1 < x0 or y1 < y0:
        return
    img[y0, x0:x1 + 1] = color
    img[y1, x0:x1 + 1] = color
    img[y0:y1 + 1, x0] = color
    img[y0:y1 + 1, x1] = color


def label_from_post(store, n, body):
    """Builds the stored frame label from the page's post; drawn boxes arrive in native corners
    (the page's conversion) and in display corners with the mode, and must agree."""
    it = store.item(n)
    recs, ids = store.visible(n)
    drawn = []
    for d in body.get("drawn", []):
        nb = tuple(int(v) for v in d["native"])
        chk = view.box_to_native(tuple(d["display"]), d["mode"], store.screen)
        if tuple(chk) != nb:
            raise ValueError("drawn box conversion mismatch: page %r, server %r" % (nb, chk))
        drawn.append({"box": [nb[0], nb[1], nb[2] - nb[0], nb[3] - nb[1]], "role": d["role"]})
    fl = {
        "capture": it["capture"],
        "shard_sha256": store.sha[it["capture"]],
        "list_index": int(it["list_index"]),
        "repeat": bool(it["repeat"]),
        "practice": bool(it["practice"]),
        "seconds": round(float(body.get("seconds", 0.0)), 1),
        "suggestions": "off" if it["repeat"] else body.get("suggestions", "before"),
        "sprites": [],
        "objects": [{"id": int(o["id"]), "role": o["role"]} for o in body["objects"]],
        "drawn": drawn,
    }
    for s in body["sprites"]:
        e = {"i": int(s["i"]), "object": None if s.get("object") is None else int(s["object"]), "hidden": bool(s.get("hidden"))}
        if not e["hidden"]:
            e["role_source"] = s.get("role_source", "user")
        elif s.get("forced"):
            e["forced"] = True
        if s.get("suggested") is not None:
            e["suggested"] = s["suggested"]
        fl["sprites"].append(e)
    validate_frame_label(fl, ids.tolist())
    return fl


def with_suggestion_fields(fl):
    """A frame saved before role suggestions existed, with their fields filled in (the saved file
    is left as it is): suggestions "before", every sprite in an object role_source "user"."""
    fl = json.loads(json.dumps(fl))
    fl.setdefault("suggestions", "off" if fl.get("repeat") else "before")
    for s in fl["sprites"]:
        if not s.get("hidden"):
            s.setdefault("role_source", "user")
    return fl


def export(store, labels_dir, min_coverage=0.9):
    frames = []
    missing = []
    for n in range(len(store.fj["order"])):
        s = store.saved(n)
        if s is None:
            missing.append(n)
        else:
            frames.append(with_suggestion_fields(s))
    if missing:
        raise SystemExit("export: %d frames not labelled yet (order positions %s)" % (len(missing), missing[:10]))
    dump_json({"version": LABELS_VERSION, "frames": frames}, os.path.join(labels_dir, "labels.json"))
    for g in store.games():
        state = store.gallery_state(g)
        if not state:
            print("roles_%s.json: not written (no gallery entries saved)" % g)
            continue
        sh, info = store.gallery_shard(g)
        r = rolesmod.roles_file(g, sh, info["sha256"], store.table(g), state)
        validate_roles(r)
        dump_json(r, os.path.join(labels_dir, "roles_%s.json" % g))
        print("roles_%s.json: %d entries, coverage %.3f%s" % (g, len(r["entries"]), r["coverage"],
              "" if r["coverage"] >= min_coverage else " (below %.2f)" % min_coverage))
    print("labels.json: %d frames" % len(frames))


def make_handler(store):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            parts = [p for p in u.path.split("/") if p]
            try:
                with store.lock:
                    if not parts or parts == ["index.html"]:
                        return self._send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
                    if parts == ["gallery"]:
                        return self._send(200, open(os.path.join(HERE, "gallery.html"), "rb").read(), "text/html; charset=utf-8")
                    if parts == ["api", "state"]:
                        order = []
                        for n, it in enumerate(store.fj["order"]):
                            order.append({"n": n, "practice": it["practice"], "done": os.path.exists(store.work_path(n))})
                        modes = {}
                        for m in view.MODES:
                            aff, size = view.affine(m, store.screen)
                            modes[m] = {"affine": aff, "size": size}
                        return self._json({"order": order, "roles": ROLES, "modes": modes, "games": store.games()})
                    if parts[:2] == ["api", "frame"]:
                        n = int(parts[2])
                        return self._send(200, store.frame_png(n, int(q.get("prev", 0)), q.get("rot", "up")), "image/png")
                    if parts[:2] == ["api", "sprites"]:
                        n = int(parts[2])
                        recs, ids = store.visible(n)
                        sp = []
                        for i in ids.tolist():
                            r = recs[i]
                            sp.append({"i": i, "box": [int(r["x"]), int(r["y"]), int(r["x"]) + int(r["width"]), int(r["y"]) + int(r["height"])],
                                       "code": int(r["code"]), "palette": int(r["palette"])})
                        sug = store.suggestions(n, recs, ids)
                        return self._json({"sprites": sp, "saved": store.saved(n), "suggest": {str(i): r for i, r in sug.items()}})
                    if parts[:2] == ["api", "gallery"]:
                        g = parts[2]
                        t = store.table(g)
                        pre = store.prefill(g)
                        st = store.gallery_state(g)
                        known = dict(pre)
                        known.update({tuple(int(v) for v in k.split(",")): e["role"] for k, e in st.items()})
                        nb = rolesmod.neighbour_suggestions([(r["code"], r["palette"]) for r in t["rows"]], known,
                                                            rolesmod.group_spans(store.game_frames(g), store.shards))
                        rows = []
                        for r in t["rows"]:
                            k = "%d,%d" % (r["code"], r["palette"])
                            s = nb.get((r["code"], r["palette"]))
                            rows.append({"key": k, "code": r["code"], "palette": r["palette"], "instances": r["instances"],
                                         "n_examples": len(r["examples"]), "prefill": pre.get((r["code"], r["palette"])),
                                         "suggest": None if s is None else {"role": s[0], "why": s[1]},
                                         "label": st.get(k)})
                        return self._json({"rows": rows, "total": t["total"], "roles": ROLES})
                    if parts[:2] == ["api", "crop"] or parts[:2] == ["api", "context"]:
                        g, code, pal, k = parts[2], int(parts[3]), int(parts[4]), int(parts[5].split(".")[0])
                        return self._send(200, store.crop_png(g, code, pal, k, parts[1] == "context"), "image/png")
                self._send(404, b"not found", "text/plain")
            except Exception as e:  # report to the page
                self._json({"error": repr(e)}, 500)

        def do_POST(self):
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            try:
                with store.lock:
                    if parts[:2] == ["api", "save"]:
                        n = int(parts[2])
                        fl = label_from_post(store, n, body)
                        dump_json(fl, store.work_path(n))
                        return self._json({"ok": True})
                    if parts[:2] == ["api", "gallery"]:
                        g = parts[2]
                        st = {}
                        for k, e in body["state"].items():
                            if e["role"] not in ROLES or e["source"] not in GALLERY_SOURCES:
                                raise ValueError("bad gallery entry")
                            st[k] = {"role": e["role"], "source": e["source"]}
                        dump_json(st, store.gallery_path(g))
                        return self._json({"ok": True})
                self._send(404, b"not found", "text/plain")
            except Exception as e:
                self._json({"error": repr(e)}, 400)

    return H


def main(argv):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--roles", action="store_true", help="open the role gallery")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--port", type=int, default=PORT)
    a = ap.parse_args(argv)
    store = Store(a.shard_dir, a.frames, a.work)
    if a.export:
        export(store, a.labels_dir)
        return
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(store))
    url = "http://127.0.0.1:%d/%s" % (a.port, "gallery" if a.roles else "")
    print("labeller at %s (Ctrl-C to stop; work is saved as you go)" % url, flush=True)
    if not a.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main(sys.argv[1:])
