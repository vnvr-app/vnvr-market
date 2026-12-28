#!/usr/bin/env python3
"""Checks the models of the VNVR market and writes its index.

  market.py check --root DIR [--base DIR] [--only id,id] [--summary FILE]
  market.py index --root DIR --files URL --out index.json

check reads models/<id>/ under --root, downloads each model, compares its
sha256, and runs it once on ONNX Runtime. With --base (the market before the
change) only models that changed are run, and a change needs a higher version.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request

LICENSES = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MPL-2.0", "CC0-1.0", "CC-BY-4.0", "Unlicense"}
FORMATS = {"yolox", "yolov5", "yolov8"}
FILES = {"vnvr-model.json", "market.json", "README.md"}
MODEL_KEYS = {"schema", "id", "name", "version", "license", "source", "file", "sha256", "format", "input", "labels", "classes", "threshold"}
INPUT_KEYS = {"width", "height", "color", "scale", "letterbox", "pad"}
MARKET_KEYS = {"author", "homepage", "description", "url", "minApp", "trainingData"}
MAX_BYTES = 200 << 20
MAX_OPSET = 22  # ONNX Runtime 1.22, which VNVR uses
ID = re.compile(r"[a-z0-9-]{1,40}")
CLASS = re.compile(r"[a-z0-9_-]{1,32}")
SEMVER = re.compile(r"(\d{1,5})\.(\d{1,5})\.(\d{1,5})")
SHA = re.compile(r"[0-9a-f]{64}")


class Bad(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Bad(why)


def text(v, least, most):
    return isinstance(v, str) and least <= len(v.strip()) <= most and all(c.isprintable() for c in v)


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def https(v):
    if not text(v, 9, 500) or " " in v:
        return False
    try:
        u = urllib.parse.urlsplit(v)
        return u.scheme == "https" and bool(u.hostname) and u.username is None
    except ValueError:
        return False


def version(v):
    m = SEMVER.fullmatch(v) if isinstance(v, str) else None
    return tuple(int(x) for x in m.groups()) if m else None


def once(pairs):
    out = {}
    for k, v in pairs:
        need(k not in out, f"key {k!r} is there twice")
        out[k] = v
    return out


def read_json(path):
    need(os.path.isfile(path), f"{os.path.basename(path)} is missing")
    need(os.path.getsize(path) <= 64 << 10, f"{os.path.basename(path)} is larger than 64 KB")
    try:
        with open(path, encoding="utf-8") as f:
            v = json.load(f, object_pairs_hook=once)
    except (ValueError, UnicodeDecodeError) as e:
        raise Bad(f"{os.path.basename(path)} is not valid JSON: {e}")
    need(isinstance(v, dict), f"{os.path.basename(path)} must be an object")
    return v


def only_keys(d, keys, where):
    extra = sorted(set(d) - keys)
    need(not extra, f"{where}: unknown field {', '.join(extra)}")


def read_model(root, mid):
    """The two descriptions of a model, checked."""
    d = os.path.join(root, "models", mid)
    need(ID.fullmatch(mid) and not mid.startswith("builtin"), "the folder's name must be 1 to 40 of a-z, 0-9 and -, and not start with builtin")
    need(not os.path.islink(d) and os.path.isdir(d), "must be a folder")
    for n in os.listdir(d):
        need(n in FILES and os.path.isfile(os.path.join(d, n)) and not os.path.islink(os.path.join(d, n)),
             f"{n}: only {', '.join(sorted(FILES))} belong here (the model file stays at its own address)")
    need(os.path.isfile(os.path.join(d, "README.md")) and os.path.getsize(os.path.join(d, "README.md")) >= 100,
         "README.md must say what the model is for, how it was trained and what it is weak at")
    m, k = read_json(os.path.join(d, "vnvr-model.json")), read_json(os.path.join(d, "market.json"))

    only_keys(m, MODEL_KEYS, "vnvr-model.json")
    need(m.get("schema") == 1, "schema must be 1")
    need(m.get("id") == mid, "id must be the folder's name")
    need(text(m.get("name"), 2, 60) and len(m["name"].encode()) <= 64, "name must be 2 to 60 characters")
    need(version(m.get("version")), "version must be like 1.0.0")
    need(m.get("license") in LICENSES, f"license must be one of {', '.join(sorted(LICENSES))}")
    need(https(m.get("source")), "source must be the https address of the model's home")
    need(isinstance(m.get("file"), str) and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,80}\.onnx", m["file"]) and ".." not in m["file"], "file must be a plain name that ends in .onnx")
    need(isinstance(m.get("sha256"), str) and SHA.fullmatch(m["sha256"]), "sha256 must be the 64 lower-case hex digits of the model file")
    need(m.get("format") in FORMATS, "format must be yolox, yolov5 or yolov8")
    i = m.get("input")
    need(isinstance(i, dict), "input is required")
    only_keys(i, INPUT_KEYS, "input")
    for s in ("width", "height"):
        need(type(i.get(s)) is int and 32 <= i[s] <= 1280 and i[s] % 32 == 0, f"input.{s} must be 32 to 1280 and divisible by 32")
    need(i.get("color", "rgb") in ("rgb", "bgr"), "input.color must be rgb or bgr")
    need(type(i.get("scale", 255)) is int and i.get("scale", 255) in (1, 255), "input.scale must be 1 or 255")
    need(i.get("letterbox", "center") in ("center", "topleft"), "input.letterbox must be center or topleft")
    need(type(i.get("pad", 114)) is int and 0 <= i.get("pad", 114) <= 255, "input.pad must be 0 to 255")
    ls = m.get("labels")
    need(isinstance(ls, list) and 1 <= len(ls) <= 1000 and all(text(x, 1, 64) and len(x.encode()) <= 64 for x in ls), "labels must list 1 to 1000 names of up to 64 characters")
    need(len(set(ls)) == len(ls), "labels: a name is there twice")
    cs = m.get("classes")
    need(isinstance(cs, dict) and 1 <= len(cs) <= 256, "classes must say which labels VNVR reports, and as what")
    for a, b in cs.items():
        need(a in ls, f"classes: {a!r} is not in labels")
        need(isinstance(b, str) and CLASS.fullmatch(b), f"classes: {b!r} must be 1 to 32 of a-z, 0-9, - and _")
    if "threshold" in m:
        need(number(m["threshold"]) and 0.05 <= m["threshold"] <= 0.95, "threshold must be 0.05 to 0.95")

    only_keys(k, MARKET_KEYS, "market.json")
    need(text(k.get("author"), 2, 60), "author must be 2 to 60 characters")
    need(https(k.get("homepage")), "homepage must be an https address")
    need(https(k.get("url")), "url must be the https address the model file is downloaded from")
    ds = k.get("description")
    need(isinstance(ds, dict) and "en" in ds and set(ds) <= {"en", "vi"}, "description needs en, and vi if you can")
    for lang, t in ds.items():
        need(text(t, 20, 300), f"description.{lang} must be 20 to 300 characters on one line")
    need(text(k.get("trainingData"), 5, 500), "trainingData must say what data the model was trained on")
    need(version(k.get("minApp")), "minApp must be the oldest VNVR version it works with, like 0.8.0")
    return m, k


def download(url, dst):
    class Https(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            need(newurl.startswith("https://"), "url leads to an address without https")
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    h, n, end = hashlib.sha256(), 0, time.monotonic() + 600
    try:
        q = urllib.request.Request(url, headers={"User-Agent": "vnvr-market"})
        with urllib.request.build_opener(Https).open(q, timeout=60) as r, open(dst, "wb") as f:
            while b := r.read(1 << 20):
                n += len(b)
                need(n <= MAX_BYTES, "the model file is larger than 200 MB")
                need(time.monotonic() < end, "the download takes longer than 10 minutes")
                h.update(b)
                f.write(b)
    except OSError as e:
        raise Bad(f"the model could not be downloaded: {e}")
    return h.hexdigest(), n


def run_model(path, m):
    """Opens the model as VNVR does and runs it on a grey picture."""
    import numpy as np
    import onnx
    import onnxruntime as ort

    try:
        g = onnx.load(path, load_external_data=False)
        for t in g.graph.initializer:
            need(t.data_location != onnx.TensorProto.EXTERNAL, "the weights must be inside the .onnx file")
        onnx.checker.check_model(g)
    except Bad:
        raise
    except Exception as e:
        raise Bad(f"not a valid ONNX file: {str(e)[:200]}")
    for o in g.opset_import:
        need(o.domain in ("", "ai.onnx"), f"uses operators of {o.domain!r}: only standard ONNX operators work everywhere")
        need(o.version <= MAX_OPSET, f"opset {o.version} is too new: export with opset {MAX_OPSET} or lower")
    try:
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    except Exception as e:
        raise Bad(f"ONNX Runtime could not open it: {str(e)[:200]}")
    ins = s.get_inputs()
    need(len(ins) == 1 and ins[0].type == "tensor(float)", "must have one input, float32")
    w, h = m["input"]["width"], m["input"]["height"]
    want = [1, 3, h, w]
    shape = ins[0].shape
    need(len(shape) == 4 and all(not isinstance(a, int) or a == b for a, b in zip(shape, want)), f"the input is {shape}, vnvr-model.json says {want}")
    x = np.full(want, 114 / m["input"].get("scale", 255), dtype=np.float32)
    try:
        s.run(None, {ins[0].name: x})
        t0 = time.perf_counter()
        out = s.run(None, {ins[0].name: x})[0]
        ms = (time.perf_counter() - t0) * 1000
    except Exception as e:
        raise Bad(f"did not run: {str(e)[:200]}")
    c = len(m["labels"])
    need(getattr(out, "ndim", 0) == 3 and out.shape[0] == 1 and out.dtype == np.float32, f"the first output must be [1, …, …] float32, not {getattr(out, 'shape', '?')}")
    if m["format"] == "yolox":
        need(out.shape[1:] == (sum((w // k) * (h // k) for k in (8, 16, 32)), 5 + c), f"yolox with {c} labels: the output is {list(out.shape)}")
    elif m["format"] == "yolov5":
        need(out.shape[2] == 5 + c, f"yolov5 with {c} labels: the output must be [1, N, {5 + c}], not {list(out.shape)}")
    else:
        need(out.shape[1] == 4 + c, f"yolov8 with {c} labels: the output must be [1, {4 + c}, N], not {list(out.shape)}")
    need(bool(np.isfinite(out).all()), "the output holds values that are not numbers")
    return ms


def model_ids(root):
    d = os.path.join(root, "models")
    return sorted(n for n in os.listdir(d) if n != ".gitkeep") if os.path.isdir(d) else []


def changed(root, base, mid):
    """What the version covers, against the market before the change."""
    def pick(r):
        m, k = (read_json(os.path.join(r, "models", mid, f)) for f in ("vnvr-model.json", "market.json"))
        return m, k["url"]
    if not base or not os.path.isdir(os.path.join(base, "models", mid)):
        return True, None
    new, old = pick(root), pick(base)
    return new != old, old[0].get("version")


def check(a):
    ids, rows, failed = model_ids(a.root), [], False
    chosen = set(a.only.split(",")) if a.only else None
    for mid in ids:
        if chosen is not None and mid not in chosen:
            continue
        note = ""
        try:
            m, k = read_model(a.root, mid)
            run, old = changed(a.root, a.base, mid)
            if run:
                if old is not None:
                    need(version(m["version"]) > (version(old) or (0, 0, 0)), f"the model changed: version must be higher than {old}")
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, "model.onnx")
                    sha, n = download(k["url"], path)
                    need(sha == m["sha256"], f"sha256 is {sha}, vnvr-model.json says {m['sha256']}")
                    ms = run_model(path, m)
                note = f"{m['name']} {m['version']}, {m['license']}, {n / 1e6:.1f} MB, {ms:.0f} ms on this CPU; finds {', '.join(sorted(set(m['classes'].values())))}"
            else:
                note = "not changed"
            mark = "✅"
        except Bad as e:
            failed, mark, note = True, "❌", str(e)
        except KeyError as e:
            failed, mark, note = True, "❌", f"field {e} is missing"
        print(f"{mark} {mid}: {note}")
        rows.append(f"| {mark} | `{mid[:60]}` | {note.replace('|', '/').replace(chr(10), ' ')} |")
    if a.summary:
        with open(a.summary, "a", encoding="utf-8") as f:
            f.write("\n".join(["| | Model | Result |", "|---|---|---|", *rows, ""]) + "\n")
    return 1 if failed else 0


def index(a):
    out = []
    for mid in model_ids(a.root):
        m, k = read_model(a.root, mid)
        with open(os.path.join(a.sizes, mid)) as f:
            size = int(f.read())
        out.append({"manifest": m, "file": f"{a.files}{mid}-{m['version']}.onnx", "bytes": size, "author": k["author"], "homepage": k["homepage"], "description": k["description"], "minApp": k["minApp"]})
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"schema": 1, "models": out}, f, ensure_ascii=False, indent=1)
    print(f"{len(out)} models")
    return 0


def fetch(a):
    """Downloads one checked model, for the market's own release."""
    m, k = read_model(a.root, a.id)
    sha, n = download(k["url"], a.out)
    need(sha == m["sha256"], "sha256 does not match")
    run_model(a.out, m)
    print(n)
    return 0


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("check")
    c.add_argument("--root", required=True)
    c.add_argument("--base")
    c.add_argument("--only")
    c.add_argument("--summary")
    c.set_defaults(f=check)
    c = s.add_parser("index")
    for n in ("--root", "--files", "--sizes", "--out"):
        c.add_argument(n, required=True)
    c.set_defaults(f=index)
    c = s.add_parser("fetch")
    for n in ("--root", "--id", "--out"):
        c.add_argument(n, required=True)
    c.set_defaults(f=fetch)
    a = p.parse_args()
    try:
        return a.f(a)
    except Bad as e:
        print(f"❌ {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
