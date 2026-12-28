import argparse
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(__file__))
import market  # noqa: E402

try:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper
except ImportError:
    onnx = None


def model_bytes(shape=(1, 6, 21), dtype=None, domain="", opset=17, value=0.1, side=64):
    """A model that answers with a constant of the given shape."""
    dtype = dtype or TensorProto.FLOAT
    out = helper.make_tensor("c", dtype, shape, [value] * int(np.prod(shape)))
    nodes = [helper.make_node("ReduceSum", ["x"], ["s"], keepdims=0), helper.make_node("Mul", ["s", "zero"], ["z"]), helper.make_node("Add", ["c", "z"], ["y"])]
    zero = helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0])
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, side, side])], [helper.make_tensor_value_info("y", dtype, shape)], [out, zero])
    ops = [helper.make_opsetid("", opset)] + ([helper.make_opsetid(domain, 1)] if domain else [])
    return helper.make_model(g, opset_imports=ops, ir_version=8).SerializeToString()


@unittest.skipIf(onnx is None, "onnx is not installed")
class Market(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.bytes = model_bytes()
        self.manifest = {"schema": 1, "id": "cats", "name": "Cats", "version": "1.0.0", "license": "MIT", "source": "https://example.com/cats", "file": "cats.onnx",
                         "sha256": hashlib.sha256(self.bytes).hexdigest(), "format": "yolov8", "input": {"width": 64, "height": 64}, "labels": ["cat", "dog"], "classes": {"cat": "cat"}}
        self.market = {"author": "Someone", "homepage": "https://example.com", "description": {"en": "Finds cats in the garden."}, "url": "https://example.com/cats.onnx", "minApp": "0.8.0", "trainingData": "Own pictures"}
        self.readme = "Finds cats. " * 20

    def write(self, root=None):
        d = os.path.join(root or self.root, "models", "cats")
        os.makedirs(d, exist_ok=True)
        for n, v in (("vnvr-model.json", self.manifest), ("market.json", self.market)):
            with open(os.path.join(d, n), "w") as f:
                f.write(v if isinstance(v, str) else json.dumps(v))
        with open(os.path.join(d, "README.md"), "w") as f:
            f.write(self.readme)
        return d

    def check(self, base=None):
        def fake(url, dst):
            with open(dst, "wb") as f:
                f.write(self.bytes)
            return hashlib.sha256(self.bytes).hexdigest(), len(self.bytes)

        out = io.StringIO()
        with mock.patch.object(market, "download", fake), contextlib.redirect_stdout(out):
            code = market.check(argparse.Namespace(root=self.root, base=base, only=None, summary=None))
        return code, out.getvalue()

    def refused(self, why):
        code, out = self.check()
        self.assertEqual(code, 1, out)
        self.assertIn(why, out)

    def test_good(self):
        self.write()
        code, out = self.check()
        self.assertEqual(code, 0, out)

    def test_descriptions(self):
        cases = [
            ("manifest", "id", "dogs", "folder's name"), ("manifest", "license", "AGPL-3.0", "license must be"), ("manifest", "version", "1.0", "version must be"),
            ("manifest", "file", "../cats.onnx", "plain name"), ("manifest", "sha256", "abc", "64 lower-case"), ("manifest", "format", "ssd", "format must be"),
            ("manifest", "input", {"width": 65, "height": 64}, "divisible by 32"), ("manifest", "input", {"width": True, "height": 64}, "divisible by 32"),
            ("manifest", "labels", ["cat", "cat"], "twice"), ("manifest", "classes", {"bird": "bird"}, "not in labels"), ("manifest", "classes", {"cat": "Big Cat"}, "must be 1 to 32"),
            ("manifest", "threshold", 2, "threshold"), ("manifest", "name", 5, "name must be"), ("manifest", "extra", 1, "unknown field"),
            ("market", "url", "http://example.com/a.onnx", "https address"), ("market", "url", "https://u:p@example.com/a", "https address"),
            ("market", "description", {"vi": "Tìm mèo trong vườn nhà bạn."}, "needs en"), ("market", "description", {"en": "short"}, "20 to 300"), ("market", "minApp", "", "minApp"), ("market", "trainingData", "", "trainingData"),
        ]
        for where, key, value, why in cases:
            with self.subTest(key=key, value=value):
                kept = dict(getattr(self, where))
                getattr(self, where)[key] = value
                self.write()
                self.refused(why)
                setattr(self, where, kept)

    def test_broken_json(self):
        self.manifest = '{"schema":1,"schema":1}'
        self.write()
        self.refused("there twice")
        self.manifest = "{"
        self.write()
        self.refused("not valid JSON")

    def test_files(self):
        d = self.write()
        with open(os.path.join(d, "cats.onnx"), "wb") as f:
            f.write(b"x")
        self.refused("the model file stays at its own address")
        os.remove(os.path.join(d, "cats.onnx"))
        self.readme = "x"
        self.write()
        self.refused("README.md must say")

    def test_other_file_than_described(self):
        self.write()
        self.bytes = model_bytes(value=0.2)
        self.refused("sha256 is")

    def test_models(self):
        for name, b, why in (("not onnx", b"hello", "not a valid ONNX file"), ("labels", model_bytes(shape=(1, 9, 21)), "yolov8 with 2 labels"), ("flat", model_bytes(shape=(1, 6)), "the first output must be"),
                             ("side", model_bytes(side=96), "the input is"), ("nan", model_bytes(value=float("nan")), "not numbers"), ("operators", model_bytes(domain="com.example"), "only standard ONNX")):
            with self.subTest(name):
                self.bytes = b
                self.manifest["sha256"] = hashlib.sha256(b).hexdigest()
                self.write()
                self.refused(why)

    def test_change_needs_version(self):
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base)
        self.write(base)
        self.write()
        self.assertIn("not changed", self.check(base)[1])
        self.manifest["name"] = "Better cats"
        self.write()
        code, out = self.check(base)
        self.assertEqual(code, 1)
        self.assertIn("higher than 1.0.0", out)
        self.manifest["version"] = "1.0.1"
        self.write()
        self.assertEqual(self.check(base)[0], 0)

    def test_index(self):
        self.write()
        sizes = os.path.join(self.root, "sizes")
        os.mkdir(sizes)
        with open(os.path.join(sizes, "cats"), "w") as f:
            f.write("12\n")
        out = os.path.join(self.root, "index.json")
        with contextlib.redirect_stdout(io.StringIO()):
            market.index(argparse.Namespace(root=self.root, files="https://x/", sizes=sizes, out=out))
        with open(out) as f:
            e = json.load(f)["models"][0]
        self.assertEqual((e["file"], e["bytes"], e["manifest"]["id"]), ("https://x/cats-1.0.0.onnx", 12, "cats"))


if __name__ == "__main__":
    unittest.main()
