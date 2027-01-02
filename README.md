**English** · [Tiếng Việt](README.vi.md)

# VNVR model library

[![Discord](https://img.shields.io/badge/Discord-Join%20us-5865F2?logo=discord&logoColor=white)](https://discord.gg/Akb7XrJgYg)

AI models people share for [VNVR](https://github.com/vnvr-app/vnvr-desktop). They show up in the app under **AI › Model library**.

Every model here was opened and run by the checks of this repository, and read by a maintainer. That says it works in VNVR and its licence allows use at work. It does not say how well it finds things: try it on one camera first.

## Share your model

You need an ONNX model of YOLOX, YOLOv5, YOLOv8 or YOLO11, and the right to share it.

1. Put the `.onnx` file at an https address that stays: a GitHub release or Hugging Face.
2. Fork this repository and add a folder `models/<id>/` with three files. Copy [`models/yolox-s-pets`](models/yolox-s-pets) to start.
3. Open a pull request. The checks download the model, compare its `sha256` and run it. What is wrong is written in the check's summary.
4. A maintainer reads it and merges. A few minutes later it is in the app.

| File | What it holds |
|---|---|
| `vnvr-model.json` | How VNVR runs the model ([all fields](https://github.com/vnvr-app/vnvr-desktop/blob/main/docs/reference/ai-detectors.md)). Here `source`, `sha256`, `license` and `classes` are required |
| `market.json` | `author`, `homepage`, `description` (`en`, and `vi` if you can), `url` of the `.onnx`, `minApp` (`0.8.0`), `trainingData` |
| `README.md` | What it is for, how it was trained, what it is weak at |

`shasum -a 256 model.onnx` prints the sha256 (Windows: `certutil -hashfile model.onnx SHA256`).

Check it on your computer first:

```bash
pip install -r tools/requirements.txt
python tools/market.py check --root . --only <id>
```

**A new version** is a pull request that changes the folder and raises `version`. VNVR shows an update to everyone who has the model; nobody is updated on their own.

## What is accepted

- Licences: Apache-2.0, MIT, BSD, ISC, MPL-2.0, CC0-1.0, CC-BY-4.0, Unlicense. VNVR is used at work, so no AGPL, GPL, non-commercial or research-only models. Models trained with Ultralytics' tools are usually AGPL-3.0.
- Up to 200 MB, one float32 input, standard ONNX operators, opset 22 or lower, weights inside the file.
- No models that recognise a particular person, or sort people by origin, religion, health or the like.
- No pictures in this repository.

By opening a pull request you confirm that you may share the model under its licence. Something wrong with a model? [Open an issue](https://github.com/vnvr-app/vnvr-market/issues/new).

## How it works

A merge copies the model file to this repository's release `models` and writes `index.json` on the branch `index`, which VNVR reads. The app downloads only from that release and compares the sha256, so a file cannot change after it was reviewed. Removing a folder removes the model from the library; computers that have it keep it.

The checks and tools are Apache-2.0. Each model has its own licence.
