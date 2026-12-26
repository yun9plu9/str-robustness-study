import os
import sys
import time
import string
from pathlib import Path

import torch

from pipeline_core import ROOT, ALPHABET

WEIGHTS = {
    "crnn": "hub/checkpoints/crnn-679d0e31.pt",
    "trba": "hub/checkpoints/trba-cfaed284.pt",
    "abinet": "hub/checkpoints/abinet-1d1e373e.pt",
    "parseq": "hub/checkpoints/parseq-bb5792a6.pt",
    "svtrv2-s": "svtrv2-s/best.pth",
}

MODELS = tuple(WEIGHTS)

def checkpoint_path(name):
    path = ROOT / "models" / "weights" / WEIGHTS[name]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path

def verify_alphabet(chars):
    normalized = {c.lower() for c in chars}
    if not ALPHABET <= normalized:
        raise ValueError(
            f"Missing characters: {ALPHABET - normalized}"
        )

class STRHubAdapter:
    def __init__(self, name):
        repo = ROOT / "models" / "parseq"
        sys.path.insert(0, str(repo))

        from strhub.models.utils import create_model
        from strhub.data.module import SceneTextDataModule

        self.model = create_model(name, pretrained=False)

        state = torch.load(
            checkpoint_path(name),
            map_location="cpu"
        )

        target = (
            self.model.model
            if name == "parseq"
            else self.model
        )

        target.load_state_dict(state, strict=True)
        self.model.eval().to("cuda")

        verify_alphabet(self.model.hparams.charset_train)

        self.transform = SceneTextDataModule.get_transform(
            self.model.hparams.img_size
        )

    @torch.inference_mode()
    def predict(self, images):
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        batch = torch.stack([
            self.transform(im) for im in images
        ]).to("cuda")

        torch.cuda.synchronize()
        t1 = time.perf_counter()

        probs = self.model(batch).softmax(-1)

        torch.cuda.synchronize()
        t2 = time.perf_counter()

        labels, _ = self.model.tokenizer.decode(probs)

        torch.cuda.synchronize()
        t3 = time.perf_counter()

        return list(labels), {
            "preprocess_s": t1 - t0,
            "inference_s": t2 - t1,
            "decode_s": t3 - t2,
            "total_s": t3 - t0,
        }

class SVTRAdapter:
    def __init__(self):
        import yaml

        repo = ROOT / "models" / "OpenOCR"
        sys.path.insert(0, str(repo))
        os.chdir(repo)

        from tools.infer_rec import OpenRecognizer

        path = ROOT / "models/weights/svtrv2-s/config.yml"

        with path.open(encoding="utf-8-sig") as f:
            cfg = yaml.safe_load(f)

        cfg["Global"].update({
            "device": "gpu",
            "use_amp": False,
            "distributed": False,
            "pretrained_model": str(
                checkpoint_path("svtrv2-s")
            ),
            "checkpoints": None,
        })

        cfg["Architecture"]["Decoder"]["infer_gtc"] = False
        cfg["PostProcess"]["name"] = "CTCLabelDecode"

        dictionary = (
            repo / cfg["Global"]["character_dict_path"]
        ).resolve()

        chars = dictionary.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        verify_alphabet(chars)

        cfg["Global"]["character_dict_path"] = str(dictionary)
        cfg["PostProcess"]["character_dict_path"] = str(dictionary)

        self.recognizer = OpenRecognizer(
            config=cfg,
            backend="torch",
            use_gpu="true"
        )

    @torch.inference_mode()
    def predict(self, images):
        # Keep individual image geometry unchanged.
        # Batch size 1 is the initial reference protocol.
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        results = self.recognizer(
            img_numpy_list=images,
            batch_num=1
        )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        return [r["text"] for r in results], {
            "inference_s": sum(
                float(r["elapse"]) for r in results
            ),
            "total_s": elapsed,
        }

def load_adapter(name):
    if name not in MODELS:
        raise ValueError(name)

    if name == "svtrv2-s":
        return SVTRAdapter()

    return STRHubAdapter(name)
