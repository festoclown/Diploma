"""Build compact fixed-pool inputs for the statistical series.

The six original tasks use the frozen pools of review_analysis.py, never a
new clustering run. Eleven additional UCI tasks use the same pool protocol.
The output archive contains only derived arrays, so the statistical experiment
can run offline even without sentence-transformers.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_wine
from sklearn.preprocessing import StandardScaler

from clusterization.backend import Backend
from clusterization.light_series import DOMAINS, make_pool
from clusterization.sampling import reserve_test_split
from clusterization.storage import environment, file_hash

BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
# Source paths are the official repository downloads. The dataset page is used
# for attribution, including the original authors and license.
SOURCES = {
    "seeds": (236, BASE + "00236/seeds_dataset.txt"),
    "glass": (42, BASE + "glass/glass.data"),
    "ionosphere": (52, BASE + "ionosphere/ionosphere.data"),
    "yeast": (110, BASE + "yeast/yeast.data"),
    "pendigits": (81, BASE + "pendigits/pendigits.tra"),
    "letter": (59, BASE + "letter-recognition/letter-recognition.data"),
    "segmentation": (50, BASE + "image/segmentation.test"),
    "sms": (228, "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"),
    "sentiment": (331, "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"),
}


def raw_file(name, cache):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / name
    if not target.exists():
        with urlopen(SOURCES[name][1], timeout=60) as response:
            target.write_bytes(response.read())
    return target


def read_extra(name, cache):
    if name in {"iris", "wine"}:
        ds = (load_iris if name == "iris" else load_wine)()
        return ds.data, ds.target, {
            "page": f"https://archive.ics.uci.edu/dataset/{53 if name == 'iris' else 109}",
            "source": "scikit-learn bundled dataset", "raw_sha256": None}
    path = raw_file(name, cache)
    source = dict(page=f"https://archive.ics.uci.edu/dataset/{SOURCES[name][0]}",
                  source=SOURCES[name][1], raw_sha256=file_hash(path))
    if name in {"sms", "sentiment"}:
        with ZipFile(path) as archive:
            members = (["SMSSpamCollection"] if name == "sms" else
                       sorted(n for n in archive.namelist() if n.endswith("_labelled.txt") and not n.startswith("__MACOSX/")))
            pairs = []
            for member in members:
                raw = archive.read(member)
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    text = raw.decode("cp1252")
                for line in text.split("\n"):
                    if line.strip():
                        line = line.rstrip("\r")
                        pairs.append(line.split("\t", 1) if name == "sms" else line.rsplit("\t", 1))
        if name == "sms":
            y, x = zip(*pairs)
        else:
            x, y = zip(*pairs)
        assert set(y) == ({"ham", "spam"} if name == "sms" else {"0", "1"})
        assert len(y) in ({5574, 5572} if name == "sms" else {3000})
        return np.asarray(x), np.asarray(y), source
    sep = r"\s+" if name in {"seeds", "yeast"} else ","
    frame = pd.read_csv(path, sep=sep, header=None,
                        skiprows=5 if name == "segmentation" else 0)
    if name in {"glass", "yeast"}:
        frame = frame.iloc[:, 1:]  # discard record/name identifiers
    if name in {"letter", "segmentation"}:
        x, y = frame.iloc[:, 1:], frame.iloc[:, 0]
    else:
        x, y = frame.iloc[:, :-1], frame.iloc[:, -1]
    return x.to_numpy(dtype=np.float64), y.to_numpy(), source


def pack(archive, manifest, name, pool, y, groups, reserve, test, candidates, **meta):
    assert len(y) == pool.shape[1] == len(groups)
    assert not np.intersect1d(groups[reserve], groups[test]).size
    assert sorted(c["id"] for c in candidates) == [c["id"] for c in candidates]
    buffer = io.BytesIO()
    np.savez_compressed(buffer, pool=pool, y=y, groups=groups, reserve=reserve, test=test,
                        silhouette=np.array([c["silhouette"] for c in candidates]))
    payload = buffer.getvalue()
    archive.writestr(name + ".npz", payload)
    manifest[name] = dict(**meta, n=len(y), classes=int(len(np.unique(y))),
                          reserve=len(reserve), test=len(test),
                          candidates=candidates, sha256=hashlib.sha256(payload).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True, help="Frozen pools of the original six tasks")
    parser.add_argument("--model", type=Path, required=True, help="Local all-MiniLM-L6-v2 snapshot")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    backend = Backend("cpu")
    manifest = {}
    model = None
    extra = ["iris", "wine", "seeds", "glass", "ionosphere", "yeast",
             "pendigits", "letter", "segmentation", "sms", "sentiment"]
    names = list(DOMAINS) + extra
    with ZipFile(args.out, "w", ZIP_DEFLATED) as archive:
        for name in names:
            if name in DOMAINS:
                with np.load(args.original / (name + ".npz")) as f:
                    arrays = {key: f[key] for key in ("pool", "y", "groups", "reserve", "test")}
                cand = json.loads((args.original / (name + "-candidates.json")).read_text())
                domain = {"измерения": "tabular", "изображения": "visual", "тексты": "text"}[DOMAINS[name]]
                pack(archive, manifest, name, candidates=cand, cohort="original", domain=domain,
                     source="Original fixed pool from review_analysis.py", **arrays)
            else:
                x, y, source = read_extra(name, args.cache)
                domain = "text" if name in {"sms", "sentiment"} else (
                    "visual" if name in {"pendigits", "letter", "segmentation"} else "tabular")
                rng = np.random.default_rng(2026)
                # Uniform label-blind subsampling. Deduplication groups depend on
                # raw observations only; groups stay together in the split.
                ix = np.sort(rng.choice(len(y), min(600, len(y)), replace=False))
                x, y = x[ix], np.unique(y[ix], return_inverse=True)[1]
                if domain == "text":
                    _, groups = np.unique(np.array([" ".join(t.lower().split()) for t in x]),
                                          return_inverse=True)
                    if model is None:
                        from sentence_transformers import SentenceTransformer
                        model = SentenceTransformer(str(args.model), device="cpu",
                                                    local_files_only=True, trust_remote_code=False)
                        model.max_seq_length = 256
                        model.eval()
                    vectors = model.encode(x.tolist(), batch_size=64,
                                           normalize_embeddings=True, show_progress_bar=False)
                    x = backend.project(vectors, 50)
                else:
                    _, groups = np.unique(x, axis=0, return_inverse=True)
                    x = StandardScaler().fit_transform(x).astype(np.float32)
                pool, cand = make_pool(backend, x)
                reserve, test = reserve_test_split(groups, 31415)
                pack(archive, manifest, name, pool, y, groups, reserve, test, cand,
                     cohort="additional", domain=domain, dimension=x.shape[1], **source)
            print(name, manifest[name]["n"], manifest[name]["reserve"], flush=True)
        archive.writestr("manifest.json", json.dumps(
            dict(datasets=manifest, environment=environment(),
                 model_sha256=file_hash(args.model / "model.safetensors"),
                 subsample_seed=2026, split_seed=31415), ensure_ascii=False, indent=2))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
