"""
nb_common.py â€” shared helpers for the new-dataset Kaggle notebooks.

Extraction is done with the *official* STALL code (OmerBenHayun/STALL @ audited SHA): video_index.build_video_csv
(8 fps, seeded 1/2 s windows) -> dataset_utils.prefill_emb_cache(compact=True) with the STALL class
(DINOv3 ViT-L/16 L24 CLS, 224x224, ImageNet norm, fp32). The cache layout is
    <emb_dir>/real/<source>/<stem>_<d>s.pt      and      <emb_dir>/annotated/<generator>/<stem>_<d>s.pt
which is exactly what run_simple_nb_eval.py --pt-root reads.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

STALL_REPO = "https://github.com/OmerBenHayun/STALL.git"
STALL_SHA = "f6dbb617a08d522f42ac02341028da8c58e669d1"
DINO_REPO = "https://github.com/facebookresearch/dinov3.git"
DINO_SHA = "6876159a11b4df116f30f667f8c9888617df0751"
DINO_WEIGHT_NAME = "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
PARAMS_SHA16 = "beede546ca438524"   # stall_params_vatex_dino_v3.npz used for every local result

WORK = Path("/kaggle/working")
NB_SRC = WORK / "nb_src"


def _pick_tmp() -> Path:
    for c in (os.environ.get("STALL_TMP"), "/kaggle/temp", "/tmp"):
        if not c:
            continue
        try:
            p = Path(c) / "stall_nb"
            p.mkdir(parents=True, exist_ok=True)
            return p
        except OSError:
            pass
    raise RuntimeError("no writable temp dir")


TMP = _pick_tmp()


def sh(cmd, check=True, **kw):
    print("$", cmd if isinstance(cmd, str) else " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=check, **kw)


def disk_report():
    for p in (WORK, TMP):
        u = shutil.disk_usage(p)
        print(f"  disk {str(p):28s} free {u.free / 1e9:6.1f} GB / total {u.total / 1e9:6.1f} GB")


def sha16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def find_in_input(name: str, max_depth: int = 6) -> Optional[Path]:
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    base = len(root.parts)
    for d, dirs, files in os.walk(root, followlinks=True):
        if len(Path(d).parts) - base >= max_depth:
            dirs[:] = []
        if name in files:
            return Path(d) / name
    return None


def hf_token() -> Optional[str]:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


# ----------------------------------------------------------------------------- setup

def ensure_tools():
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        sh("apt-get -qq update && apt-get -qq install -y ffmpeg > /dev/null")
    sh([sys.executable, "-m", "pip", "install", "-q", "remotezip", "huggingface_hub>=0.23", "modelscope"], check=False)


def setup_stall() -> Dict[str, Path]:
    """Clone official STALL + dinov3 at audited SHAs, link the DINOv3 checkpoint from /kaggle/input."""
    repos = TMP / "repos"
    repos.mkdir(parents=True, exist_ok=True)
    stall_root, dino_root = repos / "STALL", repos / "STALL" / "dinov3"
    if not (stall_root / ".git").exists():
        sh(["git", "clone", "-q", STALL_REPO, str(stall_root)])
    if not (dino_root / ".git").exists():
        sh(["git", "clone", "-q", DINO_REPO, str(dino_root)])
    for repo, sha in ((stall_root, STALL_SHA), (dino_root, DINO_SHA)):
        cur = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if cur != sha:
            sh(["git", "-C", str(repo), "fetch", "-q", "origin", sha])
            sh(["git", "-C", str(repo), "checkout", "-q", "--detach", sha])

    w_src = find_in_input(DINO_WEIGHT_NAME)
    if w_src is None:
        raise FileNotFoundError(f"Add the Kaggle dataset that contains {DINO_WEIGHT_NAME} as an Input.")
    w_dst = dino_root / "weights" / DINO_WEIGHT_NAME
    w_dst.parent.mkdir(parents=True, exist_ok=True)
    if w_dst.is_symlink() or w_dst.exists():
        w_dst.unlink()
    w_dst.symlink_to(w_src)
    w_hash = sha16(w_src)
    print(f"[weights] {w_src} sha256[:16]={w_hash}")
    assert w_hash.startswith("8aa4cbdd"), "DINOv3 checkpoint hash does not match the file name (8aa4cbddâ€¦)"

    params = stall_root / "precomputed" / "stall_params_vatex_dino_v3.npz"
    p_hash = sha16(params)
    print(f"[params]  {params} sha256[:16]={p_hash}")
    assert p_hash == PARAMS_SHA16, "VATEX params differ from the ones used for the local results"
    src = str(stall_root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return {"stall_root": stall_root, "dino_root": dino_root, "weights": w_dst, "params": params}


_MODEL = None


def stall_model(env):
    global _MODEL
    if _MODEL is None:
        import torch
        from stall import STALL
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cpu":
            print("!! No GPU â€” extraction will be very slow. Enable GPU (T4/P100) in Settings > Accelerator.")
        _MODEL = STALL(device=dev, data_dict=dict(np.load(env["params"])),
                       dino_repo=str(env["dino_root"]), dino_weights=str(env["weights"]))
    return _MODEL


# ----------------------------------------------------------------------------- download helpers

def hf_file(repo: str, filename: str, dest: Path, token: Optional[str] = None) -> Path:
    from huggingface_hub import hf_hub_download
    dest.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", local_dir=str(dest), token=token))


def hf_list(repo: str, prefix: str = "", token: Optional[str] = None) -> List[str]:
    from huggingface_hub import HfApi
    return [f for f in HfApi().list_repo_files(repo, repo_type="dataset", token=token) if f.startswith(prefix)]


def hf_url(repo: str, filename: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}"


def remote_zip_names(url: str, token: Optional[str] = None) -> List[str]:
    from remotezip import RemoteZip
    kw = {"headers": {"Authorization": f"Bearer {token}"}} if token else {}
    with RemoteZip(url, **kw) as z:
        return [i.filename for i in z.infolist() if not i.is_dir()]


def remote_zip_extract(url: str, members: List[str], out_dir: Path, workers: int = 8,
                       token: Optional[str] = None, retries: int = 4) -> int:
    """Download only the listed members of a remote zip (HTTP range requests). Flat output by basename."""
    from remotezip import RemoteZip
    kw = {"headers": {"Authorization": f"Bearer {token}"}} if token else {}
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [m for m in members if not (out_dir / Path(m).name).exists()]

    def job(chunk):
        ok = 0
        for attempt in range(retries):
            left = [m for m in chunk if not (out_dir / Path(m).name).exists()]
            if not left:
                break
            try:
                with RemoteZip(url, **kw) as z:
                    for m in left:
                        tmp = out_dir / (Path(m).name + ".part")
                        with z.open(m) as s, open(tmp, "wb") as d:
                            shutil.copyfileobj(s, d, 1 << 20)
                        tmp.rename(out_dir / Path(m).name)
                        ok += 1
            except Exception as e:  # network hiccup: reopen and continue
                print(f"   retry {attempt + 1}/{retries} for {url.rsplit('/', 1)[-1]}: {type(e).__name__}: {e}", flush=True)
                time.sleep(5 * (attempt + 1))
        return ok

    chunks = [todo[i::workers] for i in range(workers)] if todo else []
    with ThreadPoolExecutor(max(1, len(chunks))) as ex:
        n = sum(ex.map(job, chunks))
    print(f"  {url.rsplit('/', 1)[-1]}: {n} new files -> {out_dir}  ({len(members) - len(todo)} already there)", flush=True)
    return n


# ----------------------------------------------------------------------------- index + extract

def index_and_extract(env, video_root: Path, emb_dir: Path, durations=(2,), only_models: Optional[Dict[int, Iterable[str]]] = None,
                      tag: str = "set", batch_size: int = 64, workers: int = 8, video_batch: int = 8) -> Path:
    """video_root/{real,fake}/<source>/*.mp4  ->  emb_dir/{real,annotated}/<source>/*_<d>s.pt (official STALL pipeline).

    only_models: optional {duration: set_of_source_models} to restrict which sources get which window length
                 (real sources are always kept).
    """
    import pandas as pd
    from video_index import build_video_csv
    from dataset_utils import prefill_emb_cache

    csv = TMP / f"index_{tag}.csv"
    real_dir, fake_dir = video_root / "real", video_root / "fake"
    build_video_csv(output_csv=str(csv),
                    real_dir=str(real_dir) if real_dir.exists() else None,
                    fake_dir=str(fake_dir) if fake_dir.exists() else None,
                    n_workers=16)
    df = pd.read_csv(csv)
    model = stall_model(env)
    for d in durations:
        sel = df
        if only_models and d in only_models:
            keep = set(only_models[d])
            sel = df[(df["subset"] == "real") | df["source_model"].isin(keep)]
        sel = sel[sel[f"{d}_sec_idxs"].notna()]
        sub_csv = TMP / f"index_{tag}_{d}s.csv"
        sel.to_csv(sub_csv, index=False)
        t, n = time.time(), 0
        print(f"[extract {tag} {d}s] {len(sel)} videos", flush=True)
        for _ in prefill_emb_cache(str(sub_csv), str(emb_dir / f"{d}s"), model, batch_size=batch_size,
                                   duration_sec=d, compact=True, num_workers=workers, video_batch=video_batch):
            n += 1
            if n % 500 == 0:
                print(f"   {n}/{len(sel)}  {n / (time.time() - t):.1f} videos/s", flush=True)
        print(f"[extract {tag} {d}s] done: {n} new in {(time.time() - t) / 60:.1f} min", flush=True)
    return csv


def pack_embeddings(emb_root: Path, out_npz: Path):
    """All .pt caches under emb_root/{real,annotated}/<src>/ -> one float16 npz (X, src, is_real, stem)."""
    import torch
    if not emb_root.exists():
        print(f"  (no embeddings at {emb_root})"); return
    X, src, real, stem = [], [], [], []
    for top in sorted(p for p in emb_root.iterdir() if p.is_dir()):
        for s in sorted(p for p in top.iterdir() if p.is_dir()):
            for f in sorted(s.glob("*.pt")):
                X.append(torch.load(f, map_location="cpu").float().numpy().astype(np.float16))
                src.append(s.name); real.append(top.name == "real"); stem.append(f.stem)
    if not X:
        print(f"  (nothing to pack in {emb_root})"); return
    np.savez_compressed(out_npz, X=np.stack(X), src=np.array(src), is_real=np.array(real), stem=np.array(stem))
    print(f"  packed {len(X)} clips -> {out_npz} ({out_npz.stat().st_size / 1e6:.0f} MB)")


def score(env, specs: Dict[str, Path], out_dir: Path, use_ref: bool = True, n_boot: int = 1000):
    """Run run_simple_nb_eval.py on emb dirs (NAME -> dir with real/ and annotated/)."""
    cmd = [sys.executable, str(NB_SRC / "stall_pnb_research" / "scripts" / "run_simple_nb_eval.py"),
           "--params", str(env["params"]), "--out", str(out_dir), "--n-boot", str(n_boot)]
    for name, d in specs.items():
        if Path(d).exists() and any(Path(d).iterdir()):
            cmd += ["--pt-root", f"{name}={d}"]
    ref = find_in_input("ref_reals_2s.npz") if use_ref else None
    if ref is not None:
        cmd += ["--npz", f"REF={ref}"]
    else:
        print("  (ref_reals_2s.npz not attached: Gate-2 only among this notebook's real sources)")
    sh(cmd)


def show_results(out_dir: Path, methods=("B0", "Step1_wN", "HardNB_0.99", "SPE_0.99", "SPErel_0.99")):
    import pandas as pd
    pd.set_option("display.width", 200)
    for name in ("macro.csv", "bootstrap.csv", "real_shift.csv"):
        p = out_dir / name
        if p.exists():
            df = pd.read_csv(p)
            if "method" in df.columns and name == "macro.csv":
                df = df[df["method"].isin(methods)]
            print(f"\n== {name}\n", df.round(4).to_string(index=False))


def bundle(out_dir: Path, extra: Iterable[Path] = ()) -> Path:
    z = WORK / f"{out_dir.name}.zip"
    with __import__("zipfile").ZipFile(z, "w", __import__("zipfile").ZIP_DEFLATED) as zf:
        for p in list(out_dir.rglob("*")) + [Path(e) for e in extra]:
            if p.is_file():
                zf.write(p, p.relative_to(WORK) if WORK in p.parents else p.name)
    print(f"[bundle] {z} ({z.stat().st_size / 1e6:.0f} MB) â€” download this file from the Output panel")
    return z


def rm(path: Path):
    shutil.rmtree(path, ignore_errors=True)
