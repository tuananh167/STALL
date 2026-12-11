"""
Build the Kaggle notebooks that extract DINOv3 (official STALL pipeline) on the new datasets and score them
with the simplified normal-bundle methods.

    python stall_pnb_research/kaggle/build_nb_newdata.py

Writes stall_pnb_research/kaggle/NB_K*.ipynb. Each notebook is self-contained: the three source files
(nb_common.py, simple_nb.py, run_simple_nb_eval.py) are embedded byte-exact (base64) and their SHA-256 is
checked when the notebook runs, so Kaggle numbers come from exactly the code that produced the local results.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PNB = HERE.parent
SOURCES = {
    "nb_common.py": HERE / "nb_common.py",
    "stall_pnb_research/src/simple_nb.py": PNB / "src" / "simple_nb.py",
    "stall_pnb_research/scripts/run_simple_nb_eval.py": PNB / "scripts" / "run_simple_nb_eval.py",
}


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def write_sources_cell(strict: bool) -> dict:
    payload = {rel: base64.b64encode(p.read_bytes()).decode() for rel, p in SOURCES.items()}
    expected = {rel: sha16(p) for rel, p in SOURCES.items()}
    return code(f'''
# Cell 1 — write the locked source files (byte-exact) and verify their SHA-256
import base64, hashlib, sys
from pathlib import Path
NB_SRC = Path("/kaggle/working/nb_src")
PAYLOAD = {json.dumps(payload)}
EXPECTED = {json.dumps(expected, indent=1)}
for rel, b64 in PAYLOAD.items():
    p = NB_SRC / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(base64.b64decode(b64))
    h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    print(f"{{rel:55s}} sha256[:16]={{h}}  {{'OK' if h == EXPECTED[rel] else 'MISMATCH'}}")
    {"assert h == EXPECTED[rel], 'LOCKED CODE CHANGED — Tier 3 must run the locked version'" if strict else "pass"}
sys.path.insert(0, str(NB_SRC))
''')


SETUP = code('''
# Cell 2 — tools, official STALL + DINOv3 at audited SHAs, checkpoint + params integrity
import importlib, nb_common
importlib.reload(nb_common)
from nb_common import *
import torch
print("PyTorch", torch.__version__, "| CUDA", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
ensure_tools()
env = setup_stall()
disk_report()
''')


def header(title, tier, purpose, inputs, runtime, outputs):
    return md(f"""
# {title}

**Tier:** {tier}

**Mục đích:** {purpose}

**Trước khi chạy (Kaggle → Settings):**
- Accelerator: **GPU T4 ×1** (hoặc P100). Internet: **ON**.
- Add Input (bắt buộc): Kaggle dataset chứa `dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth` (cùng checkpoint đã dùng cho STALL).
- Add Input (khuyên dùng): dataset chứa `ref_reals_2s.npz` (MSVD + DiDeMo + Panda70M) để Gate 2 so với cùng mốc real như local.
{inputs}

**Trích xuất:** đúng pipeline STALL chính thức (`video_index.py` → `dataset_utils.prefill_emb_cache(compact=True)`, DINOv3 ViT-L/16 L24 CLS, 8 fps, cửa sổ seed 42, fp32). Code STALL được clone ở SHA `f6dbb617…` (đã đối chiếu trùng khớp với repo local), params VATEX phải có SHA-256 `beede546ca438524`, checkpoint phải có SHA-256 bắt đầu bằng `8aa4cbdd`.

**Thời gian ước lượng:** {runtime} *(chưa đo trên Kaggle)*. Có thể chạy lại khi phiên bị ngắt: video đã tải và embedding đã trích xuất đều được bỏ qua.

**Kết quả mang về:** {outputs}
""")


FOOTER_NOTE = md("""
### Gửi lại kết quả
Tải file `.zip` ở cuối (Output panel → Download). Trong đó có `per_generator.csv`, `macro.csv`, `bootstrap.csv`, `real_shift.csv`, `run_info.json` và embedding đã đóng gói (`*_emb_2s.npz`, float16) — gửi zip này lại để điền bảng ở Mục 7.4 của báo cáo. Embedding đóng gói cho phép chấm thêm phương pháp mới ở local mà không cần trích xuất lại.
""")


# ----------------------------------------------------------------------------- K1 GenVideo

NB_K1 = [
    header("K1 — GenVideo: DINOv3 + Normal-Bundle đơn giản hóa",
           "**Tier 2 (dev)** — hoàn tất benchmark thứ 3 đã có B0/Step 1 trong log.",
           "Kiểm định H1–H6 trên GenVideo (10 generator gồm `Show_1` pixel-space; MSR-VTT real). Quy tắc R1/R2 dùng kết quả này.",
           "- Add Input: dataset MSR-VTT `khoahunhtngng/msrvtt` (giống `docs/download_genvideo.md`).\n- GenVideo-Val.zip (~13 GB) tự tải từ ModelScope `cccnju/Gen-Video`.",
           "tải + giải nén ~30–45 phút; trích xuất ~1.5–2.5 giờ (≈17k fake + 10k real)",
           "`simple_nb_GenVideo.zip`"),
    write_sources_cell(strict=False),
    SETUP,
    code('''
# Cell 3 — config
N_REAL_MAX = None          # None = toàn bộ 10,000 MSR-VTT; đặt 3000 để chạy nhanh hơn
ONE_SEC = {"HotShot", "MoonValley"}   # chấm ở cửa sổ 1 s như log Step 1
ROOT, EMB = TMP / "genvideo", WORK / "emb_genvideo"
GV_MD5 = "812e14ee004a32e5bf0e14082065f03d"
'''),
    code('''
# Cell 4 — fake videos: GenVideo-Val.zip from ModelScope
import hashlib, shutil
if not (ROOT / "fake").exists():
    zp = TMP / "GenVideo-Val.zip"
    if not zp.exists():
        sh(["modelscope", "download", "--dataset", "cccnju/Gen-Video", "GenVideo-Val.zip", "--local_dir", str(TMP)])
    md5 = hashlib.md5()
    with open(zp, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            md5.update(b)
    print("md5", md5.hexdigest()); assert md5.hexdigest() == GV_MD5, "GenVideo-Val.zip md5 mismatch"
    sh(["unzip", "-q", "-o", str(zp), "-d", str(TMP / "gv_unzip")])
    zp.unlink()
    (ROOT / "fake").mkdir(parents=True, exist_ok=True)
    for d in sorted((TMP / "gv_unzip" / "GenVideo-Val" / "Fake").iterdir()):
        shutil.move(str(d), str(ROOT / "fake" / d.name))
    rm(TMP / "gv_unzip")
print({d.name: len(list(d.glob("*.mp4"))) for d in sorted((ROOT / "fake").iterdir())})
disk_report()
'''),
    code('''
# Cell 5 — real videos: MSR-VTT from the attached Kaggle input (symlinks, no copy)
import random
real_dir = ROOT / "real" / "MSR-VTT"
real_dir.mkdir(parents=True, exist_ok=True)
roots = [p for p in Path("/kaggle/input").rglob("*") if p.is_dir() and p.name in ("TrainValVideo", "TestVideo")]
assert roots, "Không thấy TrainValVideo/TestVideo — hãy Add Input dataset khoahunhtngng/msrvtt"
vids = sorted(v for r in roots for v in r.glob("*.mp4"))
if N_REAL_MAX:
    vids = sorted(random.Random(0).sample(vids, min(N_REAL_MAX, len(vids))))
for v in vids:
    dst = real_dir / v.name
    if not dst.exists():
        dst.symlink_to(v)
print("MSR-VTT real:", len(vids))
'''),
    code('''
# Cell 6 — DINOv3 extraction (2 s for 8 generators, 1 s for HotShot/MoonValley; real at both)
fake_gens = sorted(d.name for d in (ROOT / "fake").iterdir() if d.is_dir())
index_and_extract(env, ROOT, EMB, durations=(2, 1),
                  only_models={2: set(fake_gens) - ONE_SEC, 1: ONE_SEC}, tag="genvideo")
'''),
    code('''
# Cell 7 — score + Gate 2, pack embeddings, bundle
OUT = WORK / "simple_nb_GenVideo"
score(env, {"GV2s": EMB / "2s", "GV1s": EMB / "1s"}, OUT)
show_results(OUT)
pack_embeddings(EMB / "2s", WORK / "genvideo_emb_2s.npz")
pack_embeddings(EMB / "1s", WORK / "genvideo_emb_1s.npz")
bundle(OUT, extra=[WORK / "genvideo_emb_2s.npz", WORK / "genvideo_emb_1s.npz"])
'''),
    FOOTER_NOTE,
]

# ----------------------------------------------------------------------------- K2/K3 real-only

NB_K2 = [
    header("K2/K3 — Real-only stress: KoNViD-1k, Kinetics-400 val, thang nén H.264",
           "**Gate 1 / Gate 2 (chỉ video thật)** — không có video AI.",
           "Đo $|\\text{AUC}-0.5|$ giữa các nguồn real khác miền (KoNViD UGC, Kinetics, MSVD/DiDeMo/Panda70M qua `ref_reals_2s.npz`) và giữa bản gốc với bản nén lại CRF 23/30/38 của cùng 300 video. Đây là điều kiện (b) của quy tắc R2 cho `SPErel`.",
           "- KoNViD-1k: bản mirror HF `shuoxing/KoNViD_1k_videos` (1200 mp4, 2.4 GB; mirror cộng đồng, không phải trang gốc Konstanz).\n- Kinetics-400 val: HF `kiyoonkim/kinetics-400-targz` (2 phần × ~1.5 GB).\n- YouTube-UGC / LIVE-VQC **không** có: không có bản tải trực tiếp công khai.",
           "tải ~10 phút; nén lại 900 video ~20–30 phút (CPU); trích xuất ~20–30 phút",
           "`simple_nb_RealOnly.zip` (chủ yếu `real_shift.csv`)"),
    write_sources_cell(strict=False),
    SETUP,
    code('''
# Cell 3 — config
N_KINETICS, N_COMP, CRFS, SEED = 1500, 300, (23, 30, 38), 0
ROOT, EMB = TMP / "realonly", WORK / "emb_realonly"
'''),
    code('''
# Cell 4 — KoNViD-1k (HF mirror) + Kinetics-400 val parts
import random, tarfile
from huggingface_hub import snapshot_download
kon_dl = Path(snapshot_download("shuoxing/KoNViD_1k_videos", repo_type="dataset",
                                local_dir=str(TMP / "konvid_dl"), allow_patterns=["*.mp4"]))
kon = ROOT / "real" / "KoNViD1k"; kon.mkdir(parents=True, exist_ok=True)
for v in sorted(kon_dl.glob("*.mp4")):
    if not (kon / v.name).exists():
        (kon / v.name).symlink_to(v)
print("KoNViD:", len(list(kon.glob("*.mp4"))))

kx = TMP / "k400_x"
if not kx.exists():
    for part in ("val/part_0.tar.gz", "val/part_1.tar.gz"):
        tgz = hf_file("kiyoonkim/kinetics-400-targz", part, TMP / "k400")
        with tarfile.open(tgz) as tf:
            tf.extractall(kx)
        tgz.unlink()
kvids = sorted(kx.rglob("*.mp4"))
kin = ROOT / "real" / "Kinetics400val"; kin.mkdir(parents=True, exist_ok=True)
for v in random.Random(SEED).sample(kvids, min(N_KINETICS, len(kvids))):
    if not (kin / v.name).exists():
        (kin / v.name).symlink_to(v)
print("Kinetics val:", len(list(kin.glob("*.mp4"))), "of", len(kvids))
disk_report()
'''),
    code('''
# Cell 5 — compression ladder on the SAME 300 KoNViD videos (Gate 1, content held fixed)
from concurrent.futures import ThreadPoolExecutor
sub = random.Random(SEED).sample(sorted(kon.glob("*.mp4")), N_COMP)
orig = ROOT / "real" / "KoNViD300_orig"; orig.mkdir(parents=True, exist_ok=True)
for v in sub:
    if not (orig / v.name).exists():
        (orig / v.name).symlink_to(v.resolve())
def enc(args):
    v, crf = args
    out = ROOT / "real" / f"KoNViD300_crf{crf}" / v.name
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(v), "-c:v", "libx264", "-preset", "medium",
                    "-crf", str(crf), "-pix_fmt", "yuv420p", "-an", str(out)], check=True)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(enc, [(v.resolve(), c) for v in sub for c in CRFS]))
print({d.name: len(list(d.glob("*.mp4"))) for d in sorted((ROOT / "real").iterdir())})
'''),
    code('''
# Cell 6 — DINOv3 extraction (2 s)
index_and_extract(env, ROOT, EMB, durations=(2,), tag="realonly")
'''),
    code('''
# Cell 7 — Gate 2 / Gate 1 tables, pack, bundle
OUT = WORK / "simple_nb_RealOnly"
score(env, {"REALONLY": EMB / "2s"}, OUT)
show_results(OUT)
pack_embeddings(EMB / "2s", WORK / "realonly_emb_2s.npz")
bundle(OUT, extra=[WORK / "realonly_emb_2s.npz"])
'''),
    FOOTER_NOTE,
]

# ----------------------------------------------------------------------------- K4 AIGVDBench

NB_K4 = [
    header("K4 — AIGVDBench (CVPR 2026): 31 generator, video sinh từ cùng nội dung với video thật",
           "**Tier 2b (dev mở rộng, kiểm soát nội dung)** — không dùng làm Tier 3.",
           "Các zip mã nguồn mở (T2V / I2V / V2V) đặt tên video **trùng ID với video thật** → so real–fake trên cùng nội dung (câu hỏi K4: lợi thế của `SPErel` có biến mất khi nội dung cố định?). Thêm 11 generator thương mại (Kling, Sora, Gen-3, Jimeng, Luma, Vidu, Wan…).",
           "- Không cần thêm Input: tải trực tiếp HF `AIGVDBench/AIGVDBench` bằng HTTP range (`remotezip`) — chỉ lấy đúng các video được chọn, không tải cả zip 378 GB.\n- Mẫu: 1000 video real lấy ngẫu nhiên (seed 0) từ `Split/test.jsonl`; mỗi generator mã nguồn mở lấy **đúng 300 ID real đầu tiên** đó (cặp cùng nội dung); mỗi generator thương mại lấy ngẫu nhiên 300/2000.\n- Video có fps < 8 hoặc ngắn hơn 2 s bị pipeline STALL loại (số lượng in ra ở bước đánh chỉ mục).",
           "tải ~20–25 GB (~30–60 phút); trích xuất 2 s + 1 s ~1.5–2 giờ (≈10k video)",
           "`simple_nb_AIGVDBench.zip`"),
    write_sources_cell(strict=False),
    SETUP,
    code('''
# Cell 3 — config + sampling plan (fixed seeds, written to disk before downloading)
import json, random
REPO = "AIGVDBench/AIGVDBench"
N_REAL, N_PER_GEN, SEED = 1000, 300, 0
ROOT, EMB = TMP / "aigvd", WORK / "emb_aigvd"
test_ids = [json.loads(l)["Video_id"] for l in open(hf_file(REPO, "Split/test.jsonl", TMP / "aigvd_meta"))]
real_ids = random.Random(SEED).sample(test_ids, N_REAL)
paired = real_ids[:N_PER_GEN]
zips = [z for z in hf_list(REPO, "AIGVDBench/") if z.endswith(".zip") and "/Real/" not in z]
def gen_name(z):
    p = z.split("/")
    return f"{p[2]}-{Path(z).stem}" if p[1] == "OpenSource" else f"CS-{Path(z).stem}"
plan = {"real_ids": real_ids, "paired_ids": paired, "generators": {gen_name(z): z for z in zips}}
(WORK / "aigvd_sampling_plan.json").write_text(json.dumps(plan, indent=1))
print(len(test_ids), "test ids |", len(zips), "generator zips:", sorted(plan["generators"]))
'''),
    code('''
# Cell 4 — download only the sampled videos (resumable)
url_real = hf_url(REPO, "AIGVDBench/Real/Real.zip")
names = set(remote_zip_names(url_real))
remote_zip_extract(url_real, [f"videos/{i}" for i in real_ids if f"videos/{i}" in names], ROOT / "real" / "AIGVD_Real")
for g, z in sorted(plan["generators"].items()):
    url = hf_url(REPO, z)
    names = remote_zip_names(url)
    if g.startswith("CS-"):
        members = random.Random(SEED).sample(sorted(names), min(N_PER_GEN, len(names)))
    else:
        s = set(names)
        members = [f"videos/{i}" for i in paired if f"videos/{i}" in s]
        if len(members) < len(paired):
            print(f"   {g}: only {len(members)}/{len(paired)} paired ids present")
    remote_zip_extract(url, members, ROOT / "fake" / g)
disk_report()
'''),
    code('''
# Cell 5 — DINOv3 extraction at 2 s AND 1 s (many open-source clips are only ~1.4–2 s long:
# at 2 s they would be dropped by the STALL index, so the 1 s window is the one that covers every generator)
index_and_extract(env, ROOT, EMB, durations=(2, 1), tag="aigvd")
'''),
    code('''
# Cell 6 — score (shared real pool) + macro by paradigm, for both window lengths
import pandas as pd
OUT = WORK / "simple_nb_AIGVDBench"
score(env, {"AIGVD2s": EMB / "2s", "AIGVD1s": EMB / "1s"}, OUT)
show_results(OUT)
pg = pd.read_csv(OUT / "per_generator.csv")
pg["paradigm"] = pg["generator"].str.split("-").str[0]
print("\\nClips per generator (2 s / 1 s):\\n", pg[pg.method == "B0"].pivot_table(index="generator", columns="dataset", values="n_fake").fillna(0).astype(int))
tab = pg[pg.method.isin(["B0", "Step1_wN", "HardNB_0.99", "SPE_0.99", "SPErel_0.99"])].pivot_table(
    index=["dataset", "paradigm"], columns="method", values="auroc", aggfunc="mean")
print("\\nMacro AUROC by paradigm (T2V / I2V / V2V = same content as real; CS = closed-source)\\n", tab.round(4))
tab.to_csv(OUT / "macro_by_paradigm.csv")
pack_embeddings(EMB / "2s", WORK / "aigvd_emb_2s.npz")
pack_embeddings(EMB / "1s", WORK / "aigvd_emb_1s.npz")
bundle(OUT, extra=[WORK / "aigvd_emb_2s.npz", WORK / "aigvd_emb_1s.npz", WORK / "aigvd_sampling_plan.json"])
'''),
    FOOTER_NOTE,
]

# ----------------------------------------------------------------------------- K5 Tier 3

NB_K5 = [
    header("K5 — Tier 3 KHÓA KÍN: GenBuster-Bench + DF26 (chạy đúng 1 lần)",
           "**Tier 3 — Locked Blind Evaluation.** Chỉ chạy **sau** khi đã chốt R1/R2 bằng K1–K4. Không chỉnh code/tham số sau khi xem kết quả.",
           "Đánh giá cuối trên generator 2025–2026: GenBuster-Bench (in-domain CogVideoX/EasyAnimate/Hunyuan/LTX, out-of-domain Kling/Sora/Gen-3/Jimeng/Luma/Pika/Vidu/Wanx, wild) và DF26 (Veo 3.1, Kling 3.0, Wan 2.6, Grok Imagine, Wan 2.2, HunyuanVideo 1.5, LTX 2.3; video nói trước camera). Cell 1 **dừng** nếu code khác bản đã khóa.",
           "- GenBuster-Bench: HF `l8cv/GenBuster-Bench` (zip 2.2 GB, công khai).\n- DF26: HF `DF26/DF26` là **gated** → đăng nhập HF, bấm chấp nhận điều khoản trên trang dataset, tạo token *read*, thêm vào Kaggle **Add-ons → Secrets** với tên `HF_TOKEN`.\n- Lưu ý: real của DF26 lấy từ **OpenVid** (kế hoạch PNB từng loại OpenVid khỏi hiệu chuẩn vì nghi nhiễm CGI/AI) → báo cáo kèm cảnh báo này.",
           "tải ~6 GB (~10 phút); trích xuất ~20–30 phút (≈5.8k clip)",
           "`simple_nb_Tier3.zip` + `TIER3_LOCK.json`"),
    write_sources_cell(strict=True),
    SETUP,
    code('''
# Cell 3 — GenBuster-Bench
import zipfile
gzip_ = hf_file("l8cv/GenBuster-Bench", "GenBuster-Bench.zip", TMP / "gbb")
gx = TMP / "gbb_x"
if not gx.exists():
    with zipfile.ZipFile(gzip_) as zf:
        zf.extractall(gx)
base = next(gx.rglob("GenBuster-Bench"))
RG = TMP / "genbuster"
for split in sorted(p for p in base.iterdir() if p.is_dir()):        # id / ood / wild
    for kind in sorted(p for p in split.iterdir() if p.is_dir()):     # real / fake
        if kind.name == "real":
            groups = [(RG / "real" / f"{split.name}-real", kind)]
        else:
            groups = [(RG / "fake" / f"{split.name}-{g.name}", g) for g in sorted(kind.iterdir()) if g.is_dir()]
        for dst, srcdir in groups:
            dst.mkdir(parents=True, exist_ok=True)
            for v in srcdir.rglob("*.mp4"):
                if not (dst / v.name).exists():
                    (dst / v.name).symlink_to(v)
print({f"{d.parent.name}/{d.name}": len(list(d.glob("*.mp4"))) for d in sorted(RG.glob("*/*"))})
'''),
    code('''
# Cell 4 — DF26 (gated: needs Kaggle secret HF_TOKEN after accepting the terms on HF)
from huggingface_hub import snapshot_download
tok = hf_token()
assert tok, "DF26 is gated: accept terms at https://huggingface.co/datasets/DF26/DF26 and add Kaggle secret HF_TOKEN"
dfr = Path(snapshot_download("DF26/DF26", repo_type="dataset", local_dir=str(TMP / "df26"), token=tok,
                             allow_patterns=["real/**", "fake/**", "metadata/**", "README.md", "LICENSE.md"]))
RD = TMP / "df26_tree"
for cat in sorted(p for p in (dfr / "real").iterdir() if p.is_dir()):
    dst = RD / "real" / "DF26_real"; dst.mkdir(parents=True, exist_ok=True)
    for v in cat.rglob("*.mp4"):
        n = dst / f"{cat.name}__{v.name}"
        if not n.exists(): n.symlink_to(v)
for cat in sorted(p for p in (dfr / "fake").iterdir() if p.is_dir()):
    for g in sorted(p for p in cat.iterdir() if p.is_dir()):
        dst = RD / "fake" / g.name; dst.mkdir(parents=True, exist_ok=True)
        for v in g.rglob("*.mp4"):
            n = dst / f"{cat.name}__{v.name}"
            if not n.exists(): n.symlink_to(v)
print({f"{d.parent.name}/{d.name}": len(list(d.glob("*.mp4"))) for d in sorted(RD.glob("*/*"))})
'''),
    code('''
# Cell 5 — DINOv3 extraction at 2 s and 1 s (pre-declared: 2 s is the primary result for generators with
# >= 50 clips at 2 s; the 1 s table covers every generator, including clips shorter than 2 s)
EMB_G, EMB_D = WORK / "emb_genbuster", WORK / "emb_df26"
index_and_extract(env, RG, EMB_G, durations=(2, 1), tag="genbuster")
index_and_extract(env, RD, EMB_D, durations=(2, 1), tag="df26")
'''),
    code('''
# Cell 6 — the single locked evaluation + lock record
import datetime, json
OUT = WORK / "simple_nb_Tier3"
score(env, {"GenBusterBench2s": EMB_G / "2s", "GenBusterBench1s": EMB_G / "1s",
            "DF26_2s": EMB_D / "2s", "DF26_1s": EMB_D / "1s"}, OUT)
show_results(OUT)
lock = {"utc": datetime.datetime.utcnow().isoformat(), "code_sha16": EXPECTED, "params_sha16": PARAMS_SHA16,
        "stall_sha": STALL_SHA, "dinov3_sha": DINO_SHA, "note": "Tier 3 run — report every number as is"}
(OUT / "TIER3_LOCK.json").write_text(json.dumps(lock, indent=1))
packs = []
for nm, e in (("genbuster", EMB_G), ("df26", EMB_D)):
    for d in ("2s", "1s"):
        p = WORK / f"{nm}_emb_{d}.npz"; pack_embeddings(e / d, p); packs.append(p)
bundle(OUT, extra=[p for p in packs if p.exists()])
'''),
    FOOTER_NOTE,
]


# ----------------------------------------------------------------------------- K6 rerun of the weekly notebook

NB_K6 = [
    header("K6 — Chạy lại 4 bộ (AEGIS, GenBuster++, GenBuster-200K-mini, DeepAction) + nén H.264 theo ĐÚNG giao thức STALL",
           "**Unseen generators** — chạy lại notebook `akitt123/notebookafc1e341cd` để loại các sai khác giao thức.",
           "Cùng 4 bộ, chạy **toàn bộ dataset** (`FULL = True`; AEGIS 436, GenBuster++ 2,000, GenBuster-mini 9,800, DeepAction 2,615). Danh sách video notebook cũ đã chọn (seed 42) được ghi lại để chấm riêng tập con đó khi so sánh, nhưng sửa 4 điểm lệch giao thức: (1) DINOv3 **fp32** thay vì autocast fp16; (2) fps/số khung bằng **ffprobe** của `video_index.py`; (3) **loại** video < 8 fps như STALL; (4) **không trộn** cửa sổ 1 s/2 s — chấm riêng bảng 2 s (chính) và bảng 1 s. Thêm: chẩn đoán độ dài clip real/fake, đo ảnh hưởng fp16, và chấm `HardNB` / `SPE` / `SPErel`.",
           "- Không cần thêm Input ngoài checkpoint DINOv3 (+ `ref_reals_2s.npz` nếu có). Nên thêm secret `HF_TOKEN` để tải nhanh hơn.\n- Có thể bật/tắt từng bộ ở Cell 3 để chia thành nhiều phiên Kaggle.",
           "tải ~15 GB; full + fp32 + cả 2 s và 1 s: ~9–12 giờ — **bắt buộc tách 2 phiên** bằng `RUN` ở Cell 3: phiên 1 AEGIS+nén+GenBuster++ (~4 giờ), phiên 2 GenBuster-mini+DeepAction (~6–8 giờ; nếu sát 12 giờ thì đặt `DURATIONS = (2,)`)",
           "`k6_out.zip` (so sánh với notebook cũ, chẩn đoán độ dài clip, kết quả 5 phương pháp, embedding)"),
    write_sources_cell(strict=False),
    SETUP,
    code('''
# Cell 3 — config (giống notebook cũ để chọn ĐÚNG các video đó)
import numpy as np, pandas as pd, zipfile, tarfile, shutil, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download, HfApi
RUN = {"AEGIS": True, "CODEC": True, "GENBUSTER_PP": True, "GENBUSTER_MINI": True, "DEEPACTION": True}
SEED, CAP_MINI, CAP_DA, CRFS = 42, 500, 200, (23, 28, 35)   # caps = mẫu của notebook cũ (chỉ để ghi lại)
FULL = True                        # True = chạy TOÀN BỘ GenBuster-mini (9,800) và DeepAction (2,615);
                                   # danh sách video notebook cũ đã chọn vẫn được ghi ra old_sample_ids.json để so sánh
OLD_SAMPLE = {}
DURATIONS = (2, 1)                 # 2 s = kết quả chính; 1 s = bảng phụ phủ cả clip ngắn
EMB = WORK / "emb_k6"
TOK = hf_token()
SPECS = {}                         # dataset name -> emb dir, filled below
def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src)
'''),
    code('''
# Cell 4 — AEGIS hard test (full 436) + nén lại H.264 CRF 23/28/35 (cả real lẫn fake, preset veryfast như notebook cũ)
if RUN["AEGIS"]:
    csv_p = hf_hub_download("Clarifiedfish/AEGIS", "data/mapping_test_data.csv", repo_type="dataset", token=TOK)
    tar_p = hf_hub_download("Clarifiedfish/AEGIS", "data/hard_test_set_video.tar", repo_type="dataset", token=TOK)
    raw = TMP / "aegis_raw"
    if not any(raw.rglob("*.mp4")):
        with tarfile.open(tar_p) as tf:
            tf.extractall(raw)
    by_pair = {(p.parent.name.lower(), p.name.lower()): p for p in raw.rglob("*.mp4")}
    by_name = {p.name.lower(): p for p in raw.rglob("*.mp4")}
    RA = TMP / "aegis"
    for _, r in pd.read_csv(csv_p).iterrows():
        vp = Path(str(r["video_path"]))
        f = by_pair.get((vp.parent.name.lower(), vp.name.lower())) or by_name.get(vp.name.lower())
        if f is not None:
            top = "real" if str(r["source"]).lower() == "real" else "fake"
            link(f, RA / top / str(r["generator"]) / vp.name)
    print({f"{d.parent.name}/{d.name}": len(list(d.glob("*.mp4"))) for d in sorted(RA.glob("*/*"))})
    index_and_extract(env, RA, EMB / "AEGIS", durations=DURATIONS, tag="aegis")
    for d in DURATIONS:
        SPECS[f"AEGIS_{d}s"] = EMB / "AEGIS" / f"{d}s"
    if RUN["CODEC"]:
        for crf in CRFS:
            RC = TMP / f"aegis_crf{crf}"
            jobs = [(v, RC / v.parent.parent.name / v.parent.name / v.name) for v in sorted(RA.glob("*/*/*.mp4"))]
            def enc(j):
                src, dst = j
                if dst.exists():
                    return
                dst.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src.resolve()), "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", str(crf), "-an", "-movflags", "+faststart", str(dst)], check=False)
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(enc, jobs))
            index_and_extract(env, RC, EMB / f"AEGIS_crf{crf}", durations=DURATIONS, tag=f"aegis_crf{crf}")
            for d in DURATIONS:
                SPECS[f"AEGIScrf{crf}_{d}s"] = EMB / f"AEGIS_crf{crf}" / f"{d}s"
            rm(RC)
    disk_report()
'''),
    code('''
# Cell 5 — GenBuster-Bench++ (full 1000 real / 1000 fake)
if RUN["GENBUSTER_PP"]:
    zp = hf_hub_download("l8cv/GenBuster-Bench-plusplus", "GenBuster-Bench-plusplus.zip", repo_type="dataset", token=TOK)
    RP = TMP / "gbpp"
    with zipfile.ZipFile(zp) as zf:
        for nm in sorted(zf.namelist()):
            low = nm.lower()
            if not low.endswith(".mp4") or not (low.startswith("video/real/") or low.startswith("video/fake/")):
                continue
            top, src = ("real", "GenBusterPP_Real") if low.startswith("video/real/") else ("fake", "GenBusterPP_Mix")
            dst = RP / top / src / Path(nm).name
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(nm) as s, open(dst, "wb") as o:
                    shutil.copyfileobj(s, o)
    print({f"{d.parent.name}/{d.name}": len(list(d.glob("*.mp4"))) for d in sorted(RP.glob("*/*"))})
    index_and_extract(env, RP, EMB / "GBPP", durations=DURATIONS, tag="gbpp")
    for d in DURATIONS:
        SPECS[f"GBPP_{d}s"] = EMB / "GBPP" / f"{d}s"
    rm(RP); Path(zp).unlink(missing_ok=True)
    disk_report()
'''),
    code('''
# Cell 6 — GenBuster-200K-mini: tái lập ĐÚNG lựa chọn của notebook cũ (RandomState(42), nhóm theo thứ tự sắp xếp)
if RUN["GENBUSTER_MINI"]:
    zp = hf_hub_download("l8cv/GenBuster-200K-mini", "GenBuster-200K-mini.zip", repo_type="dataset", token=TOK)
    rng = np.random.RandomState(SEED)
    by_group = {}
    with zipfile.ZipFile(zp) as zf:
        for nm in sorted(zf.namelist()):
            if not nm.lower().endswith(".mp4"):
                continue
            p = nm.split("/")
            if len(p) >= 3 and p[0] == "train" and p[1] == "real":
                key = ("real", "GenBuster_Real")
            elif len(p) >= 4 and p[0] == "train" and p[1] == "fake":
                key = ("fake", p[2])
            else:
                continue
            by_group.setdefault(key, []).append(nm)
        RM = TMP / "gbmini"
        for (sub_k, src_k), items in sorted(by_group.items()):
            lim = min(len(items), max(CAP_MINI * 2, 1000)) if sub_k == "real" else min(len(items), CAP_MINI)
            sel = sorted(rng.choice(len(items), lim, replace=False))
            OLD_SAMPLE[f"gbmini/{sub_k}/{src_k}"] = [Path(items[i]).stem for i in sel]
            if FULL:
                sel = range(len(items))
            print(f"  {sub_k:4s} | {src_k:16s}: {len(sel)}/{len(items)}  (notebook cũ: {lim})")
            for i in sel:
                nm = items[i]
                dst = RM / sub_k / src_k / Path(nm).name
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(nm) as s, open(dst, "wb") as o:
                        shutil.copyfileobj(s, o)
    index_and_extract(env, RM, EMB / "GBMINI", durations=DURATIONS, tag="gbmini")
    for d in DURATIONS:
        SPECS[f"GBMINI_{d}s"] = EMB / "GBMINI" / f"{d}s"
    rm(RM); Path(zp).unlink(missing_ok=True)
    disk_report()
'''),
    code('''
# Cell 7 — DeepAction v1: tái lập ĐÚNG lựa chọn của notebook cũ (Pexels real 100, tối đa 200 / generator)
if RUN["DEEPACTION"]:
    files = [f for f in HfApi().list_repo_files("faridlab/deepaction_v1", repo_type="dataset", token=TOK) if f.lower().endswith(".mp4")]
    rng = np.random.RandomState(SEED)
    by_folder = {}
    for f in sorted(files):
        by_folder.setdefault(f.split("/")[0], []).append(f)
    sel = []
    for folder, fl in sorted(by_folder.items()):
        is_real = folder.lower() == "pexels"
        lim = len(fl) if is_real else min(len(fl), CAP_DA)
        idx = sorted(rng.choice(len(fl), lim, replace=False))
        OLD_SAMPLE[f"deepaction/{folder}"] = [fl[i].replace("/", "__")[:-4] for i in idx]
        if FULL:
            idx = range(len(fl))
        sel += [(fl[i], "real" if is_real else "fake", folder) for i in idx]
        print(f"  {'real' if is_real else 'fake':4s} | {folder:24s}: {len(idx)}/{len(fl)}  (notebook cũ: {lim})")
    dl = TMP / "deepaction_dl"; RD = TMP / "deepaction"
    def get(t):
        rf, top, folder = t
        dst = RD / top / folder / rf.replace("/", "__")
        if dst.exists():
            return
        p = hf_hub_download("faridlab/deepaction_v1", rf, repo_type="dataset", local_dir=str(dl), token=TOK)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(p, dst)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, sel))
    print({f"{d.parent.name}/{d.name}": len(list(d.glob("*.mp4"))) for d in sorted(RD.glob("*/*"))})
    index_and_extract(env, RD, EMB / "DEEPACTION", durations=DURATIONS, tag="deepaction")
    for d in DURATIONS:
        SPECS[f"DEEPACTION_{d}s"] = EMB / "DEEPACTION" / f"{d}s"
    rm(RD); rm(dl)
    disk_report()
'''),
    code('''
# Cell 8 — CHẨN ĐOÁN: notebook cũ trộn cửa sổ 1 s / 2 s. Real và fake có độ dài khác nhau không?
# Dùng CSV chỉ mục của video_index.py (ffprobe). "short" = không đủ 2 s ở 8 fps -> notebook cũ đã chấm bằng 1 s.
rows = []
for tag in ("aegis", "gbpp", "gbmini", "deepaction"):
    p = TMP / f"index_{tag}.csv"
    if not p.exists():
        continue
    df = pd.read_csv(p)
    for (sub, src), g in df.groupby(["subset", "source_model"]):
        rows.append(dict(benchmark=tag, subset=sub, source=src, n_indexed=len(g),
                         frac_short_lt2s=float(g["2_sec_idxs"].isna().mean()),
                         median_dur_s=float(g["duration_seconds"].median()), median_fps=float(g["fps"].median())))
diag = pd.DataFrame(rows)
print(diag.round(3).to_string(index=False))
(WORK / "k6_out").mkdir(exist_ok=True)
(WORK / "k6_out" / "old_sample_ids.json").write_text(json.dumps(OLD_SAMPLE))   # stem của video notebook cũ đã chọn
diag.to_csv(WORK / "k6_out" / "duration_diagnosis.csv", index=False)
print("\\nNếu frac_short_lt2s của fake khác real nhiều -> kết quả notebook cũ có thể bị lẫn hiệu ứng độ dài clip.")
'''),
    code('''
# Cell 9 — ảnh hưởng của autocast fp16 (notebook cũ) so với fp32 (STALL), trên 64 video AEGIS
import torch, json as _json
from PIL import Image
import cv2
from stall import load_video_frames
m = stall_model(env)
df = pd.read_csv(TMP / "index_aegis.csv") if (TMP / "index_aegis.csv").exists() else None
if df is not None:
    df = df[df["2_sec_idxs"].notna()].sample(min(64, len(df)), random_state=0)
    dmax, cos = [], []
    for _, r in df.iterrows():
        fr = load_video_frames(r["video_path"], _json.loads(r["2_sec_idxs"]))
        x = torch.stack([m.transform(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in fr]).to(m.device)
        with torch.no_grad():
            e32 = m.model(x).float()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                e16 = m.model(x).float()
        dmax.append(float((e32 - e16).abs().max())); cos.append(float(torch.nn.functional.cosine_similarity(e32, e16).min()))
    print(f"fp16 vs fp32 over {len(dmax)} clips: max|Δ| median={np.median(dmax):.3e} max={np.max(dmax):.3e} | min cos={np.min(cos):.6f}")
'''),
    code('''
# Cell 10 — chấm điểm tất cả (B0, Step1_wN, HardNB, SPE, SPErel) + so với notebook cũ
OUT = WORK / "k6_out" / "simple_nb"
score(env, {k: v for k, v in SPECS.items() if v.exists()}, OUT)
show_results(OUT)
OLD = {  # notebook cũ (fp16, trộn 1 s/2 s): (B0, Step1)
    "kling": (.6058, .7393), "sora": (.6076, .6651), "GenBusterPP_Mix": (.7828, .8134),
    "cogvideox": (.8113, .8333), "easyanimate": (.8379, .9816), "hunyuanvideo": (.7156, .7587), "ltxvideo": (.7637, .8287),
    "BDAnimateDiffLightning": (.7461, .8516), "CogVideoX5B": (.4226, .4046), "RunwayML": (.7053, .8004),
    "StableDiffusion": (.5898, .7386), "Veo": (.4596, .4296), "VideoPoet": (.6606, .6870)}
pg = pd.read_csv(OUT / "per_generator.csv")
cmp_ = pg[pg.method.isin(["B0", "Step1_wN", "SPE_0.99", "SPErel_0.99"])].pivot_table(
    index=["dataset", "generator", "n_real", "n_fake"], columns="method", values="auroc").reset_index()
cmp_["old_B0"] = cmp_["generator"].map(lambda g: OLD.get(g, (np.nan, np.nan))[0])
cmp_["old_Step1"] = cmp_["generator"].map(lambda g: OLD.get(g, (np.nan, np.nan))[1])
print(cmp_.round(4).to_string(index=False))
cmp_.to_csv(WORK / "k6_out" / "compare_with_old_notebook.csv", index=False)
'''),
    code('''
# Cell 11 — đóng gói
packs = []
for k, d in SPECS.items():
    if d.exists():
        p = WORK / f"k6_emb_{k}.npz"; pack_embeddings(d, p); packs.append(p)
bundle(WORK / "k6_out", extra=[p for p in packs if p.exists()])
'''),
    FOOTER_NOTE,
]


def write_nb(cells, name):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = HERE / name
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    for rel, p in SOURCES.items():
        print(f"{rel:55s} {sha16(p)}")
    write_nb(NB_K1, "NB_K1_GenVideo_SimpleNB.ipynb")
    write_nb(NB_K2, "NB_K2K3_RealOnly_Gates.ipynb")
    write_nb(NB_K4, "NB_K4_AIGVDBench_ContentControlled.ipynb")
    write_nb(NB_K5, "NB_K5_Tier3_Locked_GenBuster_DF26.ipynb")
    write_nb(NB_K6, "NB_K6_Rerun_AEGIS_GenBuster_DeepAction.ipynb")
