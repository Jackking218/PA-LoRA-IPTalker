#!/usr/bin/env python3
"""Build a single-cohort external blind MOS evaluation HTML5 kit for PA-LoRA v2 (EXP-20261216-01).
Strictly designed for N >= 8-10 independent external evaluators (zero internal/pilot mixing).
24 questions x 4 anonymous arms (A/B/C/D):
  - 12 active-speech Extreme-Yaw-60 (>45 deg)
  - 4 mid-pose / dark / dynamic-turn (30-45 deg)
  - 4 near-frontal / HDTF-Holdout (<=15 deg + unseen HDTF)
  - 4 cross-audio dubbing (>45 deg, mismatched clean HDTF speech, zero GT leakage)
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

TZ_SH = timezone(timedelta(hours=8))
EXP4 = Path("runs/EXP-20261216-01")
MAN200 = Path("data/test_manifest_v1.json")
MAN48 = Path("manifests/gt45_ext_manifest_v1.json")
CA_MAN = EXP4 / "cross_audio/cross_audio_40_as_test_manifest.json"
STRATA_P = Path("manifests/eval_strata_tags_v2.json")

ARMS = ("wav2lip_256", "musetalk_v15", "arm0_frozen_orig", "pa_lora_v2_s456")
LABELS = ("A", "B", "C", "D")


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def transcode_web(src_mp4: Path, dst_mp4: Path) -> None:
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src_mp4),
        "-c:v", "copy", "-c:a", "aac", "-ar", "44100", "-b:a", "128k",
        "-movflags", "+faststart", str(dst_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src_mp4}: {res.stderr.strip()}")


def main() -> None:
    rng = random.Random(20261216)
    m200 = json.loads(MAN200.read_text(encoding="utf-8"))["test_ok"]
    m48 = json.loads(MAN48.read_text(encoding="utf-8"))["test_ok"]
    mca = json.loads(CA_MAN.read_text(encoding="utf-8"))["test_ok"]
    tags = json.loads(STRATA_P.read_text(encoding="utf-8"))["tags_by_clip"]

    used_ytids: set[str] = set()
    items: list[dict] = []

    def take_unique(cands: list[dict], k: int, split_root: str, group: str) -> None:
        picked = 0
        for e in cands:
            if picked >= k:
                break
            yt = e["ytb_id"]
            if yt in used_ytids:
                continue
            used_ytids.add(yt)
            items.append({
                "clip_id": e["clip_id"],
                "ytb_id": yt,
                "split_root": split_root,
                "group": group,
                "bucket": e["angle_bucket_p90"],
                "p90_abs_yaw": float(e.get("p90_abs_yaw", e.get("target_p90_abs_yaw", 0.0))),
            })
            picked += 1
        assert picked == k, f"Group {group}: wanted {k}, got {picked}"

    # 1. 12 active-speech Extreme-Yaw-60 (>45 deg): 4 from test200 + 8 from gt45_ext
    gt45_200 = [e for e in m200 if e["angle_bucket_p90"] == "gt_45" and tags.get(e["clip_id"], {}).get("active_speech")]
    gt45_48 = [e for e in m48 if tags.get(e["clip_id"], {}).get("active_speech")]
    gt45_200.sort(key=lambda e: -float(tags.get(e["clip_id"], {}).get("gt_real_lse_c", 0.0)))
    gt45_48.sort(key=lambda e: (not bool(tags.get(e["clip_id"], {}).get("low_light")), -float(tags.get(e["clip_id"], {}).get("gt_real_lse_c", 0.0))))
    take_unique(gt45_200, 4, "test200", "extreme_yaw_active")
    take_unique(gt45_48, 8, "gt45_ext", "extreme_yaw_active")

    # 2. 4 mid-pose 30-45 deg (2 low_light + 2 dynamic_turn active speech)
    m30_dark = [e for e in m200 if e["angle_bucket_p90"] == "30_45" and tags.get(e["clip_id"], {}).get("active_speech") and tags.get(e["clip_id"], {}).get("low_light")]
    m30_dyn = [e for e in m200 if e["angle_bucket_p90"] == "30_45" and tags.get(e["clip_id"], {}).get("active_speech") and tags.get(e["clip_id"], {}).get("dynamic_turn")]
    take_unique(m30_dark, 2, "test200", "mid_pose_dark_dyn")
    take_unique(m30_dyn, 2, "test200", "mid_pose_dark_dyn")

    # 3. 4 near-frontal / HDTF-Holdout (2 le_15 active + 2 hdtf_holdout)
    le15 = [e for e in m200 if e["angle_bucket_p90"] == "le_15" and tags.get(e["clip_id"], {}).get("active_speech")]
    hdtf = [e for e in m200 if e["angle_bucket_p90"] == "hdtf_holdout"]
    take_unique(le15, 2, "test200", "near_frontal_hdtf")
    take_unique(hdtf, 2, "test200", "near_frontal_hdtf")

    # 4. 4 cross-audio dubbing (>45 deg, unique ytids where possible)
    ca45 = [e for e in mca if e["angle_bucket_p90"] == "gt_45"]
    ca45_fresh = [e for e in ca45 if e["ytb_id"] not in used_ytids] + [e for e in ca45 if e["ytb_id"] in used_ytids]
    picked_ca = 0
    for e in ca45_fresh:
        if picked_ca >= 4:
            break
        items.append({
            "clip_id": e["clip_id"],
            "ytb_id": e["ytb_id"],
            "split_root": "cross_audio",
            "group": "cross_audio_gt45",
            "bucket": "gt_45",
            "p90_abs_yaw": float(e.get("target_p90_abs_yaw", 50.0)),
        })
        picked_ca += 1

    kit_root = EXP4 / "mos_v2_kit"
    pub_dir = kit_root / "mos_v2_blind_eval"
    vid_out = pub_dir / "videos"
    vid_out.mkdir(parents=True, exist_ok=True)

    key_rows = []
    html_items = []
    for qi, item in enumerate(items, 1):
        qid = f"Q{qi:02d}"
        perm = list(ARMS)
        rng.shuffle(perm)
        label_map = {}
        files_map = {}
        for lbl, arm in zip(LABELS, perm):
            src_mp4 = EXP4 / item["split_root"] / "videos" / arm / f"{item['clip_id']}.mp4"
            dst_rel = f"videos/{qid}_{lbl}.mp4"
            transcode_web(src_mp4, pub_dir / dst_rel)
            label_map[lbl] = arm
            files_map[lbl] = dst_rel
        key_rows.append({
            "qid": qid,
            "clip_id": item["clip_id"],
            "ytb_id": item["ytb_id"],
            "group": item["group"],
            "bucket": item["bucket"],
            "p90_abs_yaw": round(item["p90_abs_yaw"], 2),
            "label_to_arm": label_map,
        })
        html_items.append({
            "qid": qid,
            "group_hint": "Cross-Audio Dubbing" if item["group"] == "cross_audio_gt45" else "Talking Portrait",
            "videos": files_map,
        })

    # Write private decryption key OUTSIDE the distributed folder
    key_path = EXP4 / "results/mos_v2_blind_key_PRIVATE.json"
    key_path.write_text(json.dumps({
        "experiment": "EXP-20261216-01",
        "generated_at": now_iso(),
        "cohort_policy": "Single homogeneous external blind panel (target N >= 8-10; strictly no internal/pilot mixing)",
        "arms": list(ARMS),
        "n_questions": len(key_rows),
        "questions": key_rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write clean self-contained bilingual HTML5 evaluation page
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<title>Talking-Head Blind Quality Evaluation (PA-LoRA v2 Study)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; max-width: 1180px; margin: 20px auto; padding: 0 16px; color: #1f2937; }}
  .card {{ border: 1px solid #d1d5db; border-radius: 10px; padding: 16px; margin-bottom: 20px; background: #fff; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  video {{ width: 100%; border-radius: 6px; background: #000; }}
  .arm-box {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 8px; background: #f9fafb; }}
  label {{ display: flex; justify-content: space-between; font-size: 13px; margin: 4px 0; }}
  select {{ width: 72px; }}
  button {{ background: #b91c1c; color: #fff; border: none; padding: 10px 18px; border-radius: 6px; font-size: 15px; cursor: pointer; }}
</style>
</head>
<body>
<h1>说话人像双盲主观评测 / Blind Talking-Head Quality Evaluation (24 Questions)</h1>
<p><strong>单一同质外部盲测说明 / Protocol:</strong> 请佩戴耳机观看每题的 4 段匿名视频（A/B/C/D，顺序已逐题随机打乱），按 1–5 分（1=很差, 3=一般, 5=极好）独立评价：
<b>口型同步 (Sync)</b>、<b>视觉自然度与口周清晰度 (Nat)</b>、<b>身份与轮廓保真 (ID)</b>。完成后点击页面底部按钮导出 JSON 结果回传。</p>
<div class="card">
  Evaluator ID (编号，如 EXT-01): <input id="eval_id" type="text" placeholder="EXT-01" style="padding:6px;width:180px;" />
  <span id="prog" style="margin-left:18px;font-weight:bold;color:#b91c1c;">Progress: 0 / 24</span>
</div>
<div id="questions"></div>
<div class="card">
  <button onclick="exportJson()">导出评分 JSON / Export Ratings JSON</button>
</div>
<script>
const ITEMS = {json.dumps(html_items, ensure_ascii=False)};
const LABELS = ["A", "B", "C", "D"];
const DIMS = [["sync", "Sync 口型同步"], ["nat", "Nat 视觉自然度"], ["id", "ID 身份保真"]];
const root = document.getElementById("questions");
ITEMS.forEach((it, idx) => {{
  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `<h3>${{it.qid}} (${{idx+1}}/24) — ${{it.group_hint}}</h3><div class="grid">` +
    LABELS.map(l => `<div class="arm-box"><div><b>Video ${{l}}</b></div><video controls loop preload="metadata" src="${{it.videos[l]}}"></video>` +
      DIMS.map(([dk, dl]) => `<label><span>${{dl}}</span><select data-q="${{it.qid}}" data-l="${{l}}" data-d="${{dk}}" onchange="updateProg()"><option value="">--</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option></select></label>`).join("") +
      `</div>`).join("") + `</div>`;
  root.appendChild(card);
}});
function updateProg() {{
  let done = 0;
  ITEMS.forEach(it => {{
    const sels = document.querySelectorAll(`select[data-q="${{it.qid}}"]`);
    if ([...sels].every(s => s.value !== "")) done++;
  }});
  document.getElementById("prog").textContent = `Progress: ${{done}} / ${{ITEMS.length}}`;
}}
function exportJson() {{
  const eid = document.getElementById("eval_id").value.trim();
  if (!eid) {{ alert("Please enter Evaluator ID (e.g. EXT-01)."); return; }}
  const ratings = [];
  let missing = 0;
  ITEMS.forEach(it => {{
    LABELS.forEach(l => {{
      const rec = {{ qid: it.qid, label: l }};
      DIMS.forEach(([dk]) => {{
        const v = document.querySelector(`select[data-q="${{it.qid}}"][data-l="${{l}}"][data-d="${{dk}}"]`).value;
        if (!v) missing++;
        rec[dk] = v ? parseInt(v, 10) : null;
      }});
      ratings.push(rec);
    }});
  }});
  if (missing > 0 && !confirm(`There are ${{missing}} unrated fields. Export anyway?`)) return;
  const blob = new Blob([JSON.stringify({{ evaluator_id: eid, submitted_at: new Date().toISOString(), ratings }}, null, 2)], {{type:"application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `mos_v2_${{eid}}.json`;
  a.click();
}}
</script>
</body>
</html>
"""
    (pub_dir / "index.html").write_text(html, encoding="utf-8")

    tar_path = EXP4 / "results/mos_v2_blind_kit.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(pub_dir, arcname="mos_v2_blind_eval")

    h_path = EXP4 / "results/hashes_mos_v2_kit.sha256"
    h_lines = [
        f"{sha256_file(tar_path)}  mos_v2_blind_kit.tar.gz",
        f"{sha256_file(key_path)}  mos_v2_blind_key_PRIVATE.json",
    ]
    h_path.write_text("\n".join(h_lines) + "\n", encoding="utf-8")
    print(f"Built MOS v2 blind kit: {tar_path} ({tar_path.stat().st_size / 1024**2:.1f} MiB), {len(key_rows)} questions x 4 arms = {len(key_rows)*4} videos.")


if __name__ == "__main__":
    main()
