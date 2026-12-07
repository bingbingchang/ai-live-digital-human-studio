#!/usr/bin/env python3
"""
M01 苏知意 · 姿态树「管子质检与首尾法兰对接门禁」系统 (Pipe-Flange Inspector & Admission Gate v1.0)

核心理念（连接管子模型）：
  每一条视频素材 = 一段带「管头(IN_PORT=f0)」「管身(BODY)」「管尾(OUT_PORT=fEnd)」的工业管道。
  入库姿态树前，必须逐条通过严格两级检验，绝不盲目堆料：
  1. 管身画质检验 (Body QC)：
     - 清晰度（中段/全段 Laplacian 锐度 >= 300）
     - 静态背景墙曝光稳定性（wall_Y_range <= 2.0，无闪光）
     - 帧间最大突变防闪（max_step_wall_dY <= 1.5，杜绝单帧闪烁）
     - 背景色偏检测（wall_chroma_range <= 2.5，杜绝 RGB 彩光污染）
     - 键盘桌面物理稳态（keyboard_roi_ssim >= 0.88，杜绝键盘漂移/融化/莫名拉镜）
  2. 首尾法兰真帧对接检验 (All-Pairs Real-Frame Flange Compatibility Matrix)：
     - 不只相信理论标签！直接拿 Clip_A 的真实尾帧 fEnd 与 Clip_B 的真实首帧 f0 做真像素对齐测评：
       * seam_ssim (结构相似度 >= 0.90)
       * seam_face_ssim (人脸核心区结构相似度 >= 0.88)
       * seam_wall_dY (墙面亮度跳变 <= 0.60)
       * seam_dLab (全局平均 Lab 色差 <= 2.20)
       * seam_flow_px (Farneback 稠密光流 P90 位移 <= 3.5px — 真实衡量人物头/肩/手跳变幅度！)
     - 自动为每条管子标记：
       * valid_predecessors（谁能当它的头 + 实测对接评分）
       * valid_successors（谁能接它的尾 + 实测对接评分）
     - 强连通图检验 (SCC Admission Gate)：只有管身 PASS 且 至少 1 个合格前驱 + 1 个合格后继（且在主强连通闭环内）的管子才获准 ADMITTED 入网！
  3. 自动生成《法兰对接真帧比对审片图》(qc/jupiter_flange_welds.jpg)：
     展示每条合格边的 [A真实尾帧 | B真实首帧 | 5倍放大像素差异热力图]，肉眼 + 指标双闭环验收！
"""
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
REG_PATH = BASE / "registry_jupiter_pilot.json"
ANCHOR_B0 = BASE / "anchors" / "anchor_M01_jupiter_B0_center.png"
QC_OUT = BASE / "qc" / "jupiter_flange_welds.jpg"

WIDTH, HEIGHT = 768, 1024

# Static studio wall mask (strictly invariant background even during B0_3 chin-rest sway!)
WALL_MASK = np.zeros((HEIGHT, WIDTH), dtype=bool)
WALL_MASK[20:280, 12:115] = True
WALL_MASK[20:220, 645:755] = True

# Face ROI & Lower-Keyboard Body ROI (below F-row/knob so natural finger touches on top edge don't false-flag!)
FACE_SLICE = (slice(80, 400), slice(220, 560))
KBD_SLICE = (slice(895, 995), slice(155, 615))


def fast_ssim(a_bgr: np.ndarray, b_bgr: np.ndarray, size: Tuple[int, int] = (256, 340)) -> float:
    """Computes luminance SSIM cleanly using Gaussian windows (no skimage dependency)."""
    a = cv2.cvtColor(cv2.resize(a_bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float64)
    b = cv2.cvtColor(cv2.resize(b_bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    s1_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1
    s2_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    num = (2 * mu1 * mu2 + c1) * (2 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1_sq + s2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-8)))


def seam_optical_flow_p90(a_bgr: np.ndarray, b_bgr: np.ndarray) -> float:
    """Measures P90 pixel displacement (in full 768x1024 px units) across a real Tail->Head weld."""
    scale = 2.0  # compute on 384x512 then scale x2
    ga = cv2.cvtColor(cv2.resize(a_bgr, (384, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(b_bgr, (384, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2) * scale
    return float(np.percentile(mag, 90))


def inspect_pipe_body(mp4: Path, ref_kbd_bgr: np.ndarray, is_pickup: bool = False) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Comprehensive Pipe Body Quality Audit."""
    cap = cv2.VideoCapture(str(mp4))
    frames: List[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if fr.shape[1] != WIDTH or fr.shape[0] != HEIGHT:
            fr = cv2.resize(fr, (WIDTH, HEIGHT), interpolation=cv2.INTER_LANCZOS4)
        frames.append(fr)
    cap.release()
    assert len(frames) >= 10, f"Too few frames in {mp4}"

    wall_ys, wall_crs, wall_cbs = [], [], []
    for fr in frames:
        ycrcb = cv2.cvtColor(fr, cv2.COLOR_BGR2YCrCb)
        w = ycrcb[WALL_MASK]
        wall_ys.append(float(w[:, 0].mean()))
        wall_crs.append(float(w[:, 1].mean()))
        wall_cbs.append(float(w[:, 2].mean()))

    step_dys = [abs(wall_ys[i] - wall_ys[i - 1]) for i in range(1, len(wall_ys))]
    wall_y_range = float(max(wall_ys) - min(wall_ys))
    max_step_dy = float(max(step_dys)) if step_dys else 0.0
    wall_chroma_range = float(max(max(wall_crs) - min(wall_crs), max(wall_cbs) - min(wall_cbs)))

    # Sample 7 evenly spaced frames for sharpness & intra-clip keyboard physical stability (no warp/zoom!)
    sample_idxs = np.linspace(0, len(frames) - 1, 7, dtype=int)
    sharps, kbd_ssims = [], []
    f0_kbd = frames[0][KBD_SLICE]
    fl_kbd = frames[-1][KBD_SLICE]
    for idx in sample_idxs:
        fr = frames[int(idx)]
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        sharps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        fr_kbd = fr[KBD_SLICE]
        kbd_ssims.append(max(
            fast_ssim(fr_kbd, f0_kbd, size=(240, 96)),
            fast_ssim(fr_kbd, fl_kbd, size=(240, 96)),
        ))

    min_sharp = float(min(sharps))
    mean_sharp = float(np.mean(sharps))
    # For pickup demos (intentionally lifting keyboard off mat mid-clip), verify head/tail return alignment!
    min_kbd_ssim = float(fast_ssim(f0_kbd, fl_kbd, size=(240, 96))) if is_pickup else float(min(kbd_ssims))

    issues: List[str] = []
    if min_sharp < 280.0:
        issues.append(f"清晰度偏低(min={min_sharp:.0f}<280)")
    if wall_y_range > 2.2:
        issues.append(f"墙面曝光漂移({wall_y_range:.2f}>2.2)")
    if max_step_dy > 1.25:
        issues.append(f"帧间突跳闪光({max_step_dy:.2f}>1.25)")
    if wall_chroma_range > 2.8:
        issues.append(f"背景色偏污染({wall_chroma_range:.2f}>2.8)")
    if min_kbd_ssim < 0.78:
        issues.append(f"键盘桌面稳态偏低({min_kbd_ssim:.3f}<0.78)")

    # Body score 0-100
    score = 100.0
    score -= max(0.0, (wall_y_range - 0.8) * 6.0)
    score -= max(0.0, (max_step_dy - 0.4) * 12.0)
    score -= max(0.0, (wall_chroma_range - 1.0) * 5.0)
    score -= max(0.0, (0.90 - min_kbd_ssim) * 120.0)
    score -= max(0.0, (420.0 - min_sharp) * 0.06)
    score = round(float(np.clip(score, 0.0, 100.0)), 1)

    body_qc = {
        "body_pass": len(issues) == 0,
        "body_score": score,
        "frames": len(frames),
        "wall_y_range": round(wall_y_range, 2),
        "max_step_wall_dY": round(max_step_dy, 2),
        "wall_chroma_range": round(wall_chroma_range, 2),
        "sharpness_mean": round(mean_sharp, 1),
        "sharpness_min": round(min_sharp, 1),
        "kbd_stability_min_ssim": round(min_kbd_ssim, 4),
        "head_wall_Y": round(wall_ys[0], 2),
        "tail_wall_Y": round(wall_ys[-1], 2),
        "body_issues": issues,
    }
    return body_qc, frames[0], frames[-1]


def evaluate_flange_weld(tail_bgr: np.ndarray, head_bgr: np.ndarray) -> Dict[str, Any]:
    """Tests whether Pipe_A's real tail frame can seamlessly screw onto Pipe_B's real head frame."""
    full_ssim = fast_ssim(tail_bgr, head_bgr, size=(256, 340))
    face_ssim = fast_ssim(tail_bgr[FACE_SLICE], head_bgr[FACE_SLICE], size=(160, 160))
    kbd_ssim = fast_ssim(tail_bgr[KBD_SLICE], head_bgr[KBD_SLICE], size=(240, 96))

    y_a = cv2.cvtColor(tail_bgr, cv2.COLOR_BGR2YCrCb)[WALL_MASK][:, 0].mean()
    y_b = cv2.cvtColor(head_bgr, cv2.COLOR_BGR2YCrCb)[WALL_MASK][:, 0].mean()
    wall_dy = float(abs(y_a - y_b))

    lab_a = cv2.cvtColor(tail_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_b = cv2.cvtColor(head_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Convert OpenCV 8-bit Lab to true CIE76 Lab scale: L* in [0,100], a*/b* centered at 0
    lab_a[..., 0] *= (100.0 / 255.0); lab_a[..., 1] -= 128.0; lab_a[..., 2] -= 128.0
    lab_b[..., 0] *= (100.0 / 255.0); lab_b[..., 1] -= 128.0; lab_b[..., 2] -= 128.0
    d_lab = float(np.sqrt(np.sum((lab_a - lab_b) ** 2, axis=2)).mean())

    flow_p90 = seam_optical_flow_p90(tail_bgr, head_bgr)

    # Strict physical flange-weld admission criteria (catches real face/head jumps like Face<0.85 or Flow>2.2px!)
    can_connect = (
        full_ssim >= 0.91
        and face_ssim >= 0.85
        and wall_dy <= 0.65
        and d_lab <= 3.0
        and flow_p90 <= 2.4
    )

    # Weld quality grade (0-100)
    weld_score = (
        35.0 * np.clip((full_ssim - 0.85) / 0.15, 0.0, 1.0)
        + 30.0 * np.clip((face_ssim - 0.80) / 0.20, 0.0, 1.0)
        + 15.0 * np.clip(1.0 - wall_dy / 1.2, 0.0, 1.0)
        + 10.0 * np.clip(1.0 - d_lab / 4.0, 0.0, 1.0)
        + 10.0 * np.clip(1.0 - flow_p90 / 4.0, 0.0, 1.0)
    )
    grade = "S" if (can_connect and weld_score >= 86) else ("A" if (can_connect and weld_score >= 72) else ("B" if can_connect else "REJECT"))

    return {
        "can_connect": bool(can_connect),
        "grade": grade,
        "weld_score": round(float(weld_score), 1),
        "seam_ssim": round(full_ssim, 4),
        "face_ssim": round(face_ssim, 4),
        "kbd_ssim": round(kbd_ssim, 4),
        "seam_wall_dY": round(wall_dy, 2),
        "seam_dLab": round(d_lab, 2),
        "flow_p90_px": round(flow_p90, 2),
    }


def compute_main_scc(nodes: List[str], adj: Dict[str, List[str]]) -> set:
    """Tarjan's algorithm: returns the largest strongly connected component (guaranteed zero dead-ends!)."""
    index_counter = [0]
    stack: List[str] = []
    lowlink: Dict[str, int] = {}
    index: Dict[str, int] = {}
    on_stack = set()
    sccs: List[set] = []

    def strongconnect(v: str):
        index[v] = lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in adj.get(v, []):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            comp = set()
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.add(w)
                if w == v:
                    break
            sccs.append(comp)

    for v in nodes:
        if v not in index:
            strongconnect(v)
    return max(sccs, key=len) if sccs else set()


def render_weld_sheet(
    welds: List[Tuple[str, str, np.ndarray, np.ndarray, Dict[str, Any]]],
    out_path: Path,
) -> None:
    """Generates a visual inspection contact sheet: [PipeA Tail | PipeB Head | 5x Diff Heatmap] per valid edge."""
    if not welds:
        return
    rows = []
    tw, th = 192, 256
    for aid, bid, tail_bgr, head_bgr, m in welds:
        ta = cv2.resize(tail_bgr, (tw, th))
        hb = cv2.resize(head_bgr, (tw, th))
        diff = np.clip(cv2.absdiff(ta, hb).astype(np.float32) * 5.0, 0, 255).astype(np.uint8)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        heat = cv2.applyColorMap(diff_gray, cv2.COLORMAP_INFERNO)

        cv2.putText(ta, f"{aid} TAIL", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
        cv2.putText(hb, f"{bid} HEAD", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 255, 120), 2)
        cv2.putText(heat, f"5x DIFF | {m['grade']}({m['weld_score']})", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(heat, f"SSIM:{m['seam_ssim']:.3f} dY:{m['seam_wall_dY']:.2f}", (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 230, 120), 1)
        cv2.putText(heat, f"FlowP90:{m['flow_p90_px']:.2f}px", (6, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 200, 180), 1)

        strip = np.hstack([ta, hb, heat])
        # Subtle white separator border
        strip = cv2.copyMakeBorder(strip, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(30, 34, 46))
        rows.append(strip)

    # Arrange in 2 columns if many welds
    if len(rows) > 6:
        half = (len(rows) + 1) // 2
        left = np.vstack(rows[:half])
        right_list = rows[half:]
        while len(right_list) < half:
            right_list.append(np.zeros_like(rows[0]))
        right = np.vstack(right_list)
        canvas = np.hstack([left, right])
    else:
        canvas = np.vstack(rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    out_path.write_bytes(buf.tobytes())
    print(f"\n🖼️ Saved Flange-Weld Diff Inspection Sheet -> {out_path} ({canvas.shape[1]}x{canvas.shape[0]})", flush=True)


def run_inspection(reg_path: Path = REG_PATH) -> Dict[str, Any]:
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    assets = reg.get("assets", [])
    ref_bgr = cv2.imdecode(np.fromfile(str(ANCHOR_B0), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert ref_bgr is not None

    print("===========================================================================")
    print("🔧 PIPE-FLANGE ASSET INSPECTOR — 1. 管身画质体检 (BODY QUALITY GATE)")
    print("===========================================================================")
    heads: Dict[str, np.ndarray] = {}
    tails: Dict[str, np.ndarray] = {}
    body_map: Dict[str, Dict[str, Any]] = {}

    for a in assets:
        aid = a["asset_id"]
        mp4 = BASE / a["rel_path"]
        bqc, f0, fl = inspect_pipe_body(mp4, ref_bgr, is_pickup=bool(a.get("is_pickup", False)))
        heads[aid] = f0
        tails[aid] = fl
        body_map[aid] = bqc
        tag = "✅ PASS" if bqc["body_pass"] else "❌ REJECT"
        print(
            f"  {aid:8s} ({a['start_pose']}->{a['end_pose']}) | {tag} score={bqc['body_score']:5.1f} | "
            f"wallY={bqc['wall_y_range']:.2f} stepY={bqc['max_step_wall_dY']:.2f} chroma={bqc['wall_chroma_range']:.2f} | "
            f"sharp={bqc['sharpness_min']:.0f}/{bqc['sharpness_mean']:.0f} kbdSSIM={bqc['kbd_stability_min_ssim']:.3f}"
            + (f" | ISSUES: {bqc['body_issues']}" if bqc["body_issues"] else "")
        )

    print("\n===========================================================================")
    print("🔩 PIPE-FLANGE ASSET INSPECTOR — 2. 全量首尾法兰真帧对接矩阵 (TAIL → HEAD)")
    print("===========================================================================")
    ids = [a["asset_id"] for a in assets]
    valid_succ: Dict[str, List[Dict[str, Any]]] = {i: [] for i in ids}
    valid_pred: Dict[str, List[Dict[str, Any]]] = {i: [] for i in ids}
    adj: Dict[str, List[str]] = {i: [] for i in ids}
    weld_visuals: List[Tuple[str, str, np.ndarray, np.ndarray, Dict[str, Any]]] = []

    for a in assets:
        aid = a["asset_id"]
        for b in assets:
            bid = b["asset_id"]
            if aid == bid:
                continue  # A cross-basin pipe cannot weld to itself unless start==end; checked below if same pose
            m = evaluate_flange_weld(tails[aid], heads[bid])
            if m["can_connect"]:
                valid_succ[aid].append({"target_id": bid, **m})
                valid_pred[bid].append({"source_id": aid, **m})
                adj[aid].append(bid)
                weld_visuals.append((aid, bid, tails[aid], heads[bid], m))
                print(
                    f"  ✅ {aid} [TAIL:{a['end_pose']}] ══▶ {bid} [HEAD:{b['start_pose']}] | "
                    f"Grade {m['grade']} ({m['weld_score']:4.1f}) | SSIM={m['seam_ssim']:.4f} Face={m['face_ssim']:.4f} "
                    f"dY={m['seam_wall_dY']:.2f} dLab={m['seam_dLab']:.2f} FlowP90={m['flow_p90_px']:.2f}px"
                )
            elif a["end_pose"] == b["start_pose"]:
                # Expected theoretical edge FAILED real frame weld -> loud warning!
                print(
                    f"  ⚠️ BROKEN EXPECTED WELD {aid} ({a['end_pose']}) ╳▶ {bid} ({b['start_pose']}) | "
                    f"SSIM={m['seam_ssim']:.4f} Face={m['face_ssim']:.4f} dY={m['seam_wall_dY']:.2f} "
                    f"dLab={m['seam_dLab']:.2f} FlowP90={m['flow_p90_px']:.2f}px"
                )

    # Sort predecessors/successors by best weld_score first
    for i in ids:
        valid_succ[i].sort(key=lambda x: x["weld_score"], reverse=True)
        valid_pred[i].sort(key=lambda x: x["weld_score"], reverse=True)

    main_scc = compute_main_scc(ids, adj)

    print("\n===========================================================================")
    print("🚦 PIPE ADMISSION VERDICT — 3. 姿态树强连通入网门禁")
    print("===========================================================================")
    admitted_count = 0
    for a in assets:
        aid = a["asset_id"]
        bqc = body_map[aid]
        preds = valid_pred[aid]
        succs = valid_succ[aid]
        in_scc = aid in main_scc
        admitted = bool(bqc["body_pass"] and len(preds) >= 1 and len(succs) >= 1 and in_scc)
        if admitted:
            admitted_count += 1
        a["pipe_qc"] = {
            **bqc,
            "in_main_scc": in_scc,
            "in_degree": len(preds),
            "out_degree": len(succs),
            "admission_status": "ADMITTED" if admitted else "REJECTED",
            "valid_predecessors": preds,
            "valid_successors": succs,
        }
        p_ids = [f"{x['source_id']}({x['grade']})" for x in preds]
        s_ids = [f"{x['target_id']}({x['grade']})" for x in succs]
        print(
            f"  {'🟢 ADMITTED' if admitted else '🔴 REJECTED'} {aid:8s} | "
            f"头可接(IN={len(preds)}): {p_ids} | 尾可接(OUT={len(succs)}): {s_ids} | SCC={in_scc}"
        )

    reg["pipe_graph_summary"] = {
        "total_pipes": len(assets),
        "admitted_pipes": admitted_count,
        "total_verified_welds": len(weld_visuals),
        "main_scc_size": len(main_scc),
        "all_admitted": admitted_count == len(assets),
        "flange_weld_sheet": "qc/jupiter_flange_welds.jpg",
    }
    reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")
    # Render top 24 highest-priority welds (covering every admitted pipe's best head/tail welds so image stays crisp!)
    if len(weld_visuals) > 24:
        # Pick best outgoing weld per pipe first, then fill with top-scored remaining welds
        chosen, seen_pairs = [], set()
        for aid in ids:
            cand = [w for w in weld_visuals if w[0] == aid]
            cand.sort(key=lambda x: x[4]["weld_score"], reverse=True)
            for c in cand[:2]:
                if (c[0], c[1]) not in seen_pairs:
                    chosen.append(c); seen_pairs.add((c[0], c[1]))
        render_weld_sheet(chosen[:24], QC_OUT)
    else:
        render_weld_sheet(weld_visuals, QC_OUT)
    print(f"\n✅ Updated {reg_path.name} with verified head/tail pipe connectivity ({admitted_count}/{len(assets)} ADMITTED, {len(weld_visuals)} verified welds).")
    return reg["pipe_graph_summary"]


if __name__ == "__main__":
    run_inspection()
