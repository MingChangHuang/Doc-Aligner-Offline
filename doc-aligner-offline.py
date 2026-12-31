# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 10:28:23 2026

@author: user
"""

"""
單據助手 V0.16（DocAligner 四角順序修正版）
- 優先使用本機 onnxruntime 執行 DocAligner（支援 4 點座標輸出與熱圖輸出）
- 若 ONNX 載入、推論或輸出解析失敗，會在 Log 明確印出詳細原因後退回 OpenCV
- 保留「保持方正」核取方塊（預設不開啟）、手動四角預覽與面積均衡合併
"""
import os
from threading import Thread
import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, BooleanVar, Listbox, SINGLE, END

import cv2
import numpy as np

try:
    import onnxruntime as ort
    _ORT_IMPORT_ERR = None
except Exception as e:
    ort = None
    _ORT_IMPORT_ERR = f"{type(e).__name__}: {e}"

IMAGE_FILETYPES = [
    ("圖片檔案", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
    ("所有檔案", "*.*"),
]
ONNX_FILETYPES = [
    ("ONNX 模型", "*.onnx"),
    ("所有檔案", "*.*"),
]
BATCH_MIN_CONFIDENCE = 0.24

# --- 基礎工具函式 ---
def imread_cn(f):
    try:
        data = np.fromfile(f, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    try:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def imwrite_cn(f, img):
    if img is None or getattr(img, "size", 0) == 0:
        return False
    ext = os.path.splitext(f)[1].lower() or ".jpg"
    if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"):
        ext = ".jpg"
        f = os.path.splitext(f)[0] + ext
    try:
        ok, enc = cv2.imencode(ext, img)
    except cv2.error:
        return False
    if not ok or enc is None:
        return False
    try:
        enc.tofile(f)
    except OSError:
        return False
    return True


def unique_path(path):
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    i = 1
    while os.path.exists(f"{base}_{i}{ext}"):
        i += 1
    return f"{base}_{i}{ext}"


def adjust_brightness(image, beta=15):
    beta = int(np.clip(beta, -100, 100))
    if beta == 0:
        return image
    return cv2.convertScaleAbs(image, alpha=1.0, beta=beta)


# --- 功能 A 核心：裁切與變換邏輯 ---
def order_points(pts):
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def repair_quad(pts, w=None, h=None):
    """DocAligner 熱圖通道本身就是 TL,TR,BR,BL 順序，不可再用角度重排。
    文件貼邊/出框時某角會被預測到另一角附近，角度重排會產生蝴蝶結（對角線）。
    這裡保留通道順序，檢查凸性與邊長，壞角用平行四邊形關係補回。"""
    q = np.asarray(pts, dtype=np.float64).reshape(4, 2).copy()
    def ok(qq):
        if not cv2.isContourConvex(qq.astype(np.float32)):
            return False
        sides = [np.linalg.norm(qq[(i+1)%4]-qq[i]) for i in range(4)]
        diag = np.hypot(w or 1000, h or 1000)
        return min(sides) > diag*0.03
    if ok(q):
        return q.astype(np.float32)
    # 逐一嘗試用其他三角補壞角，挑對邊長度最接近（最像矩形文件）的候選
    best, best_score = None, None
    for i in range(4):
        cand = q.copy()
        cand[i] = q[i-1] + q[(i+1)%4] - q[(i+2)%4]
        if w and h:
            cand[i,0] = np.clip(cand[i,0], 0, w-1); cand[i,1] = np.clip(cand[i,1], 0, h-1)
        if not ok(cand):
            continue
        sides = [np.linalg.norm(cand[(j+1)%4]-cand[j]) for j in range(4)]
        score = abs(np.log(sides[0]/max(sides[2],1))) + abs(np.log(sides[1]/max(sides[3],1)))
        if best_score is None or score < best_score:
            best, best_score = cand, score
    if best is not None:
        return best.astype(np.float32)
    # 全部補法都失敗才退回角度排序
    return order_points(q)

def shrink_quad(pts, ratio=0.0):
    """ratio < 0 代表微微外擴留白，避免切到單據邊緣。"""
    rect = np.asarray(pts, dtype=np.float32).reshape(4,2)
    ratio = float(np.clip(ratio, -0.05, 0.45))
    if ratio == 0:
        return rect
    center = rect.mean(axis=0)
    return center + (rect - center) * (1.0 - ratio)


def four_point_transform(image, pts):
    rect = repair_quad(pts, image.shape[1], image.shape[0])
    (tl, tr, br, bl) = rect
    w = max(1, int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))))
    h = max(1, int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _rect_angle(quad):
    """由四邊平均方向估計紙張旋轉角（度，限 ±20）。"""
    q = np.asarray(quad, float)
    angs = []
    for i in range(4):
        d = q[(i + 1) % 4] - q[i]
        a = np.degrees(np.arctan2(d[1], d[0]))
        angs.append((a + 45.0) % 90.0 - 45.0)
    return float(np.clip(np.median(angs), -20.0, 20.0))


def rect_deskew_crop(image, quad, pad_ratio=0.006):
    """保持方正的裁切：只依紙張傾斜角把影像「轉正」（純旋轉，不做透視拉伸）。"""
    img = _ensure_bgr(image)
    h, w = img.shape[:2]
    q = repair_quad(quad, w, h)
    ang = _rect_angle(q)
    if abs(ang) < 0.3:
        rot, qr = img, q
    else:
        c = q.mean(axis=0)
        M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0)
        cs, sn = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sn + w * cs), int(h * cs + w * sn)
        M[0, 2] += nw / 2 - c[0]
        M[1, 2] += nh / 2 - c[1]
        rot = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        qr = cv2.transform(q.reshape(1, 4, 2), M).reshape(4, 2)
    rh, rw = rot.shape[:2]
    pad = int(round(min(rh, rw) * pad_ratio))
    x0 = int(max(0, np.floor(qr[:, 0].min()) - pad))
    y0 = int(max(0, np.floor(qr[:, 1].min()) - pad))
    x1 = int(min(rw, np.ceil(qr[:, 0].max()) + pad + 1))
    y1 = int(min(rh, np.ceil(qr[:, 1].max()) + pad + 1))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return rot
    return rot[y0:y1, x0:x1]


def _ensure_bgr(img):
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


# --- DocAligner 純離線 ONNX 推理（含完整診斷訊息） ---
_ORT_SESSION = None
_ORT_MODEL_PATH = None
_ORT_FAILED_PATHS = {}


def resolve_docaligner_onnx_path(custom_path=None):
    candidates = []
    if custom_path and custom_path.strip():
        candidates.append(custom_path.strip())
    env_p = os.environ.get("DOCALIGNER_ONNX_PATH", "").strip()
    if env_p:
        candidates.append(env_p)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates.extend([
        os.path.join(base_dir, "models", "docaligner.onnx"),
        os.path.join(base_dir, "models", "fastvit_sa24_h_e_bifpn_256_fp32.onnx"),
        os.path.join(base_dir, "models", "lcnet100_h_e_bifpn_256_fp32.onnx"),
    ])
    for p in candidates:
        if os.path.isfile(p):
            return os.path.abspath(p)
    return None


def _get_ort_session(custom_path=None):
    global _ORT_SESSION, _ORT_MODEL_PATH
    if ort is None:
        return None, f"未安裝或匯入 onnxruntime 失敗（{_ORT_IMPORT_ERR}）"

    if custom_path and custom_path.strip() and not os.path.isfile(custom_path.strip()):
        return None, f"指定的 ONNX 檔案不存在：{custom_path.strip()}"

    model_path = resolve_docaligner_onnx_path(custom_path)
    if not model_path:
        return None, "找不到本機 ONNX 權重檔（請確認路徑或 models/ 資料夾）"

    if _ORT_SESSION is not None and _ORT_MODEL_PATH == model_path:
        return _ORT_SESSION, f"已快取載入：{os.path.basename(model_path)}"

    if model_path in _ORT_FAILED_PATHS:
        return None, f"先前載入失敗：{_ORT_FAILED_PATHS[model_path]}"

    avail = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail] or ["CPUExecutionProvider"]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        _ORT_SESSION = sess
        _ORT_MODEL_PATH = model_path
        used = sess.get_providers()
        return sess, f"成功載入：{os.path.basename(model_path)}，providers={used}"
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        _ORT_FAILED_PATHS[model_path] = err
        return None, f"ONNX 載入失敗（{model_path}）：{err}"


def _heatmap_to_quad(heatmaps, w_orig, h_orig):
    """將 (4, H, W) 角點熱圖轉回原圖四角座標。回傳 (quad, detail)。"""
    hm = np.squeeze(heatmaps)
    if hm.ndim != 3:
        return None, f"熱圖維度不符（預期 3D，實際 {hm.shape}）"
    if hm.shape[0] != 4 and hm.shape[-1] == 4:
        hm = np.transpose(hm, (2, 0, 1))
    if hm.shape[0] != 4:
        return None, f"熱圖通道數不符（預期 4 通道，實際 shape={hm.shape}）"
    _, hh, hw = hm.shape
    pts = []
    for i in range(4):
        m = hm[i].astype(np.float32)
        m = np.maximum(m, 0.0)
        max_v = float(m.max())
        if max_v <= 1e-6:
            return None, f"熱圖第 {i} 通道全為 0（max={max_v:.2e}）"
        mask_u8 = (m / max_v > 0.45).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            mom = cv2.moments(c)
            if mom["m00"] > 1e-5:
                cx = mom["m10"] / mom["m00"]
                cy = mom["m01"] / mom["m00"]
            else:
                _, _, _, max_loc = cv2.minMaxLoc(m)
                cx, cy = float(max_loc[0]), float(max_loc[1])
        else:
            _, _, _, max_loc = cv2.minMaxLoc(m)
            cx, cy = float(max_loc[0]), float(max_loc[1])
        pts.append([cx * (w_orig / float(hw)), cy * (h_orig / float(hh))])
    return repair_quad(np.asarray(pts, dtype=np.float32), w_orig, h_orig), f"熱圖解析成功 shape={hm.shape}"


def detect_quad_docaligner_offline(img, custom_onnx_path=None):
    """純離線 DocAligner ONNX 推論；回傳 (quad_or_None, detail_message)。"""
    sess, load_msg = _get_ort_session(custom_onnx_path)
    if sess is None:
        return None, load_msg

    inp = sess.get_inputs()[0]
    shape = inp.shape
    h_in = shape[2] if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0 else 256
    w_in = shape[3] if len(shape) == 4 and isinstance(shape[3], int) and shape[3] > 0 else 256

    h_orig, w_orig = img.shape[:2]
    # DocAligner 對文件方向敏感：四個方向都推論，取熱圖信心最高者，
    # 信心太低（min < 0.03）視為模型沒抓到，退回 OpenCV 備援。
    best = None  # (score, quad, detail)
    for k in range(4):
        im = np.rot90(img, -k) if k else img
        hh, ww = im.shape[:2]
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (w_in, h_in), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        blob = np.transpose(resized, (2, 0, 1))[None, ...]
        try:
            outputs = sess.run(None, {inp.name: blob})
        except Exception as e:
            return None, f"ONNX 推論失敗：{type(e).__name__}: {e}"
        if not outputs:
            continue
        out = np.asarray(outputs[0])
        if out.size == 8:
            if k:
                continue
            pts = out.reshape(4, 2).astype(np.float32)
            if float(np.max(np.abs(pts))) <= 1.5:
                pts[:, 0] *= w_orig; pts[:, 1] *= h_orig
            else:
                pts[:, 0] *= (w_orig / float(w_in)); pts[:, 1] *= (h_orig / float(h_in))
            return repair_quad(pts, w_orig, h_orig), f"點回歸成功 out.shape={out.shape}"
        hm = np.squeeze(out)
        if hm.ndim != 3 or hm.shape[0] != 4:
            continue
        conf = [float(hm[i].max()) for i in range(4)]
        score = min(conf)
        quad, hm_msg = _heatmap_to_quad(out, ww, hh)
        if quad is None:
            continue
        q = np.asarray(quad, dtype=np.float64)
        if k == 1:
            q = np.column_stack([q[:, 1], (h_orig - 1) - q[:, 0]])
        elif k == 2:
            q = np.column_stack([(w_orig - 1) - q[:, 0], (h_orig - 1) - q[:, 1]])
        elif k == 3:
            q = np.column_stack([(w_orig - 1) - q[:, 1], q[:, 0]])
        q = order_points(q.astype(np.float32)) if k else repair_quad(q, w_orig, h_orig)
        detail = f"{hm_msg} rot={k*90} conf={[round(c,3) for c in conf]}"
        if best is None or score > best[0]:
            best = (score, q, detail)
    if best is not None and best[0] >= 0.03:
        return best[1].astype(np.float32), best[2]
    if best is not None:
        return None, f"ONNX 信心太低 score={best[0]:.3f}（{best[2]}）"
    return None, "ONNX 無可用輸出"


# --- 傳統 CV 備援偵測 ---
def _is_likely_full_frame_doc(gray):
    h, w = gray.shape[:2]
    border = max(4, int(min(h, w) * 0.03))
    border_mean = np.mean([
        gray[:border, :].mean(), gray[-border:, :].mean(),
        gray[:, :border].mean(), gray[:, -border:].mean()
    ])
    center_median = np.median(gray[h // 4:3 * h // 4, w // 4:3 * w // 4])
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    border_edge_ratio = (
        edges[:border, :].mean() + edges[-border:, :].mean() +
        edges[:, :border].mean() + edges[:, -border:].mean()
    ) / (4.0 * 255.0)
    return bool(border_mean > 155 and border_edge_ratio < 0.16 and center_median > 155 and abs(center_median - border_mean) < 35)


def _score_candidate(pts, img_w, img_h, is_quad, fill_ratio=1.0, full_frame_doc=False):
    rect = order_points(pts)
    area = cv2.contourArea(rect)
    area_ratio = area / float(img_w * img_h)
    max_ratio = 0.998 if full_frame_doc else 0.975
    if area_ratio < 0.05 or area_ratio > max_ratio:
        return -1.0
    sides = [np.linalg.norm(rect[(i + 1) % 4] - rect[i]) for i in range(4)]
    if min(sides) < min(img_w, img_h) * 0.08:
        return -1.0
    cx, cy = rect.mean(axis=0)
    dist_center = np.hypot((cx - img_w * 0.5) / img_w, (cy - img_h * 0.5) / img_h)
    center_score = max(0.0, 1.0 - dist_center * 1.0)
    quad_bonus = 0.35 if is_quad else 0.0
    score = min(area_ratio, 0.85) * 1.2 + float(np.clip(fill_ratio, 0.0, 1.0)) * 0.8 + center_score * 0.35 + quad_bonus
    if not full_frame_doc and area_ratio > 0.6:
        score -= (area_ratio - 0.6) * 3.0  # 非滿版文件時，過大框多半是背景/桌面
    return score


def _extract_masks(small):
    h, w = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    k = max(3, int(min(h, w) * 0.025) | 1)
    k2 = max(3, int(min(h, w) * 0.035) | 1)
    masks = []
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    lab_f = lab.astype(float)
    chroma = np.sqrt((lab_f[:, :, 1] - 128) ** 2 + (lab_f[:, :, 2] - 128) ** 2)
    for sat_t, val_t in ((45, 110), (60, 95), (35, 130)):
        pm = ((hsv[:, :, 1] < sat_t) & (hsv[:, :, 2] > val_t)).astype(np.uint8) * 255
        pm = cv2.morphologyEx(pm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k2, k2)))
        masks.append(pm)
    for chroma_t in (12, 18, 24):
        m = np.where((chroma < chroma_t) & (lab[:, :, 0] > 100), 255, 0).astype(np.uint8)
        masks.append(cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k2, k2))))
    edges = cv2.Canny(blur, 35, 120)
    masks.append(cv2.morphologyEx(cv2.dilate(edges, np.ones((5, 5), np.uint8)), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)))
    for ch in (1, 2):
        _, cm = cv2.threshold(cv2.GaussianBlur(lab[:, :, ch], (7, 7), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        masks.extend([cm, 255 - cm])
    return masks


def refine_quad_edges(img, quad, search_radius=None):
    img = _ensure_bgr(img)
    lab = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32), (3, 3), 0)
    h, w = lab.shape[:2]
    quad = order_points(quad).astype(float)
    orig_area = cv2.contourArea(quad.astype(np.float32))
    diag = np.hypot(w, h)
    radius = search_radius or int(np.clip(diag * 0.02, 10, 60))
    offsets = np.arange(-radius, radius + 1, dtype=float)
    lines = []
    refined_any = False
    for i in range(4):
        p1, p2 = quad[i], quad[(i + 1) % 4]
        edge = p2 - p1
        length = np.linalg.norm(edge)
        coarse = ((p1 + p2) / 2, edge / length if length > 0 else np.array([1.0, 0.0]))
        if length < 20:
            lines.append(coarse)
            continue
        direction = edge / length
        normal = np.array([-direction[1], direction[0]])
        ts = np.linspace(0.08, 0.92, 48)
        base = p1[None, :] + ts[:, None] * edge[None, :]
        xs = (base[:, [0]] + offsets[None, :] * normal[0]).astype(np.float32)
        ys = (base[:, [1]] + offsets[None, :] * normal[1]).astype(np.float32)
        profs = [cv2.remap(lab[:, :, ch], xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for ch in range(3)]
        strength = np.linalg.norm(np.gradient(np.stack(profs, axis=2), axis=1), axis=2)
        idx = np.argmax(strength, axis=1)
        best = strength[np.arange(len(ts)), idx]
        pts, wts = [], []
        for k in range(len(ts)):
            if best[k] >= 4:
                pts.append(base[k] + normal * offsets[idx[k]])
                wts.append(min(float(best[k]), 60.0))
        if len(pts) < 10:
            lines.append(coarse)
            continue
        c = np.average(pts, axis=0, weights=wts)
        d = np.asarray(pts) - c
        _, eigvec = np.linalg.eigh((d * np.asarray(wts)[:, None]).T @ d)
        lines.append((c, eigvec[:, -1]))
        refined_any = True
    refined = []
    max_move = max(40.0, diag * 0.045)
    for i in range(4):
        p1, d1 = lines[i - 1]
        p2, d2 = lines[i]
        mat = np.column_stack([d1, -d2])
        if abs(np.linalg.det(mat)) < 1e-6:
            refined.append(quad[i])
            continue
        pt = p1 + np.linalg.solve(mat, p2 - p1)[0] * d1
        if np.linalg.norm(pt - quad[i]) > max_move:
            pt = quad[i]
        refined.append(pt)
    refined = np.asarray(refined, np.float32)
    refined[:, 0] = np.clip(refined[:, 0], 0, w - 1)
    refined[:, 1] = np.clip(refined[:, 1], 0, h - 1)
    refined = order_points(refined)
    if not cv2.isContourConvex(refined) or (orig_area > 0 and cv2.contourArea(refined) < orig_area * 0.6):
        return order_points(quad), False
    return refined, refined_any


def _quad_geometry_ok(q):
    """文件四角合理性：對邊比例、內角、長寬比、bbox 填充率。"""
    q = np.asarray(q, dtype=np.float64).reshape(4, 2)
    if not cv2.isContourConvex(q.astype(np.float32)):
        return False
    sides = [np.linalg.norm(q[(i+1)%4]-q[i]) for i in range(4)]
    if min(sides) < 20:
        return False
    if max(sides[0],sides[2])/max(min(sides[0],sides[2]),1) > 2.2: return False
    if max(sides[1],sides[3])/max(min(sides[1],sides[3]),1) > 2.2: return False
    w_avg=(sides[0]+sides[2])/2; h_avg=(sides[1]+sides[3])/2
    if max(w_avg,h_avg)/max(min(w_avg,h_avg),1) > 3.2: return False
    for i in range(4):
        v1=q[i-1]-q[i]; v2=q[(i+1)%4]-q[i]
        cosang=np.dot(v1,v2)/max(np.linalg.norm(v1)*np.linalg.norm(v2),1e-6)
        ang=np.degrees(np.arccos(np.clip(cosang,-1,1)))
        if ang < 50 or ang > 130: return False
    x,y,bw,bh=cv2.boundingRect(q.astype(np.int32))
    if bw*bh<=0 or cv2.contourArea(q.astype(np.float32))/(bw*bh) < 0.55: return False
    return True


def _find_inner_quad(img, outer):
    """外框可能是墊子/桌面時，在框內找內層文件矩形（證件、存摺）。"""
    h,w=img.shape[:2]
    x,y,bw,bh=cv2.boundingRect(np.asarray(outer,np.int32))
    x1,y1=max(0,x),max(0,y); x2,y2=min(w,x+bw),min(h,y+bh)
    if x2-x1<80 or y2-y1<80: return None
    roi=img[y1:y2,x1:x2]
    gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    gray=cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(gray,50,150)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    cnts,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    outer_area=cv2.contourArea(np.asarray(outer,np.float32))
    best=None; best_area=0
    for c in cnts:
        a=cv2.contourArea(c)
        if a < outer_area*0.04 or a > outer_area*0.65: continue
        peri=cv2.arcLength(c,True)
        approx=cv2.approxPolyDP(c,0.02*peri,True)
        if len(approx)!=4 or not cv2.isContourConvex(approx): continue
        q=approx.reshape(4,2).astype(np.float32)+np.array([x1,y1],np.float32)
        q=order_points(q)
        if not _quad_geometry_ok(q): continue
        sides=[np.linalg.norm(q[(i+1)%4]-q[i]) for i in range(4)]
        ratio=max((sides[0]+sides[2])/2,(sides[1]+sides[3])/2)/max(min((sides[0]+sides[2])/2,(sides[1]+sides[3])/2),1)
        if ratio < 1.15 or ratio > 2.4: continue
        if a>best_area: best,best_area=q,a
    return best


def detect_document_quad_ex(img, shrink_ratio=-0.015, custom_onnx_path=None):
    img = _ensure_bgr(img)
    if img is None or img.size == 0:
        return None, False, 0.0, "none", "影像無效"
    h_orig, w_orig = img.shape[:2]

    # 1. DocAligner 純離線 ONNX 優先
    ai_quad, ai_detail = detect_quad_docaligner_offline(img, custom_onnx_path=custom_onnx_path)
    if ai_quad is not None:
        quad_src = repair_quad(ai_quad, w_orig, h_orig)
        area_ratio = cv2.contourArea(quad_src) / float(max(h_orig * w_orig, 1))
        is_convex = cv2.isContourConvex(quad_src)
        if 0.015 <= area_ratio <= 0.99 and is_convex and _quad_geometry_ok(quad_src):
            engine_tag = "docaligner-onnx"
            # 小證件（佔比 < 15%）外擴 ROI 再跑一次 ONNX 精修角點
            if area_ratio < 0.15:
                x, y, bw, bh = cv2.boundingRect(quad_src.astype(np.int32))
                pad_x = int(bw * 0.30)
                pad_y = int(bh * 0.30)
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(w_orig, x + bw + pad_x)
                y2 = min(h_orig, y + bh + pad_y)
                if (x2 - x1) >= 32 and (y2 - y1) >= 32:
                    roi = img[y1:y2, x1:x2]
                    roi_quad, roi_detail = detect_quad_docaligner_offline(roi, custom_onnx_path=custom_onnx_path)
                    if roi_quad is not None:
                        refined = roi_quad.astype(np.float32) + np.array([x1, y1], dtype=np.float32)
                        refined = repair_quad(refined, w_orig, h_orig)
                        ref_area = cv2.contourArea(refined) / float(max(h_orig * w_orig, 1))
                        if 0.012 <= ref_area <= 0.99 and 0.4*area_ratio <= ref_area <= 2.5*area_ratio and _quad_geometry_ok(refined):
                            quad_src = refined
                            area_ratio = ref_area
                            engine_tag = "docaligner-onnx-roi"
                            ai_detail = f"{ai_detail} -> roi({roi_detail})"
            # 內層搜尋只在外框過大（疑似墊子/桌面）時啟用，
            # 且內框面積至少為外框 30%，避免把文件內的表格誤認成文件。
            if False and area_ratio > 0.25:  # 內層搜尋誤裁文件內表格，暫停用
                inner = _find_inner_quad(img, quad_src)
                if inner is not None:
                    inner_ratio = cv2.contourArea(inner) / float(max(h_orig * w_orig, 1))
                    if inner_ratio >= 0.3 * area_ratio:
                        quad_src = inner
                        area_ratio = inner_ratio
                        engine_tag = engine_tag + "-inner"
            quad = shrink_quad(quad_src, ratio=shrink_ratio) if shrink_ratio != 0 else quad_src
            quad[:, 0] = np.clip(quad[:, 0], 0, w_orig - 1)
            quad[:, 1] = np.clip(quad[:, 1], 0, h_orig - 1)
            return quad.astype(np.float32), False, 0.95, engine_tag, f"{ai_detail}, area={area_ratio:.3f}"
        ai_detail = f"ONNX 框未通過幾何檢查（area_ratio={area_ratio:.2f}, convex={is_convex}）| {ai_detail}"

    # 2. 傳統 CV 備援
    scale = min(1.0, 1000.0 / max(h_orig, w_orig))
    small = cv2.resize(img, (max(1, int(w_orig * scale)), max(1, int(h_orig * scale))))
    sh, sw = small.shape[:2]
    gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    full_frame_doc = _is_likely_full_frame_doc(gray_small)

    best_pts = None
    best_score = 0.0
    for m in _extract_masks(small):
        cnts, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:6]:
            if cv2.contourArea(c) < sw * sh * 0.05:
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            quad = None
            for eps in (0.02, 0.03, 0.05, 0.08):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad = approx.reshape(4, 2).astype(float)
                    break
            if quad is None:
                quad = cv2.boxPoints(cv2.minAreaRect(hull)).astype(float)
            sc = _score_candidate(quad, sw, sh, is_quad=True, full_frame_doc=full_frame_doc)
            if sc > best_score:
                best_score = sc
                best_pts = quad

    if best_pts is None:
        if full_frame_doc:
            return (
                np.array([[0, 0], [w_orig - 1, 0], [w_orig - 1, h_orig - 1], [0, h_orig - 1]], dtype="float32"),
                True, 0.5, "fallback-full", f"改用滿版（ONNX原因：{ai_detail}）"
            )
        return None, False, 0.0, "fallback-none", f"ONNX原因：{ai_detail}"

    quad, _ = refine_quad_edges(img, order_points(best_pts / scale))
    if not full_frame_doc and shrink_ratio != 0:
        quad = shrink_quad(quad, ratio=shrink_ratio)
    quad[:, 0] = np.clip(quad[:, 0], 0, w_orig - 1)
    quad[:, 1] = np.clip(quad[:, 1], 0, h_orig - 1)
    return quad.astype(np.float32), full_frame_doc, min(best_score / 4.0, 0.9), "opencv-fallback", f"ONNX原因：{ai_detail}"


def fallback_center_crop(img, margin=0.0):
    h, w = img.shape[:2]
    margin = float(np.clip(margin, 0.0, 0.45))
    if margin <= 0:
        return img
    dx, dy = int(w * margin), int(h * margin)
    return img[dy:max(dy + 1, h - dy), dx:max(dx + 1, w - dx)]


# --- 功能 B 核心：視覺面積均衡合併 ---
def merge_visual_balance(image_list, border_thickness=5, cols=2):
    if not image_list:
        return None
    cols = max(1, int(cols))
    border_thickness = max(0, int(border_thickness))
    image_list = [_ensure_bgr(img) for img in image_list if img is not None]
    if not image_list:
        return None
    avg_area = sum(img.shape[0] * img.shape[1] for img in image_list) / len(image_list)
    processed_imgs = []
    for img in image_list:
        h, w = img.shape[:2]
        scale = np.sqrt(avg_area / (h * w))
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        res = cv2.resize(img, (new_w, new_h), interpolation=interp)
        if border_thickness > 0:
            res = cv2.copyMakeBorder(res, border_thickness, border_thickness, border_thickness, border_thickness, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        processed_imgs.append(res)
    rows_list = []
    for i in range(0, len(processed_imgs), cols):
        row_subset = processed_imgs[i:i + cols]
        if len(row_subset) > 1:
            max_h = max(img.shape[0] for img in row_subset)
            aligned_row = []
            for img in row_subset:
                h_i = img.shape[0]
                if h_i < max_h:
                    diff = max_h - h_i
                    img = cv2.copyMakeBorder(img, diff // 2, diff - diff // 2, 0, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
                aligned_row.append(img)
            rows_list.append(np.hstack(aligned_row))
        else:
            rows_list.append(row_subset[0])
    max_w = max(row.shape[1] for row in rows_list)
    final_rows = []
    for row in rows_list:
        w_r = row.shape[1]
        if w_r != max_w:
            diff_w = max_w - w_r
            row = cv2.copyMakeBorder(row, 0, 0, diff_w // 2, diff_w - diff_w // 2, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        final_rows.append(row)
    return np.vstack(final_rows)


# --- 裁切預覽與手動微調四角 ---
class CropPreviewDialog:
    CORNER_NAMES = ["左上", "右上", "右下", "左下"]
    MAX_W, MAX_H = 920, 660

    def __init__(self, parent, image, quad, title, status_text=""):
        self.image = _ensure_bgr(image)
        self.h, self.w = self.image.shape[:2]
        self.initial_quad = order_points(quad).astype("float32")
        self.quad = self.initial_quad.copy()
        self.result = {"action": "skip", "quad": self.quad.copy()}
        self._drag = None
        self._selected = 0
        self._photo = None
        self._loupe_photo = None
        self.win = tk.Toplevel(parent)
        self.win.title(title)
        self.win.transient(parent)
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", self._skip)
        self.scale = min(self.MAX_W / self.w, self.MAX_H / self.h, 3.0)
        self.disp_w = max(1, int(round(self.w * self.scale)))
        self.disp_h = max(1, int(round(self.h * self.scale)))
        main = ttk.Frame(self.win, padding=10)
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main)
        left.pack(side="left")
        right = ttk.Frame(main, padding=(12, 0, 0, 0))
        right.pack(side="left", fill="y")
        if status_text:
            ttk.Label(left, text=status_text).pack(anchor="w", pady=(0, 6))
        self.canvas = tk.Canvas(left, width=self.disp_w, height=self.disp_h, highlightthickness=1, highlightbackground="#94A3B8", cursor="crosshair")
        self.canvas.pack()
        self._draw_image()
        self._draw_overlay()
        ttk.Label(right, text="放大鏡").pack(anchor="w")
        self.loupe = tk.Canvas(right, width=168, height=168, highlightthickness=1, highlightbackground="#94A3B8")
        self.loupe.pack(pady=(4, 10))
        self.info = ttk.Label(right, text="", wraplength=190, justify="left")
        self.info.pack(anchor="w", pady=(0, 12))
        ttk.Label(right, text="拖曳紅色角點或邊中點\n方向鍵微調（Shift 加速）\n滾輪或按鈕縮放預覽\nEnter 確認 / Esc 跳過", justify="left").pack(anchor="w", pady=(0, 10))
        self.snap_var = BooleanVar(value=True)
        ttk.Checkbutton(right, text="磁吸角點（自動吸附邊緣角點）", variable=self.snap_var).pack(anchor="w", pady=(0, 10))
        zoom_row = ttk.Frame(right)
        zoom_row.pack(fill="x", pady=(0, 16))
        ttk.Button(zoom_row, text="＋ 放大", command=lambda: self._zoom(1.3)).pack(side="left", expand=True, fill="x", padx=(0, 2))
        ttk.Button(zoom_row, text="－ 縮小", command=lambda: self._zoom(1 / 1.3)).pack(side="left", expand=True, fill="x", padx=(2, 0))
        for text, cmd in [
            ("確認裁切 (Enter)", self._confirm),
            ("用原圖（不裁切）", self._use_original),
            ("重設偵測框", self._reset),
            ("全圖框", self._full_frame),
            ("跳過此張 (Esc)", self._skip),
            ("中止全部", self._cancel_all),
        ]:
            ttk.Button(right, text=text, command=cmd).pack(fill="x", pady=2)
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<MouseWheel>", lambda e: self._zoom(1.15 if e.delta > 0 else 1 / 1.15))
        self.canvas.bind("<Button-4>", lambda e: self._zoom(1.15))
        self.canvas.bind("<Button-5>", lambda e: self._zoom(1 / 1.15))
        self.win.bind("<Return>", lambda e: self._confirm())
        self.win.bind("<Escape>", lambda e: self._skip())
        for key, dx, dy in [("<Left>", -1, 0), ("<Right>", 1, 0), ("<Up>", 0, -1), ("<Down>", 0, 1)]:
            self.win.bind(key, lambda e, dx=dx, dy=dy: self._nudge(dx, dy, 1))
            self.win.bind("<Shift-" + key[1:], lambda e, dx=dx, dy=dy: self._nudge(dx, dy, 10))
        self._update_info()
        self._update_loupe()
        self.win.grab_set()
        self.win.focus_set()

    def _to_disp(self, pt):
        return pt[0] * self.scale, pt[1] * self.scale

    def _to_orig(self, x, y):
        return (float(np.clip(x / self.scale, 0, self.w - 1)), float(np.clip(y / self.scale, 0, self.h - 1)))

    def _draw_image(self):
        disp = cv2.resize(self.image, (self.disp_w, self.disp_h), interpolation=cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LINEAR)
        ok, enc = cv2.imencode(".png", disp)
        if ok:
            self._photo = tk.PhotoImage(data=enc.tobytes())
            self.canvas.create_image(0, 0, anchor="nw", image=self._photo, tags="bg")

    def _draw_overlay(self):
        self.canvas.delete("overlay")
        pts = [self._to_disp(p) for p in self.quad]
        self.canvas.create_polygon([c for p in pts for c in p], outline="#DC2626", fill="", width=2, tags="overlay")
        for i in range(4):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % 4]
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            self.canvas.create_rectangle(mx - 6, my - 6, mx + 6, my + 6, fill="#FFFFFF", outline="#2563EB", width=2, tags="overlay")
        for i, (x, y) in enumerate(pts):
            self.canvas.create_oval(x - 10, y - 10, x + 10, y + 10, fill="#FACC15" if i == self._selected else "#FFFFFF", outline="#DC2626", width=2, tags="overlay")
            self.canvas.create_text(x, y, text=str(i + 1), fill="#DC2626", font=("", 9, "bold"), tags="overlay")

    def _update_info(self):
        q = order_points(self.quad)
        w_out = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
        h_out = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
        x, y = self.quad[self._selected]
        self.info.config(text=f"選取：{self._selected + 1} {self.CORNER_NAMES[self._selected]}（{x:.0f}, {y:.0f}）\n預估輸出：{w_out} × {h_out} px")

    def _update_loupe(self):
        cx, cy = self.quad[self._selected]
        half = 42
        x0, y0 = int(cx) - half, int(cy) - half
        patch = cv2.copyMakeBorder(self.image, half, half, half, half, cv2.BORDER_REPLICATE)[y0 + half:y0 + half + 2 * half, x0 + half:x0 + half + 2 * half]
        ok, enc = cv2.imencode(".png", cv2.resize(patch, (168, 168), interpolation=cv2.INTER_NEAREST))
        if not ok:
            return
        self._loupe_photo = tk.PhotoImage(data=enc.tobytes())
        self.loupe.delete("all")
        self.loupe.create_image(0, 0, anchor="nw", image=self._loupe_photo)
        self.loupe.create_line(84, 0, 84, 168, fill="#DC2626", width=1)
        self.loupe.create_line(0, 84, 168, 84, fill="#DC2626", width=1)
        self.loupe.create_oval(78, 78, 90, 90, outline="#DC2626", width=2)

    def _refresh(self):
        self._draw_overlay()
        self._update_info()
        self._update_loupe()

    def _on_press(self, event):
        pts = [self._to_disp(p) for p in self.quad]
        for i, (x, y) in enumerate(pts):
            if np.hypot(event.x - x, event.y - y) <= 16:
                self._selected = i
                self._drag = ("corner", i)
                self._refresh()
                return
        for i in range(4):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % 4]
            if np.hypot(event.x - (x1 + x2) / 2, event.y - (y1 + y2) / 2) <= 14:
                self._selected = i
                self._drag = ("edge", i, self._to_orig(event.x, event.y), self.quad.copy())
                self._refresh()
                return

    def _zoom(self, factor):
        new_scale = float(np.clip(self.scale * factor, 0.05, 6.0))
        if abs(new_scale - self.scale) < 1e-6:
            return
        self.scale = new_scale
        self.disp_w = max(1, int(round(self.w * self.scale)))
        self.disp_h = max(1, int(round(self.h * self.scale)))
        self.canvas.config(width=self.disp_w, height=self.disp_h)
        self.canvas.delete("bg")
        self._draw_image()
        self._refresh()

    def _snap(self, ox, oy):
        radius = 18.0 / max(self.scale, 0.05)
        r = int(min(max(radius, 12), 60))
        x0, y0 = max(0, int(ox) - r), max(0, int(oy) - r)
        x1, y1 = min(self.w, int(ox) + r), min(self.h, int(oy) + r)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return ox, oy
        corners = cv2.goodFeaturesToTrack(cv2.cvtColor(self.image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), maxCorners=30, qualityLevel=0.01, minDistance=6)
        if corners is None:
            return ox, oy
        pts = corners.reshape(-1, 2) + np.array([x0, y0], float)
        dists = np.linalg.norm(pts - np.array([ox, oy]), axis=1)
        i = int(np.argmin(dists))
        return (float(pts[i][0]), float(pts[i][1])) if dists[i] <= radius else (ox, oy)

    def _on_drag(self, event):
        if not self._drag:
            return
        ox, oy = self._to_orig(event.x, event.y)
        if self._drag[0] == "corner":
            if self.snap_var.get():
                ox, oy = self._snap(ox, oy)
            self.quad[self._drag[1]] = (ox, oy)
        else:
            _, i, (sx, sy), start_quad = self._drag
            dx, dy = ox - sx, oy - sy
            j = (i + 1) % 4
            dx = float(np.clip(dx, -min(start_quad[i][0], start_quad[j][0]), (self.w - 1) - max(start_quad[i][0], start_quad[j][0])))
            dy = float(np.clip(dy, -min(start_quad[i][1], start_quad[j][1]), (self.h - 1) - max(start_quad[i][1], start_quad[j][1])))
            self.quad = start_quad.copy()
            self.quad[i] += (dx, dy)
            self.quad[j] += (dx, dy)
        self._refresh()

    def _on_release(self, event):
        self._drag = None

    def _nudge(self, dx, dy, step):
        x, y = self.quad[self._selected]
        self.quad[self._selected] = (float(np.clip(x + dx * step, 0, self.w - 1)), float(np.clip(y + dy * step, 0, self.h - 1)))
        self._refresh()

    def _finish(self, action):
        self.result = {"action": action, "quad": order_points(self.quad)}
        self.win.grab_release()
        self.win.destroy()

    def _confirm(self):
        self._finish("crop")

    def _use_original(self):
        self._finish("original")

    def _skip(self):
        self._finish("skip")

    def _cancel_all(self):
        self._finish("cancel_all")

    def _reset(self):
        self.quad = self.initial_quad.copy()
        self._refresh()

    def _full_frame(self):
        m = 2
        self.quad = np.array([[m, m], [self.w - 1 - m, m], [self.w - 1 - m, self.h - 1 - m], [m, self.h - 1 - m]], dtype="float32")
        self._refresh()

    def show(self):
        self.win.wait_window()
        return self.result


# --- UI 介面系統 ---
class ScannerV30_16_DocAligner:
    def __init__(self, root):
        self.root = root
        self.root.title("單據助手 V0.16 (DocAligner 四角順序修正版)")
        self.root.geometry("840x700")
        self.root.minsize(740, 600)
        self.merge_files = []
        self._running = False
        self._action_buttons = []
        self._setup_styles()
        self._build_layout()

    def _setup_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("微軟正黑體", 15, "bold"), foreground="#0F172A")
        style.configure("Sub.TLabel", font=("微軟正黑體", 9), foreground="#475569")
        style.configure("Card.TLabelframe", padding=12)
        style.configure("Primary.TButton", font=("微軟正黑體", 10, "bold"), padding=(12, 8))
        style.configure("TButton", font=("微軟正黑體", 9), padding=(8, 5))

    def _build_layout(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)
        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="單據助手 V0.16", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="DocAligner 離線 ONNX · 詳細錯誤紀錄 · 面積均衡合併", style="Sub.TLabel").pack(side="left", padx=(12, 0), pady=(4, 0))
        notebook = ttk.Notebook(outer)
        notebook.pack(fill="both", expand=True)
        tab_merge = ttk.Frame(notebook, padding=10)
        tab_crop = ttk.Frame(notebook, padding=14)
        notebook.add(tab_merge, text="  合併與排序  ")
        notebook.add(tab_crop, text="  批次裁切增亮  ")
        self.sort_by_name = BooleanVar(value=False)
        self._build_merge_tab(tab_merge)
        self._build_crop_tab(tab_crop)
        log_box = ttk.Labelframe(outer, text="執行紀錄", style="Card.TLabelframe")
        log_box.pack(fill="x", pady=(10, 0))
        self.log = scrolledtext.ScrolledText(log_box, height=8, font=("Consolas", 9), wrap=tk.WORD)
        self.log.pack(fill="x")

    def _build_merge_tab(self, parent):
        parent.columnconfigure(0, weight=3)
        parent.columnconfigure(1, weight=2)
        parent.rowconfigure(0, weight=1)
        left = ttk.Labelframe(parent, text="已選檔案清單（依上至下合併）", style="Card.TLabelframe")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        toolbar = ttk.Frame(left)
        toolbar.pack(fill="x", pady=(0, 8))
        ttk.Button(toolbar, text="＋ 加入", command=self.add_merge_files, style="Primary.TButton").pack(side="left", padx=(0, 4))
        ttk.Button(toolbar, text="↑ 上移", command=self.move_up).pack(side="left", padx=2)
        ttk.Button(toolbar, text="↓ 下移", command=self.move_down).pack(side="left", padx=2)
        ttk.Button(toolbar, text="移除", command=self.remove_selected).pack(side="left", padx=2)
        ttk.Button(toolbar, text="清空", command=self.clear_files).pack(side="right")
        list_wrap = ttk.Frame(left)
        list_wrap.pack(fill="both", expand=True)
        sb = ttk.Scrollbar(list_wrap)
        sb.pack(side="right", fill="y")
        self.file_listbox = Listbox(list_wrap, selectmode=SINGLE, yscrollcommand=sb.set, font=("微軟正黑體", 10), relief="flat", highlightthickness=1, highlightbackground="#CBD5E1", selectbackground="#DBEAFE", selectforeground="#0F172A")
        self.file_listbox.pack(side="left", fill="both", expand=True)
        sb.config(command=self.file_listbox.yview)
        self.count_label = ttk.Label(left, text="共 0 張圖片", style="Sub.TLabel")
        self.count_label.pack(anchor="w", pady=(6, 0))
        right = ttk.Labelframe(parent, text="版面設定", style="Card.TLabelframe")
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        self.col_num = tk.IntVar(value=2)
        self.border_val = tk.IntVar(value=8)
        self._add_labeled_scale(right, "每列張數", self.col_num, 1, 4, unit="張")
        self._add_labeled_scale(right, "黑框粗細", self.border_val, 0, 20, unit="px")
        ttk.Checkbutton(right, text="加入時依檔名排序", variable=self.sort_by_name).pack(anchor="w", pady=(8, 14))
        ttk.Separator(right, orient="horizontal").pack(fill="x", pady=(0, 14))
        btn = ttk.Button(right, text="執行面積均衡合併", command=self.run_merge, style="Primary.TButton")
        btn.pack(fill="x")
        self._action_buttons.append(btn)
        ttk.Label(right, text="輸出：FINAL_BALANCED_MERGE.jpg（同名自動加序號）", style="Sub.TLabel").pack(anchor="w", pady=(6, 0))

    def _build_crop_tab(self, parent):
        card = ttk.Labelframe(parent, text="DocAligner 離線偵測、透視裁切與增亮", style="Card.TLabelframe")
        card.pack(fill="x")
        default_onnx = resolve_docaligner_onnx_path() or ""
        self.onnx_path_var = tk.StringVar(value=default_onnx)
        onnx_row = ttk.Frame(card)
        onnx_row.pack(fill="x", pady=(0, 10))
        ttk.Label(onnx_row, text="離線 ONNX 權重：").pack(side="left")
        ttk.Entry(onnx_row, textvariable=self.onnx_path_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(onnx_row, text="瀏覽", command=self.pick_onnx_file).pack(side="left")

        self.bright_val = tk.IntVar(value=15)
        self.pad_pct = tk.IntVar(value=2)
        self.fallback_mode = tk.StringVar(value="保留原圖")
        self.preview_var = BooleanVar(value=False)
        self.square_var = BooleanVar(value=False)
        self._add_labeled_scale(card, "增亮程度", self.bright_val, 0, 100, unit="")
        self._add_labeled_scale(card, "邊緣外擴留白", self.pad_pct, 0, 5, unit="%")
        mode_row = ttk.Frame(card)
        mode_row.pack(fill="x", pady=(4, 12))
        ttk.Label(mode_row, text="偵測失敗保底：").pack(side="left")
        ttk.Combobox(mode_row, textvariable=self.fallback_mode, values=["保留原圖", "略過", "中心裁切保底"], state="readonly", width=16).pack(side="left", padx=8)
        ttk.Checkbutton(mode_row, text="依檔名排序", variable=self.sort_by_name).pack(side="left", padx=8)
        preview_row = ttk.Frame(card)
        preview_row.pack(fill="x", pady=(0, 12))
        ttk.Checkbutton(preview_row, text="裁切前預覽微調（逐張確認，可拖曳四角；關閉則全自動批次）", variable=self.preview_var).pack(side="left")
        square_row = ttk.Frame(card)
        square_row.pack(fill="x", pady=(0, 12))
        ttk.Checkbutton(
            square_row,
            text="保持方正（只轉正再裁成長方形，不做透視拉伸；關閉則做透視校正）",
            variable=self.square_var
        ).pack(side="left")

        action = ttk.Frame(card)
        action.pack(fill="x", pady=(8, 0))
        btn = ttk.Button(action, text="選擇檔案並批次裁切", command=self.run_crop, style="Primary.TButton")
        btn.pack(side="left")
        self._action_buttons.append(btn)
        ttk.Label(action, text="輸出至同層 CROP_RESULT 資料夾（同名自動加序號）", style="Sub.TLabel").pack(side="left", padx=12)

    def pick_onnx_file(self):
        p = filedialog.askopenfilename(title="選擇本機 DocAligner ONNX 權重", filetypes=ONNX_FILETYPES)
        if p:
            self.onnx_path_var.set(p)
            self.log_m(f"已設定 ONNX 權重：{p}")

    def _add_labeled_scale(self, parent, label, var, from_, to, unit=""):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(0, 10))
        top = ttk.Frame(row)
        top.pack(fill="x")
        ttk.Label(top, text=label).pack(side="left")
        val_lbl = ttk.Label(top, text=f"{var.get()}{unit}", style="Sub.TLabel")
        val_lbl.pack(side="right")
        ttk.Scale(row, from_=from_, to=to, variable=var, orient="horizontal", command=lambda _=None: val_lbl.config(text=f"{int(var.get())}{unit}")).pack(fill="x", pady=(4, 0))

    def refresh_listbox(self, select_idx=None):
        self.file_listbox.delete(0, END)
        for i, path in enumerate(self.merge_files, 1):
            self.file_listbox.insert(END, f"{i}. {os.path.basename(path)}")
        self.count_label.config(text=f"共 {len(self.merge_files)} 張圖片")
        if select_idx is not None and 0 <= select_idx < len(self.merge_files):
            self.file_listbox.selection_set(select_idx)
            self.file_listbox.see(select_idx)

    def add_merge_files(self):
        files = filedialog.askopenfilenames(title="選擇要加入合併清單的圖片", filetypes=IMAGE_FILETYPES)
        if not files:
            return
        items = sorted(files, key=lambda p: os.path.basename(p).lower()) if self.sort_by_name.get() else list(files)
        added = 0
        for f in items:
            if f not in self.merge_files:
                self.merge_files.append(f)
                added += 1
        self.refresh_listbox(select_idx=len(self.merge_files) - 1 if self.merge_files else None)
        self.log_m(f"加入 {added} 張圖片（目前共 {len(self.merge_files)} 張）。")

    def move_up(self):
        sel = self.file_listbox.curselection()
        if not sel or sel[0] == 0:
            return
        idx = sel[0]
        self.merge_files[idx - 1], self.merge_files[idx] = self.merge_files[idx], self.merge_files[idx - 1]
        self.refresh_listbox(select_idx=idx - 1)

    def move_down(self):
        sel = self.file_listbox.curselection()
        if not sel or sel[0] >= len(self.merge_files) - 1:
            return
        idx = sel[0]
        self.merge_files[idx + 1], self.merge_files[idx] = self.merge_files[idx], self.merge_files[idx + 1]
        self.refresh_listbox(select_idx=idx + 1)

    def remove_selected(self):
        sel = self.file_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        removed = os.path.basename(self.merge_files.pop(idx))
        self.refresh_listbox(select_idx=min(idx, len(self.merge_files) - 1) if self.merge_files else None)
        self.log_m(f"已移除：{removed}")

    def clear_files(self):
        self.merge_files.clear()
        self.refresh_listbox()
        self.log_m("已清空合併清單。")

    def log_m(self, msg):
        self.root.after(0, self._append_log, msg)

    def _append_log(self, msg):
        self.log.insert(END, msg + "\n")
        self.log.see(END)

    def _set_running(self, running):
        self._running = running
        for btn in self._action_buttons:
            btn.config(state="disabled" if running else "normal")

    def _start_worker(self, target, args):
        if self._running:
            self.log_m("已有工作執行中，請等它完成。")
            return
        self._set_running(True)

        def runner():
            try:
                target(*args)
            except Exception as e:
                self.log_m(f"執行發生錯誤：{type(e).__name__}: {e}")
            finally:
                self.root.after(0, self._set_running, False)
        Thread(target=runner, daemon=True).start()

    def _crop_by_mode(self, image, quad):
        if self.square_var.get():
            return rect_deskew_crop(image, quad)
        return four_point_transform(image, quad)

    def run_crop(self):
        files = filedialog.askopenfilenames(title="選擇要裁切的單據圖片", filetypes=IMAGE_FILETYPES)
        if files:
            ordered = sorted(files, key=lambda p: os.path.basename(p).lower()) if self.sort_by_name.get() else list(files)
            params = (
                ordered,
                int(self.bright_val.get()),
                -int(self.pad_pct.get()) / 100.0,
                self.fallback_mode.get(),
                self.onnx_path_var.get(),
            )
            if self.preview_var.get():
                self._run_crop_preview(*params)
            else:
                self._start_worker(self.work_crop, params)

    def _run_crop_preview(self, files, b_val, shrink_ratio, fallback_mode, onnx_path):
        if self._running:
            self.log_m("已有工作執行中，請等它完成。")
            return
        self._set_running(True)
        out = os.path.join(os.path.dirname(files[0]), "CROP_RESULT")
        ok_count = 0
        try:
            os.makedirs(out, exist_ok=True)
            _, status_msg = _get_ort_session(onnx_path)
            self.log_m(f"[ONNX 狀態] {status_msg}")
            for idx, f in enumerate(files, 1):
                name = os.path.basename(f)
                img = imread_cn(f)
                if img is None:
                    self.log_m(f"讀取失敗：{name}")
                    continue
                pts, is_full, conf, engine, detail = detect_document_quad_ex(
                    img, shrink_ratio=shrink_ratio, custom_onnx_path=onnx_path
                )
                self.log_m(f"偵測明細：{name} [{engine}] {detail}")
                h, w = img.shape[:2]
                if pts is not None:
                    status = f"[{engine}] 滿版單據，可拖曳微調" if is_full else f"[{engine}] 信心 {conf:.0%}，可拖曳四角微調"
                    quad = pts
                else:
                    status = f"[{engine}] 自動偵測失敗，請手動拖曳四角"
                    mx, my = w * 0.05, h * 0.05
                    quad = np.array([[mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my]], dtype="float32")
                preview_img = adjust_brightness(img, b_val)
                result = CropPreviewDialog(self.root, preview_img, quad, title=f"裁切預覽 {idx}/{len(files)}：{name}", status_text=status).show()
                action = result["action"]
                if action == "cancel_all":
                    self.log_m("已中止全部裁切。")
                    break
                if action == "skip":
                    self.log_m(f"已跳過：{name}")
                    continue
                res = preview_img if action == "original" else self._crop_by_mode(preview_img, result["quad"])
                tag = "使用原圖" if action == "original" else "裁切成功（預覽確認）"
                out_path = unique_path(os.path.join(out, name))
                if imwrite_cn(out_path, res):
                    ok_count += 1
                    self.log_m(f"{tag}：{name} [{engine}, conf={conf:.2f}] -> {os.path.basename(out_path)}")
                else:
                    self.log_m(f"寫出失敗：{name}")
        except Exception as e:
            self.log_m(f"預覽裁切發生錯誤：{type(e).__name__}: {e}")
        finally:
            self._set_running(False)
        self.log_m(f"預覽裁切完成，成功 {ok_count}/{len(files)} 張，輸出於 CROP_RESULT。")

    def work_crop(self, files, b_val, shrink_ratio, fallback_mode, onnx_path):
        out = os.path.join(os.path.dirname(files[0]), "CROP_RESULT")
        os.makedirs(out, exist_ok=True)
        _, status_msg = _get_ort_session(onnx_path)
        self.log_m(f"[ONNX 狀態] {status_msg}")
        ok_count = 0
        for f in files:
            name = os.path.basename(f)
            try:
                img = imread_cn(f)
                if img is None:
                    self.log_m(f"讀取失敗：{name}")
                    continue
                pts, is_full, conf, engine, detail = detect_document_quad_ex(
                    img, shrink_ratio=shrink_ratio, custom_onnx_path=onnx_path
                )
                self.log_m(f"偵測明細：{name} [{engine}] {detail}")
                if pts is not None and not is_full and conf < BATCH_MIN_CONFIDENCE:
                    pts = None
                if pts is not None:
                    res = adjust_brightness(self._crop_by_mode(img, pts), b_val)
                    tag = "滿版保留" if is_full else "裁切成功"
                elif fallback_mode == "保留原圖":
                    res = adjust_brightness(img, b_val)
                    tag = "偵測失敗，已保留原圖增亮"
                elif fallback_mode == "中心裁切保底":
                    res = adjust_brightness(fallback_center_crop(img, margin=0.02), b_val)
                    tag = "偵測失敗，已中心裁切保底"
                else:
                    self.log_m(f"偵測失敗（已略過）：{name} [{engine}]")
                    continue
                out_path = unique_path(os.path.join(out, name))
                if imwrite_cn(out_path, res):
                    ok_count += 1
                    self.log_m(f"{tag}：{name} [{engine}, conf={conf:.2f}] -> {os.path.basename(out_path)}")
                else:
                    self.log_m(f"寫出失敗：{name}")
            except Exception as e:
                self.log_m(f"處理失敗：{name}（{type(e).__name__}: {e}）")
        self.log_m(f"裁切完成，成功 {ok_count}/{len(files)} 張，輸出於 CROP_RESULT。")

    def run_merge(self):
        if not self.merge_files:
            self.log_m("請先按「＋ 加入」建立合併清單。")
            return
        self._start_worker(self.work_merge, (list(self.merge_files), int(self.col_num.get()), int(self.border_val.get())))

    def work_merge(self, files, cols, border):
        self.log_m("開始合併，順序如下：")
        for i, f in enumerate(files, 1):
            self.log_m(f"  {i}. {os.path.basename(f)}")
        imgs = [img for f in files if (img := imread_cn(f)) is not None]
        result = merge_visual_balance(imgs, border_thickness=border, cols=cols)
        if result is not None:
            out_path = unique_path(os.path.join(os.path.dirname(files[0]), "FINAL_BALANCED_MERGE.jpg"))
            self.log_m(f"合併完成：{out_path}" if imwrite_cn(out_path, result) else "合併寫出失敗。")
        else:
            self.log_m("沒有可合併的有效圖片。")


if __name__ == "__main__":
    root = tk.Tk()
    app = ScannerV30_16_DocAligner(root)
    root.mainloop()