"""
dimensions.py - length / width / height of each block in mm (objective 1.2).

L, W : top camera. Block outline inside each YOLO box, corrected for the side wall a wide lens sees on
       blocks away from the image centre, then pixels -> mm at the block's TOP-FACE plane.
H    : side camera, lens about level with the blocks. Front-face height in px -> mm from side_coef
       (--known_mm for one block, or --fit_side on several caliper-measured heights), or from an ArUco card standing
       in the blocks' front-face plane (side_marker_mm in calib.json). With both, the marker wins and a >1 mm
       disagreement warns (side camera moved).
Tolerance: nominal_mm [L, W, H] in calib.json (or --nominal); tol_mm defaults to ASTM C936 (1.6, 1.6, 3.2).

Scale (mm/px), pick one:
  --scale_ref 50      ArUco marker (DICT_4X4_50, id any) lying on the bed, black square side measured as 50 mm.
                      Works on phone photos. --save_calib stores the scale so later runs need no marker.
  --calib calib.json  stored values: K, dist (from --calibrate_camera), side_K, side_dist (--camera side),
                      mm_per_px_bed, cam_height_mm, side_coef, side_marker_mm, nominal_mm, tol_mm

Examples:
  python dimensions.py --make_marker marker.png                       (print it, measure the black square)
  python dimensions.py --img top.jpg --side_img side.jpg --calib calib.json
  python dimensions.py --side_img side.jpg --known_mm 60.2 --block Middle --calib calib.json
  python dimensions.py --calibrate_camera checker_photos/ --board 9x6 --square_mm 25 --calib calib.json
  python dimensions.py --calibrate_camera side_checker/ --camera side --calib calib.json
  python dimensions.py --fit_side side_samples.csv --calib calib.json   (CSV rows: side_px,height_mm)
  python dimensions.py --selftest

The measured H also corrects L/W for the top-face plane; without it L/W read too large (warned).
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

from block_detect import detect_blocks, draw_overlay

ARUCO = cv2.aruco.DICT_4X4_50
TOL_ASTM_C936 = (1.6, 1.6, 3.2)   # mm, L/W +/- 1/16 in, H +/- 1/8 in (ASTM C936 pavers)
H_AGREE_MM = 1.0                  # side ArUco vs side_coef: larger gap = side camera moved


# ----------------------------------------------------------------------------------------------- scale
def load_calib(path, warn=False):
    """warn: say so when the file is missing (the pipeline then runs with no scale and no height calibration)."""
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if warn and path:
        print(f"WARNING: {path} not found (run from the repo folder?): no stored scale, no side-camera height")
    return {}


def save_calib(path, **upd):
    c = load_calib(path)
    c.update(upd)
    with open(path, "w") as f:
        json.dump(c, f, indent=1)
    print(f"saved {sorted(upd)} -> {path}")


def undistort(img, calib):
    return cv2.undistort(img, np.array(calib["K"]), np.array(calib["dist"])) if "K" in calib else img


def marker_scale(img, side_mm, calib):
    """mm/px on the bed plane from an ArUco marker; also camera height if K is known. None if no marker."""
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # default corners read the side 1 px short (1%)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO), p)
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    c = corners[0].reshape(4, 2)
    side_px = np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)])
    out = dict(mm_per_px_bed=float(side_mm / side_px), marker_px=tuple(c.mean(0)))   # centre: YOLO can box the marker sheet
    if "K" in calib:                                  # image already undistorted -> dist = 0
        obj = np.array([[0, 0, 0], [side_mm, 0, 0], [side_mm, side_mm, 0], [0, side_mm, 0]], np.float32)
        ok, rvec, tvec = cv2.solvePnP(obj, c.astype(np.float32), np.array(calib["K"]), None)
        if ok:   # camera height above the bed = distance of the camera centre from the marker plane
            R = cv2.Rodrigues(rvec)[0]
            out["cam_height_mm"] = float(abs((-R.T @ tvec)[2, 0]))
    return out


def calibrate_camera(folder, board=(9, 6), square_mm=25.0):
    """Checkerboard photos -> K, dist. board = inner corners (cols, rows)."""
    obj = np.zeros((board[0] * board[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:board[0], 0:board[1]].T.reshape(-1, 2) * square_mm
    objs, imgs, size = [], [], None
    for p in sorted(glob.glob(os.path.join(folder, "*.*"))):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        size = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, board)
        print(f"{'ok  ' if ok else 'MISS'} {os.path.basename(p)}")
        if ok:
            objs.append(obj)
            imgs.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1),
                                         (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)))
    assert len(imgs) >= 5, f"only {len(imgs)} usable checkerboard photos, need 5+ (15 recommended)"
    rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, size, None, None)
    print(f"reprojection error {rms:.3f} px (aim < 0.5)")
    return dict(K=K.tolist(), dist=dist.ravel().tolist())


# ------------------------------------------------------------------------------------------------- L, W
def outline_rect(img, box, pad_frac=0.06):
    """Block outline (silhouette) in a padded YOLO box -> (cv2.minAreaRect in full-image px, fill ratio), or None.
    GrabCut seeded with the YOLO box (outside it = background); the piece at the box centre is the block.
    A single colour threshold split real blocks whose colour is close to the background, GrabCut did not."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    p = max(6, int(pad_frac * max(x2 - x1, y2 - y1)))
    X1, Y1, X2, Y2 = max(0, x1 - p), max(0, y1 - p), min(W, x2 + p), min(H, y2 + p)
    roi = img[Y1:Y2, X1:X2]
    m = np.zeros(roi.shape[:2], np.uint8)
    r = (max(1, x1 - X1 - 2), max(1, y1 - Y1 - 2))     # box grown 2 px (YOLO boxes can sit inside the edge)
    r = r + (min(x2 - X1 + 2, X2 - X1 - 1) - r[0], min(y2 - Y1 + 2, Y2 - Y1 - 1) - r[1])
    cv2.grabCut(roi, m, r, None, None, 5, cv2.GC_INIT_WITH_RECT)
    fg = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n < 2:
        return None
    k = lab[(y1 + y2) // 2 - Y1, (x1 + x2) // 2 - X1] or 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # ponytail: minAreaRect on the contour is ~1 px accurate; per-side sub-pixel line fits if 0.5 mm is missed
    cnt = max(cnts, key=cv2.contourArea)
    (cx, cy), (w, h), a = cv2.minAreaRect(cnt)
    fill = cv2.contourArea(cnt) / max(w * h, 1)        # 1.0 = clean rectangle; low = merged shadow, chip, bad box
    return ((cx + X1, cy + Y1), (w, h), a), fill


def top_face_mm(rect, centre, mm_per_px_bed, cam_height_mm=None, height_mm=None):
    """Silhouette rect -> (L, W) of the TOP face in mm.
    Pinhole: the top face is the bed footprint scaled by s = Z/(Z-h) about the image centre. A side whose
    outward normal points toward the centre shows the bottom edge (side wall visible): move it out by s.
    ponytail: ignores chamfers and lens distortion left after undistort."""
    (cx, cy), (w, h), a = rect
    Z, hh = cam_height_mm, height_mm or 0.0
    s = Z / (Z - hh) if Z else 1.0
    t = np.radians(a)
    off = np.array([cx, cy]) - np.asarray(centre, float)
    sizes = []
    for n, half in ((np.array([np.cos(t), np.sin(t)]), w / 2), (np.array([-np.sin(t), np.cos(t)]), h / 2)):
        d = [off @ n + half, -(off @ n) + half]       # signed distance of each side from centre along its normal
        sizes.append(sum(x if x >= 0 else s * x for x in d))
    scale = mm_per_px_bed / s                          # mm/px at the top-face plane = bed scale * (Z-h)/Z
    L, W_ = sorted((sizes[0] * scale, sizes[1] * scale), reverse=True)
    return L, W_


# ---------------------------------------------------------------------------------------------------- H
def fit_line(csv_path, x_name):
    """CSV rows <x_name>,height_mm (a header line is fine) -> linear coef and residuals."""
    d = np.genfromtxt(csv_path, delimiter=",", skip_header=0, invalid_raise=False)
    d = d[~np.isnan(d).any(axis=1)]
    coef = np.polyfit(d[:, 0], d[:, 1], 1)
    res = d[:, 1] - np.polyval(coef, d[:, 0])
    print(f"height_mm = {coef[0]:.5f} * {x_name} + {coef[1]:.3f}   max |residual| {abs(res).max():.3f} mm "
          f"(aim <= 0.3; if worse try separate fits per Left/Middle/Right)")
    return coef.tolist()


def side_heights(img, model, conf=0.5, flip=False, mid_frac=0.7, search_frac=0.08, ignore_pts=()):
    """Side camera (lens about level with the blocks): front-face height in px of each block.
    YOLO (models/height_detection.pt) finds each front face; its box edges are a few px off, so in every column of
    the middle mid_frac of the box the vertical brightness change is averaged across columns (concrete texture
    averages out, straight edges add up) and the strongest row within search_frac of the box edges is the edge.
    The top is searched at/below the box top: a lens above the block tops shows a strip of the top face, and its far
    edge (the silhouette) is not the block height. On 28 labelled photos this cut the spread between the 3 blocks of
    one photo from 9.2 to 8.5 px vs the raw box; box_px is kept so calipers can decide (--fit_side on either).
    flip: the side camera faces the row from the other side, so its left-to-right order is Right, Middle, Left.
    ponytail: lens at about block mid-height removes the top strip and the ambiguity.
    ignore_pts: e.g. the side ArUco centre, so a YOLO box on the marker card is not a block."""
    res = detect_blocks(img, model, conf=conf, ignore_pts=ignore_pts)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    for b in res["blocks"]:
        x1, y1, x2, y2 = b["box"]
        m, s = int((1 - mid_frac) / 2 * (x2 - x1)), max(2, int(search_frac * (y2 - y1)))
        cols = slice(x1 + m, max(x2 - m, x1 + m + 1))
        b0 = max(0, y2 - s)
        top = y1 + float(gy[y1:y1 + s, cols].mean(axis=1).argmax())     # at/below the box top: front-face edge,
        bottom = b0 + float(gy[b0:y2 + s, cols].mean(axis=1).argmax())  # not the far edge of a visible top strip
        b.update(top=top, bottom=bottom, h_px=bottom - top, box_px=float(y2 - y1))
        if flip:
            b["label"] = {"Left": "Right", "Right": "Left"}.get(b["label"], b["label"])
    res["image"] = img
    return res


def draw_side(img, res):
    """Side photo: YOLO boxes, the measured top/bottom edges (red) and the height in mm (res["side_coef"]), or
    "not calibrated" (--known_mm / --fit_side)."""
    vis = draw_overlay(img, res)
    s = max(0.6, vis.shape[1] / 1500.0)
    for b in res["blocks"]:
        if "h_px" in b:
            x1, _, x2, y2 = b["box"]
            for y in (b["top"], b["bottom"]):
                cv2.line(vis, (x1, round(y)), (x2, round(y)), (0, 0, 255), max(1, round(s)))
            t = (f"{b['h_px'] * res['side_mm_per_px']:.1f} mm" if res.get("side_mm_per_px") else
                 f"{np.polyval(res['side_coef'], b['h_px']):.1f} mm" if res.get("side_coef") is not None
                 else "not calibrated")
            cv2.putText(vis, t, (x1 + 10, y2 - int(15 * s)), cv2.FONT_HERSHEY_SIMPLEX, s, (0, 0, 255), max(2, round(s * 2)))
    return vis


def one_block_coef(known_mm, h_px):
    """side_coef from one caliper-measured block: mm = px * known_mm / h_px (camera distance fixed, so height in px
    is proportional to height in mm).
    ponytail: one point, no offset; the multi-height fit (--fit_side) also corrects an edge-detection offset."""
    return [known_mm / h_px, 0.0]


def prep_side(side, calib):
    """Side frame undistorted (side_K/side_dist) + side ArUco scale (marker_scale dict, or None). Used by the pipeline
    and by the side-only calibration run, so --fit_side px match pipeline px."""
    if "side_K" in calib:
        side = undistort(side, dict(K=calib["side_K"], dist=calib["side_dist"]))
    return side, (marker_scale(side, calib["side_marker_mm"], {}) if "side_marker_mm" in calib else None)


def side_height(res, side, side_model, calib, conf=0.5):
    """Side-camera height onto res["blocks"], matched by label: side_px, H_fit_mm (side_coef), H_marker_mm (side
    ArUco, side_marker_mm = its black-square side, card standing in the blocks' front-face plane), and H_mm /
    H_source: the marker when found ("side_marker"), else side_coef ("side"). Both are kept for the caliper check.
    The side frame is undistorted with side_K/side_dist when present. Sets res["side"]. Needs no top-view mm scale.
    ponytail: the marker gives scale only; an edge-detection offset that --fit_side absorbs stays in H_marker_mm."""
    side, mk = prep_side(side, calib)
    res["side"] =side_heights(side, side_model, conf=conf, flip=calib.get("side_flip", False),
                               ignore_pts=[mk["marker_px"]] if mk else ())
    coef, mpp = calib.get("side_coef"), mk and mk["mm_per_px_bed"]
    res["side"].update(side_coef=coef, side_mm_per_px=mpp)
    warn, px = [], {}
    if res["side"]["status"] != "ok":
        warn.append(f"side camera: {res['side']['message']} Side height not measured.")
    else:
        px = {s["label"]: s["h_px"] for s in res["side"]["blocks"]}
    if "side_marker_mm" in calib and mk is None:
        warn.append("side ArUco not found" + (": H from side_coef" if coef else ""))
    if coef is None and mk is None:
        warn.append("side camera not calibrated (dimensions.py --known_mm): height not measured")
    for b in res["blocks"]:
        p = b["side_px"] = px.get(b["label"])
        fit = float(np.polyval(coef, p)) if p is not None and coef is not None else None
        mark = float(p * mpp) if p is not None and mpp else None
        b.update(H_fit_mm=fit, H_marker_mm=mark)
        if mark is not None or fit is not None:
            b.update(H_mm=mark if mark is not None else fit, H_source="side_marker" if mark is not None else "side")
        if mark is not None and fit is not None and abs(mark - fit) > H_AGREE_MM:
            warn.append(f"{b['label']}: side ArUco H {mark:.1f} vs side_coef H {fit:.1f} mm: side camera moved? "
                        f"redo --fit_side")
    return warn


# ------------------------------------------------------------------------------------------- pipeline
def calib_from(res):
    """Scale values measure() used, for --save_calib ({} when the marker was not found)."""
    return {k: res[k] for k in ("mm_per_px_bed", "cam_height_mm") if res.get(k) is not None}


def check_tolerance(dims, nominal=None, tol=None):
    """dims/nominal/tol: (L, W, H) in mm, H may be None. Returns (status, reasons). status: pass|fail|no_standard."""
    if not nominal or not tol:
        return "no_standard", []
    reasons = [f"{n} {v:.1f} mm vs {nom} +/- {t}" for n, v, nom, t in zip("LWH", dims, nominal, tol)
               if v is not None and abs(v - nom) > t]
    return ("fail" if reasons else "pass"), reasons


def measure(img, model, calib, scale_ref=None, nominal=None, tol=None, min_fill=0.85, side=None, side_model=None,
            **det_kw):
    """img = top-camera frame (BGR). Returns {"status", "message", "warnings", "blocks"}; status from detect_blocks.
    side = side-camera frame + side_model (height YOLO): H in mm when calibrated (side_coef)."""
    img = undistort(img, calib)
    sc = dict(calib)
    m = marker_scale(img, scale_ref or 1.0, calib)    # looked for even without --scale_ref: a marker is never a block
    if m:
        det_kw = dict(det_kw, ignore_pts=[m.pop("marker_px")])
    if scale_ref:
        if m is None:
            return dict(status="no_marker", message="ArUco marker not found.", warnings=[], blocks=[])
        sc.update(m)
    if "mm_per_px_bed" not in sc:
        raise SystemExit("no scale: use --scale_ref or a --calib with mm_per_px_bed (see --save_calib)")
    nominal = nominal or sc.get("nominal_mm")
    tol = tol or sc.get("tol_mm") or (TOL_ASTM_C936 if nominal else None)
    res = detect_blocks(img, model, **det_kw)
    warn = []
    if side is not None:
        warn += side_height(res, side, side_model, sc, det_kw.get("conf", 0.5))
    if not sc.get("cam_height_mm"):
        warn.append("camera height unknown: no side-wall/height correction, L/W read too large")
    cxy = (np.array(sc["K"])[:2, 2] if "K" in sc else np.array(img.shape[1::-1]) / 2)
    for b in res["blocks"]:
        H = b.setdefault("H_mm", None)
        b.setdefault("H_source", "not measured")
        out = outline_rect(img, b["box"])
        if out is None:
            b.update(L_mm=None, W_mm=None, tolerance="no_outline", reasons=["outline not found"])
            continue
        rect, b["fill"] = out
        b["rect"] = rect
        b["L_mm"], b["W_mm"] = top_face_mm(rect, cxy, sc["mm_per_px_bed"], sc.get("cam_height_mm"), H)
        b["tolerance"], b["reasons"] = check_tolerance((b["L_mm"], b["W_mm"], H), nominal, tol)
        if b["fill"] < min_fill:                       # do not trust L/W from a non-rectangular outline
            b["tolerance"], b["reasons"] = "bad_outline", [f"outline fills {b['fill']:.2f} of its rectangle"]
    if not any(b["H_mm"] for b in res["blocks"]) and sc.get("cam_height_mm"):
        warn.append("no block height (side camera): L/W read too large")
    res.update(warnings=warn, image=img, mm_per_px_bed=sc["mm_per_px_bed"], cam_height_mm=sc.get("cam_height_mm"))
    return res


def draw(img, res):
    vis = img.copy()
    s = max(0.6, vis.shape[1] / 1500.0)
    th = max(2, round(s * 2))
    for b in res["blocks"]:
        col = {"pass": (0, 200, 0), "fail": (0, 0, 255)}.get(b.get("tolerance"), (0, 200, 255))
        cv2.rectangle(vis, tuple(b["box"][:2]), tuple(b["box"][2:]), (255, 160, 0), 1)   # YOLO box (thin blue)
        if "rect" in b:
            cv2.drawContours(vis, [cv2.boxPoints(b["rect"]).astype(int)], -1, col, th)
        x1, y1 = b["box"][:2]
        f = lambda v: "-" if v is None else f"{v:.1f}"
        for i, t in enumerate([b["label"], f"L {f(b.get('L_mm'))}  W {f(b.get('W_mm'))}", f"H {f(b.get('H_mm'))} mm",
                               b.get("tolerance", "")]):
            cv2.putText(vis, t, (x1 + 10, y1 + int((40 + 35 * i) * s)), cv2.FONT_HERSHEY_SIMPLEX, s, col, th)
    cv2.putText(vis, res["status"] + "  " + "; ".join(res.get("warnings", [])), (10, int(35 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, s * 0.7, (0, 200, 255), th)
    return vis


def save(res, out, stem):
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(f"{out}/{stem}_dims.png", draw(res["image"], res))
    if "side" in res:
        cv2.imwrite(f"{out}/{stem}_side.png", draw_side(res["side"]["image"], res["side"]))
    keep = ("label", "box", "L_mm", "W_mm", "H_mm", "H_source", "H_fit_mm", "H_marker_mm", "side_px", "fill",
            "tolerance", "reasons")
    blocks = [{k: (list(map(int, b[k])) if k == "box" else b.get(k)) for k in keep} for b in res["blocks"]]
    with open(f"{out}/{stem}_dims.json", "w") as f:
        json.dump(dict(status=res["status"], message=res["message"], warnings=res["warnings"], blocks=blocks), f, indent=1)
    for b in blocks:
        print(f"  {b['label']}: L {b['L_mm']}  W {b['W_mm']}  H {b['H_mm']} ({b['H_source']}, side {b['side_px']})"
              f"  {b['tolerance']} {b['reasons'] or ''}")
    for w in res["warnings"]:
        print("  WARNING:", w)
    print(f"{res['status']}: {res['message'] or 'ok'} -> {out}/{stem}_dims.*")


# ---------------------------------------------------------------------------------------------- tests
def selftest():
    from block_detect import FakeYOLO

    # 1. Pinhole scene: camera 400 mm above the bed, 0.25 mm/px on the bed (f = 1600 px), blocks 200x100x60 mm.
    #    Each block is drawn as the hull of its bottom and top faces, so off-centre blocks show a side wall.
    Z, mpp, f, hgt = 400.0, 0.25, 1600.0, 60.0
    W_, H_ = 3400, 1200
    c = np.array([W_ / 2, H_ / 2])
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(60, 4, (H_, W_, 3)), 0, 255).astype(np.uint8)
    boxes = []
    for X in (-220.0, 0.0, 220.0):                                  # block centres (mm from the optical axis)
        corners = np.array([[X - 100, -50], [X + 100, -50], [X + 100, 50], [X - 100, 50]])
        pts = np.vstack([corners * f / Z, corners * f / (Z - hgt)]) + c
        hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
        cv2.fillPoly(img, [hull], (170, 170, 170))
        x, y, w, h = cv2.boundingRect(hull)
        boxes.append([x, y, x + w, y + h])
    img = np.clip(img.astype(np.int16) + rng.normal(0, 4, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
    calib = dict(mm_per_px_bed=mpp, cam_height_mm=Z)
    for b in boxes:                                                  # L/W with the true height
        rect, fill = outline_rect(img, b)
        L, W = top_face_mm(rect, c, mpp, Z, hgt)
        assert abs(L - 200) < 0.6 and abs(W - 100) < 0.6 and fill > 0.95, (b, L, W, fill)
    naive = top_face_mm(outline_rect(img, boxes[0])[0], c, mpp)              # no correction: side wall counted
    assert naive[0] > 210, naive


    # 2. Tolerance check
    assert check_tolerance((200, 100, None), (200, 100, 60), (1, 1, 1)) == ("pass", [])
    assert check_tolerance((200, 100, 60))[0] == "no_standard"

    # 3. --save_calib stores the scale measure() used: same values as a separate marker_scale() pass
    mk = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(ARUCO), 0, 160)
    scene = img.copy()
    scene[20:220, 20:220] = 255
    scene[40:200, 40:200] = mk[..., None]                           # 160 px marker, say 40 mm -> 0.25 mm/px
    r = measure(scene, FakeYOLO(boxes + [[20, 20, 220, 220]]), {}, scale_ref=40.0)  # YOLO boxes the marker
    assert r["status"] == "ok" and len(r["blocks"]) == 3, (r["status"], [b["box"] for b in r["blocks"]])
    assert calib_from(r) == calib_from(marker_scale(scene, 40.0, {})), (calib_from(r), marker_scale(scene, 40.0, {}))
    assert abs(calib_from(r)["mm_per_px_bed"] - 0.25) < 0.01, calib_from(r)
    assert calib_from(dict(status="no_marker")) == {}

    # 4. Side camera: textured front faces 250/280/300 px tall on a bright backdrop + bed, each with a light 12 px
    #    top-face strip above it (lens above the tops). YOLO boxes include the strip and are 4 px loose at the bottom.
    side = np.full((800, 1600, 3), 200, np.uint8)
    side[600:] = 225
    sboxes, true_px = [], [250, 280, 300]
    for x1, hp in zip((100, 600, 1100), true_px):
        side[600 - hp:600, x1:x1 + 400] = np.clip(rng.normal(95, 25, (hp, 400, 3)), 0, 255)
        side[600 - hp - 12:600 - hp, x1 + 10:x1 + 410] = 175          # top strip, shifted (perspective)
        sboxes.append([x1, 600 - hp - 12, x1 + 400, 604])
    s = side_heights(side, FakeYOLO(sboxes))
    assert s["status"] == "ok", s["status"]
    for b, hp in zip(s["blocks"], true_px):
        assert abs(b["h_px"] - hp) <= 2, (b["label"], b["h_px"], hp)   # strip and loose box ignored
    assert [b["label"] for b in side_heights(side, FakeYOLO(sboxes), flip=True)["blocks"]] == ["Right", "Middle", "Left"]
    import tempfile
    sp = os.path.join(tempfile.mkdtemp(), "side.csv")
    np.savetxt(sp, [[x, x / 5] for x in (250, 280, 300)], delimiter=",")   # 5 px per mm
    coef = fit_line(sp, "side_px")
    r = measure(img, FakeYOLO(boxes), dict(calib, side_coef=coef), side=side, side_model=FakeYOLO(sboxes),
                nominal=(200, 100, 60), tol=(1.6, 1.6, 3.2))
    assert [b["H_source"] for b in r["blocks"]] == ["side"] * 3, [b["H_source"] for b in r["blocks"]]
    assert [round(b["H_mm"]) for b in r["blocks"]] == [50, 56, 60], [b["H_mm"] for b in r["blocks"]]
    assert [b["tolerance"] for b in r["blocks"]] == ["fail", "fail", "pass"], [b["reasons"] for b in r["blocks"]]
    r = measure(img, FakeYOLO(boxes), calib, side=side, side_model=FakeYOLO(sboxes))
    assert r["blocks"][0]["side_px"] and r["blocks"][0]["H_mm"] is None and any("--known_mm" in w for w in r["warnings"])
    assert draw_side(side, s).shape == side.shape
    assert np.polyval(one_block_coef(60.0, 300.0), 290.0) == 58.0
    assert draw_side(side, dict(s, side_coef=one_block_coef(60.0, 300.0))).shape == side.shape

    # 5. Side ArUco in the front-face plane: 100 px marker called 20 mm -> 0.2 mm/px, the same scale as coef.
    #    YOLO also boxes the marker card; it must not count as a block.
    mk = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(ARUCO), 1, 100)
    side_m = side.copy()
    side_m[10:150, 650:790] = 255
    side_m[30:130, 670:770] = mk[..., None]
    sm = FakeYOLO(sboxes + [[650, 10, 790, 150]])
    r = measure(img, FakeYOLO(boxes), dict(calib, side_coef=coef, side_marker_mm=20.0), side=side_m, side_model=sm)
    assert [b["H_source"] for b in r["blocks"]] == ["side_marker"] * 3, (r["side"]["status"], r["warnings"])
    assert all(abs(b["H_marker_mm"] - b["H_fit_mm"]) < 0.5 for b in r["blocks"]), [(b["H_marker_mm"], b["H_fit_mm"]) for b in r["blocks"]]
    assert not any("moved" in w for w in r["warnings"]), r["warnings"]
    assert draw_side(r["side"]["image"], r["side"]).shape == side.shape
    r = measure(img, FakeYOLO(boxes), dict(calib, side_coef=coef, side_marker_mm=22.0), side=side_m, side_model=sm)
    assert any("moved" in w for w in r["warnings"]), r["warnings"]          # 10% apart: camera bumped
    r = measure(img, FakeYOLO(boxes), dict(calib, side_coef=coef, side_marker_mm=20.0), side=side,
                side_model=FakeYOLO(sboxes))                                  # marker out of view: fit, warned
    assert [b["H_source"] for b in r["blocks"]] == ["side"] * 3 and any("ArUco not found" in w for w in r["warnings"])

    # 6. Standard from calib.json: nominal_mm alone -> ASTM C936 tolerance
    h60 = dict(calib, side_coef=[0.0, 60.0])                                  # every block H = 60 mm
    kw = dict(side=side, side_model=FakeYOLO(sboxes))
    r = measure(img, FakeYOLO(boxes), dict(h60, nominal_mm=[200, 100, 60]), **kw)
    assert [b["tolerance"] for b in r["blocks"]] == ["pass"] * 3, [b["reasons"] for b in r["blocks"]]
    r = measure(img, FakeYOLO(boxes), dict(h60, nominal_mm=[198, 100, 60]), **kw)
    assert all(b["tolerance"] == "fail" for b in r["blocks"]), [b["L_mm"] for b in r["blocks"]]   # 2 mm > 1.6
    print("selftest: ALL PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--weights", default="models/best.pt")
    ap.add_argument("--img", help="top-camera photo")
    ap.add_argument("--side_img", help="side-camera photo (for height); alone: print side_px per block for --fit_side")
    ap.add_argument("--side_weights", default="models/height_detection.pt", help="side-view YOLO")
    ap.add_argument("--calib", default="calib.json")
    ap.add_argument("--save_calib", action="store_true", help="store the --scale_ref result in --calib")
    ap.add_argument("--scale_ref", type=float, help="ArUco marker black-square side in mm (measured)")
    ap.add_argument("--nominal", help="L,W,H mm, e.g. 200,100,60 (from the standard)")
    ap.add_argument("--tol", help="L,W,H tolerance mm, e.g. 1.6,1.6,3.2 (from the standard)")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--out", default="dims_out")
    ap.add_argument("--calibrate_camera", metavar="DIR")
    ap.add_argument("--board", default="9x6", help="checkerboard INNER corners, cols x rows")
    ap.add_argument("--square_mm", type=float, default=25.0)
    ap.add_argument("--camera", default="top", choices=("top", "side"), help="which camera --calibrate_camera is for")
    ap.add_argument("--fit_side", metavar="CSV", help="rows side_px,height_mm -> side_coef in --calib")
    ap.add_argument("--known_mm", type=float, help="with --side_img: caliper height of --block -> side_coef (one block)")
    ap.add_argument("--block", default="Middle", choices=("Left", "Middle", "Right"), help="block measured for --known_mm")
    ap.add_argument("--make_marker", metavar="PNG")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.make_marker:
        img = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(ARUCO), 0, 600)
        cv2.imwrite(a.make_marker, cv2.copyMakeBorder(img, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=255))
        return print(f"wrote {a.make_marker}: print it flat (no 'fit to page' distortion matters, you measure it), "
                     f"then measure the black square side with calipers -> --scale_ref")
    if a.calibrate_camera:
        c = calibrate_camera(a.calibrate_camera, tuple(map(int, a.board.split("x"))), a.square_mm)
        return save_calib(a.calib, **(c if a.camera == "top" else dict(side_K=c["K"], side_dist=c["dist"])))
    if a.fit_side:
        return save_calib(a.calib, side_coef=fit_line(a.fit_side, "side_px"))
    from ultralytics import YOLO
    triple = lambda s: tuple(map(float, s.split(","))) if s else None
    calib = load_calib(a.calib)
    side = cv2.imread(a.side_img) if a.side_img else None
    assert a.side_img is None or side is not None, f"could not read {a.side_img}"
    side_model = YOLO(a.side_weights) if a.side_img else None
    if a.side_img and not a.img:   # calibration: side photo only, same undistort + marker skip as side_height()
        side, mk = prep_side(side, calib)
        s = side_heights(side, side_model, conf=a.conf, flip=calib.get("side_flip", False),
                         ignore_pts=[mk["marker_px"]] if mk else ())
        if a.known_mm:
            px = {b["label"]: b["h_px"] for b in s["blocks"]}.get(a.block)
            if px is None:
                raise SystemExit(f"{a.block} block not found in {a.side_img} ({s['message'] or s['status']}): not saved")
            calib["side_coef"] = one_block_coef(a.known_mm, px)
            save_calib(a.calib, side_coef=calib["side_coef"])
        s.update(side_coef=calib.get("side_coef"), side_mm_per_px=mk and mk["mm_per_px_bed"])
        os.makedirs(a.out, exist_ok=True)
        stem = os.path.splitext(os.path.basename(a.side_img))[0]
        cv2.imwrite(f"{a.out}/{stem}_side.png", draw_side(side, s))
        for b in s["blocks"]:
            H = f"  H fit {np.polyval(calib['side_coef'], b['h_px']):.2f} mm" if "side_coef" in calib else ""
            H += f"  H marker {b['h_px'] * mk['mm_per_px_bed']:.2f} mm" if mk else ""
            print(f"  {b['label']}: side_px {b['h_px']:.1f}  (box {b['box_px']:.0f}){H}")
        if "side_marker_mm" in calib and mk is None:
            print("  WARNING: side ArUco not found")
        print(f"{s['status']}: {s['message'] or 'ok'} -> {a.out}/{stem}_side.png")
        raise SystemExit(0 if s["status"] == "ok" else 1)
    kw = dict(model=YOLO(a.weights), calib=calib, scale_ref=a.scale_ref,
              nominal=triple(a.nominal), tol=triple(a.tol), conf=a.conf)
    if not a.img:
        ap.error("--img is required")
    img = cv2.imread(a.img)
    assert img is not None, f"could not read {a.img}"
    res = measure(img, side=side, side_model=side_model, **kw)
    if a.save_calib and a.scale_ref and calib_from(res):
        save_calib(a.calib, **calib_from(res))
    save(res, a.out, os.path.splitext(os.path.basename(a.img))[0])
    raise SystemExit(0 if res["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
