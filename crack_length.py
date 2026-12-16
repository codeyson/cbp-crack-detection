"""
crack_length.py - crack mask -> crack length in mm, and the crack Type (A/B/C) by the 1/3 rule (crack_type)

    mask -> keep block interior -> fill small holes, drop small blobs -> skeleton (1 px centre line)
         -> prune short side spurs -> length in px (straight step 1, diagonal sqrt2) -> x mm_per_px

    from crack_length import crack_length_mm
    res = crack_length_mm(mask, mm_per_px=0.10, valid_region=block["interior"])

Self-test: python crack_length.py      Dependencies: numpy, scipy, scikit-image

KNOWN BIASES:
  * Step counting overestimates straight cracks by 0% (0/45/90 deg) up to ~8% (near 20/70 deg). Not a constant
    factor: calibrate against independently measured crack lengths.
  * Rough mask edges make side spurs that inflate length. Annotate thin masks; set spur_px ~1.5x the mask width.
  * Thick masks shorten each crack end by about half the mask width.
  * Broken (fragmented) predictions undercount length.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

_S8 = np.ones((3, 3), bool)            # 8-connectivity
_K8 = np.ones((3, 3), int)
_K8[1, 1] = 0                          # counts the 8 neighbours


def remove_small_blobs(mask, max_px):
    """Drop connected pieces of mask with fewer than max_px pixels."""
    lab, n = ndi.label(mask, structure=_S8)
    keep = np.bincount(lab.ravel()) >= max_px
    keep[0] = False
    return keep[lab]


def prune_spurs(sk, k):
    """Remove side branches shorter than ~k px. Isolated pieces shorter than ~2k px also disappear."""
    x = sk.copy()
    for _ in range(k):                                    # 1) eat the ends k times
        x &= ndi.convolve(x.astype(int), _K8, mode="constant") > 1
    grow = x & (ndi.convolve(x.astype(int), _K8, mode="constant") == 1)   # 2) regrow the surviving ends
    for _ in range(k):                                    #    along the original skeleton
        grow = ndi.binary_dilation(grow, structure=_S8) & sk
    return x | grow


def skeleton_length_px(sk):
    """Straight steps count 1, diagonal steps sqrt2. A diagonal already linked through an L-corner is skipped."""
    s = sk.astype(bool)
    h = s[:, :-1] & s[:, 1:]
    v = s[:-1, :] & s[1:, :]
    d1 = s[:-1, :-1] & s[1:, 1:] & ~s[:-1, 1:] & ~s[1:, :-1]
    d2 = s[:-1, 1:] & s[1:, :-1] & ~s[:-1, :-1] & ~s[1:, 1:]
    return float(h.sum() + v.sum() + np.sqrt(2) * (d1.sum() + d2.sum()))


def crack_length_mm(mask, mm_per_px, min_area_px=30, spur_px=8, valid_region=None):
    """
    mask         : 2-D array, truthy = crack (threshold the model's probability first)
    mm_per_px    : scale at the block's TOP-SURFACE plane (from calibration)
    min_area_px  : blobs AND holes smaller than this are removed (holes make skeleton loops that inflate length)
    spur_px      : side spurs shorter than this are pruned; 0 disables
    valid_region : block interior mask (block_detect's b["interior"]) to keep edges/background out
    """
    m = np.asarray(mask).astype(bool)
    if valid_region is not None:
        m &= np.asarray(valid_region).astype(bool)
    m = ~remove_small_blobs(~m, min_area_px)              # fill small holes
    m = remove_small_blobs(m, min_area_px)
    sk = prune_spurs(skeletonize(m), spur_px)
    px = skeleton_length_px(sk)
    lab, n = ndi.label(sk, structure=_S8)
    longest, axis = 0.0, None
    for i in range(1, n + 1):                             # longest single crack and the image axis it runs along
        piece = lab == i
        p = skeleton_length_px(piece)
        if p > longest:
            ys, xs = np.nonzero(piece)
            longest, axis = p, "x" if np.ptp(xs) >= np.ptp(ys) else "y"
    return {"length_mm": px * mm_per_px, "length_px": px, "n_pieces": int(n), "skeleton": sk,
            "longest_mm": longest * mm_per_px, "longest_px": longest, "longest_axis": axis}


def crack_type(res, block_w_px, block_h_px):
    """Type from the revised criteria: A no crack; B longest crack <= 1/3 of the block dimension it runs along;
    C longer. res = crack_length_mm() of the block; block_w_px/block_h_px = block size along image x/y in the same px.
    Returns (type, ratio).
    ponytail: "runs along" = the wider side of the crack's bounding box; a 45-degree crack picks x. Branches stay
    part of their crack (spurs pruned). Expert validation of the criteria may change both."""
    if not res["longest_px"]:
        return "A", 0.0
    ratio = res["longest_px"] / (block_w_px if res["longest_axis"] == "x" else block_h_px)
    return ("B" if ratio <= 1 / 3 else "C"), ratio


def run_tests():
    from skimage.draw import line
    L = lambda m, **kw: crack_length_mm(m, 1.0, **kw)["length_px"]
    blank = lambda: np.zeros((400, 400), bool)
    near = lambda got, want, pct: abs(got - want) <= want * pct / 100

    m = blank(); m[50, 10:110] = True
    assert near(L(m), 99, 2), "horizontal line"
    assert near(crack_length_mm(m, 0.25)["length_mm"], 99 * 0.25, 2), "mm scaling"
    region = blank(); region[:, 10:60] = True
    assert near(L(m, valid_region=region), 49, 3), "valid_region clips"
    m2 = m.copy(); m2[200:203, 200:203] = True
    assert near(L(m2), 99, 2), "tiny blob ignored"

    d = blank(); rr, cc = line(0, 0, 99, 99); d[rr, cc] = True
    assert near(L(d), 99 * np.sqrt(2), 1), "diagonal line (naive pixel count is 100)"

    band = blank(); band[46:55, 20:220] = True
    assert near(L(band), 199, 6), "thick band"

    holed = band.copy()                                    # pinholes used to read 523-937 px instead of ~199
    rng = np.random.default_rng(0)
    holed[rng.integers(46, 55, 60), rng.integers(20, 220, 60)] = False
    assert near(L(holed), L(band), 2), f"pinholes inflate length: {L(holed):.0f} vs {L(band):.0f}"

    rough = band.copy()
    for c in np.random.default_rng(1).integers(25, 215, 15):
        rough[44:46, c:c + 2] = True; rough[55:57, c:c + 2] = True
    assert L(rough, spur_px=12) < L(rough, spur_px=0) and near(L(rough, spur_px=12), 199, 3), "spur pruning"

    T = lambda m: crack_type(crack_length_mm(m, 1.0, min_area_px=1), m.shape[1], m.shape[0])[0]
    assert T(blank()) == "A", "no crack -> A"
    m = np.zeros((100, 400), bool); m[50, 10:61] = True     # 50 px along x of a 400 px side: 1/8
    assert T(m) == "B", "short crack along the long side -> B"
    m = np.zeros((100, 400), bool); m[25:76, 200] = True    # 50 px along y of a 100 px side: 1/2
    assert T(m) == "C", "same length along the short side -> C"
    m = np.zeros((300, 300), bool); m[150, 10:111] = True   # exactly 1/3 -> B (rule is <= 1/3)
    assert T(m) == "B", "exactly 1/3 -> B"
    m = np.zeros((300, 300), bool); m[150, 10:111] = True; m[20, 10:71] = True
    r = crack_length_mm(m, 1.0, min_area_px=1)
    assert near(r["longest_px"], 100, 2) and near(r["length_px"], 160, 2), "longest is one crack, not the total"

    print("selftest: ALL PASS")


if __name__ == "__main__":
    run_tests()
