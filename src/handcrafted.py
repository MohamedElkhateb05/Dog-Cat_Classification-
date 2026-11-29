"""Method 1 - Handcrafted descriptors, written from scratch (Task 2).

Only NumPy and OpenCV colour conversion are used here. No ready-made
descriptor functions (no skimage.feature.hog / local_binary_pattern / graycomatrix).

Every family has two functions:
    xxx_features(img)  -> 1-D float vector
    xxx_names()        -> list of (column name, how it is computed), same length
so the feature dictionary JSON can be generated automatically.

Input to every function: an RGB uint8 image (H x W x 3), already preprocessed
by Task 1 (filtering / contrast / resizing).
"""
from __future__ import annotations

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Settings (the choices the project asks you to make and justify)
# --------------------------------------------------------------------------
RGB_BINS = 16            # bins per R, G, B histogram
HUE_BINS = 18            # 18 bins -> 20 degrees per bin
LBP_P, LBP_R = 8, 1      # neighbours, radius
LBP_GRID = (4, 4)        # grid of cells for the local LBP histograms
GLCM_LEVELS = 32         # grey levels after quantisation (256 -> 32)
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES_DEG = (0, 45, 90, 135)
HOG_CELL = 16            # pixels per cell (16 at 128x128 -> 8x8 cells)
HOG_BLOCK = 2            # cells per block side (2x2 cells per block)
HOG_BINS = 9             # unsigned orientations, 0-180 degrees
HOG_POOL_GRID = (2, 2)   # pooled HOG: average blocks into a 2x2 grid of regions

EPS = 1e-12


def to_grey(img):
    """RGB uint8 -> float grey in [0, 255]."""
    if img.ndim == 2:
        return img.astype(np.float64)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float64)


# ==========================================================================
# Family A - colour statistics
# ==========================================================================
def _moments(x):
    """mean, std, skewness, kurtosis (excess, i.e. normal = 0) of a 1-D array."""
    m = x.mean()
    d = x - m
    var = (d ** 2).mean()
    sd = np.sqrt(var)
    if sd < 1e-8:
        return [m, 0.0, 0.0, 0.0]
    skew = (d ** 3).mean() / sd ** 3
    kurt = (d ** 4).mean() / var ** 2 - 3.0
    return [m, sd, skew, kurt]


def _hist(x, bins, lo, hi):
    """Normalised histogram (sums to 1) with our own binning code."""
    idx = np.floor((x - lo) / (hi - lo) * bins).astype(np.int64)
    idx = np.clip(idx, 0, bins - 1)
    h = np.bincount(idx, minlength=bins).astype(np.float64)
    return h / (h.sum() + EPS)


def colour_features(img):
    rgb = img.reshape(-1, 3).astype(np.float64) / 255.0
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float64)
    hsv[:, 0] /= 179.0          # OpenCV stores H in 0..179
    hsv[:, 1:] /= 255.0
    feats = []
    for c in range(3):
        feats += _moments(rgb[:, c])
    for c in range(3):
        feats += _moments(hsv[:, c])
    for c in range(3):
        feats += list(_hist(rgb[:, c], RGB_BINS, 0.0, 1.0))
    feats += list(_hist(hsv[:, 0], HUE_BINS, 0.0, 1.0 + 1e-9))
    return np.asarray(feats, dtype=np.float64)


def colour_names():
    out = []
    for space, chans in (("rgb", "RGB"), ("hsv", "HSV")):
        for ch in chans:
            for stat, how in (("mean", "mean"), ("std", "standard deviation"),
                              ("skew", "skewness E[(x-m)^3]/s^3"),
                              ("kurt", "excess kurtosis E[(x-m)^4]/s^4 - 3")):
                out.append((f"colour_{space}_{ch}_{stat}",
                            f"{how} of channel {ch} ({space.upper()}, scaled to [0,1]) over all pixels"))
    for ch in "RGB":
        for b in range(RGB_BINS):
            out.append((f"colour_hist_{ch}_bin{b:02d}",
                        f"fraction of pixels with {ch} in bin {b} of {RGB_BINS} equal bins over [0,255]"))
    for b in range(HUE_BINS):
        lo, hi = b * 360 / HUE_BINS, (b + 1) * 360 / HUE_BINS
        out.append((f"colour_hue_bin{b:02d}",
                    f"fraction of pixels with hue in [{lo:.0f},{hi:.0f}) degrees ({HUE_BINS} bins)"))
    return out


# ==========================================================================
# Family B1 - uniform LBP
# ==========================================================================
def _bilinear_sample(padded, rows, cols):
    """Sample a padded image at float coordinates (arrays of the same shape)."""
    r0 = np.floor(rows).astype(np.int64)
    c0 = np.floor(cols).astype(np.int64)
    fr, fc = rows - r0, cols - c0
    a = padded[r0, c0]
    b = padded[r0, c0 + 1]
    c = padded[r0 + 1, c0]
    d = padded[r0 + 1, c0 + 1]
    return (a * (1 - fr) * (1 - fc) + b * (1 - fr) * fc
            + c * fr * (1 - fc) + d * fr * fc)


def lbp_image(grey, P=LBP_P, R=LBP_R):
    """Rotation-invariant uniform LBP code map, values 0 .. P+1.

    For each pixel, P neighbours on a circle of radius R are compared with the
    centre (1 if neighbour >= centre). A pattern is "uniform" if it has at most
    2 transitions 0->1 / 1->0 around the circle; its code is the number of 1s
    (0..P). Every non-uniform pattern gets the single code P+1.
    """
    grey = grey.astype(np.float64)
    H, W = grey.shape
    pad = int(np.ceil(R)) + 1
    padded = np.pad(grey, pad, mode="edge")
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    bits = np.zeros((P, H, W), dtype=np.uint8)
    for p in range(P):
        dr = np.round(-R * np.sin(2 * np.pi * p / P), 5)
        dc = np.round(R * np.cos(2 * np.pi * p / P), 5)
        nb = _bilinear_sample(padded, rr + pad + dr, cc + pad + dc)
        bits[p] = nb >= grey
    transitions = np.abs(np.diff(np.concatenate([bits, bits[:1]], axis=0).astype(np.int8), axis=0)).sum(0)
    ones = bits.sum(0)
    return np.where(transitions <= 2, ones, P + 1).astype(np.int64)


def lbp_features(img):
    codes = lbp_image(to_grey(img))
    nb = LBP_P + 2
    feats = [np.bincount(codes.ravel(), minlength=nb) / codes.size]
    H, W = codes.shape
    gy, gx = LBP_GRID
    for i in range(gy):
        for j in range(gx):
            cell = codes[i * H // gy:(i + 1) * H // gy, j * W // gx:(j + 1) * W // gx]
            feats.append(np.bincount(cell.ravel(), minlength=nb) / max(cell.size, 1))
    return np.concatenate(feats).astype(np.float64)


def lbp_names():
    nb = LBP_P + 2
    def code_desc(k):
        return "non-uniform patterns" if k == LBP_P + 1 else f"uniform patterns with {k} ones"
    out = [(f"lbp_global_code{k}", f"fraction of pixels in the whole image with LBP(P={LBP_P},R={LBP_R}) "
            f"code {k} ({code_desc(k)})") for k in range(nb)]
    gy, gx = LBP_GRID
    for i in range(gy):
        for j in range(gx):
            for k in range(nb):
                out.append((f"lbp_cell_r{i}c{j}_code{k}",
                            f"fraction of pixels in grid cell (row {i}, col {j}) of a {gy}x{gx} grid with "
                            f"LBP code {k} ({code_desc(k)})"))
    return out


# ==========================================================================
# Family B2 - GLCM statistics
# ==========================================================================
def glcm(q, d, angle_deg, levels=GLCM_LEVELS):
    """Symmetric, normalised grey-level co-occurrence matrix (levels x levels)."""
    a = np.deg2rad(angle_deg)
    dr = int(round(np.sin(a) * d))
    dc = int(round(np.cos(a) * d))
    H, W = q.shape
    r0, r1 = max(0, -dr), min(H, H - dr)
    c0, c1 = max(0, -dc), min(W, W - dc)
    i = q[r0:r1, c0:c1].ravel()
    j = q[r0 + dr:r1 + dr, c0 + dc:c1 + dc].ravel()
    M = np.bincount(i * levels + j, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    M = M + M.T                      # symmetric: count (i,j) and (j,i)
    return M / (M.sum() + EPS)


def glcm_props(P):
    """contrast, homogeneity, energy, correlation, entropy of a normalised GLCM."""
    L = P.shape[0]
    I, J = np.mgrid[0:L, 0:L].astype(np.float64)
    contrast = (P * (I - J) ** 2).sum()
    homogeneity = (P / (1.0 + (I - J) ** 2)).sum()
    energy = np.sqrt((P ** 2).sum())
    mi, mj = (I * P).sum(), (J * P).sum()
    si = np.sqrt((P * (I - mi) ** 2).sum())
    sj = np.sqrt((P * (J - mj) ** 2).sum())
    correlation = 1.0 if (si < 1e-15 or sj < 1e-15) else (P * (I - mi) * (J - mj)).sum() / (si * sj)
    nz = P[P > 0]
    entropy = -(nz * np.log2(nz)).sum()
    return [contrast, homogeneity, energy, correlation, entropy]


GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation", "entropy")


def quantise(grey, levels=GLCM_LEVELS):
    return np.clip((grey * levels / 256.0).astype(np.int64), 0, levels - 1)


def glcm_features(img):
    q = quantise(to_grey(img))
    feats = []
    for d in GLCM_DISTANCES:
        for ang in GLCM_ANGLES_DEG:
            feats += glcm_props(glcm(q, d, ang))
    return np.asarray(feats, dtype=np.float64)


def glcm_names():
    how = {"contrast": "sum P(i,j)(i-j)^2",
           "homogeneity": "sum P(i,j)/(1+(i-j)^2)",
           "energy": "sqrt(sum P(i,j)^2)",
           "correlation": "sum P(i,j)(i-mi)(j-mj)/(si sj)",
           "entropy": "-sum P(i,j) log2 P(i,j)"}
    out = []
    for d in GLCM_DISTANCES:
        for ang in GLCM_ANGLES_DEG:
            for p in GLCM_PROPS:
                out.append((f"glcm_d{d}_a{ang}_{p}",
                            f"GLCM {p} = {how[p]}; grey quantised to {GLCM_LEVELS} levels, symmetric "
                            f"normalised GLCM at distance {d} px, angle {ang} deg"))
    return out


# ==========================================================================
# Family C - HOG and pooled HOG
# ==========================================================================
def _gradients(grey):
    """Centred differences [-1, 0, 1]; borders set to 0."""
    gx = np.zeros_like(grey)
    gy = np.zeros_like(grey)
    gx[:, 1:-1] = grey[:, 2:] - grey[:, :-2]
    gy[1:-1, :] = grey[2:, :] - grey[:-2, :]
    return gx, gy


def hog_cells(grey, cell=HOG_CELL, bins=HOG_BINS):
    """Per-cell orientation histograms, shape (n_cells_y, n_cells_x, bins).

    Unsigned orientation 0-180 deg, each pixel votes its gradient magnitude
    into one orientation bin (hard assignment), averaged over the cell area.
    """
    gx, gy = _gradients(grey.astype(np.float64))
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    b = np.minimum((ang / (180.0 / bins)).astype(np.int64), bins - 1)
    ncy, ncx = grey.shape[0] // cell, grey.shape[1] // cell
    H, W = ncy * cell, ncx * cell
    b, mag = b[:H, :W], mag[:H, :W]
    cy = (np.arange(H) // cell)[:, None]
    cx = (np.arange(W) // cell)[None, :]
    flat = ((cy * ncx + cx) * bins + b).ravel()
    hist = np.bincount(flat, weights=mag.ravel(), minlength=ncy * ncx * bins)
    return hist.reshape(ncy, ncx, bins) / (cell * cell)


def hog_blocks(cells, block=HOG_BLOCK):
    """Block-normalised HOG with L2-Hys: L2 norm, clip at 0.2, L2 norm again.

    Returns shape (n_blocks_y, n_blocks_x, block*block*bins); blocks overlap
    with a stride of one cell.
    """
    ncy, ncx, bins = cells.shape
    nby, nbx = ncy - block + 1, ncx - block + 1
    out = np.zeros((nby, nbx, block * block * bins))
    for y in range(nby):
        for x in range(nbx):
            v = cells[y:y + block, x:x + block, :].ravel()
            v = v / np.sqrt((v ** 2).sum() + 1e-10)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt((v ** 2).sum() + 1e-10)
            out[y, x] = v
    return out


def hog_features(img):
    return hog_blocks(hog_cells(to_grey(img))).ravel()


def hog_pooled_features(img):
    """Lower-dimensional HOG: average the block descriptors inside a coarse grid."""
    blocks = hog_blocks(hog_cells(to_grey(img)))
    nby, nbx, D = blocks.shape
    gy, gx = HOG_POOL_GRID
    feats = []
    for i in range(gy):
        for j in range(gx):
            reg = blocks[i * nby // gy:(i + 1) * nby // gy, j * nbx // gx:(j + 1) * nbx // gx]
            feats.append(reg.reshape(-1, D).mean(0))
    return np.concatenate(feats)


def _hog_grid(size):
    ncy, ncx = size[0] // HOG_CELL, size[1] // HOG_CELL
    return ncy - HOG_BLOCK + 1, ncx - HOG_BLOCK + 1


def _block_entry_names():
    out = []
    for by in range(HOG_BLOCK):
        for bx in range(HOG_BLOCK):
            for o in range(HOG_BINS):
                lo = o * 180 // HOG_BINS
                out.append((f"cell{by}{bx}_ori{o}", by, bx, lo, lo + 180 // HOG_BINS))
    return out


def hog_names(size):
    nby, nbx = _hog_grid(size)
    out = []
    for y in range(nby):
        for x in range(nbx):
            for tag, by, bx, lo, hi in _block_entry_names():
                out.append((f"hog_block_r{y}c{x}_{tag}",
                            f"HOG: block (row {y}, col {x}), cell ({by},{bx}) inside the block, orientation "
                            f"{lo}-{hi} deg; {HOG_CELL}px cells, {HOG_BLOCK}x{HOG_BLOCK} cell blocks, "
                            f"{HOG_BINS} unsigned bins, L2-Hys block normalisation"))
    return out


def hog_pooled_names(size):
    gy, gx = HOG_POOL_GRID
    out = []
    for i in range(gy):
        for j in range(gx):
            for tag, by, bx, lo, hi in _block_entry_names():
                out.append((f"hogpool_r{i}c{j}_{tag}",
                            f"Pooled HOG: mean over the HOG blocks in region (row {i}, col {j}) of a "
                            f"{gy}x{gx} grid of entry cell ({by},{bx}), orientation {lo}-{hi} deg"))
    return out


# ==========================================================================
# All families together
# ==========================================================================
FAMILIES = {
    "colour": colour_features,
    "lbp": lbp_features,
    "glcm": glcm_features,
    "hog": hog_features,
    "hogpool": hog_pooled_features,
}


def family_names(family, size):
    """Column names + descriptions for one family. size = (H, W) of the images."""
    if family == "colour":
        return colour_names()
    if family == "lbp":
        return lbp_names()
    if family == "glcm":
        return glcm_names()
    if family == "hog":
        return hog_names(size)
    if family == "hogpool":
        return hog_pooled_names(size)
    raise ValueError(family)
