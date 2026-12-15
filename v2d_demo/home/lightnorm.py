"""Taking the room's light and the webcam's settings out of a picture before looking for colours (finder.py,
lidsee.py).

A webcam's picture of the same table changes with the room's light and with the webcam's own settings: automatic or
fixed exposure and gain (everything brighter or darker), white balance (the colours shift: a white thing reads
blue-ish, pink-ish, warm), gamma. Fixed colour ranges tuned on one picture then break: the orange bowl turned pink,
the pink plate salmon, the white lid lavender. normalise() undoes the global part: it finds what is white in the
picture and scales the three colour channels, in linear light, so that white is neutral and at a fixed brightness
(TARGET_WHITE). The colour presets in finder.COLOURS describe the normalised picture.

What is white:
  - a reference when given (white_bgr: the colour a known white reads in this picture, e.g. the paper of the printed
    calibration board; black_bgr optionally, the board's black, for the black level). set_reference() remembers it
    for one picture, so every finder looking at that picture (or a crop of it) uses it without being told.
  - else an estimate from the picture itself: the median of three estimates of the light's colour, each of which
    scales with the picture (gain the light's blue by 20 % and the estimate's blue grows 20 %): "shades of grey"
    (a p-norm of the pixels, p = 6: led by the brightest), "grey edges" (the same of the picture's edges) and the
    brightest pixels that are near-neutral under the first two (the arm at rest, paper, a lid, a rack: the white
    things on the table). Clipped pixels are left out (they hold no colour). The brightness is set from those
    brightest near-neutral pixels, but only when they stand out from the rest of the picture (a white thing is in
    view); otherwise it is left as it is. When a white thing is burnt out (all three channels clipped, as the rack and
    the arm are on automatic exposure over a dark cloth) its colour is lost: the camera's own balance is kept and the
    white taken as just at clipping.

Everything is per channel in linear light (the picture decoded with gamma 2.2), so the normalisation is three
lookup tables: fast. Pixels clipped in the picture (a channel at 250 or more) whose other channels, corrected, come
close to it are taken as white (grey at their brightest corrected channel), not tinted by the correction.
"""
from collections import OrderedDict
from dataclasses import dataclass

import cv2
import numpy as np

GAMMA = 2.2
TARGET_WHITE = 0.80          # the white's linear level after normalising (about 230 of 255)
GAIN_RANGE = (0.4, 4.0)      # exposure correction at most this much down or up
WHITE_STANDS_OUT = 1.5       # the near-neutral brightest pixels must be this much brighter (linear) than the picture's
                             # median to set the brightness from them (else no white thing is in view)
CLIP = 250                   # a channel this high is clipped
CLIP_WHITE = 0.85            # ... and its other channels, corrected, at least this share of it (linear): a clipped
                             # white (a coloured thing clipped in one channel, e.g. a pink plate's red, keeps its colour)
CLIP_WHITE_AREA = 0.003      # this share of the picture clipped in all three channels: the white is there, burnt out
_LIN = ((np.arange(256) / 255.0) ** GAMMA).astype(np.float32)


@dataclass
class Light:
    """How a picture is lit: per channel (B, G, R) gains on linear light that take it to the normalised picture."""
    gains: np.ndarray
    white: np.ndarray            # the white as it reads in the picture (linear BGR)
    source: str                  # 'reference', 'scene' (a white seen) or 'scene_dim' (no white: brightness kept)
    black: np.ndarray = None     # the black level (linear BGR), when a reference gave it

    def luts(self):
        """Per-channel lookup tables (uint8 -> uint8) for the normalised picture."""
        out = []
        for c in range(3):
            lin = _LIN.copy()
            if self.black is not None:
                lin = np.maximum(lin - self.black[c], 0) / max(1e-4, 1 - self.black[c])
            out.append(np.round(255 * np.clip(lin * self.gains[c], 0, 1) ** (1 / GAMMA)).astype(np.uint8))
        return out


def _lin(bgr):
    return _LIN[bgr]


def estimate(bgr):
    """The light of a picture from the picture itself (see the module's docstring)."""
    H, W = bgr.shape[:2]
    f = max(1, int(round(max(H, W) / 320)))
    small = cv2.resize(bgr, (max(1, W // f), max(1, H // f)), interpolation=cv2.INTER_AREA) if f > 1 else bgr
    lin = _lin(small)
    mx = lin.max(2)
    ok = (mx < _LIN[CLIP - 8]) & (mx > 0.004)
    if ok.sum() < 50:
        return Light(np.ones(3, np.float32), np.ones(3, np.float32), 'scene_dim')
    px = lin[ok]
    sog = (px.astype(np.float64) ** 6).mean(0) ** (1 / 6)
    sm = cv2.GaussianBlur(lin, (0, 0), 1.0)
    g = np.sqrt(cv2.Sobel(sm, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(sm, cv2.CV_32F, 0, 1) ** 2)
    ok_e = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ge = (g[ok_e].astype(np.float64) ** 6).mean(0) ** (1 / 6) if ok_e.sum() > 50 else sog
    wp, level, sel_n = None, None, 0
    # the brightest near-neutral pixels, re-chosen as the estimate moves; started from the other two estimates
    # together, or when nothing is near-neutral under that (grey edges misled by large flat coloured patches), from
    # shades of grey alone, or from the camera's own balance
    for w in (np.sqrt(np.maximum(sog, 1e-6) * np.maximum(ge, 1e-6)), np.maximum(sog, 1e-6), np.ones(3)):
        for _ in range(4):
            n = lin / (w / w.mean())
            Y = n.mean(2)
            dev = np.abs(n / np.maximum(Y[..., None], 1e-5) - 1).max(2)
            cand = ok & (dev < 0.25) & (Y > 0.01)
            if cand.sum() < 30:
                break
            thr = np.quantile(Y[cand], 0.98)
            sel = cand & (Y >= thr)
            sel_n = int(sel.sum())
            wp = np.median(lin[sel], 0)
            w = wp
        if wp is not None:
            break
    ests = [sog / sog.sum(), ge / ge.sum()] + ([wp / wp.sum()] if wp is not None and wp.sum() > 0 else [])
    chroma = np.median(np.array(ests), 0) if len(ests) == 3 else np.mean(np.array(ests), 0)
    burnt = (small >= CLIP).all(2)                            # a white thing clipped in all three channels: the
    if burnt.sum() >= max(30, CLIP_WHITE_AREA * burnt.size):  # brightest thing there is reads neutral, so the camera's
        chroma = np.full(3, 1 / 3)                            # own balance is the best guess, and white is at least
        wp, sel_n = np.full(3, float(_LIN[CLIP])), int(burnt.sum())   # that bright
    bal = (1 / 3) / np.maximum(chroma, 1e-4)
    Yall = float(np.median((lin * bal).mean(2)))
    if wp is not None and sel_n >= 5:
        level = float((wp * bal).mean())
    k, source = 1.0, 'scene_dim'
    if level is not None and level > WHITE_STANDS_OUT * max(Yall, 1e-4):
        k, source = float(np.clip(TARGET_WHITE / max(level, 1e-4), *GAIN_RANGE)), 'scene'
    white = (chroma * 3 * (level if level is not None else 1.0)).astype(np.float32)
    return Light((bal * k).astype(np.float32), white, source)


def from_reference(white_bgr, black_bgr=None):
    """The light from a known white (and black) as they read in the picture (8-bit BGR)."""
    w = _LIN[np.clip(np.round(np.asarray(white_bgr, float)), 0, 255).astype(int)].astype(np.float64)
    b = None if black_bgr is None else _LIN[np.clip(np.round(np.asarray(black_bgr, float)), 0, 255).astype(int)]
    ww = w if b is None else np.maximum(w - b, 1e-4) / np.maximum(1 - b, 1e-4)
    gains = TARGET_WHITE / np.maximum(ww, 1e-4)
    gains = np.clip(gains, GAIN_RANGE[0] * 0.5, GAIN_RANGE[1] * 2)
    return Light(gains.astype(np.float32), w.astype(np.float32), 'reference',
                 None if b is None else np.asarray(b, np.float32))


# ------------------------------------------------------------------------------------------------ per picture
_cache = OrderedDict()           # frame key -> Light (the last few pictures)
_refs = OrderedDict()            # frame key -> Light from a reference (set_reference)
_CACHE_N = 8


def _root(a):
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


def _frame(bgr):
    """The whole picture bgr is a crop of (numpy view), or bgr itself."""
    r = _root(bgr)
    if r is bgr or r.ndim != 3 or r.shape[2] != 3 or r.dtype != np.uint8 or bgr.ndim != 3 \
            or bgr.strides != r.strides:
        return bgr
    return r


def _key(img):
    sub = np.ascontiguousarray(img[::23, ::29])
    return (id(img), img.shape, hash(sub.tobytes()))


def set_reference(bgr, white_bgr, black_bgr=None):
    """Remember the white (and black) a reference reads in this picture: the finders looking at it, or at a crop of
    it, normalise with it instead of estimating. Returns the Light."""
    light = from_reference(white_bgr, black_bgr)
    _refs[_key(_frame(bgr))] = light
    while len(_refs) > _CACHE_N:
        _refs.popitem(last=False)
    return light


def light_of(bgr, white_bgr=None, black_bgr=None):
    """The Light for a picture: from the reference given, or set for it, or estimated (cached per picture; a crop
    uses the whole picture's)."""
    if white_bgr is not None:
        return from_reference(white_bgr, black_bgr)
    frame = _frame(bgr)
    k = _key(frame)
    if k in _refs:
        return _refs[k]
    if k not in _cache:
        _cache[k] = estimate(frame)
        while len(_cache) > _CACHE_N:
            _cache.popitem(last=False)
    return _cache[k]


def normalise(bgr, white_bgr=None, black_bgr=None, light=None):
    """The picture with the light taken out (uint8 BGR, same size): white neutral, at TARGET_WHITE."""
    light = light or light_of(bgr, white_bgr, black_bgr)
    luts = light.luts()
    out = cv2.merge([cv2.LUT(np.ascontiguousarray(bgr[..., c]), luts[c]) for c in range(3)])
    clip_c = bgr >= CLIP
    clipped = clip_c.any(2)
    if clipped.any():                                         # clipped: white (at its brightest corrected channel)
        o = _LIN[out[clipped]]                                # where the channels that are not clipped could be as
        cc = clip_c[clipped]                                  # high as the clipped ones (a pink plate's clipped red
        hi = np.where(cc, o, 0).max(1)                        # with its green and blue well below stays pink)
        lo = np.where(cc, 1.0, o).min(1)
        white = lo >= CLIP_WHITE * hi
        idx = np.flatnonzero(clipped.ravel())[white]
        flat = out.reshape(-1, 3)
        flat[idx] = flat[idx].max(1, keepdims=True)
    return out


def hsv(bgr, white_bgr=None, black_bgr=None, light=None):
    """HSV (OpenCV: hue 0-180) of the normalised picture."""
    return cv2.cvtColor(normalise(bgr, white_bgr, black_bgr, light), cv2.COLOR_BGR2HSV)


_levels = OrderedDict()


def levels(bgr, light):
    """The whole picture's median brightness and saturation (HSV V and S, 0-255) once normalised with light: the
    table's own, as the table fills most of the picture (a crop: its whole picture's)."""
    frame = _frame(bgr)
    k = (_key(frame), tuple(np.round(light.gains, 4)))
    if k not in _levels:
        H, W = frame.shape[:2]
        f = max(1, int(round(max(H, W) / 320)))
        small = np.ascontiguousarray(frame[::f, ::f])
        h = hsv(small, light=light)
        _levels[k] = dict(v=float(np.median(h[..., 2])), s=float(np.median(h[..., 1])))
        while len(_levels) > _CACHE_N * 2:
            _levels.popitem(last=False)
    return _levels[k]
