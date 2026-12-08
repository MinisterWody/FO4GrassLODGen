from __future__ import annotations
import contextlib
import io
import os
import struct
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np
from . import rust
from . import texconv as _texconv
from PIL import Image

ALPHA_THRESHOLD = 128


def _coverage(a: np.ndarray, threshold: int = ALPHA_THRESHOLD) -> float:
    return float(np.count_nonzero(a >= threshold)) / a.size if a.size else 0.0


def _preserve_coverage(a: np.ndarray, target: float, threshold: int = ALPHA_THRESHOLD) -> np.ndarray:
    if a.size == 0 or target <= 0:
        return np.zeros_like(a, dtype=np.uint8)
    if target >= 1:
        return np.maximum(a, threshold).astype(np.uint8)
    if a.dtype == np.uint8:
        return _preserve_coverage_u8(a, target, threshold)
    af = a.astype(np.float32)
    lo, hi = 0.0, 8.0
    for _ in range(18):
        mid = (lo + hi) * 0.5
        cov = float(np.count_nonzero(np.clip(af * mid, 0, 255) >= threshold)) / a.size
        if cov < target:
            lo = mid
        else:
            hi = mid
    # select whichever endpoint gives closer discrete coverage
    opts = []
    for f in (lo, hi):
        q = np.clip(np.floor(af * f + 0.5), 0, 255).astype(np.uint8)
        opts.append((abs(_coverage(q, threshold) - target), q))
    return min(opts, key=lambda x: x[0])[1]


_ALPHAS = np.arange(256, dtype=np.float32)


def _preserve_coverage_u8(a: np.ndarray, target: float, threshold: int) -> np.ndarray:
    """``_preserve_coverage`` of 8-bit alpha: every texel of a value scales the same, so
    each step counts the 256 values (how many texels have each) instead of the texels. The same
    float32 arithmetic per value, so the same choice and the same result."""
    hist = np.bincount(np.asarray(a).ravel(), minlength=256)
    size = a.size
    lo, hi = 0.0, 8.0
    for _ in range(18):
        mid = (lo + hi) * 0.5
        cov = float(hist[np.clip(_ALPHAS * mid, 0, 255) >= threshold].sum()) / size
        if cov < target:
            lo = mid
        else:
            hi = mid
    opts = []
    for f in (lo, hi):
        lut = np.clip(np.floor(_ALPHAS * f + 0.5), 0, 255).astype(np.uint8)
        opts.append((abs(float(hist[lut >= threshold].sum()) / size - target), lut))
    return min(opts, key=lambda x: x[0])[1][a]


def _quads(img: np.ndarray) -> list[np.ndarray]:
    """The texels each next-level texel averages, as up to four arrays of the next level's size.

    Direct3D/DDS mip dimensions are max(1, base >> level): odd dimensions floor-divide
    (53 -> 26 -> 13 ...), so the unpaired last row/column is left out, and a dimension
    of 1 stays 1 (its texels pair only along the other axis). Order: (0,0), (0,1),
    (1,0), (1,1).
    """
    h, w = img.shape[:2]
    nh = max(1, h // 2)
    nw = max(1, w // 2)
    kh = 1 if h == 1 else 2
    kw = 1 if w == 1 else 2
    crop = img[: nh * kh, : nw * kw]
    return [crop[dy::kh, dx::kw] for dy in range(kh) for dx in range(kw)]


def _down2_rgba(img: np.ndarray, *, threshold: int = ALPHA_THRESHOLD, preserve: bool = True) -> np.ndarray:
    """Next mip level: colour weighted by alpha, alpha averaged, then coverage restored.

    Vectorised with the same arithmetic as the old per-texel loop: every sum
    is of whole numbers below 2**24, so it is exact in float32 in any order.
    """
    quads = [q.astype(np.float32) for q in _quads(np.asarray(img))]
    asum = quads[0][..., 3].copy()
    rgb = quads[0][..., :3] * quads[0][..., 3:4]
    for q in quads[1:]:
        asum += q[..., 3]
        rgb += q[..., :3] * q[..., 3:4]
    nh, nw = asum.shape
    outf = np.zeros((nh, nw, 4), np.float32)
    has = asum > 1e-6
    outf[..., :3] = np.divide(rgb, asum[..., None], out=np.zeros_like(rgb), where=has[..., None])
    outf[..., 3] = asum / np.float32(len(quads))
    ao = np.clip(np.floor(outf[..., 3] + 0.5), 0, 255).astype(np.uint8)
    if preserve:
        ao = _preserve_coverage(ao, _coverage(img[..., 3], threshold), threshold)
    out = np.empty((nh, nw, 4), np.uint8)
    out[..., :3] = np.clip(np.floor(outf[..., :3] + 0.5), 0, 255).astype(np.uint8)
    out[..., 3] = ao
    return out


# Alpha boost (Advanced > Alpha boost): after the coverage match, alpha goes through
# 1 - (1 - a)^n with n = 1 + 3 * boost. 1 (100%) is the four-layer response;
# 0 leaves the matched alpha as it is, so the texture covers what the render covers.
BOOST_LAYERS = 4.0


def boost_exponent(boost: float) -> float:
    return 1.0 + (BOOST_LAYERS - 1.0) * min(max(float(boost), 0.0), 1.0)


def boost_alpha(alpha_u8: np.ndarray, boost: float = 1.0) -> np.ndarray:
    """The boosted alpha (uint8) of a coverage-matched alpha (uint8)."""
    n = boost_exponent(boost)
    if n == 1.0:
        return np.asarray(alpha_u8, np.uint8).copy()
    af = np.asarray(alpha_u8).astype(np.float32) / 255.0
    boosted = 1.0 - np.power(1.0 - af, n)
    return np.clip(np.floor(boosted * 255.0 + 0.5), 0, 255).astype(np.uint8)


def resolve_fant_keep_coverage_x4(
    img: np.ndarray, width: int, height: int, *, threshold: int = ALPHA_THRESHOLD, boost: float = 1.0, matched=None
) -> np.ndarray:
    """Canonical high-resolution -> runtime diffuse resolve.

    This intentionally reproduces the selected synthetic candidate exactly:
      * FANT/area (box) downsampling
      * premultiplied-alpha color filtering in the source/sRGB values
      * alpha scale chosen so alpha-test coverage at 128 matches the
        high-resolution raster's coverage at 128 (keep-coverage 0.5)
      * four-layer-equivalent alpha transfer A'=1-(1-A)^4

    The returned 64x64 RGBA image is the canonical diffuse from which the mesh
    fitter works (after a BC3 base-level round trip) and which is subsequently
    cropped into the runtime DDS.
    """
    src = np.asarray(img, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 4:
        raise ValueError('RGBA image required')
    h, w, _ = src.shape
    if width <= 0 or height <= 0 or w % width or h % height:
        raise ValueError((src.shape, (height, width)))
    sy = h // height
    sx = w // width
    sf = src.astype(np.float32) / 255.0
    a = sf[..., 3]
    premul = sf[..., :3] * a[..., None]

    # Exact area average for the integral 1024/2048 -> 64 ratios used here.
    out_a = a.reshape(height, sy, width, sx).mean(axis=(1, 3))
    out_p = premul.reshape(height, sy, width, sx, 3).mean(axis=(1, 3))
    rgb = np.zeros_like(out_p, dtype=np.float32)
    valid = out_a > 1e-8
    rgb[valid] = out_p[valid] / out_a[valid, None]

    # Keep coverage at the alpha cutoff using the high-resolution raster as the target,
    # matching the selected DirectXTex-style synthetic candidate. At the default cutoff the
    # reference stays 0.5, as validated (it selects the same texels as 128 / 255).
    ref = 0.5 if threshold == ALPHA_THRESHOLD else float(threshold) / 255.0
    target = float(np.mean((src[..., 3].astype(np.float32) / 255.0) >= ref))

    def cov(f: float) -> float:
        return float(np.mean(np.clip(out_a * f, 0.0, 1.0) >= ref))

    lo = 0.0
    hi = 1.0
    while cov(hi) < target and hi < 128.0:
        hi *= 2.0
    if hi >= 128.0 and cov(hi) < target:
        corrected = out_a.copy()
    else:
        for _ in range(40):
            mid = (lo + hi) * 0.5
            if cov(mid) < target:
                lo = mid
            else:
                hi = mid
        opts = []
        for f in (lo, hi):
            aa = np.clip(out_a * f, 0.0, 1.0)
            opts.append((abs(float(np.mean(aa >= ref)) - target), aa))
        corrected = min(opts, key=lambda x: x[0])[1]
    alpha_u8 = np.clip(np.floor(corrected * 255.0 + 0.5), 0, 255).astype(np.uint8)

    # Selected user-validated alpha response: four identical alpha layers overlaid (Alpha
    # boost 100%; less boost, fewer layers). ``matched`` (a list) receives the alpha before it.
    if matched is not None:
        matched.append(alpha_u8)
    out = np.empty((height, width, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.floor(rgb * 255.0 + 0.5), 0, 255).astype(np.uint8)
    out[..., 3] = boost_alpha(alpha_u8, boost)
    return out


def _keep_transparent_border(
    img: np.ndarray, target_coverage: float, *, threshold: int = ALPHA_THRESHOLD
) -> np.ndarray:
    """Keep every mip clamp-safe by forcing its perimeter transparent.

    Once a mip is too small to have an interior (1xN, 2xN, Nx1, Nx2), the
    entire mip is transparent. This is deliberate: out-of-range triangle UVs
    must never turn into an opaque clamped smear at the tail of the mip chain.
    """
    out = np.asarray(img, dtype=np.uint8).copy()
    h, w, _ = out.shape
    if h < 3 or w < 3:
        out[...] = 0
        return out
    out[0, :, :] = 0
    out[-1, :, :] = 0
    out[:, 0, :] = 0
    out[:, -1, :] = 0
    interior = out[1:-1, 1:-1, 3]
    if interior.size:
        desired = min(1.0, target_coverage * (h * w) / interior.size)
        out[1:-1, 1:-1, 3] = _preserve_coverage(interior, desired, threshold)
    return out


def _erase_keep_coverage(
    img: np.ndarray, mask: np.ndarray, target_coverage: float, *, threshold: int = ALPHA_THRESHOLD
) -> np.ndarray:
    """Force the texels in ``mask`` transparent and keep the level's coverage in the rest."""
    out = np.asarray(img, dtype=np.uint8).copy()
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return out
    lost = bool((out[..., 3][mask] >= threshold).any())
    out[mask] = 0
    rest = ~mask
    if lost and rest.any():
        desired = min(1.0, target_coverage * mask.size / int(rest.sum()))
        alpha = out[..., 3]
        alpha[rest] = _preserve_coverage(alpha[rest], desired, threshold)
    return out


# Rings of texels that take the colour of their visible neighbours; anything further
# away gets the mean visible colour.
BLEED_STEPS = 8


def bleed_rgb(rgb: np.ndarray, known: np.ndarray, *, steps: int = BLEED_STEPS) -> np.ndarray:
    """Fill the texels outside ``known`` with colour spread out from the ``known`` ones.

    Each step gives every unfilled texel next to a filled one the mean of its filled
    8-neighbours; after ``steps`` rings the rest get the mean of the known texels. Known
    texels are returned unchanged. Used so that bilinear filtering, mip reduction and block
    compression never mix black from empty texels into the visible edge (edge padding).
    """
    rgb = np.asarray(rgb)
    known = np.asarray(known, dtype=bool)
    if known.all() or not known.any():
        return rgb.copy()
    # Rust code: the Rust twin, checked against this one in check mode.
    use = rust.mode()
    got, err, tn = None, '', 0.0
    if use != 'off' and rgb.dtype == np.uint8:
        t = perf_counter()
        try:
            got = rust.bleed(rgb, known, steps)
        except rust.Unavailable as e:
            err = str(e)
        tn = perf_counter() - t
        if use == 'on' and got is not None:
            rust.tally('bleed', 'used', rust_seconds=tn)
            return got
    t = perf_counter()
    out = _bleed_rgb(rgb, known, steps)
    if use != 'off' and rgb.dtype == np.uint8:
        tp = perf_counter() - t
        if got is None:
            rust.tally('bleed', 'python', tp, tn, err)
        else:
            differ = int(np.count_nonzero(out != got))
            detail = f'{differ} of {out.size} values ({rgb.shape})' if differ else ''
            rust.tally('bleed', 'different' if differ else 'same', tp, tn, detail)
    return out


def _bleed_rgb(rgb: np.ndarray, known: np.ndarray, steps: int) -> np.ndarray:
    """The Python body of ``bleed_rgb`` (``known`` has known and unknown texels)."""
    h, w, c = rgb.shape
    W = w + 2
    # The image with a one-texel frame of unfilled texels, so every texel has 8 neighbours;
    # flat, so a texel's neighbours are fixed offsets.
    work = np.zeros((h + 2, W, c), np.float32)
    work[1:-1, 1:-1][known] = rgb[known]
    filled = np.zeros((h + 2, W), bool)
    filled[1:-1, 1:-1] = known
    flat_work = work.reshape(-1, c)
    flat_filled = filled.reshape(-1)
    # Each ring is worked out on its own texels only (it was every texel of the image
    # each step), with the same float32 sums in the same neighbour order, so the result is the
    # same to the bit.
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    offsets = [dy * W + dx for dy, dx in shifts]
    for _ in range(max(0, int(steps))):
        near = np.zeros((h, w), bool)
        for dy, dx in shifts:
            near |= filled[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
        near &= ~filled[1:-1, 1:-1]
        ys, xs = np.nonzero(near)
        if not len(ys):
            break
        at = (ys + 1) * W + (xs + 1)
        acc = np.zeros((len(at), c), np.float32)
        cnt = np.zeros(len(at), np.float32)
        for off in offsets:
            k = flat_filled[at + off]
            acc += flat_work[at + off] * k[:, None]
            cnt += k
        flat_work[at] = acc / cnt[:, None]
        flat_filled[at] = True
        if filled[1:-1, 1:-1].all():
            break
    work = work[1:-1, 1:-1]
    filled = filled[1:-1, 1:-1]
    out = rgb.copy()
    ring = filled & ~known
    out[ring] = np.clip(np.floor(work[ring] + 0.5), 0, 255).astype(rgb.dtype)
    if not filled.all():
        # The rest: the mean of the known texels (one value; worked out once).
        mean = work[known].mean(axis=0)
        out[~filled] = np.clip(np.floor(mean + 0.5), 0, 255).astype(rgb.dtype)
    return out


def bleed_transparent_rgba(img: np.ndarray, *, steps: int = BLEED_STEPS) -> np.ndarray:
    """RGBA with the RGB of fully transparent texels bled from visible ones; alpha unchanged."""
    img = np.asarray(img, dtype=np.uint8)
    out = img.copy()
    out[..., :3] = bleed_rgb(img[..., :3], img[..., 3] > 0, steps=steps)
    return out


def mip_chain(
    base: np.ndarray,
    *,
    threshold: int = ALPHA_THRESHOLD,
    transparent_border: bool = False,
    bleed: bool = True,
    erase=None,
) -> list[np.ndarray]:
    """Coverage-preserving mip chain. With ``bleed`` every level's transparent texels carry
    the colour of the nearby visible texels (alpha, and so coverage, is unchanged).

    ``erase(height, width)`` gives the texels of a mip level to force transparent (the edge
    texels cards read from outside the texture, cardfit.clamp_footprint); the level's
    coverage is kept in the others. ``transparent_border`` erases the whole outer ring.
    Rust code: the Rust twin, checked against this one in check mode."""
    first = np.asarray(base, dtype=np.uint8)

    def python():
        return _mip_chain(first, threshold, transparent_border, bleed, erase)

    if first.ndim != 3 or first.shape[2] != 4:
        return python()

    def in_rust():
        masks = None
        if not transparent_border and erase is not None:
            masks = [erase(h, w) for h, w in rust.chain_sizes(*first.shape[:2])[1:]]
        return rust.mip_chain(first, int(threshold), transparent_border, masks, bleed, BLEED_STEPS)

    return rust.twin('mip_chain', in_rust, python)


def _mip_chain(first: np.ndarray, threshold, transparent_border: bool, bleed: bool, erase) -> list[np.ndarray]:
    out = [bleed_transparent_rgba(first) if bleed else first]
    while out[-1].shape[0] > 1 or out[-1].shape[1] > 1:
        target = _coverage(out[-1][..., 3], threshold)
        nxt = _down2_rgba(out[-1], threshold=threshold, preserve=True)
        if transparent_border:
            nxt = _keep_transparent_border(nxt, target, threshold=threshold)
        elif erase is not None:
            nxt = _erase_keep_coverage(nxt, erase(*nxt.shape[:2]), target, threshold=threshold)
        out.append(bleed_transparent_rgba(nxt) if bleed else nxt)
    return out


def _dxt5_payload(img: np.ndarray) -> bytes:
    bio = io.BytesIO()
    Image.fromarray(img, 'RGBA').save(bio, format='DDS', pixel_format='DXT5')
    raw = bio.getvalue()
    if raw[:4] != b'DDS ' or raw[84:88] != b'DXT5':
        raise ValueError('Pillow did not emit DXT5')
    return raw[128:]


def write_dxt5_mipped(
    path: str | Path,
    base: np.ndarray,
    *,
    threshold: int = ALPHA_THRESHOLD,
    transparent_border: bool = False,
    erase=None,
) -> list[float]:
    mips = mip_chain(base, threshold=threshold, transparent_border=transparent_border, erase=erase)
    return write_dxt5_levels(path, mips, threshold=threshold)


def write_dxt5_levels(
    path: str | Path, mips: list[np.ndarray], *, threshold: int = ALPHA_THRESHOLD, reuse=None
) -> list[float]:
    """Write a diffuse texture from a ready mip chain (BC7 with texconv, else DXT5).

    ``reuse``: a bcreuse.Reuse for each of the first levels, the blocks texconv already
    compressed."""
    h, w, _ = mips[0].shape
    if _texconv.active():
        return _write_bc7_texconv(path, mips, threshold, reuse)
    payloads = [_dxt5_payload(x) for x in mips]
    for im, p in zip(mips, payloads):
        ih, iw, _ = im.shape
        expected = max(1, (iw + 3) // 4) * max(1, (ih + 3) // 4) * 16
        if len(p) != expected:
            raise ValueError((iw, ih, len(p), expected))
    # DDS_HEADER for classic DXT5 + mip chain
    DDSD_CAPS = 0x1
    DDSD_HEIGHT = 0x2
    DDSD_WIDTH = 0x4
    DDSD_PIXELFORMAT = 0x1000
    DDSD_MIPMAPCOUNT = 0x20000
    DDSD_LINEARSIZE = 0x80000
    flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_MIPMAPCOUNT | DDSD_LINEARSIZE
    linear = len(payloads[0])
    DDPF_FOURCC = 0x4
    DDSCAPS_COMPLEX = 0x8
    DDSCAPS_TEXTURE = 0x1000
    DDSCAPS_MIPMAP = 0x400000
    caps = DDSCAPS_TEXTURE | DDSCAPS_COMPLEX | DDSCAPS_MIPMAP
    fourcc = struct.unpack('<I', b'DXT5')[0]
    hdr = (
        b'DDS '
        + struct.pack('<7I', 124, flags, h, w, linear, 0, len(mips))
        + struct.pack('<11I', *([0] * 11))
        + struct.pack('<8I', 32, DDPF_FOURCC, fourcc, 0, 0, 0, 0, 0)
        + struct.pack('<5I', caps, 0, 0, 0, 0)
    )
    if len(hdr) != 128:
        raise AssertionError(len(hdr))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + b''.join(payloads))
    # structural validation + first mip decode by Pillow
    check = path.read_bytes()
    if struct.unpack_from('<I', check, 28)[0] != len(mips):
        raise ValueError('DDS mip count')
    with Image.open(path, formats=['DDS']) as im:
        im.load()
        if im.size != (w, h):
            raise ValueError('DDS base decode size')
    return [_coverage(x[..., 3], threshold) for x in mips]


def resolve_fant_keep_coverage_x4_any(
    img: np.ndarray, width: int, height: int, *, threshold: int = ALPHA_THRESHOLD, boost: float = 1.0, matched=None
) -> np.ndarray:
    """FANT/area + keep-coverage + x4 alpha for arbitrary source/target sizes.

    The validated fast path above requires integral box factors. Aspect-correct
    cropped billboards do not generally divide evenly, so this function performs
    the same premultiplied-alpha area filtering with Pillow's BOX/FANT-style
    resampler in float space, then applies the same coverage correction and x4
    alpha response. Integral cases use the exact validated implementation.
    """
    src = np.asarray(img, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] != 4:
        raise ValueError('RGBA image required')
    h, w, _ = src.shape
    if width <= 0 or height <= 0:
        raise ValueError((src.shape, (height, width)))
    if w % width == 0 and h % height == 0:
        return resolve_fant_keep_coverage_x4(src, width, height, threshold=threshold, boost=boost, matched=matched)

    # Rust code: the Rust twin, checked against this one in check mode.
    use = rust.mode()
    got, err, tn = None, '', 0.0
    if use != 'off':
        t = perf_counter()
        try:
            got = rust.resolve(src, width, height, float(threshold), _boost_table(float(boost)))
        except rust.Unavailable as e:
            err = str(e)
        tn = perf_counter() - t
        if use == 'on' and got is not None:
            rust.tally('diffuse_resolve', 'used', rust_seconds=tn)
            if matched is not None:
                matched.append(got[1])
            return got[0]
    t = perf_counter()
    out, alpha_u8 = _resolve_any(src, width, height, threshold, boost)
    if use != 'off':
        tp = perf_counter() - t
        if got is None:
            rust.tally('diffuse_resolve', 'python', tp, tn, err)
        else:
            differ = int(np.count_nonzero(out != got[0])) + int(np.count_nonzero(alpha_u8 != got[1]))
            detail = f'{differ} of {out.size + alpha_u8.size} values ({w}x{h} to {width}x{height})' if differ else ''
            rust.tally('diffuse_resolve', 'different' if differ else 'same', tp, tn, detail)
    if matched is not None:
        matched.append(alpha_u8)
    return out


@lru_cache(maxsize=16)
def _boost_table(boost: float) -> np.ndarray:
    """``boost_alpha`` of every alpha (the Rust resolve looks its alpha up here)."""
    table = boost_alpha(np.arange(256, dtype=np.uint8), boost)
    table.setflags(write=False)
    return table


def _resolve_any(src: np.ndarray, width: int, height: int, threshold: int, boost: float):
    """The resolve of ``resolve_fant_keep_coverage_x4_any`` for sizes that do not divide:
    (RGBA, the coverage-matched alpha before the boost)."""
    sf = src.astype(np.float32) / 255.0
    a = sf[..., 3]
    premul = sf[..., :3] * a[..., None]

    def resize_f(ch: np.ndarray) -> np.ndarray:
        im = Image.fromarray(np.asarray(ch, dtype=np.float32), mode='F')
        return np.asarray(im.resize((width, height), Image.Resampling.BOX), dtype=np.float32)

    out_a = resize_f(a)
    out_p = np.stack([resize_f(premul[..., i]) for i in range(3)], axis=-1)
    rgb = np.zeros_like(out_p, dtype=np.float32)
    valid = out_a > 1e-8
    rgb[valid] = out_p[valid] / out_a[valid, None]

    ref = float(threshold) / 255.0
    target = float(np.mean((src[..., 3].astype(np.float32) / 255.0) >= ref))

    def cov(f: float) -> float:
        return float(np.mean(np.clip(out_a * f, 0.0, 1.0) >= ref))

    lo = 0.0
    hi = 1.0
    while cov(hi) < target and hi < 128.0:
        hi *= 2.0
    if hi >= 128.0 and cov(hi) < target:
        corrected = out_a.copy()
    else:
        for _ in range(40):
            mid = (lo + hi) * 0.5
            if cov(mid) < target:
                lo = mid
            else:
                hi = mid
        opts = []
        for f in (lo, hi):
            aa = np.clip(out_a * f, 0.0, 1.0)
            opts.append((abs(float(np.mean(aa >= ref)) - target), aa))
        corrected = min(opts, key=lambda x: x[0])[1]
    alpha_u8 = np.clip(np.floor(corrected * 255.0 + 0.5), 0, 255).astype(np.uint8)
    out = np.empty((height, width, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.floor(rgb * 255.0 + 0.5), 0, 255).astype(np.uint8)
    out[..., 3] = boost_alpha(alpha_u8, boost)
    return out, alpha_u8


def _down2_rgb_data(img: np.ndarray) -> np.ndarray:
    """Next BC5 data level (smooth/spec): plain average (exact in float32: whole numbers)."""
    src = np.asarray(img, dtype=np.uint8)
    h, w, c = src.shape
    if c < 2:
        raise ValueError('BC5 source needs at least two channels')
    quads = [q[..., :3].astype(np.float32) for q in _quads(src)]
    total = quads[0].copy()
    for q in quads[1:]:
        total += q
    return np.clip(np.floor(total / np.float32(len(quads)) + 0.5), 0, 255).astype(np.uint8)


def bc5_mip_chain(base: np.ndarray) -> list[np.ndarray]:
    """Mip chain of a smooth/spec (BC5 data) map: plain averages. Rust code: the
    Rust twin, checked against this one in check mode."""
    src = np.asarray(base, dtype=np.uint8)
    if src.ndim != 3 or src.shape[2] < 2:
        raise ValueError('BC5 RGB/RG image required')
    return rust.twin('bc5_chain', lambda: rust.data_chain(src, normal=False), lambda: _bc5_mip_chain(src))


def _bc5_mip_chain(src: np.ndarray) -> list[np.ndarray]:
    if src.shape[2] == 2:
        tmp = np.empty((src.shape[0], src.shape[1], 3), np.uint8)
        tmp[..., :2] = src
        tmp[..., 2] = 255
        src = tmp
    else:
        src = src[..., :3].copy()
    out = [src]
    while out[-1].shape[0] > 1 or out[-1].shape[1] > 1:
        out.append(_down2_rgb_data(out[-1]))
    return out


def _bc5_payload(img: np.ndarray) -> bytes:
    bio = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)[..., :3], 'RGB').save(bio, format='DDS', pixel_format='BC5')
    raw = bio.getvalue()
    if raw[:4] != b'DDS ' or raw[84:88] != b'DX10':
        raise ValueError('Pillow did not emit BC5/DX10')
    # Pillow's BC5 encoder emits a 148-byte DX10-header DDS. The BC5 block payload
    # is format-identical to legacy ATI2, which is the convention used by FO4.
    return raw[148:]


def write_bc5_mipped(path: str | Path, base: np.ndarray) -> None:
    """Write a FO4-style legacy ATI2/BC5 texture with a complete mip chain."""
    write_bc5_levels(path, bc5_mip_chain(base))


def write_bc5_levels(path: str | Path, mips: list[np.ndarray], *, builtin: bool = False, reuse=None) -> None:
    """Write a legacy ATI2/BC5 texture from a ready mip chain (any number of levels).

    ``builtin`` skips texconv (for tiny constant textures where it gains nothing). ``reuse``: a
    bcreuse.Reuse for each of the first levels, the blocks texconv already compressed."""
    h, w, _ = mips[0].shape
    if _texconv.active() and not builtin:
        _write_bc5_texconv(path, mips, reuse)
        return
    payloads = [_bc5_payload(x) for x in mips]
    for im, p in zip(mips, payloads):
        ih, iw, _ = im.shape
        expected = max(1, (iw + 3) // 4) * max(1, (ih + 3) // 4) * 16
        if len(p) != expected:
            raise ValueError((iw, ih, len(p), expected))
    DDSD_CAPS = 0x1
    DDSD_HEIGHT = 0x2
    DDSD_WIDTH = 0x4
    DDSD_PIXELFORMAT = 0x1000
    DDSD_MIPMAPCOUNT = 0x20000
    DDSD_LINEARSIZE = 0x80000
    flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_MIPMAPCOUNT | DDSD_LINEARSIZE
    DDPF_FOURCC = 0x4
    DDSCAPS_COMPLEX = 0x8
    DDSCAPS_TEXTURE = 0x1000
    DDSCAPS_MIPMAP = 0x400000
    caps = DDSCAPS_TEXTURE | DDSCAPS_COMPLEX | DDSCAPS_MIPMAP
    fourcc = struct.unpack('<I', b'ATI2')[0]
    hdr = (
        b'DDS '
        + struct.pack('<7I', 124, flags, h, w, len(payloads[0]), 0, len(mips))
        + struct.pack('<11I', *([0] * 11))
        + struct.pack('<8I', 32, DDPF_FOURCC, fourcc, 0, 0, 0, 0, 0)
        + struct.pack('<5I', caps, 0, 0, 0, 0)
    )
    if len(hdr) != 128:
        raise AssertionError(len(hdr))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + b''.join(payloads))
    # Pillow can read legacy ATI2; validate mip 0 and dimensions.
    with Image.open(path, formats=['DDS']) as im:
        im.load()
        if im.size != (w, h):
            raise ValueError('BC5 base decode size')


# --- optional texconv.exe path (see texconv.py); built-in writers remain the fallback ---
_DDSD_STD = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000
_DDSCAPS_STD = 0x1000 | 0x8 | 0x400000


def _check_payloads(mips, payloads):
    for im, payload in zip(mips, payloads):
        ih, iw = im.shape[:2]
        expected = max(1, (iw + 3) // 4) * max(1, (ih + 3) // 4) * 16
        if len(payload) != expected:
            raise ValueError((iw, ih, len(payload), expected))


def _bc7_texconv_file(mips, payloads) -> bytes:
    """BC7_UNORM (DX10 header) file from texconv payloads."""
    _check_payloads(mips, payloads)
    h, w, _ = mips[0].shape
    hdr = (
        b'DDS '
        + struct.pack('<7I', 124, _DDSD_STD, h, w, len(payloads[0]), 0, len(mips))
        + struct.pack('<11I', *([0] * 11))
        + struct.pack('<8I', 32, 0x4, struct.unpack('<I', b'DX10')[0], 0, 0, 0, 0, 0)
        + struct.pack('<5I', _DDSCAPS_STD, 0, 0, 0, 0)
        + struct.pack('<5I', 98, 3, 0, 1, 0)
    )
    if len(hdr) != 148:
        raise AssertionError(len(hdr))
    return hdr + b''.join(payloads)


def _bc5_texconv_file(mips, payloads) -> bytes:
    """BC5U legacy-header file from texconv payloads."""
    _check_payloads(mips, payloads)
    h, w, _ = mips[0].shape
    hdr = (
        b'DDS '
        + struct.pack('<7I', 124, _DDSD_STD, h, w, len(payloads[0]), 1, len(mips))
        + struct.pack('<11I', *([0] * 11))
        + struct.pack('<8I', 32, 0x4, struct.unpack('<I', b'BC5U')[0], 0, 0, 0, 0, 0)
        + struct.pack('<5I', _DDSCAPS_STD, 0, 0, 0, 0)
    )
    if len(hdr) != 128:
        raise AssertionError(len(hdr))
    return hdr + b''.join(payloads)


def _write_file(path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


# A texconv batch collects the textures written by one thread and compresses them with
# one texconv run per format when it ends (see ``texconv_batch``).
_BATCH = threading.local()


@contextlib.contextmanager
def texconv_batch():
    """Within this block, texconv-compressed textures of this thread are written together
    at the end: one texconv run for all BC7 textures and one for all BC5 textures,
    instead of one run per texture. Without texconv it does nothing. The files exist
    once the block has ended without an error.
    """
    if not _texconv.active() or getattr(_BATCH, 'jobs', None) is not None:
        yield
        return
    _BATCH.jobs = []
    try:
        yield
    finally:
        pending = _BATCH.jobs
        _BATCH.jobs = None
    runs = []
    for fmt, build in (('bc7', _bc7_texconv_file), ('bc5', _bc5_texconv_file)):
        chosen = [(path, mips) for f, path, mips in pending if f == fmt]
        if chosen:
            runs.append((fmt, build, chosen))

    memory = getattr(_BATCH, 'memory', None)

    def run(fmt, build, chosen):
        for (path, mips), pl in zip(chosen, _encode_batch(fmt, chosen, memory)):
            _write_file(path, build(mips, pl))

    if len(runs) < 2:
        for r in runs:
            run(*r)
        return
    # The formats' texconv runs at the same time: BC7 mostly waits for the GPU and
    # BC5 works on the CPU. Separate processes writing separate files: the same bytes.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(len(runs) - 1, thread_name_prefix='texconv') as ex:
        others = [ex.submit(run, *r) for r in runs[1:]]
        run(*runs[0])
        for f in others:
            f.result()


@contextlib.contextmanager
def remember_encoded():
    """Within this block (on this thread) texconv batches remember what they compressed,
    so that a texture written again (the BC7 check's next round) keeps the bytes of its blocks
    whose texels are unchanged, under the Rust code setting (bcreuse.chain)."""
    if getattr(_BATCH, 'memory', None) is not None:
        yield
        return
    _BATCH.memory = {}
    try:
        yield
    finally:
        _BATCH.memory = None


# The parity part of a texture's blocks sent to texconv once each (bcreuse.chain), one tally per
# texture.
AGAIN_PART = 'texture_block_reuse'


def _encode_batch(fmt: str, chosen: list, memory: dict | None) -> list[list[bytes]]:
    """The payloads of ``chosen`` ((path, mips) of one format) from one texconv run, under the
    Rust code setting: texconv is given each texture's distinct blocks once, in a
    strip, without those compressed in the round before (a texture written again in this
    ``remember_encoded`` block), and one small level as it is. 'check' gives it the levels too and
    compares; 'on' takes the strip's bytes when the probe level and the samples agree, and
    compresses the texture whole otherwise; 'off' gives it the levels."""
    from . import bcreuse

    use = rust.mode()
    if use == 'off':
        result = _texconv.encode_textures([mips for _p, mips in chosen], fmt)
    else:
        t0 = perf_counter()
        plans = []
        for path, mips in chosen:
            before = memory.get((fmt, str(path))) if memory is not None else None
            plans.append(bcreuse.chain(mips, *before) if before is not None else bcreuse.chain(mips))
        tp = perf_counter() - t0
        if use == 'check':
            textures = [mips for _p, mips in chosen]
        else:
            textures = [[mips[p.probe]] for (_p, mips), p in zip(chosen, plans)]
        t = perf_counter()
        out = _texconv.encode_textures(textures + [[p.image] for p in plans], fmt)
        tw = perf_counter() - t
        result = []
        redo = []
        for i, p in enumerate(plans):
            strip = out[len(chosen) + i][0]
            if use == 'check':
                got, _ok = bcreuse.chain_payloads(p, strip, None)
                bad = [k for k, (a, b) in enumerate(zip(got, out[i])) if a != b]
                detail = f'level {bad[0]} of {chosen[i][0]} differs ({p.reused} blocks not sent)' if bad else ''
                rust.tally(AGAIN_PART, 'different' if bad else 'same', tw, tp, detail)
                result.append(out[i])
                continue
            got, confirmed = bcreuse.chain_payloads(p, strip, out[i][0])
            if confirmed:
                rust.tally(AGAIN_PART, 'used', rust_seconds=tp + tw)
                result.append(got)
            else:
                result.append(None)
                redo.append(i)
        if redo:
            # (texconv gave a known block, or the probe level, other bytes: compressed whole)
            for i, payloads in zip(redo, _texconv.encode_textures([chosen[i][1] for i in redo], fmt)):
                result[i] = payloads
                rust.tally(AGAIN_PART, 'python', 0.0, tp + tw, 'texconv gave a reused block other bytes')
    if memory is not None:
        for (path, mips), payloads in zip(chosen, result):
            memory[(fmt, str(path))] = (mips, payloads)
    return result


def _texconv_write(path, mips, fmt, reuse=None) -> None:
    jobs = getattr(_BATCH, 'jobs', None)
    if jobs is not None:
        jobs.append((fmt, path, mips))
        return
    if reuse:
        payloads = _encode_reusing(mips, fmt, reuse)
    else:
        # (its distinct blocks once, as in a batch)
        payloads = _encode_batch(fmt, [(path, mips)], None)[0]
    _write_file(path, (_bc7_texconv_file if fmt == 'bc7' else _bc5_texconv_file)(mips, payloads))


# The parity part of the block reuse (bcreuse), one tally per texture.
REUSE_PART = 'atlas_block_reuse'


def _encode_reusing(mips, fmt, reuse: list) -> list[bytes]:
    """texconv payloads of every level, the known blocks of the first levels taken from ``reuse``
    (a bcreuse.Reuse each) and the other levels' distinct blocks given once, under the Rust
    code setting: 'check' compresses everything too and compares, 'on' gives texconv the strips
    and one small level as it is, 'off' everything."""
    from . import bcreuse

    use = rust.mode()
    first = len(reuse)
    if use == 'off' or any(lv.shape[0] % 4 or lv.shape[1] % 4 for lv in mips[:first]):
        return _texconv.encode_levels(mips, fmt)
    t0 = perf_counter()
    plans = [bcreuse.plan(lv, r) for lv, r in zip(mips, reuse)]
    rest = bcreuse.chain(mips[first:]) if len(mips) > first else None
    strips = [[p.image] for p in plans] + ([[rest.image]] if rest is not None else [])
    if use == 'check':
        t = perf_counter()
        out = _texconv.encode_textures([mips] + strips, fmt)
        tw = perf_counter() - t
        whole = out[0]
        diff = ''
        for k, (r, p) in enumerate(zip(reuse, plans)):
            got, _confirmed = bcreuse.assemble(r, p, out[1 + k][0])
            diff = bcreuse.where_different(got, whole[k], r)
            if diff:
                diff = f'level {k}: {diff}'
                break
        if not diff and rest is not None:
            levels, _ok = bcreuse.chain_payloads(rest, out[-1][0], None)
            bad = [first + k for k, (a, b) in enumerate(zip(levels, whole[first:])) if a != b]
            diff = f'level {bad[0]} differs ({rest.reused} blocks not sent)' if bad else ''
        rust.tally(REUSE_PART, 'different' if diff else 'same', tw, perf_counter() - t0 - tw, diff)
        return whole
    probe = [[mips[first + rest.probe]]] if rest is not None else []
    out = _texconv.encode_textures(probe + strips, fmt)
    got, confirmed = [], True
    for k, (r, p) in enumerate(zip(reuse, plans)):
        level, ok = bcreuse.assemble(r, p, out[len(probe) + k][0])
        got.append(level)
        confirmed = confirmed and ok
    if rest is not None:
        levels, held = bcreuse.chain_payloads(rest, out[-1][0], out[0][0])
        got += levels
        confirmed = confirmed and held
    if not confirmed:
        # (texconv gave a reused block, or the probe level, other bytes now: compressed whole)
        rust.tally(REUSE_PART, 'python', 0.0, perf_counter() - t0, 'texconv gave a reused block other bytes')
        return _texconv.encode_levels(mips, fmt)
    rust.tally(REUSE_PART, 'used', rust_seconds=perf_counter() - t0)
    return got


def _write_bc7_texconv(path, mips, threshold, reuse=None) -> list[float]:
    """BC7_UNORM (DX10 header) compressed by texconv -bc q (batched inside ``texconv_batch``)."""
    _texconv_write(path, mips, 'bc7', reuse)
    return [_coverage(x[..., 3], threshold) for x in mips]


def _write_bc5_texconv(path, mips, reuse=None) -> None:
    """BC5U/BC5_UNORM legacy-header texture compressed by texconv (batched inside ``texconv_batch``)."""
    _texconv_write(path, mips, 'bc5', reuse)


# ---------------------------------------------------------------------------
# Reading mip levels back (WebUI preview).

# Bytes per 4x4 block of the block-compressed formats, by FourCC and by DXGI format.
_FOURCC_BLOCK = {
    b'DXT1': 8,
    b'DXT2': 16,
    b'DXT3': 16,
    b'DXT4': 16,
    b'DXT5': 16,
    b'ATI1': 8,
    b'BC4U': 8,
    b'BC4S': 8,
    b'ATI2': 16,
    b'BC5U': 16,
    b'BC5S': 16,
}
_DXGI_BLOCK = {
    70: 8,
    71: 8,
    72: 8,
    73: 16,
    74: 16,
    75: 16,
    76: 16,
    77: 16,
    78: 16,
    79: 8,
    80: 8,
    81: 8,
    82: 16,
    83: 16,
    84: 16,
    94: 16,
    95: 16,
    96: 16,
    97: 16,
    98: 16,
    99: 16,
}
_DXGI_PIXEL = {28: 4, 29: 4, 87: 4, 88: 4, 91: 4, 93: 4}  # 8-bit RGBA / BGRA layouts
_DDPF_FOURCC_FLAG = 0x4


@dataclass(frozen=True, slots=True)
class DdsLevel:
    level: int
    width: int
    height: int
    offset: int
    size: int


@dataclass(frozen=True, slots=True)
class DdsLayout:
    """Where every mip level of a DDS file lies, read from its header."""

    format: str  # FourCC, 'DXGI <n>' or 'RGB<bits>'
    header: bytes  # 128 bytes, plus the 20-byte DX10 extension when present
    block_bytes: int  # 0 for uncompressed formats
    pixel_bytes: int  # 0 for block-compressed formats
    levels: tuple[DdsLevel, ...]


def dds_layout(raw: bytes) -> DdsLayout:
    """The mip levels of a 2D DDS texture. Raises ValueError for anything this reader cannot slice."""
    if len(raw) < 128 or raw[:4] != b'DDS ' or struct.unpack_from('<I', raw, 4)[0] != 124:
        raise ValueError('not a DDS file')
    height, width, _pitch, _depth, mip_count = struct.unpack_from('<5I', raw, 12)
    pf_flags, fourcc, bits = struct.unpack_from('<I4sI', raw, 80)
    head = 128
    block = pixel = 0
    if pf_flags & _DDPF_FOURCC_FLAG and fourcc == b'DX10':
        if len(raw) < 148:
            raise ValueError('truncated DX10 header')
        dxgi, dim, _misc, array_size = struct.unpack_from('<4I', raw, 128)
        if dim != 3 or array_size not in (0, 1):
            raise ValueError('only single 2D textures are supported')
        head = 148
        name = f'DXGI {dxgi}'
        block = _DXGI_BLOCK.get(dxgi, 0)
        pixel = _DXGI_PIXEL.get(dxgi, 0)
    elif pf_flags & _DDPF_FOURCC_FLAG:
        name = fourcc.decode('latin-1')
        block = _FOURCC_BLOCK.get(fourcc, 0)
    elif bits in (24, 32):
        name = f'RGB{bits}'
        pixel = bits // 8
    else:
        name = f'flags {pf_flags:#x}'
    if not (block or pixel):
        raise ValueError(f'unsupported DDS pixel format: {name}')
    if not (1 <= width <= 16384 and 1 <= height <= 16384):
        raise ValueError('bad DDS size')
    count = max(1, mip_count)
    levels = []
    offset = head
    for i in range(count):
        w, h = max(1, width >> i), max(1, height >> i)
        size = (max(1, (w + 3) // 4) * max(1, (h + 3) // 4) * block) if block else w * h * pixel
        if offset + size > len(raw):
            if i == 0:
                raise ValueError('truncated DDS file')
            break  # keep the levels that are complete
        levels.append(DdsLevel(i, w, h, offset, size))
        offset += size
        if w == 1 and h == 1:
            break
    return DdsLayout(name, bytes(raw[:head]), block, pixel, tuple(levels))


def decode_dds_level(raw: bytes, level: int, layout: DdsLayout | None = None) -> Image.Image:
    """One mip level as an RGBA image.

    The level is cut out into a DDS of its own (same header, that level's size, one mip) and
    decoded by Pillow, the decoder the preview already uses for level 0.
    """
    layout = layout or dds_layout(raw)
    if not 0 <= level < len(layout.levels):
        raise ValueError(f'mip level {level} out of range 0..{len(layout.levels) - 1}')
    lv = layout.levels[level]
    hdr = bytearray(layout.header)
    pitch = lv.size if layout.block_bytes else lv.width * layout.pixel_bytes
    struct.pack_into('<3I', hdr, 12, lv.height, lv.width, pitch)
    struct.pack_into('<I', hdr, 28, 1)
    with Image.open(io.BytesIO(bytes(hdr) + raw[lv.offset : lv.offset + lv.size]), formats=['DDS']) as im:
        im.load()
        return im.convert('RGBA')


class CompressedLevel:
    """A written block-compressed texture's base level, for decoding parts of it: every
    4 x 4 block decodes on its own, so a part's alpha is that part of compressed_alpha's."""

    def __init__(self, path: str | Path):
        self.raw = Path(path).read_bytes()
        self.layout = dds_layout(self.raw)
        lv = self.layout.levels[0]
        self.width, self.height = lv.width, lv.height
        self.blocks = None
        if self.layout.block_bytes and not (lv.width % 4 or lv.height % 4):
            self.blocks = np.frombuffer(self.raw, np.uint8, lv.size, lv.offset).reshape(
                lv.height // 4, lv.width // 4, self.layout.block_bytes
            )
        self._whole = None

    def alpha(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        """(h, w) uint8: the alpha of the part at (x, y) as the game decodes it."""
        if self.blocks is not None and not (x % 4 or y % 4 or w % 4 or h % 4) and w and h:
            part = np.ascontiguousarray(self.blocks[y // 4 : (y + h) // 4, x // 4 : (x + w) // 4])
            hdr = bytearray(self.layout.header)
            struct.pack_into('<3I', hdr, 12, h, w, part.nbytes)
            struct.pack_into('<I', hdr, 28, 1)
            with Image.open(io.BytesIO(bytes(hdr) + part.tobytes()), formats=['DDS']) as im:
                return np.asarray(im.convert('RGBA'))[..., 3].copy()
        if self._whole is None:
            self._whole = np.asarray(decode_dds_level(self.raw, 0, self.layout))[..., 3].copy()
        return self._whole[y : y + h, x : x + w]


def compressed_alpha(path: str | Path, band_rows: int = 512, threads: int | None = None) -> np.ndarray:
    """Alpha of a written texture's base level as the game decodes it (H x W uint8).

    A block-compressed level is decoded in bands of rows, which bounds the memory a large
    atlas needs (four bytes per texel for one band instead of for the whole texture). The bands
    are decoded on threads (Pillow's decoder releases the GIL): every 4 x 4 block
    decodes on its own, so the alpha is the same."""
    raw = Path(path).read_bytes()
    layout = dds_layout(raw)
    lv = layout.levels[0]
    if not layout.block_bytes or lv.width % 4 or lv.height % 4 or lv.height <= band_rows:
        return np.asarray(decode_dds_level(raw, 0, layout))[..., 3].copy()
    band_rows -= band_rows % 4
    out = np.empty((lv.height, lv.width), np.uint8)
    row_bytes = lv.width // 4 * layout.block_bytes

    def band(y):
        rows = min(band_rows, lv.height - y)
        size = rows // 4 * row_bytes
        hdr = bytearray(layout.header)
        struct.pack_into('<3I', hdr, 12, rows, lv.width, size)
        struct.pack_into('<I', hdr, 28, 1)
        start = lv.offset + y // 4 * row_bytes
        with Image.open(io.BytesIO(bytes(hdr) + raw[start : start + size]), formats=['DDS']) as im:
            out[y : y + rows] = np.asarray(im.convert('RGBA'))[..., 3]

    starts = list(range(0, lv.height, band_rows))
    n = max(1, min(threads or min(8, os.cpu_count() or 1), len(starts)))
    if n == 1:
        for y in starts:
            band(y)
    else:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(n, thread_name_prefix='bc-decode') as ex:
            list(ex.map(band, starts))
    return out
