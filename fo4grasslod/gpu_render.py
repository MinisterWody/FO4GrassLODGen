"""Billboard renders on the GPU (the default; Advanced > Performance > Renderer).

``rasterize_material_maps`` does what billboard.rasterize_material_maps does, with the same
inputs and outputs, through WebGPU (the ``wgpu`` package: Direct3D 12 or Vulkan on any GPU):

* Visibility: two passes over the triangles, each drawn grown by a sixteenth of a pixel. The
  fragment shader repeats the CPU's own steps from the pixel centre and the triangle's corners:
  its barycentrics, its inside test (which lets a centre a hair outside count), the source alpha
  test and its depth. Pass one keeps each pixel's largest depth (atomicMax on an order key of
  the float), pass two the last triangle with that depth: the CPU's winner (largest depth, and
  of equal depths the later triangle), with no depth buffer rounding.
* Shading: a compute pass over every pixel with the same arithmetic as the CPU (its barycentrics
  again, manual bilinear samples with the CPU's texel mapping, the same normal, specular and AO
  steps).

Rounding: numpy rounds every product and quotient on its own and divides exactly; a
GPU may fuse a multiply into the add after it and divide to 2.5 ulp. The shaders round every
product on its own (mul) and correct every division to the exact quotient (div).

The results are still not byte for byte those of the CPU: the GPU computes in single precision
where numpy uses double in places (the bilinear alpha and colour samples), and numpy's matrix
product for the AO lookup has its own rounding. A value right at a rounding step can come out
one step apart. On the 27 vanilla grasses, 108 renders at 2048 (llvmpipe): 3 of 76 million
pixels changed coverage; colour, normal and specular differ by at most 1 in 0.0002% of the
pixels, AO by up to 4 in 0.002%. ``self_check`` measures it on the GPU at hand.

Every worker process opens the GPU once (``_Gpu.get``) and keeps the source textures and AO
depth maps it has uploaded. ``available()`` says whether a GPU can be used, and why not.
"""

from __future__ import annotations

import functools
import os
import threading
import time
from pathlib import Path

import numpy as np

from .billboard import (
    VIEW_FRAMES,
    _file_key,
    _load_texture,
    rgb_to_rgbx,
    default_view,
    project_view,
    source_alpha_threshold,
)
from .materials import MaterialRecord, staged_path
from .source_nif import SourceMesh

# floats per vertex in the vertex table: screen x, y, depth, u, v, normal, tangent, bitangent,
# tint, position
_VERTEX_FLOATS = 20
# The source textures a process keeps on the GPU, least recently used out first,
# by size: about three models' colour, normal and specular maps of 2048 x 2048. A worker's
# renders come from many models; keeping a few on the GPU saves reading and uploading them.
_TEXTURE_BYTES = 192 << 20


_COMMON = """
struct Params {
  size: u32, dw: u32, dh: u32, nw: u32,
  nh: u32, sw: u32, sh: u32, flags: u32,
  alpha_mul: f32, threshold: f32, zero: f32, pad2: f32,
  spec_mult: f32, smoothness: f32, ao_scale: f32, ao_offset: f32,
  ao_bias: f32, ao_size: u32, ao_dirs: u32, pad0: u32,
  target_t: vec4f, target_b: vec4f, target_n: vec4f,
  ao_centre: vec4f, back0: vec4f, back1: vec4f, back2: vec4f,
};
const F_ALPHA_TEST: u32 = 1u;
const F_NORMAL: u32 = 2u;
const F_SPEC: u32 = 4u;
const F_MODEL_SPACE: u32 = 8u;
const F_TINT: u32 = 16u;
const F_AO: u32 = 32u;
const F_TILE_U: u32 = 64u;
const F_TILE_V: u32 = 128u;
const F_TURNED: u32 = 256u;
const VF: u32 = 20u;

fn wrap(u: f32, tile: bool) -> f32 {
  if (tile) { return u - floor(u); }
  return clamp(u, 0.0, 1.0);
}

struct Tap { x0: i32, y0: i32, x1: i32, y1: i32, fx: f32, fy: f32 };

// The CPU's bilinear sample (billboard._bilinear_setup): texel x = wrap(u) * (w - 1).
fn tap(u: f32, v: f32, w: u32, h: u32) -> Tap {
  let x = mul(wrap(u, (P.flags & F_TILE_U) != 0u), f32(w - 1u));
  let y = mul(wrap(v, (P.flags & F_TILE_V) != 0u), f32(h - 1u));
  let x0 = i32(floor(x));
  let y0 = i32(floor(y));
  var t: Tap;
  t.x0 = x0; t.y0 = y0;
  t.x1 = min(x0 + 1, i32(w) - 1);
  t.y1 = min(y0 + 1, i32(h) - 1);
  t.fx = x - f32(x0);
  t.fy = y - f32(y0);
  return t;
}

// numpy rounds every product and every quotient on its own and correctly. A GPU
// may fuse a product into the add after it (one rounding instead of two) and may divide to
// 2.5 ulp. mul() adds the uniform zero (P.zero, 0.0 but unknown to the compiler) to a product:
// fused or not, that is the product rounded once. div() corrects the quotient against its
// exact remainder, then takes of it and its two neighbours the one whose remainder is the
// smallest, which is the correctly rounded one. (WGSL's fma is not always fused, so the
// remainder is Dekker's: products split into halves that multiply exactly.)
fn mul(a: f32, b: f32) -> f32 {
  return a * b + P.zero;
}

fn split_hi(a: f32) -> f32 {
  let c = mul(4097.0, a);
  return c - (c - a);
}

// a - q * b, exactly (but for the rounding of the last subtraction).
fn remainder(a: f32, q: f32, b: f32) -> f32 {
  let p = mul(q, b);
  let qh = split_hi(q);
  let ql = q - qh;
  let bh = split_hi(b);
  let bl = b - bh;
  let e = (((mul(qh, bh) - p) + mul(qh, bl)) + mul(ql, bh)) + mul(ql, bl);
  return (a - p) - e;
}

fn div(a: f32, b: f32) -> f32 {
  let q0 = a / b;
  if (q0 == 0.0 || !(abs(q0) < 1.0e30) || !(abs(b) < 1.0e30) || abs(b) < 1.0e-30) { return q0; }
  let q1 = q0 + remainder(a, q0, b) / b;
  var best = q1;
  var r = abs(remainder(a, q1, b));
  let bits = bitcast<u32>(q1);
  let lo = bitcast<f32>(bits - 1u);
  let hi = bitcast<f32>(bits + 1u);
  let rl = abs(remainder(a, lo, b));
  if (rl < r) {
    best = lo;
    r = rl;
  }
  if (abs(remainder(a, hi, b)) < r) { best = hi; }
  return best;
}

// w0 * a + w1 * b + w2 * c of the float k of triangle t's corners, rounded as numpy does.
fn interp(t: u32, k: u32, w0: f32, w1: f32, w2: f32) -> f32 {
  return mul(w0, V[I[t * 3u] * VF + k]) + mul(w1, V[I[t * 3u + 1u] * VF + k]) + mul(w2, V[I[t * 3u + 2u] * VF + k]);
}

// The CPU's barycentrics (billboard.rasterize_material_maps) of the pixel centre (fx, fy) in
// triangle t, in the same order of operations: (w0, w1, den). Both shaders declare V and I.
fn bary(t: u32, fx: f32, fy: f32) -> vec3f {
  let ia = I[t * 3u];
  let ib = I[t * 3u + 1u];
  let ic = I[t * 3u + 2u];
  let x0 = V[ia * VF];
  let y0 = V[ia * VF + 1u];
  let x1 = V[ib * VF];
  let y1 = V[ib * VF + 1u];
  let x2 = V[ic * VF];
  let y2 = V[ic * VF + 1u];
  let den = mul(y1 - y2, x0 - x2) + mul(x2 - x1, y0 - y2);
  let w0 = div(mul(y1 - y2, fx - x2) + mul(x2 - x1, fy - y2), den);
  let w1 = div(mul(y2 - y0, fx - x2) + mul(x0 - x2, fy - y2), den);
  return vec3f(w0, w1, den);
}
"""

_RENDER = (
    _COMMON
    + """
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> I: array<u32>;
@group(0) @binding(3) var diffuse: texture_2d<u32>;
@group(0) @binding(4) var<storage, read_write> ZK: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> TB: array<atomic<u32>>;

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) tri: u32,
};

// The CPU counts a pixel centre a hair outside a triangle as inside (barycentrics down to
// -1e-5: at most 0.03 px at 2048). The hardware does not, so every triangle is drawn grown by
// GROW px (the fragment shader then applies the CPU's own test): edges move out by GROW,
// a corner along its bisector, by 4 px at most at a needle-sharp corner.
const GROW: f32 = 0.0625;

fn corner(i: u32) -> vec2f {
  return vec2f(V[i * VF], V[i * VF + 1u]);
}

@vertex fn vs(@builtin(vertex_index) vid: u32) -> VOut {
  let t = vid / 3u;
  let c = vid % 3u;
  let i = I[t * 3u + c];
  let p = corner(i);
  let e0 = p - corner(I[t * 3u + (c + 2u) % 3u]);
  let e1 = corner(I[t * 3u + (c + 1u) % 3u]) - p;
  let area = e0.x * e1.y - e0.y * e1.x;
  let l0 = length(e0);
  let l1 = length(e1);
  var q = p;
  if (abs(area) > 1e-8 && l0 > 0.0 && l1 > 0.0) {
    let n0 = sign(area) * vec2f(e0.y, -e0.x) / l0;
    let n1 = sign(area) * vec2f(e1.y, -e1.x) / l1;
    var m = GROW * (n0 + n1) / max(1.0 + dot(n0, n1), 1e-3);
    let ml = length(m);
    if (ml > 4.0) { m = m * (4.0 / ml); }
    q = p + m;
  }
  let s = f32(P.size);
  var o: VOut;
  o.pos = vec4f(q.x * 2.0 / s - 1.0, 1.0 - q.y * 2.0 / s, 0.5, 1.0);
  o.tri = t;
  return o;
}

fn alpha_at(u: f32, v: f32) -> f32 {
  let k = tap(u, v, P.dw, P.dh);
  let a00 = f32(textureLoad(diffuse, vec2i(k.x0, k.y0), 0).a);
  let a10 = f32(textureLoad(diffuse, vec2i(k.x1, k.y0), 0).a);
  let a01 = f32(textureLoad(diffuse, vec2i(k.x0, k.y1), 0).a);
  let a11 = f32(textureLoad(diffuse, vec2i(k.x1, k.y1), 0).a);
  let a = mul(a00, 1.0 - k.fx) + mul(a10, k.fx);
  let b = mul(a01, 1.0 - k.fx) + mul(a11, k.fx);
  return mul(a, 1.0 - k.fy) + mul(b, k.fy);
}

// Visibility as on the CPU: of the fragments that pass its tests, the one with the largest
// depth wins, and of equal depths the later triangle. Pass one keeps each pixel's largest depth
// (as an order key: atomicMax on floats' bits), pass two the last triangle with that depth. The
// depth is the CPU's own float, so no depth buffer rounding decides a tie.
fn order_key(x: f32) -> u32 {
  let b = bitcast<u32>(select(x, 0.0, x == 0.0));
  return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn pixel(o: VOut) -> u32 {
  return u32(o.pos.y) * P.size + u32(o.pos.x);
}

// The CPU's tests of a fragment (inside, then alpha): the order key of its depth, 0 if none.
fn fragment_key(o: VOut) -> u32 {
  let b = bary(o.tri, o.pos.x, o.pos.y);
  if (abs(b.z) < 1e-8) { return 0u; }
  let w0 = b.x;
  let w1 = b.y;
  let w2 = 1.0 - w0 - w1;
  if (w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5) { return 0u; }
  if ((P.flags & F_ALPHA_TEST) != 0u) {
    let uu = interp(o.tri, 3u, w0, w1, w2);
    let vv = interp(o.tri, 4u, w0, w1, w2);
    if (mul(alpha_at(uu, vv), P.alpha_mul) < P.threshold) { return 0u; }
  }
  return order_key(interp(o.tri, 2u, w0, w1, w2));
}

@fragment fn fs_depth(o: VOut) {
  let k = fragment_key(o);
  if (k != 0u) { atomicMax(&ZK[pixel(o)], k); }
}

@fragment fn fs_tri(o: VOut) {
  let k = fragment_key(o);
  if (k != 0u && k == atomicLoad(&ZK[pixel(o)])) { atomicMax(&TB[pixel(o)], o.tri + 1u); }
}
"""
)

_SHADE = (
    _COMMON
    + """
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> I: array<u32>;
@group(0) @binding(3) var diffuse: texture_2d<u32>;
@group(0) @binding(4) var normal_map: texture_2d<u32>;
@group(0) @binding(5) var spec_map: texture_2d<u32>;
@group(0) @binding(6) var<storage, read> TB: array<u32>;
@group(0) @binding(8) var<storage, read> AO: array<f32>;
@group(0) @binding(9) var<storage, read> DIRS: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> OUT: array<u32>;

fn vec3_at(i: u32, k: u32) -> vec3f {
  return vec3f(V[i * VF + k], V[i * VF + k + 1u], V[i * VF + k + 2u]);
}

fn interp3(t: u32, k: u32, w0: f32, w1: f32, w2: f32) -> vec3f {
  return vec3f(interp(t, k, w0, w1, w2), interp(t, k + 1u, w0, w1, w2), interp(t, k + 2u, w0, w1, w2));
}

fn sample_rgb(tex: texture_2d<u32>, u: f32, v: f32, w: u32, h: u32) -> vec3f {
  let k = tap(u, v, w, h);
  let c00 = vec3f(textureLoad(tex, vec2i(k.x0, k.y0), 0).rgb);
  let c10 = vec3f(textureLoad(tex, vec2i(k.x1, k.y0), 0).rgb);
  let c01 = vec3f(textureLoad(tex, vec2i(k.x0, k.y1), 0).rgb);
  let c11 = vec3f(textureLoad(tex, vec2i(k.x1, k.y1), 0).rgb);
  let a = c00 * (1.0 - k.fx) + c10 * k.fx;
  let b = c01 * (1.0 - k.fx) + c11 * k.fx;
  return a * (1.0 - k.fy) + b * k.fy;
}

fn unit(a: vec3f, fallback: vec3f) -> vec3f {
  let ln = sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
  if (ln > 1e-8) { return a / ln; }
  return fallback;
}

fn byte(x: f32) -> u32 {
  return u32(clamp(floor(x + 0.5), 0.0, 255.0));
}

fn pack3(c: vec3f, a: u32) -> u32 {
  return byte(c.x) | (byte(c.y) << 8u) | (byte(c.z) << 16u) | (a << 24u);
}

fn openness(p_model: vec3f) -> f32 {
  var p = p_model;
  if ((P.flags & F_TURNED) != 0u) {
    p = vec3f(dot(P.back0.xyz, p_model), dot(P.back1.xyz, p_model), dot(P.back2.xyz, p_model));
  }
  p = p - P.ao_centre.xyz;
  let n = P.ao_dirs;
  let size = i32(P.ao_size);
  var open = 0u;
  for (var k = 0u; k < n; k = k + 1u) {
    let qu = dot(p, DIRS[k].xyz);
    let qv = dot(p, DIRS[n + k].xyz);
    let qd = dot(p, DIRS[2u * n + k].xyz);
    let x = clamp(i32(qu * P.ao_scale + P.ao_offset), 0, size - 1);
    let y = clamp(i32(qv * P.ao_scale + P.ao_offset), 0, size - 1);
    let above = AO[k * P.ao_size * P.ao_size + u32(y) * P.ao_size + u32(x)];
    if (above <= qd + P.ao_bias) { open = open + 1u; }
  }
  return f32(open) / f32(n);
}

struct Texel {
  rgba: u32,
  n: u32,  // 3 bytes
  s: u32,  // 3 bytes
  ao: u32,
}

fn texel(px: u32) -> Texel {
  let s = P.size;
  let g = vec2u(px % s, px / s);
  let t1 = TB[px];
  if (t1 == 0u) {
    return Texel(0u, 128u | (128u << 8u) | (255u << 16u), 0u, 255u);
  }
  let t = t1 - 1u;
  let wt = bary(t, f32(g.x) + 0.5, f32(g.y) + 0.5);
  let w0 = wt.x;
  let w1 = wt.y;
  let w2 = 1.0 - w0 - w1;
  let a = I[t * 3u];
  let b = I[t * 3u + 1u];
  let c = I[t * 3u + 2u];
  let uu = interp(t, 3u, w0, w1, w2);
  let vv = interp(t, 4u, w0, w1, w2);

  var ao = 255u;
  if ((P.flags & F_AO) != 0u) {
    let pt = interp3(t, 17u, w0, w1, w2);
    ao = byte(openness(pt) * 255.0);
  }

  var rgb = sample_rgb(diffuse, uu, vv, P.dw, P.dh);
  if ((P.flags & F_TINT) != 0u) {
    rgb = rgb * (interp3(t, 14u, w0, w1, w2));
  }

  let N = unit(interp3(t, 5u, w0, w1, w2), vec3f(0.0, 0.0, 1.0));
  var model_n = N;
  if ((P.flags & F_NORMAL) != 0u) {
    let ns = sample_rgb(normal_map, uu, vv, P.nw, P.nh);
    if ((P.flags & F_MODEL_SPACE) != 0u) {
      model_n = unit(ns / 127.5 - vec3f(1.0), N);
    } else {
      let T = unit(interp3(t, 8u, w0, w1, w2), vec3f(1.0, 0.0, 0.0));
      let B = unit(interp3(t, 11u, w0, w1, w2), vec3f(0.0, 1.0, 0.0));
      let nx = ns.x / 127.5 - 1.0;
      let ny = ns.y / 127.5 - 1.0;
      let nz = sqrt(max(0.0, 1.0 - nx * nx - ny * ny));
      model_n = unit(T * nx + B * ny + N * nz, N);
    }
  }
  var tx = model_n.x * P.target_t.x + model_n.y * P.target_t.y + model_n.z * P.target_t.z;
  var ty = model_n.x * P.target_b.x + model_n.y * P.target_b.y + model_n.z * P.target_b.z;
  var tz = model_n.x * P.target_n.x + model_n.y * P.target_n.y + model_n.z * P.target_n.z;
  if (tz < 0.0) { tx = -tx; ty = -ty; tz = -tz; }
  let tv = unit(vec3f(tx, ty, tz), vec3f(0.0, 0.0, 1.0));

  var spec = vec3f(0.0);
  if ((P.flags & F_SPEC) != 0u) {
    spec = sample_rgb(spec_map, uu, vv, P.sw, P.sh);
    spec.x = spec.x * P.spec_mult;
    spec.y = spec.y * P.smoothness;
  }

  return Texel(pack3(rgb, 255u), pack3((tv + vec3f(1.0)) * 127.5, 0u), pack3(spec, 0u), ao);
}

// Four texels an invocation, so the normal and specular planes are written as
// packed RGB (3 bytes a texel, 4 texels in 3 words) and the occlusion as one byte a texel:
// the CPU then copies each plane out whole. OUT: the RGBA plane (a word a texel), then
// normal, specular and occlusion, each starting on a word.
@compute @workgroup_size(64) fn shade(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let s = P.size;
  let total = s * s;
  let group = gid.y * nw.x * 64u + gid.x;
  let first = group * 4u;
  if (first >= total) { return; }
  let rgb_words = (3u * total + 3u) / 4u;
  let n_at = total;
  let s_at = total + rgb_words;
  let a_at = total + 2u * rgb_words;
  var t: array<Texel, 4>;
  var count = 4u;
  if (total - first < 4u) { count = total - first; }
  for (var j = 0u; j < 4u; j = j + 1u) {
    if (j < count) {
      t[j] = texel(first + j);
      OUT[first + j] = t[j].rgba;
    } else {
      t[j] = Texel(0u, 0u, 0u, 0u);
    }
  }
  let w = group * 3u;
  let nw0 = t[0].n | (t[1].n << 24u);
  let nw1 = (t[1].n >> 8u) | (t[2].n << 16u);
  let nw2 = (t[2].n >> 16u) | (t[3].n << 8u);
  let sw0 = t[0].s | (t[1].s << 24u);
  let sw1 = (t[1].s >> 8u) | (t[2].s << 16u);
  let sw2 = (t[2].s >> 16u) | (t[3].s << 8u);
  OUT[n_at + w] = nw0;
  OUT[s_at + w] = sw0;
  if (w + 1u < rgb_words) { OUT[n_at + w + 1u] = nw1; OUT[s_at + w + 1u] = sw1; }
  if (w + 2u < rgb_words) { OUT[n_at + w + 2u] = nw2; OUT[s_at + w + 2u] = sw2; }
  OUT[a_at + group] = t[0].ao | (t[1].ao << 8u) | (t[2].ao << 16u) | (t[3].ao << 24u);
}

"""
)


# What to do when the wgpu package is missing (the log line and the WebUI say it).
INSTALL_HINT = (
    'install it with .venv\\Scripts\\python.exe -m pip install wgpu -c Documents\\constraints.txt in the tool folder, '
    'or run START.bat again'
)


def installed() -> bool:
    """Whether the wgpu package is installed (it is not imported)."""
    import importlib.util

    try:
        return importlib.util.find_spec('wgpu') is not None
    except (ImportError, ValueError):
        return False


class GpuUnavailable(RuntimeError):
    pass


class _Gpu:
    """One GPU device per process, with its pipelines and the textures it has uploaded."""

    _lock = threading.Lock()
    _instance: _Gpu | None = None
    _error: str | None = None

    @classmethod
    def get(cls) -> _Gpu:
        with cls._lock:
            if cls._instance is None and cls._error is None:
                try:
                    cls._instance = cls()
                except Exception as e:  # no package, no adapter, no device
                    cls._error = f'{type(e).__name__}: {e}'
                    if isinstance(e, ImportError) and getattr(e, 'name', '') == 'wgpu':
                        cls._error += f'; {INSTALL_HINT}'
            if cls._instance is None:
                raise GpuUnavailable(cls._error or 'no GPU')
            return cls._instance

    def __init__(self):
        import wgpu

        self.wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference='high-performance')
        if adapter is None:
            raise GpuUnavailable('no GPU adapter')
        info = adapter.info
        self.name = (
            f"{info.get('device', '') or 'GPU'} ({info.get('backend_type', '')}, {info.get('adapter_type', '')})"
        )
        self.software = str(info.get('adapter_type', '')).lower() == 'cpu'
        limits = adapter.limits
        want = {
            'max-storage-buffer-binding-size': min(int(limits['max-storage-buffer-binding-size']), 1 << 30),
            'max-buffer-size': min(int(limits['max-buffer-size']), 1 << 30),
            'max-texture-dimension-2d': int(limits['max-texture-dimension-2d']),
        }
        self.device = adapter.request_device_sync(required_limits=want)
        self.max_side = want['max-texture-dimension-2d']
        self.max_binding = want['max-storage-buffer-binding-size']
        dev = self.device
        render = dev.create_shader_module(code=_RENDER)
        both = wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT
        frag = wgpu.ShaderStage.FRAGMENT
        layout = dev.create_bind_group_layout(
            entries=[
                {'binding': 0, 'visibility': both, 'buffer': {'type': wgpu.BufferBindingType.uniform}},
                {'binding': 1, 'visibility': both, 'buffer': {'type': wgpu.BufferBindingType.read_only_storage}},
                {'binding': 2, 'visibility': both, 'buffer': {'type': wgpu.BufferBindingType.read_only_storage}},
                {'binding': 3, 'visibility': frag, 'texture': {'sample_type': wgpu.TextureSampleType.uint}},
                {'binding': 4, 'visibility': frag, 'buffer': {'type': wgpu.BufferBindingType.storage}},
                {'binding': 5, 'visibility': frag, 'buffer': {'type': wgpu.BufferBindingType.storage}},
            ]
        )
        self.render_layout = layout
        # Two passes over the triangles (fs_depth, fs_tri); the depth attachment is only there
        # because a render pass needs an attachment: nothing is tested or written in it.
        self.render_pipelines = [
            dev.create_render_pipeline(
                layout=dev.create_pipeline_layout(bind_group_layouts=[layout]),
                vertex={'module': render, 'entry_point': 'vs', 'buffers': []},
                primitive={'topology': wgpu.PrimitiveTopology.triangle_list, 'cull_mode': wgpu.CullMode.none},
                depth_stencil={
                    'format': wgpu.TextureFormat.depth32float,
                    'depth_write_enabled': False,
                    'depth_compare': wgpu.CompareFunction.always,
                },
                multisample={'count': 1},
                fragment={'module': render, 'entry_point': entry, 'targets': []},
            )
            for entry in ('fs_depth', 'fs_tri')
        ]
        self.shade_pipeline = dev.create_compute_pipeline(
            layout='auto', compute={'module': dev.create_shader_module(code=_SHADE), 'entry_point': 'shade'}
        )
        self._textures: dict = {}
        self._targets: dict = {}
        self._ao: dict = {}
        self.loads = 0
        self.lock = threading.Lock()
        self.dummy = self._texture_from(np.zeros((1, 1, 4), np.uint8))

    # ------------------------------------------------------------------ resources
    def _texture_from(self, rgba: np.ndarray):
        wgpu = self.wgpu
        h, w = rgba.shape[:2]
        if rgba.shape[2] == 3:
            rgba = rgb_to_rgbx(rgba)
        tex = self.device.create_texture(
            size=(w, h, 1),
            format=wgpu.TextureFormat.rgba8uint,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.device.queue.write_texture(
            {'texture': tex, 'mip_level': 0, 'origin': (0, 0, 0)},
            np.ascontiguousarray(rgba, np.uint8),
            {'offset': 0, 'bytes_per_row': w * 4, 'rows_per_image': h},
            (w, h, 1),
        )
        return tex

    def texture(self, path: Path, mode: str):
        key = (_file_key(path), mode)
        tex = self._textures.pop(key, None)
        if tex is None:
            self.loads += 1  # counted: billboards_render_gpu_texture_loads_count
            # an RGB map is read as RGBX: four bytes a texel, as the texture holds
            # them, so it is not widened again on every send (and the shared copy is RGBX)
            tex = self._texture_from(np.asarray(_load_texture(path, 'RGBX' if mode == 'RGB' else mode)))
            held = sum(t.width * t.height * 4 for t in self._textures.values())
            while self._textures and held + tex.width * tex.height * 4 > _TEXTURE_BYTES:
                old = self._textures.pop(next(iter(self._textures)))
                held -= old.width * old.height * 4
        self._textures[key] = tex  # (the newest last)
        return tex

    def targets(self, size: int):
        """The attachment, the per-pixel depth keys and triangles, and the output of a render size."""
        got = self._targets.get(size)
        if got is None:
            wgpu, dev = self.wgpu, self.device
            depth = dev.create_texture(
                size=(size, size, 1), format=wgpu.TextureFormat.depth32float, usage=wgpu.TextureUsage.RENDER_ATTACHMENT
            )
            plane = 4 * size * size
            usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
            keys = dev.create_buffer(size=plane, usage=usage)
            tris = dev.create_buffer(size=plane, usage=usage)
            # Three planes (the occlusion rides in the normal plane's spare byte), and
            # a buffer the CPU reads them from, kept: read_buffer made and freed a new one of
            # 48-64 MiB for every render.
            words = _out_words(size)
            out = dev.create_buffer(size=4 * words, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
            back = dev.create_buffer(size=4 * words, usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST)
            got = self._targets[size] = (depth, keys, tris, out, back)
            while len(self._targets) > 2:
                self._targets.pop(next(iter(self._targets)))
        return got

    def ao_buffers(self, occluder):
        key = id(occluder.depth)
        got = self._ao.get(key)
        if got is None or got[0] is not occluder.depth:
            wgpu = self.wgpu
            depth = np.ascontiguousarray(occluder.depth, np.float32)
            n = depth.shape[0]
            dirs = np.zeros((3 * n, 4), np.float32)
            dirs[:n, :3] = occluder.u
            dirs[n : 2 * n, :3] = occluder.v
            dirs[2 * n :, :3] = occluder.dirs
            usage = wgpu.BufferUsage.STORAGE
            got = (
                occluder.depth,
                self.device.create_buffer_with_data(data=depth.tobytes(), usage=usage),
                self.device.create_buffer_with_data(data=dirs.tobytes(), usage=usage),
            )
            if len(self._ao) >= 8:  # (8, was 4, as ao.MEMORY_ENTRIES)
                self._ao.pop(next(iter(self._ao)))
            self._ao[key] = got
        return got[1], got[2]


def available() -> tuple[bool, str]:
    """(True, the GPU's name) when renders can run on the GPU, else (False, why not)."""
    try:
        gpu = _Gpu.get()
    except GpuUnavailable as e:
        return False, str(e)
    return True, gpu.name


@functools.lru_cache(maxsize=1)
def _env_disabled() -> bool:
    return os.environ.get('FO4GRASSLOD_NO_GPU', '').strip() not in ('', '0')


def _params(**k) -> bytes:
    """The Params uniform (see _COMMON), 192 bytes."""
    u32 = np.zeros(20, np.uint32)
    f32 = u32.view(np.float32)
    u32[0:8] = [k['size'], k['dw'], k['dh'], k['nw'], k['nh'], k['sw'], k['sh'], k['flags']]
    f32[8:10] = [k['alpha_mul'], k['threshold']]
    f32[12:17] = [k['spec_mult'], k['smoothness'], k['ao_scale'], k['ao_offset'], k['ao_bias']]
    u32[17:19] = [k['ao_size'], k['ao_dirs']]
    vecs = np.zeros((7, 4), np.float32)
    for row, name in enumerate(('target_t', 'target_b', 'target_n', 'ao_centre', 'back0', 'back1', 'back2')):
        vecs[row, :3] = k[name]
    return u32.tobytes() + vecs.tobytes()


def rasterize_material_maps(
    mesh: SourceMesh,
    material: MaterialRecord,
    staging_root: str | Path,
    size: int = 512,
    view_axis: str | None = None,
    occluder=None,
    extra: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """billboard.rasterize_material_maps on the GPU (see the module notes)."""
    if _env_disabled():
        raise GpuUnavailable('turned off by FO4GRASSLOD_NO_GPU')
    gpu = _Gpu.get()
    # One render at a time per process: they share the device's buffers of a size (the
    # self-check runs on a thread of its own, and tests bake on threads).
    with gpu.lock:
        return _render(gpu, mesh, material, staging_root, size, view_axis, occluder, extra)


def _render(gpu, mesh, material, staging_root, size, view_axis, occluder, extra):
    wgpu, dev = gpu.wgpu, gpu.device
    t0 = time.perf_counter()
    if not material.diffuse:
        raise ValueError(f'no diffuse for {material.resource}')
    dpath = staged_path(staging_root, material.diffuse)
    if not dpath.exists():
        raise FileNotFoundError(dpath)
    if size > gpu.max_side or 16 * size * size > gpu.max_binding:
        raise GpuUnavailable(f'a {size} x {size} render is too large for this GPU')
    loads = gpu.loads
    # the sizes come from the GPU's copies: a texture already there is not read
    diffuse = gpu.texture(dpath, 'RGBA')
    flags = 0
    normal_tex = spec_tex = gpu.dummy
    nw = nh = sw = sh = 1
    if material.normal:
        p = staged_path(staging_root, material.normal)
        if p.exists():
            normal_tex = gpu.texture(p, 'RGB')
            nh, nw = normal_tex.height, normal_tex.width
            flags |= 2
    if material.specular and material.specular_enabled:
        p = staged_path(staging_root, material.specular)
        if p.exists():
            spec_tex = gpu.texture(p, 'RGB')
            sh, sw = spec_tex.height, spec_tex.width
            flags |= 4
    if material.model_space_normals:
        flags |= 8

    t_tex = time.perf_counter()
    v = mesh.vertices
    axis = (view_axis or default_view(mesh)).upper()
    horiz, depth, hmin, hmax = project_view(mesh, axis)
    frame = VIEW_FRAMES[axis]
    zmin, zmax = float(mesh.bounds_min[2]), float(mesh.bounds_max[2])
    if hmax <= hmin or zmax <= zmin:
        raise ValueError('degenerate projection')
    px = (horiz - hmin) / (hmax - hmin) * (size - 1)
    py = (zmax - v[:, 2]) / (zmax - zmin) * (size - 1)

    threshold = source_alpha_threshold(mesh, material)
    if threshold is not None:
        flags |= 1
    tint = getattr(mesh, 'vertex_colors', None)
    if tint is not None:
        flags |= 16
    if material.tile_u:
        flags |= 64
    if material.tile_v:
        flags |= 128
    alpha_mul = float(np.clip(material.alpha, 0, 1))
    uv2 = mesh.uvs.copy()
    uv2[:, 0] = uv2[:, 0] * material.u_scale + material.u_offset
    uv2[:, 1] = uv2[:, 1] * material.v_scale + material.v_offset

    n = len(v)
    table = np.zeros((n, _VERTEX_FLOATS), np.float32)
    table[:, 0] = px
    table[:, 1] = py
    table[:, 2] = depth
    table[:, 3:5] = uv2
    table[:, 5:8] = mesh.normals if mesh.normals is not None else (0.0, 0.0, 1.0)
    table[:, 8:11] = mesh.tangents if mesh.tangents is not None else (1.0, 0.0, 0.0)
    table[:, 11:14] = mesh.bitangents if mesh.bitangents is not None else (0.0, 1.0, 0.0)
    table[:, 14:17] = tint if tint is not None else 1.0
    table[:, 17:20] = v

    ao_scale = ao_offset = ao_bias = 0.0
    ao_size = ao_dirs = 1
    centre = (0.0, 0.0, 0.0)
    back = np.eye(3)
    ao_buf = dirs_buf = None
    if occluder is not None:
        from . import ao as ambient

        base = occluder
        if isinstance(occluder, ambient.TurnedOccluder):
            back = occluder.back
            base = occluder.base
            flags |= 256
        flags |= 32
        ao_dirs, ao_size = int(base.depth.shape[0]), int(base.depth.shape[1])
        ao_scale = float(np.float32(ao_size / (2.0 * base.radius)))
        ao_bias = float(np.float32(ambient.BIAS_TEXELS / ao_scale))
        ao_offset = float(np.float32(base.radius) * np.float32(ao_scale))
        centre = tuple(float(x) for x in base.centre)
        ao_buf, dirs_buf = gpu.ao_buffers(base)
    if ao_buf is None:
        ao_buf = dirs_buf = dev.create_buffer(size=16, usage=wgpu.BufferUsage.STORAGE)

    th, tw = diffuse.height, diffuse.width
    params = _params(
        size=size,
        dw=tw,
        dh=th,
        nw=nw,
        nh=nh,
        sw=sw,
        sh=sh,
        flags=flags,
        alpha_mul=alpha_mul,
        threshold=float(threshold) if threshold is not None else 0.0,
        spec_mult=max(0.0, float(material.specular_multiplier)),
        smoothness=max(0.0, float(material.smoothness)),
        ao_scale=ao_scale,
        ao_offset=ao_offset,
        ao_bias=ao_bias,
        ao_size=ao_size,
        ao_dirs=ao_dirs,
        target_t=(frame.tangent[0], frame.tangent[1], 0.0),
        target_b=(0.0, 0.0, -1.0),
        target_n=(frame.normal[0], frame.normal[1], 0.0),
        ao_centre=centre,
        back0=back[0],
        back1=back[1],
        back2=back[2],
    )
    tris = np.ascontiguousarray(mesh.triangles, np.uint32)
    t_tab = time.perf_counter()
    ubuf = dev.create_buffer_with_data(data=params, usage=wgpu.BufferUsage.UNIFORM)
    vbuf = dev.create_buffer_with_data(data=table.tobytes(), usage=wgpu.BufferUsage.STORAGE)
    ibuf = dev.create_buffer_with_data(data=tris.tobytes() if len(tris) else b'\0' * 12, usage=wgpu.BufferUsage.STORAGE)
    zt, keys, tri_ids, out, back = gpu.targets(size)

    render_bind = dev.create_bind_group(
        layout=gpu.render_layout,
        entries=[
            {'binding': 0, 'resource': {'buffer': ubuf}},
            {'binding': 1, 'resource': {'buffer': vbuf}},
            {'binding': 2, 'resource': {'buffer': ibuf}},
            {'binding': 3, 'resource': diffuse.create_view()},
            {'binding': 4, 'resource': {'buffer': keys}},
            {'binding': 5, 'resource': {'buffer': tri_ids}},
        ],
    )
    shade_bind = dev.create_bind_group(
        layout=gpu.shade_pipeline.get_bind_group_layout(0),
        entries=[
            {'binding': 0, 'resource': {'buffer': ubuf}},
            {'binding': 1, 'resource': {'buffer': vbuf}},
            {'binding': 2, 'resource': {'buffer': ibuf}},
            {'binding': 3, 'resource': diffuse.create_view()},
            {'binding': 4, 'resource': normal_tex.create_view()},
            {'binding': 5, 'resource': spec_tex.create_view()},
            {'binding': 6, 'resource': {'buffer': tri_ids}},
            {'binding': 8, 'resource': {'buffer': ao_buf}},
            {'binding': 9, 'resource': {'buffer': dirs_buf}},
            {'binding': 10, 'resource': {'buffer': out}},
        ],
    )
    enc = dev.create_command_encoder()
    enc.clear_buffer(keys)
    enc.clear_buffer(tri_ids)
    for pipeline in gpu.render_pipelines:
        rp = enc.begin_render_pass(
            color_attachments=[],
            depth_stencil_attachment={
                'view': zt.create_view(),
                'depth_clear_value': 0.0,
                'depth_load_op': wgpu.LoadOp.clear,
                'depth_store_op': wgpu.StoreOp.discard,
            },
        )
        if len(tris):
            rp.set_pipeline(pipeline)
            rp.set_bind_group(0, render_bind)
            rp.draw(3 * len(tris))
        rp.end()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(gpu.shade_pipeline)
    cp.set_bind_group(0, shade_bind)
    groups = (size * size + 255) // 256  # 64 invocations a workgroup, 4 texels each
    gx = min(groups, 65535)
    cp.dispatch_workgroups(gx, (groups + gx - 1) // gx, 1)
    cp.end()
    enc.copy_buffer_to_buffer(out, 0, back, 0, out.size)
    t1 = time.perf_counter()
    dev.queue.submit([enc.finish()])
    want_ao = extra is not None and occluder is not None
    back.map_sync(wgpu.MapMode.READ)
    t2 = time.perf_counter()
    planes = None
    try:
        planes = np.frombuffer(back.read_mapped(copy=False), np.uint8)
        got = _unpack(planes, size, want_ao, extra)
    finally:
        del planes
        back.unmap()
    if extra is not None:
        # where a render's time goes: the CPU's set-up (textures, tables, buffers),
        # the GPU's work and the copy back, and the planes copied apart
        # and the set-up's own parts: the textures (read and sent, or kept), the
        # vertex table and uniforms, the buffers, bind groups and commands
        extra['raster_parts'] = {
            'gpu_setup': t1 - t0,
            'gpu_setup_textures': t_tex - t0,
            'gpu_setup_tables': t_tab - t_tex,
            'gpu_setup_buffers': t1 - t_tab,
            'gpu_texture_loads_count': gpu.loads - loads,
            'gpu_wait': t2 - t1,
            'gpu_unpack': time.perf_counter() - t2,
        }
    return (*got, axis)


def _out_words(size: int) -> int:
    """32-bit words of a render's output: RGBA, packed normal and specular RGB, occlusion bytes."""
    total = size * size
    return total + 2 * ((3 * total + 3) // 4) + (total + 3) // 4


def _unpack(raw: np.ndarray, size: int, want_ao: bool, extra: dict | None):
    """The diffuse (RGBA), normal and specular (RGB) and occlusion planes, copied out of the
    read-back buffer (``raw``: its bytes, laid out as the shade shader writes them: each plane
    whole, so each is one copy)."""
    total = size * size
    rgb = 4 * ((3 * total + 3) // 4)
    dout = raw[: 4 * total].reshape(size, size, 4).copy()
    n_at = 4 * total
    s_at = n_at + rgb
    nout = raw[n_at : n_at + 3 * total].reshape(size, size, 3).copy()
    sout = raw[s_at : s_at + 3 * total].reshape(size, size, 3).copy()
    if want_ao:
        a_at = s_at + rgb
        extra['ao'] = raw[a_at : a_at + total].reshape(size, size).copy()
    return dout, nout, sout


def self_check(
    mesh: SourceMesh,
    material: MaterialRecord,
    staging_root: str | Path,
    size: int,
    view_axis: str,
    occluder=None,
) -> dict:
    """One view rendered on the GPU and on the CPU, compared: how far this GPU's
    rounding takes its renders from the CPU's. Per map, the share of the pixels both draw that
    differ, in %, and the largest difference; 'coverage': pixels only one of them draws."""
    from .billboard import rasterize_material_maps as cpu_render

    t = time.perf_counter()
    ce, ge = {}, {}
    c = cpu_render(mesh, material, staging_root, size, view_axis=view_axis, occluder=occluder, extra=ce)
    g = rasterize_material_maps(mesh, material, staging_root, size, view_axis=view_axis, occluder=occluder, extra=ge)
    ca, ga = c[0][..., 3] > 0, g[0][..., 3] > 0
    both = ca & ga
    out = {'size': int(size), 'pixels': int(ca.sum()), 'coverage': int((ca != ga).sum())}
    maps = [('colour', c[0], g[0]), ('normal', c[1], g[1]), ('specular', c[2], g[2])]
    if 'ao' in ce and 'ao' in ge:
        maps.append(('ao', ce['ao'], ge['ao']))
    for name, a, b in maps:
        d = np.abs(a[both].astype(np.int16) - b[both].astype(np.int16))
        d = d.max(axis=-1) if d.ndim == 2 else d
        out[name] = (round(100.0 * float((d > 0).mean()), 4) if d.size else 0.0, int(d.max()) if d.size else 0)
    out['seconds'] = round(time.perf_counter() - t, 2)
    return out


def check_text(check: dict) -> str:
    """The log line of a self_check result."""
    if 'error' in check:
        return f"GPU check: could not run ({check['error']})"
    parts = [
        f"{name} {check[name][0]:g}% (at most {check[name][1]})"
        for name in ('colour', 'normal', 'specular', 'ao')
        if name in check
    ]
    where = f"{check.get('model', '').rsplit(chr(92), 1)[-1]} {check.get('view', '')}, {check['size']} px".strip()
    return (
        f"GPU check ({where}): {check['coverage']} of {check['pixels']:,} pixels drawn differently from the CPU; "
        f"of the rest, differing: {', '.join(parts)}"
    )
