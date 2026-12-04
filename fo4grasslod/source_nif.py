from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np

from .nif_header import split_blocks
from .geometry import CardSpec

SUPPORTED_SHAPES = ('BSTriShape', 'BSMeshLODTriShape')


@dataclass(slots=True)
class SourceMesh:
    path: str
    vertices: np.ndarray
    triangles: np.ndarray
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    card: CardSpec
    uvs: np.ndarray
    # Keep the original positional field order stable for callers/tests.
    material_path: str
    direct_diffuse: str
    uv_offset: tuple[float, float]
    uv_scale: tuple[float, float]
    clamp_mode: int
    nif_alpha_threshold: int | None
    # Lighting inputs added by the material-bake path. Real NIF reads always
    # populate these; defaults keep older synthetic callers source-compatible.
    normals: np.ndarray | None = None
    tangents: np.ndarray | None = None
    bitangents: np.ndarray | None = None
    direct_normal: str = ''
    direct_specular: str = ''
    # Per-vertex RGB tint (0..1), only when the shape stores vertex colours and its shader
    # has Vertex_Colors on, and only when some colour is not white. Vertex alpha is not part of
    # it: on FO4 grass it carries the wind weight, not opacity (wind_weights).
    vertex_colors: np.ndarray | None = None
    # True when some shape stores vertex colours and its shader has Vertex_Colors on, even
    # if they are all white: the game then multiplies them by the cache's blade brightness.
    shader_vertex_colors: bool = False
    # Per-vertex wind weight (0..1): the vertex colours' alpha, which the grass vertex shader
    # bends the blade by (0 at the root); 0 for shapes without vertex colours. None when no
    # shape stores them (the grass does not move in the wind). Brightness reference Calibrated.
    wind_weights: np.ndarray | None = None


@dataclass(slots=True, frozen=True)
class _Appearance:
    material_path: str
    direct_diffuse: str
    direct_normal: str
    direct_specular: str
    uv_offset: tuple[float, float]
    uv_scale: tuple[float, float]
    clamp_mode: int
    alpha_threshold: int | None
    vertex_colors: bool = False


# BSLightingShaderProperty shader flags 2: Vertex_Colors.
SLSF2_VERTEX_COLORS = 0x20


def _byte_to_float3(raw: np.ndarray) -> np.ndarray:
    return raw.astype(np.float32) / 255.0 * 2.0 - 1.0


def _normalize_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    lens = np.linalg.norm(a, axis=1, keepdims=True)
    return np.divide(a, lens, out=np.zeros_like(a), where=lens > 1e-12)


def _decode_shape(
    block: bytes, *, has_lod_tail: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Positions, triangles, UVs, normal/tangent/bitangent and vertex RGBA (0..255, or None).

    Vertex layout (FO4 BSVertexDesc order): position (+bitangent X), UV, second UV,
    normal (+bitangent Y), tangent (+bitangent Z), colour, skinning, eye data.
    """
    if len(block) < 118:
        raise ValueError('short BSTriShape')
    desc = struct.unpack_from('<Q', block, 100)[0]
    stride = (desc & 0xF) * 4
    old_flags = struct.unpack_from('<H', block, 105)[0]
    nt = struct.unpack_from('<I', block, 108)[0]
    nv = struct.unpack_from('<H', block, 112)[0]
    ds = struct.unpack_from('<I', block, 114)[0]
    expected = nv * stride + nt * 6
    if ds != expected:
        raise ValueError(f'BSTriShape data size {ds} != {expected}')
    if not old_flags & 16:
        raise ValueError('source shape has no vertex positions')
    if not old_flags & 32:
        raise ValueError('source grass shape has no UV coordinates')
    if not old_flags & 128 or not old_flags & 256:
        raise ValueError('source grass shape has no normal/tangent basis')
    full = bool(old_flags & 16384)
    cur = 118
    verts = np.empty((nv, 3), np.float32)
    uvs = np.zeros((nv, 2), np.float32)
    normals = np.zeros((nv, 3), np.float32)
    # FO4's compact BSTriShape wire fields are named from the NIF format's
    # perspective, but the renderer convention is inverted: the split
    # BitangentX/Y/Z fields carry the renderer tangent/U direction, while the
    # packed Tangent ByteVector3 carries the renderer bitangent/V direction.
    # Keep the wire fields separate until after the shape transform so the
    # billboard normal bake operates in renderer T/B coordinates.
    nif_tangents = np.zeros((nv, 3), np.float32)
    nif_bitangents = np.zeros((nv, 3), np.float32)
    colors = np.empty((nv, 4), np.uint8) if old_flags & 512 else None
    for i in range(nv):
        if full:
            pv = np.asarray(struct.unpack_from('<4f', block, cur), dtype=np.float32)
            cur += 16
        else:
            pv = np.frombuffer(block, dtype='<f2', count=4, offset=cur).astype(np.float32)
            cur += 8
        verts[i] = pv[:3]
        nif_bitangents[i, 0] = pv[3]
        if old_flags & 32:
            uvs[i] = np.frombuffer(block, dtype='<f2', count=2, offset=cur).astype(np.float32)
            cur += 4
        if old_flags & 64:
            cur += 4  # second UV set (half2), not used
        if old_flags & 128:
            raw = np.frombuffer(block, dtype=np.uint8, count=4, offset=cur)
            cur += 4
            normals[i] = _byte_to_float3(raw[:3])
            nif_bitangents[i, 1] = float(raw[3]) / 255.0 * 2.0 - 1.0
        if old_flags & 256:
            raw = np.frombuffer(block, dtype=np.uint8, count=4, offset=cur)
            cur += 4
            nif_tangents[i] = _byte_to_float3(raw[:3])
            nif_bitangents[i, 2] = float(raw[3]) / 255.0 * 2.0 - 1.0
        if old_flags & 512:
            colors[i] = np.frombuffer(block, dtype=np.uint8, count=4, offset=cur)
            cur += 4
        if old_flags & 1024:
            cur += 12
        if old_flags & 4096:
            cur += 4
        want = 118 + (i + 1) * stride
        if cur > want:
            raise ValueError('decoded source vertex exceeds declared stride')
        cur = want
    tri_off = 118 + nv * stride
    tris = np.frombuffer(block, dtype='<u2', count=nt * 3, offset=tri_off).reshape(nt, 3).copy()
    payload_end = tri_off + nt * 6
    expected_end = payload_end + (12 if has_lod_tail else 0)
    if expected_end != len(block):
        raise ValueError(
            f'source shape trailing bytes: {len(block) - payload_end}, expected {12 if has_lod_tail else 0}'
        )

    # The shape's own NiAVObject transform is always applied. Parent transforms are validated
    # separately below; the simplified source compiler intentionally accepts them only when identity.
    trans = np.array(struct.unpack_from('<3f', block, 16), np.float32)
    rot = np.array(struct.unpack_from('<9f', block, 28), np.float32).reshape(3, 3)
    scale = struct.unpack_from('<f', block, 64)[0]
    verts = (verts * scale) @ rot.T + trans
    orient = -1.0 if scale < 0.0 else 1.0
    normals = _normalize_rows((normals @ rot.T) * orient)
    # Renderer T/U is stored in the NIF Bitangent components; renderer B/V is
    # stored in the NIF Tangent vector.  This convention is confirmed by both
    # the supplied FO4 tree LOD corpus and the authored grass corpus.
    tangent_raw = _normalize_rows((nif_bitangents @ rot.T) * orient)
    bitangent_raw = _normalize_rows((nif_tangents @ rot.T) * orient)
    # Re-orthogonalize before sampling tangent-space normals. Preserve the
    # authored UV handedness using the renderer bitangent only for its sign.
    tangents = tangent_raw - normals * np.sum(tangent_raw * normals, axis=1, keepdims=True)
    tangents = _normalize_rows(tangents)
    cross = _normalize_rows(np.cross(normals, tangents))
    handed = np.where(np.sum(cross * bitangent_raw, axis=1, keepdims=True) < 0.0, -1.0, 1.0).astype(np.float32)
    bitangents = (cross * handed).astype(np.float32)
    return verts.astype(np.float32), tris, uvs, normals, tangents, bitangents, colors


def _footer_roots(data: bytes, end: int) -> tuple[int, ...]:
    if end + 4 > len(data):
        raise ValueError('NIF is missing footer/root table')
    n = struct.unpack_from('<I', data, end)[0]
    stop = end + 4 + n * 4
    if stop != len(data):
        raise ValueError(f'NIF footer ends at {stop}, file size is {len(data)}')
    if not n:
        raise ValueError('NIF has no roots')
    return tuple(struct.unpack_from('<' + 'i' * n, data, end + 4))


def _node_children(block: bytes) -> tuple[int, ...]:
    # NiNode and the FO4 NiNode-derived containers used by foliage share the NiAVObject prefix;
    # child count begins immediately after it at byte 72. Subclasses may append data afterward.
    if len(block) < 76:
        raise ValueError('short NiNode-derived block')
    n = struct.unpack_from('<I', block, 72)[0]
    stop = 76 + n * 4
    if stop > len(block):
        raise ValueError('NiNode child table exceeds block size')
    return tuple(struct.unpack_from('<' + 'i' * n, block, 76)) if n else ()


def _identity_av(block: bytes) -> bool:
    if len(block) < 72:
        return False
    trans = np.array(struct.unpack_from('<3f', block, 16), dtype=np.float64)
    rot = np.array(struct.unpack_from('<9f', block, 28), dtype=np.float64).reshape(3, 3)
    scale = float(struct.unpack_from('<f', block, 64)[0])
    return (
        np.allclose(trans, 0.0, rtol=0.0, atol=1e-6)
        and np.allclose(rot, np.eye(3), rtol=0.0, atol=1e-6)
        and abs(scale - 1.0) <= 1e-6
    )


def _validate_hierarchy(data: bytes, blocks, end: int, shape_indices: set[int], path: Path) -> None:
    roots = _footer_roots(data, end)
    reached = set()
    seen = set()
    stack = list(roots)
    while stack:
        bi = stack.pop()
        if bi in seen:
            continue
        if bi < 0 or bi >= len(blocks):
            raise ValueError(f'invalid root/child block {bi} in {path}')
        seen.add(bi)
        typ = blocks[bi][1]
        b = blocks[bi][3]
        if typ in SUPPORTED_SHAPES:
            reached.add(bi)
            continue
        # We only need to descend scene-graph nodes. Unknown/non-node roots are harmless unless
        # they hide a grass shape, in which case that shape will fail the reachability gate below.
        if typ.endswith('Node'):
            if not _identity_av(b):
                raise ValueError(
                    f'non-identity parent node transform ({typ} block {bi}) in {path}; '
                    'parent-transform accumulation is required before this source can be compiled'
                )
            stack.extend(_node_children(b))
    missing = sorted(shape_indices - reached)
    if missing:
        raise ValueError(
            f'grass geometry blocks are not reachable through the supported identity node hierarchy '
            f'in {path}: {missing}'
        )


def _norm_resource(s: str) -> str:
    return s.replace('/', '\\').lstrip('\\').lower()


def _appearance_for_shape(h, blocks, shape_block: bytes, path: Path) -> _Appearance:
    shader_ref = struct.unpack_from('<i', shape_block, 92)[0]
    alpha_ref = struct.unpack_from('<i', shape_block, 96)[0]
    if shader_ref < 0 or shader_ref >= len(blocks) or blocks[shader_ref][1] != 'BSLightingShaderProperty':
        raise ValueError(f'grass shape has no BSLightingShaderProperty: {path}')
    sb = blocks[shader_ref][3]
    if len(sb) < 68:
        raise ValueError('short BSLightingShaderProperty')
    mat_idx = struct.unpack_from('<i', sb, 4)[0]
    material_path = h.strings[mat_idx] if 0 <= mat_idx < len(h.strings) else ''
    texref = struct.unpack_from('<i', sb, 40)[0]
    direct_diffuse = ''
    direct_normal = ''
    direct_specular = ''
    if 0 <= texref < len(blocks) and blocks[texref][1] == 'BSShaderTextureSet':
        tb = blocks[texref][3]
        if len(tb) < 4:
            raise ValueError('short BSShaderTextureSet')
        n = struct.unpack_from('<I', tb, 0)[0]
        cur = 4
        tex = []
        for _ in range(n):
            if cur + 4 > len(tb):
                raise ValueError('short texture-set string length')
            ln = struct.unpack_from('<I', tb, cur)[0]
            cur += 4
            if cur + ln > len(tb):
                raise ValueError('short texture-set string payload')
            tex.append(tb[cur : cur + ln].decode('utf-8', 'replace'))
            cur += ln
        if cur != len(tb):
            raise ValueError('texture-set trailing bytes')
        if tex:
            direct_diffuse = tex[0]
        if len(tex) > 1:
            direct_normal = tex[1]
        if len(tex) > 7:
            direct_specular = tex[7]
    flags2 = struct.unpack_from('<I', sb, 20)[0]
    uvo = struct.unpack_from('<2f', sb, 24)
    uvscl = struct.unpack_from('<2f', sb, 32)
    clamp = struct.unpack_from('<I', sb, 64)[0]
    at = None
    if 0 <= alpha_ref < len(blocks) and blocks[alpha_ref][1] == 'NiAlphaProperty':
        ab = blocks[alpha_ref][3]
        if len(ab) < 1:
            raise ValueError('short NiAlphaProperty')
        at = ab[-1]
    return _Appearance(
        material_path,
        direct_diffuse,
        direct_normal,
        direct_specular,
        (float(uvo[0]), float(uvo[1])),
        (float(uvscl[0]), float(uvscl[1])),
        clamp,
        at,
        bool(flags2 & SLSF2_VERTEX_COLORS),
    )


def _same_appearance(a: _Appearance, b: _Appearance) -> bool:
    return (
        _norm_resource(a.material_path) == _norm_resource(b.material_path)
        and _norm_resource(a.direct_diffuse) == _norm_resource(b.direct_diffuse)
        and _norm_resource(a.direct_normal) == _norm_resource(b.direct_normal)
        and _norm_resource(a.direct_specular) == _norm_resource(b.direct_specular)
        and np.allclose(a.uv_offset, b.uv_offset, rtol=0.0, atol=1e-6)
        and np.allclose(a.uv_scale, b.uv_scale, rtol=0.0, atol=1e-6)
        and a.clamp_mode == b.clamp_mode
        and a.alpha_threshold == b.alpha_threshold
    )


def read_source_mesh(path: str | Path) -> SourceMesh:
    path = Path(path)
    data = path.read_bytes()
    h, blocks, end = split_blocks(data)
    allv = []
    allt = []
    alluv = []
    alln = []
    alltangent = []
    allbitangent = []
    allcol = []
    allwind = []
    any_colours = False
    shader_colors = False
    voff = 0
    appearances = []
    shape_indices = set()
    for bi, typ, _, b in blocks:
        if typ not in SUPPORTED_SHAPES:
            continue
        v, t, uv, norm, tan, bit, col = _decode_shape(b, has_lod_tail=typ == 'BSMeshLODTriShape')
        allv.append(v)
        alluv.append(uv)
        alln.append(norm)
        alltangent.append(tan)
        allbitangent.append(bit)
        allt.append(t.astype(np.uint32) + voff)
        voff += len(v)
        app = _appearance_for_shape(h, blocks, b, path)
        appearances.append((bi, app))
        # Untinted shapes (no colours, or the shader ignores them) count as white.
        rgb = (
            (col[:, :3].astype(np.float32) / 255.0)
            if (col is not None and app.vertex_colors)
            else np.ones((len(v), 3), np.float32)
        )
        allcol.append(rgb)
        # the wind weight: the colours' alpha whatever the shader flags (0 without colours)
        allwind.append(col[:, 3].astype(np.float32) / 255.0 if col is not None else np.zeros(len(v), np.float32))
        any_colours = any_colours or col is not None
        shader_colors = shader_colors or (col is not None and app.vertex_colors)
        shape_indices.add(bi)
    if not allv:
        raise ValueError(f'no supported grass geometry in {path}')

    # The current compiler deliberately stays simple: it supports authored shape transforms, but
    # only identity transforms on scene-graph parents. Validate this rather than silently dropping
    # parent transforms. Likewise, all contributing shapes must share one effective shader/material
    # state; otherwise the billboard renderer would need per-shape material batches.
    _validate_hierarchy(data, blocks, end, shape_indices, path)
    first_bi, appearance = appearances[0]
    for bi, a in appearances[1:]:
        if not _same_appearance(appearance, a):
            raise ValueError(
                f'grass source uses differing per-shape appearance state in {path} '
                f'(blocks {first_bi} and {bi}); per-shape material batching is required'
            )

    v = np.concatenate(allv, axis=0)
    t = np.concatenate(allt, axis=0).astype(np.uint32)
    uv = np.concatenate(alluv, axis=0).astype(np.float32)
    norm = np.concatenate(alln, axis=0).astype(np.float32)
    tan = np.concatenate(alltangent, axis=0).astype(np.float32)
    bit = np.concatenate(allbitangent, axis=0).astype(np.float32)
    tint = np.concatenate(allcol, axis=0).astype(np.float32)
    vertex_colors = tint if bool((tint < 1.0).any()) else None
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    ext = hi - lo
    width = float(max(ext[0], ext[1]))
    height = float(ext[2])
    if not (width > 0 and height > 0 and np.isfinite(v).all()):
        raise ValueError(f'degenerate source grass bounds in {path}: {lo} {hi}')
    card = CardSpec(
        width=width,
        height=height,
        shift_z=float(lo[2]),
        center_x=float((lo[0] + hi[0]) * 0.5),
        center_y=float((lo[1] + hi[1]) * 0.5),
    )

    return SourceMesh(
        path=str(path),
        vertices=v,
        triangles=t,
        bounds_min=lo,
        bounds_max=hi,
        card=card,
        uvs=uv,
        material_path=appearance.material_path,
        direct_diffuse=appearance.direct_diffuse,
        uv_offset=appearance.uv_offset,
        uv_scale=appearance.uv_scale,
        clamp_mode=appearance.clamp_mode,
        nif_alpha_threshold=appearance.alpha_threshold,
        normals=norm,
        tangents=tan,
        bitangents=bit,
        direct_normal=appearance.direct_normal,
        direct_specular=appearance.direct_specular,
        vertex_colors=vertex_colors,
        shader_vertex_colors=bool(shader_colors),
        wind_weights=np.concatenate(allwind).astype(np.float32) if any_colours else None,
    )
