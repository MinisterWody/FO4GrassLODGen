from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import io
import struct

import numpy as np

from .naming import shared_normal_texture, shared_specular_texture
from .geometry import CellProxyGeometry, ProxyShape
from .nif_header import split_blocks

NIF_VERSION = 0x14020007  # 20.2.0.7
USER_VERSION = 12
BS_VERSION = 130
HEADER_LINE = b"Gamebryo File Format, Version 20.2.0.7\n"

# This exact compact FO4 descriptor is used by 23 of the 64 source grass NIFs:
#   vertex (half4), UV (half2), normal+bitangentY (4 bytes), tangent+bitangentZ (4 bytes)
#   no vertex colors; 20 bytes / vertex.
VERTEX_DESC = 0x001B00000430205
VERTEX_SIZE = 20
# The same layout plus RGBA8 vertex colour after the tangent (nifly's attribute order):
# 24 bytes / vertex, colour at byte 20, VF_COLORS (0x20) added to the flags.
VERTEX_DESC_COLOR = (0x3B << 44) | (5 << 24) | (4 << 20) | (3 << 16) | (2 << 8) | 6
VERTEX_SIZE_COLOR = 24
SLSF2_VERTEX_COLORS = 0x20

ALPHA_FLAGS = 4844  # xLODGen's own FO4 output value (0x12EC)
ALPHA_THRESHOLD = 128


def _p(fmt: str, *values) -> bytes:
    return struct.pack('<' + fmt, *values)


def _sized(s: str) -> bytes:
    b = s.encode('utf-8')
    return _p('I', len(b)) + b


def _short_header(s: str) -> bytes:
    b = s.encode('latin-1', 'replace')
    if len(b) > 255:
        raise ValueError('NIF short header string too long')
    return bytes((len(b),)) + b


def _identity_av(name_idx: int, *, flags: int = 14) -> bytes:
    # NiObjectNET + FO4 NiAVObject. FO4's ushort flags+flags2 are one LE u32 on disk.
    return b''.join(
        [
            _p('iIi', name_idx, 0, -1),
            _p('I', flags),
            _p('3f', 0.0, 0.0, 0.0),
            _p('9f', 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            _p('f', 1.0),
            _p('i', -1),
        ]
    )


def _node_block(name_idx: int, children: list[int]) -> bytes:
    return _identity_av(name_idx) + _p('I', len(children)) + b''.join(_p('i', x) for x in children)


def _float_to_byte(a: np.ndarray) -> np.ndarray:
    # xLODGen Utils.FloatToByte: round-away-from-zero after mapping [-1,1] -> [0,255].
    # Mapped values are non-negative, so floor(x + .5) is the same tie rule.
    x = np.clip(a, -1.0, 1.0)
    return np.floor(((x + 1.0) * 0.5 * 255.0) + 0.5).astype(np.uint8)


def _packed_vertices(shape: ProxyShape) -> bytes:
    n = len(shape.vertices)
    if n > 65535:
        raise ValueError(f'BSTriShape vertex count exceeds uint16: {n}')
    if not (len(shape.uvs) == len(shape.normals) == len(shape.tangents) == len(shape.bitangents) == n):
        raise ValueError('Proxy vertex attribute lengths differ')

    fields = [
        ('pos', '<f2', (3,)),
        ('bitx', '<f2'),
        ('uv', '<f2', (2,)),
        ('normal', 'u1', (3,)),
        ('bity', 'u1'),
        ('tangent', 'u1', (3,)),
        ('bitz', 'u1'),
    ]
    colored = shape.colors is not None
    if colored:
        if shape.colors.shape != (n, 4):
            raise ValueError('Proxy vertex colour array must be N x 4')
        fields.append(('color', 'u1', (4,)))
    dt = np.dtype(fields, align=False)
    if dt.itemsize != (VERTEX_SIZE_COLOR if colored else VERTEX_SIZE):
        raise AssertionError(dt.itemsize)
    out = np.empty(n, dtype=dt)
    out['pos'] = shape.vertices.astype(np.float16)
    # FO4 renderer convention is swapped relative to the compact NIF field
    # names: renderer tangent/U is stored in BitangentX/Y/Z, while renderer
    # bitangent/V is stored in the packed Tangent ByteVector3.
    out['bitx'] = shape.tangents[:, 0].astype(np.float16)
    out['uv'] = shape.uvs.astype(np.float16)
    out['normal'] = _float_to_byte(shape.normals)
    out['bity'] = _float_to_byte(shape.tangents[:, 1])
    out['tangent'] = _float_to_byte(shape.bitangents)
    out['bitz'] = _float_to_byte(shape.tangents[:, 2])
    if colored:
        out['color'] = shape.colors
    return out.tobytes(order='C')


def _shape_bounds(shape: ProxyShape) -> tuple[np.ndarray, float]:
    v = shape.vertices.astype(np.float64, copy=False)
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    center = (lo + hi) * 0.5
    radius = float(np.sqrt(((v - center) ** 2).sum(axis=1).max(initial=0.0)))
    return center.astype(np.float32), radius


def _shape_block(shape: ProxyShape, name_idx: int, shader_ref: int, alpha_ref: int) -> bytes:
    nv = len(shape.vertices)
    nt = len(shape.triangles)
    if nv > 65535:
        raise ValueError(f'Too many vertices: {nv}')
    if nt > 65535:
        raise ValueError(f'Too many triangles for LODGen merge safety: {nt}')
    if shape.triangles.dtype != np.uint16:
        tris = shape.triangles.astype(np.uint16)
    else:
        tris = shape.triangles
    center, radius = _shape_bounds(shape)
    vertex_bytes = _packed_vertices(shape)
    tri_bytes = np.asarray(tris, dtype='<u2').tobytes(order='C')
    data_size = len(vertex_bytes) + len(tri_bytes)
    colored = shape.colors is not None
    expected = nv * (VERTEX_SIZE_COLOR if colored else VERTEX_SIZE) + nt * 6
    if data_size != expected:
        raise AssertionError((data_size, expected))

    return b''.join(
        [
            _identity_av(name_idx),
            _p('3ff', float(center[0]), float(center[1]), float(center[2]), radius),
            _p('iii', -1, shader_ref, alpha_ref),
            _p('Q', VERTEX_DESC_COLOR if colored else VERTEX_DESC),
            _p('IH', nt, nv),
            _p('I', data_size),
            vertex_bytes,
            tri_bytes,
        ]
    )


def _lighting_shader_block(
    name_idx: int,
    texture_set_ref: int,
    *,
    vertex_colors: bool = False,
    backlight: float = 1.0,
    rolloff: float = 0.0,
    passthru: bool = False,
) -> bytes:
    # Mirrors xLODGen NifMain/BSLightingShaderProperty.Write for FO4 (BSVER 130).
    # The intermediate property is intentionally minimal: LODGen only needs texture set,
    # clamp mode, double-sided state, and a parseable lighting property. It rebuilds the
    # final BTO shader itself, keeping only our backlight power.
    # ``passthru`` (Light wrap): xLODGen keeps this shader as it is (PassThruMeshMask in
    # the options file), so it is written as xLODGen writes its own object LOD shaders (seen in a
    # BTO: flags 0x80400001 / 0x15, specular colour white), with our backlight and rolloff.
    shader_type = 0
    shader_flags1 = 0x80400001 if passthru else 0x80000000  # ZBuffer_Test (+ Own_Emit, Specular)
    # Double_Sided, required for crossed cards from all views (+ ZBuffer_Write, LOD_Objects)
    shader_flags2 = 0x00000015 if passthru else 0x00000010
    if vertex_colors:
        shader_flags2 |= SLSF2_VERTEX_COLORS
    vals = io.BytesIO()
    vals.write(_p('I', shader_type))
    vals.write(_p('iIi', name_idx, 0, -1))
    vals.write(_p('II', shader_flags1, shader_flags2))
    vals.write(_p('2f', 0.0, 0.0))  # UV offset
    vals.write(_p('2f', 1.0, 1.0))  # UV scale
    vals.write(_p('i', texture_set_ref))
    vals.write(_p('3f', 0.0, 0.0, 0.0))  # emissive
    vals.write(_p('f', 1.0))
    vals.write(_p('i', -1))  # wet material string index
    vals.write(_p('I', 0))  # clamp S/T; ideal for a billboard card
    vals.write(_p('f', 1.0))  # alpha
    vals.write(_p('f', 0.0))  # refraction strength
    vals.write(_p('f', 1.0))  # glossiness (LODGen sanitizes)
    vals.write(_p('3f', *((1.0, 1.0, 1.0) if passthru else (0.0, 0.0, 0.0))))  # specular color
    vals.write(_p('f', 1.0))  # specular strength
    # Subsurface rolloff: how far light wraps round the surface in the game's sun pass (0 = not
    # at all, the value of every LOD shape before 0.2.9.27; Advanced > Light wrap).
    vals.write(_p('f', float(rolloff)))
    vals.write(_p('f', np.finfo(np.float32).max))
    vals.write(_p('f', float(backlight)))  # backlight power (Advanced > Backlight; default 1.0)
    vals.write(_p('f', 1.0))  # grayscale palette scale
    vals.write(_p('f', 5.0))  # fresnel
    vals.write(_p('6f', -1.0, -1.0, -1.0, -1.0, -1.0, -1.0))
    b = vals.getvalue()
    if len(b) != 140:
        raise AssertionError(len(b))
    return b


def lighting_shader_values(block: bytes) -> dict:
    """The lighting values of an FO4 BSLightingShaderProperty block (140 bytes, the layout
    written above; LODGen writes the same in its BTOs). For tests and tools/inspect_nif.py."""
    if len(block) != 140:
        raise ValueError(f'not an FO4 lighting shader block: {len(block)} bytes')
    flags1, flags2 = struct.unpack_from('<II', block, 16)
    clamp, alpha, _refraction, gloss = struct.unpack_from('<Ifff', block, 64)
    specular_colour = struct.unpack_from('<3f', block, 80)
    strength, rolloff, rimlight, backlight = struct.unpack_from('<4f', block, 92)
    return {
        'flags1': flags1,
        'flags2': flags2,
        'texture_set': struct.unpack_from('<i', block, 40)[0],
        'clamp': clamp,
        'alpha': alpha,
        'glossiness': gloss,
        'specular_colour': specular_colour,
        'specular_strength': strength,
        'subsurface_rolloff': rolloff,
        'rimlight_power': rimlight,
        'backlight_power': backlight,
    }


def _companion_texture(diffuse: str, suffix: str) -> str:
    p = diffuse.rsplit('.', 1)[0]
    return p + suffix + '.dds'


def _texture_set_block(diffuse: str, normal_maps: bool = False, shared_specular: bool = False) -> bytes:
    tex = [
        diffuse,
        # One constant normal map for every grass card, or with the Normal map setting the
        # texture's own (for the atlas that is the same file name as the shared one).
        _companion_texture(diffuse, '_n') if normal_maps else shared_normal_texture(),
        '',
        '',
        '',
        '',
        '',
        # The texture's own smooth/spec map, or one constant map for every card when the map
        # would be the same everywhere (VisualSettings.shared_specular).
        shared_specular_texture() if shared_specular else _companion_texture(diffuse, '_s'),
        '',
        '',
    ]
    return _p('I', len(tex)) + b''.join(_sized(x) for x in tex)


def _alpha_block(name_idx: int, threshold: int = ALPHA_THRESHOLD) -> bytes:
    if not 0 <= threshold <= 255:
        raise ValueError(threshold)
    b = _p('iIiHB', name_idx, 0, -1, ALPHA_FLAGS, threshold)
    if len(b) != 15:
        raise AssertionError(len(b))
    return b


@dataclass(slots=True)
class ProxyNifStats:
    block_count: int
    shape_count: int
    texture_count: int
    vertex_count: int
    triangle_count: int
    byte_size: int


def build_proxy_nif(
    proxy: CellProxyGeometry,
    *,
    threshold: int = ALPHA_THRESHOLD,
    backlight: float = 1.0,
    normal_maps: bool = False,
    rolloff: float = 0.0,
    passthru: bool = False,
    shared_specular: bool = False,
) -> tuple[bytes, ProxyNifStats]:
    shapes = proxy.shapes
    # Every shape has its own shader property and texture set, as in the game's own NIFs,
    # also when shapes use the same texture (Build atlas: every shape of the cell). LODGen
    # gives the texture to only one of the shapes that share those blocks and writes the
    # others with its fallback set (Shared\FlatWhite01_d.dds), seen/19 atlas BTOs.
    textures = list(dict.fromkeys(s.texture_path.lower() for s in shapes))

    strings = ['FO4GrassLODCell']
    shape_name_indices: list[int] = []
    for i, s in enumerate(shapes):
        # Keep backslashes out of the f-string expression for Python 3.11 compatibility.
        model_stem = Path(s.model_path.replace("\\", "/")).stem
        name = f'Grass_{model_stem}_{s.part_index}'
        if name in strings:
            name += f'_{i}'
        shape_name_indices.append(len(strings))
        strings.append(name)
    empty_idx = len(strings)
    strings.append('')

    # block order: root, all shapes, one shader/texture pair per shape, one shared alpha property.
    root_idx = 0
    shape_indices = list(range(1, 1 + len(shapes)))
    base = 1 + len(shapes)
    alpha_idx = base + len(shapes) * 2

    blocks: list[tuple[str, bytes]] = []
    blocks.append(('NiNode', _node_block(0, shape_indices)))
    for j, (s, name_idx) in enumerate(zip(shapes, shape_name_indices)):
        blocks.append(('BSTriShape', _shape_block(s, name_idx, base + j * 2, alpha_idx)))
    for j, s in enumerate(shapes):
        blocks.append(
            (
                'BSLightingShaderProperty',
                _lighting_shader_block(
                    empty_idx,
                    base + j * 2 + 1,
                    vertex_colors=s.colors is not None,
                    backlight=backlight,
                    rolloff=rolloff,
                    passthru=passthru,
                ),
            )
        )
        blocks.append(('BSShaderTextureSet', _texture_set_block(s.texture_path.lower(), normal_maps, shared_specular)))
    blocks.append(('NiAlphaProperty', _alpha_block(empty_idx, threshold)))

    block_types: list[str] = []
    type_indices: list[int] = []
    for typ, _ in blocks:
        if typ not in block_types:
            block_types.append(typ)
        type_indices.append(block_types.index(typ))

    out = io.BytesIO()
    out.write(HEADER_LINE)
    out.write(_p('IBIII', NIF_VERSION, 1, USER_VERSION, len(blocks), BS_VERSION))
    # Four FO4 short header strings, matching NiHeader.Read/Write. Include NUL like Bethesda tools do.
    out.write(_short_header('FO4GrassLODGen\0'))
    out.write(_short_header('\0'))
    out.write(_short_header('\0'))
    out.write(_short_header('\0'))
    out.write(_p('H', len(block_types)))
    for typ in block_types:
        out.write(_sized(typ))
    for idx in type_indices:
        out.write(_p('H', idx))
    for _, b in blocks:
        out.write(_p('I', len(b)))
    out.write(_p('II', len(strings), max((len(x.encode('utf-8')) for x in strings), default=0)))
    for s in strings:
        out.write(_sized(s))
    out.write(_p('I', 0))  # unknown/group count
    for _, b in blocks:
        out.write(b)
    out.write(_p('II', 1, root_idx))
    data = out.getvalue()

    stats = ProxyNifStats(
        block_count=len(blocks),
        shape_count=len(shapes),
        texture_count=len(textures),
        vertex_count=sum(len(s.vertices) for s in shapes),
        triangle_count=sum(len(s.triangles) for s in shapes),
        byte_size=len(data),
    )
    return data, stats


@dataclass(slots=True)
class ParsedProxyShape:
    name: str
    shader_ref: int
    alpha_ref: int
    vertex_desc: int
    vertices: np.ndarray
    uvs: np.ndarray
    normals: np.ndarray
    tangents: np.ndarray
    bitangents: np.ndarray
    triangles: np.ndarray
    colors: np.ndarray | None = None


@dataclass(slots=True)
class ParsedProxyNif:
    shapes: list[ParsedProxyShape]
    textures: dict[int, list[str]]
    alpha_thresholds: dict[int, int]
    root_children: list[int]
    end_offset: int


def _byte_to_float(a: np.ndarray) -> np.ndarray:
    return a.astype(np.float32) / 255.0 * 2.0 - 1.0


def parse_proxy_nif(data: bytes) -> ParsedProxyNif:
    """Independent reader for the exact proxy subset. Used as a generation gate."""
    h, blocks, end = split_blocks(data)
    if (h.version, h.user_version, h.bsver) != (NIF_VERSION, USER_VERSION, BS_VERSION):
        raise ValueError('Unexpected NIF version tuple')
    if data[end : end + 8] != _p('II', 1, 0):
        raise ValueError('Unexpected NIF footer/root table')

    root_children: list[int] = []
    textures: dict[int, list[str]] = {}
    alpha: dict[int, int] = {}
    shapes: list[ParsedProxyShape] = []

    for bi, typ, _off, b in blocks:
        if typ == 'NiNode':
            if len(b) < 76:
                raise ValueError('Short NiNode')
            name_idx, extra, ctrl = struct.unpack_from('<iIi', b, 0)
            if extra != 0 or ctrl != -1:
                raise ValueError('Unexpected root NiObjectNET')
            count = struct.unpack_from('<I', b, 72)[0]
            if len(b) != 76 + count * 4:
                raise ValueError('NiNode size mismatch')
            root_children = list(struct.unpack_from('<' + 'i' * count, b, 76)) if count else []
        elif typ == 'BSShaderTextureSet':
            cur = 0
            n = struct.unpack_from('<I', b, cur)[0]
            cur += 4
            tt = []
            for _ in range(n):
                ln = struct.unpack_from('<I', b, cur)[0]
                cur += 4
                tt.append(b[cur : cur + ln].decode('utf-8'))
                cur += ln
            if cur != len(b):
                raise ValueError('Texture set trailing data')
            textures[bi] = tt
        elif typ == 'NiAlphaProperty':
            if len(b) != 15:
                raise ValueError('Alpha block size')
            alpha[bi] = b[-1]
        elif typ == 'BSTriShape':
            if len(b) < 118:
                raise ValueError('Short shape')
            name_idx = struct.unpack_from('<i', b, 0)[0]
            shader_ref, alpha_ref = struct.unpack_from('<ii', b, 92)
            desc = struct.unpack_from('<Q', b, 100)[0]
            nt = struct.unpack_from('<I', b, 108)[0]
            nv = struct.unpack_from('<H', b, 112)[0]
            ds = struct.unpack_from('<I', b, 114)[0]
            if desc not in (VERTEX_DESC, VERTEX_DESC_COLOR):
                raise ValueError(f'Unexpected vertex desc {desc:#x}')
            colored = desc == VERTEX_DESC_COLOR
            stride = VERTEX_SIZE_COLOR if colored else VERTEX_SIZE
            if ds != nv * stride + nt * 6:
                raise ValueError('Shape data size mismatch')
            start = 118
            vb = b[start : start + nv * stride]
            if len(vb) != nv * stride:
                raise ValueError('Short vertex payload')
            dt = np.dtype(
                [
                    ('pos', '<f2', (3,)),
                    ('bitx', '<f2'),
                    ('uv', '<f2', (2,)),
                    ('normal', 'u1', (3,)),
                    ('bity', 'u1'),
                    ('tangent', 'u1', (3,)),
                    ('bitz', 'u1'),
                ]
                + ([('color', 'u1', (4,))] if colored else []),
                align=False,
            )
            arr = np.frombuffer(vb, dtype=dt, count=nv)
            pos = arr['pos'].astype(np.float32)
            uv = arr['uv'].astype(np.float32)
            norm = _byte_to_float(arr['normal'])
            nif_tan = _byte_to_float(arr['tangent'])
            nif_bit = np.column_stack(
                [arr['bitx'].astype(np.float32), _byte_to_float(arr['bity']), _byte_to_float(arr['bitz'])]
            ).astype(np.float32)
            # Return conventional renderer T/B to callers, mirroring SourceMesh.
            tan = nif_bit
            bit = nif_tan
            tr = np.frombuffer(b, dtype='<u2', count=nt * 3, offset=start + nv * stride).reshape(nt, 3).copy()
            if start + nv * stride + nt * 6 != len(b):
                raise ValueError('Shape trailing bytes')
            name = h.strings[name_idx] if 0 <= name_idx < len(h.strings) else ''
            shapes.append(
                ParsedProxyShape(
                    name,
                    shader_ref,
                    alpha_ref,
                    desc,
                    pos,
                    uv,
                    norm,
                    tan,
                    bit,
                    tr,
                    arr['color'].copy() if colored else None,
                )
            )

    if len(root_children) != len(shapes):
        raise ValueError(f'Root child count {len(root_children)} != shape count {len(shapes)}')
    shape_block_ids = {i for i, t, _, _ in blocks if t == 'BSTriShape'}
    if set(root_children) != shape_block_ids:
        raise ValueError('Root children do not match shape blocks')
    # No two shapes may share a shader property, nor two shaders a texture set: LODGen keeps
    # the texture for one of the sharers only and writes the rest with its fallback set.
    shader_refs = [s.shader_ref for s in shapes]
    if len(set(shader_refs)) != len(shader_refs):
        raise ValueError('Shapes share a shader property')
    texture_refs = []
    for s in shapes:
        if s.alpha_ref not in alpha:
            raise ValueError('Shape alpha ref invalid')
        # shader reference must point to a BSLightingShaderProperty and its texture ref must resolve.
        try:
            _i, typ, _o, sb = blocks[s.shader_ref]
        except IndexError as e:
            raise ValueError('Shape shader ref invalid') from e
        if typ != 'BSLightingShaderProperty' or len(sb) != 140:
            raise ValueError('Shape shader block invalid')
        texref = struct.unpack_from('<i', sb, 40)[0]
        if texref not in textures:
            raise ValueError('Shader texture set ref invalid')
        texture_refs.append(texref)
        flags2 = struct.unpack_from('<I', sb, 20)[0]
        if not (flags2 & 16):
            raise ValueError('Proxy shader is not double-sided')
    if len(set(texture_refs)) != len(texture_refs):
        raise ValueError('Shaders share a texture set')
    return ParsedProxyNif(shapes, textures, alpha, root_children, end + 8)
