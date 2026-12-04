"""Grass LOD vertex colours: the 24-byte vertex layout (used by terrain shading)."""

from __future__ import annotations

import struct

import numpy as np

from fo4grasslod import grassgen, nif_proxy
from fo4grasslod.geometry import CardSpec, build_proxy
from fo4grasslod.gid import read_gid
from fo4grasslod.nif_header import split_blocks

MODEL = 'Landscape\\Grass\\TestGrass.nif'


def cell_file(folder, cx=3, cy=4, n=40):
    rng = np.random.default_rng(abs(cx * 1000 + cy))
    rows = np.zeros((n, 16), np.float32)
    bx, by = int(cx / 12) * 12 * 4096, int(cy / 12) * 12 * 4096
    rows[:, 0] = rng.uniform(100, 4000, n) + cx * 4096 - bx
    rows[:, 1] = rng.uniform(100, 4000, n) + cy * 4096 - by
    rows[:, 3] = 0.5
    rows[:, 4] = rows[:, 9] = rows[:, 11] = 1.0
    data = grassgen.encode_cell(
        cx, cy, {0x800: (grassgen.Grass(0x800, MODEL), [rows.tolist(), [], [], []])}, {MODEL.lower(): 5000}
    )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / grassgen.cell_file_name(cx, cy)
    path.write_bytes(data)
    return path


def nifly_offset(desc: int, attribute: int) -> int:
    """nifly VertexDesc::GetAttributeOffset."""
    return (desc >> (4 * attribute + 2)) & 0x3C


def test_colour_descriptor_matches_nifly_layout():
    d, c = nif_proxy.VERTEX_DESC, nif_proxy.VERTEX_DESC_COLOR
    # uv 1, normal 3, tangent (binormal) 4, colour 5
    assert [nifly_offset(d, a) for a in (1, 3, 4)] == [8, 12, 16] and nifly_offset(d, 5) == 0
    assert [nifly_offset(c, a) for a in (1, 3, 4, 5)] == [8, 12, 16, 20]
    assert (d & 0xF) * 4 == 20 and (c & 0xF) * 4 == 24
    assert d >> 44 == 0x1B and c >> 44 == 0x1B | 0x20  # + VF_COLORS


def test_coloured_proxy_round_trip_and_shader_flag(tmp_path):
    c = read_gid(cell_file(tmp_path))
    proxy = build_proxy(c, {MODEL.lower(): CardSpec(60, 80, 0)})
    plain, _ = nif_proxy.build_proxy_nif(proxy)
    for s in proxy.shapes:
        s.colors = np.tile(np.array((255, 0, 255, 255), np.uint8), (len(s.vertices), 1))
    data, st = nif_proxy.build_proxy_nif(proxy)
    q = nif_proxy.parse_proxy_nif(data)
    assert q.end_offset == len(data) and len(q.shapes) == st.shape_count
    for src, dst in zip(proxy.shapes, q.shapes):
        assert dst.vertex_desc == nif_proxy.VERTEX_DESC_COLOR
        assert np.array_equal(dst.colors, src.colors) and np.array_equal(dst.triangles, src.triangles)
        assert np.abs(dst.vertices - src.vertices).max() < 2.1
    # 4 more bytes per vertex, nothing else changes; the shader asks for vertex colours
    assert len(data) - len(plain) == 4 * st.vertex_count
    _h, blocks, _e = split_blocks(data)
    flags2 = [struct.unpack_from('<I', b, 20)[0] for _i, t, _o, b in blocks if t == 'BSLightingShaderProperty']
    assert flags2 and all(f & nif_proxy.SLSF2_VERTEX_COLORS and f & 0x10 for f in flags2)
    _h, blocks, _e = split_blocks(plain)
    flags2 = [struct.unpack_from('<I', b, 20)[0] for _i, t, _o, b in blocks if t == 'BSLightingShaderProperty']
    assert all(not f & nif_proxy.SLSF2_VERTEX_COLORS for f in flags2)
    assert all(s.colors is None for s in nif_proxy.parse_proxy_nif(plain).shapes)
