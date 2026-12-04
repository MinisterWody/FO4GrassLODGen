"""All variations of a model are built in one pass. The geometry must be, value
for value, what building every variation on its own gave (tests/reference_geometry.py)."""

from dataclasses import replace

import numpy as np
import pytest

import reference_geometry as ref
from fo4grasslod import geometry
from fo4grasslod.geometry import CardPlane, CardSpec
from fo4grasslod.gid import GidCell, GrassGroup
from fo4grasslod.shading import MacroNormalField
from fo4grasslod.terrain import TerrainBrightness

MODEL = r'landscape\grass\tuft01.nif'
TRI = ((0.05, 1.0), (0.95, 1.0), (0.5, 0.0))
TRI_B = ((0.0, 0.98), (1.1, 1.0), (0.4, -0.1))
QUAD = ((0.0, 1.0), (1.0, 1.0), (0.9, 0.1), (0.1, 0.0))
QUAD_B = ((0.1, 0.95), (0.8, 1.0), (1.0, 0.2), (0.0, 0.05))


def _field(seed):
    r = np.random.default_rng(seed)
    return MacroNormalField(silhouette_aspect=float(r.uniform(0.4, 2.5)), profile=tuple(r.uniform(0.3, 1.8, 16)))


def _instances(n, seed):
    r = np.random.default_rng(seed)
    inst = np.zeros((n, 14), np.float32)
    inst[:, 0:2] = r.uniform(0, 4096, (n, 2))
    inst[:, 2] = r.uniform(-200, 800, n)
    inst[:, 3] = r.uniform(0, 1, n)
    for i in range(n):
        # A yaw and a slope tilt: a proper rotation per placement.
        yaw, tilt = r.uniform(0, 2 * np.pi), r.uniform(-0.5, 0.5)
        cz, sz, cx, sx = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        inst[i, 4:13] = (rz @ rx).reshape(9)
    inst[:, 13] = r.uniform(-0.3, 0.6, n)
    return inst


def _variant(seed, first, second, *, extra=(), single=None, own=True, terrain=None, slots=4, k=0):
    r = np.random.default_rng(seed)
    planes = 1 if single else (2 + len(extra))
    transform = (1.0 / slots, 1.0, k / slots, 0.0)
    return CardSpec(
        width=float(r.uniform(60, 120)),
        height=float(r.uniform(40, 90)),
        shift_z=float(r.uniform(-3, 3)),
        center_x=float(r.uniform(-8, 8)),
        center_y=float(r.uniform(-8, 8)),
        width_x=float(r.uniform(50, 120)),
        width_y=float(r.uniform(30, 100)),
        position_uv=first,
        texture_uv=tuple((u * 0.9 + 0.05, v * 0.9 + 0.05) for u, v in first),
        secondary_position_uv=(second if own and not single else None),
        secondary_texture_uv=(tuple((u * 0.8 + 0.1, v) for u, v in second) if own and not single else None),
        single_arm=single,
        extra_planes=tuple(
            CardPlane(
                view,
                float(r.uniform(-5, 5)),
                float(r.uniform(-5, 5)),
                float(r.uniform(60, 130)),
                uv,
                tuple((u, v * 0.95) for u, v in uv),
                _field(seed + 7 + i),
            )
            for i, (view, uv) in enumerate(extra)
        ),
        normal_field=_field(seed + 1),
        secondary_normal_field=_field(seed + 2),
        terrain=terrain,
        uv_transforms=(transform,) * (planes if own or single else 2),
    )


def _card(layout, terrain=None):
    """A card with four variations; ``layout`` picks how their planes differ."""
    if layout == 'ultra':
        shapes = [(QUAD, TRI), (QUAD_B, TRI_B), (QUAD, TRI_B), (QUAD_B, TRI)]
        extras = [(('d1', TRI), ('d2', QUAD)), (('d1', TRI_B), ('d2', QUAD_B))] * 2
        vs = [_variant(10 + k, a, b, extra=extras[k], terrain=terrain, k=k) for k, (a, b) in enumerate(shapes)]
    elif layout == 'shared mixed':  # one texture for both arms: 6 or 8 vertices per placement
        shapes = [(TRI, QUAD), (QUAD, TRI), (TRI_B, QUAD_B), (QUAD_B, TRI_B)]
        vs = [_variant(20 + k, a, a, own=False, terrain=terrain, k=k) for k, (a, _b) in enumerate(shapes)]
        vs = [replace(v, secondary_position_uv=None, secondary_texture_uv=None) for v in vs]
    elif layout == 'high mixed':  # per-arm shapes: variations differ in their vertex counts
        shapes = [(TRI, QUAD), (QUAD, TRI), (TRI_B, QUAD_B), (QUAD_B, TRI_B)]
        vs = [_variant(30 + k, a, b, terrain=terrain, k=k) for k, (a, b) in enumerate(shapes)]
    elif layout == 'low':
        vs = [
            _variant(40 + k, uv, uv, single='y', terrain=terrain, k=k) for k, uv in enumerate((TRI, TRI_B, TRI, TRI_B))
        ]
    elif layout == 'one':
        return _variant(50, QUAD, TRI, terrain=terrain, slots=1)
    return replace(vs[0], variants=tuple(vs))


def _cell(seed, counts=(700, 9, 300)):
    groups = [
        GrassGroup(MODEL, 0x1000 + i, 1.0, True, bool(i % 2 == 0), False, _instances(n, seed + i))
        for i, n in enumerate(counts)
    ]
    return GidCell('', 'synthetic.gid', int(seed % 7) - 3, int(seed % 5) - 2, groups)


@pytest.mark.parametrize('layout', ['ultra', 'shared mixed', 'high mixed', 'low', 'one'])
@pytest.mark.parametrize('lean', [None, 24.0])
@pytest.mark.parametrize('terrain', [None, 'same', 'differs'])
def test_one_pass_equals_one_variation_at_a_time(layout, lean, terrain):
    card = _card(layout, TerrainBrightness(0.55, 0.6, 1.2, 0.8) if terrain else None)
    if terrain == 'differs' and card.variants:
        # (a build gives every variation the same terrain settings; a card may differ)
        other = TerrainBrightness(0.4, 0.9, 1.3, 0.7)
        card = replace(card, variants=(*card.variants[:-1], replace(card.variants[-1], terrain=other)))
    for seed in (1, 2, 3):
        cell = _cell(seed)
        new = geometry.build_proxy(cell, {MODEL: card}, lean_deg=lean)
        old = ref.build_proxy(cell, {MODEL: card}, lean_deg=lean)
        assert len(new.shapes) == len(old.shapes) and new.skipped_instances == old.skipped_instances
        for a, b in zip(new.shapes, old.shapes):
            for name in ('vertices', 'uvs', 'normals', 'tangents', 'bitangents', 'triangles'):
                x, y = getattr(a, name), getattr(b, name)
                assert x.dtype == y.dtype and x.shape == y.shape, name
                assert x.tobytes() == y.tobytes(), (layout, lean, name)
            assert (a.colors is None) == (b.colors is None)
            if a.colors is not None:
                assert a.colors.dtype == b.colors.dtype and a.colors.tobytes() == b.colors.tobytes()
            for name in (
                'model_path',
                'texture_path',
                'part_index',
                'vertices_per_instance',
                'arm',
                'instance_topology',
                'lead',
            ):
                assert getattr(a, name) == getattr(b, name), name


def test_shapes_fill_to_the_16_bit_limit():
    card = _card('ultra')
    cell = _cell(5, counts=(40000,))
    new = geometry.build_proxy(cell, {MODEL: card})
    old = ref.build_proxy(cell, {MODEL: card})
    assert len(new.shapes) == len(old.shapes) > 4
    for a, b in zip(new.shapes, old.shapes):
        assert a.vertices.tobytes() == b.vertices.tobytes() and a.triangles.tobytes() == b.triangles.tobytes()
        assert int(a.triangles.max()) == len(a.vertices) - 1
