"""Synthetic grass models, textures and grass-cache cells for the browser tests.

``make_models`` returns StagedAssets (as staging would after xEdit), ``write_cells``
writes Commonwealth grass-cache cells that place them.
"""

import math
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def _texture(kind, rng, size=96):
    img = np.zeros((size, size, 4), np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    cx = (size - 1) / 2
    if kind == 'taper':
        t = np.clip((yy - 4) / (size - 8), 0, 1)
        m = (yy >= 4) & (yy < size - 2) & (np.abs(xx - cx) <= size * 0.46 * t)
    elif kind == 'box':
        m = (yy >= 4) & (yy < size - 2) & (np.abs(xx - cx) <= size * 0.46)
    elif kind == 'fan':
        t = np.clip((size - 3 - yy) / (size - 8), 0, 1)
        m = (yy >= 4) & (yy < size - 2) & (np.abs(xx - cx) <= size * (0.08 + 0.38 * t))
    else:  # blades: several leaning blades
        m = np.zeros((size, size), bool)
        for _ in range(int(rng.integers(4, 9))):
            base = rng.uniform(0.15, 0.85) * size
            lean = rng.uniform(-0.35, 0.35) * size
            top = rng.uniform(0.05, 0.5) * size
            width = rng.uniform(0.03, 0.09) * size
            t = np.clip((size - 2 - yy) / max(1.0, size - 2 - top), 0, 1)
            centre = base + lean * t
            m |= (yy >= top) & (yy < size - 2) & (np.abs(xx - centre) <= width * (1 - 0.8 * t))
    rgb = np.stack([60 + 30 * np.sin(xx / 5.0), 140 + 40 * np.cos(yy / 7.0), 50 + 0 * xx], -1)
    img[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    img[..., 3] = np.where(m, 255, 0)
    img[~m, :3] = 0
    return img


def make_models(root: Path, count: int, seed: int):
    """Write textures under ``root`` and return StagedAssets for ``count`` models."""
    from fo4grasslod.geometry import CardSpec
    from fo4grasslod.materials import MaterialRecord
    from fo4grasslod.source_nif import SourceMesh
    from fo4grasslod.staging import StagedAssets

    rng = np.random.default_rng(seed)
    tex_dir = root / 'textures' / 'fake'
    tex_dir.mkdir(parents=True, exist_ok=True)
    meshes, mats, diffuse = {}, {}, []
    kinds = ['taper', 'box', 'fan', 'blades']
    for i in range(count):
        kind = kinds[i % len(kinds)]
        name = f'm{i:02d}_{kind}'
        Image.fromarray(_texture(kind, rng), 'RGBA').save(tex_dir / f'{name}_d.dds', format='DDS')
        nrm = np.zeros((32, 32, 3), np.uint8)
        nrm[...] = (128, 128, 255)
        nrm[::3, :, 0] = 160
        nrm[:, ::4, 1] = 100
        Image.fromarray(nrm, 'RGB').save(tex_dir / f'{name}_n.dds', format='DDS')
        Image.fromarray(np.full((32, 32, 3), (40 + i, 96, 0), np.uint8), 'RGB').save(
            tex_dir / f'{name}_s.dds', format='DDS'
        )

        blades = int(rng.integers(2, 6))
        verts, tris, uvs, normals, tangents, bitangents = [], [], [], [], [], []
        # Some models are wider in Y than in X, some sit off the origin.
        stretch = np.array([rng.uniform(0.4, 1.0), rng.uniform(0.4, 1.0)])
        if i % 3 == 0:
            stretch = stretch[::-1] * np.array([0.5, 1.6])
        origin = rng.uniform(-12, 12, 2) if i % 2 else np.zeros(2)
        height = rng.uniform(20, 90)
        for b in range(blades):
            ang = rng.uniform(0, np.pi) if b else (0.0 if i % 4 else np.pi / 2)
            half = rng.uniform(15, 60)
            lean = rng.uniform(-8, 8)
            d = np.array([np.cos(ang), np.sin(ang)]) * stretch
            c = origin + rng.uniform(-6, 6, 2)
            nrm_dir = np.array([-np.sin(ang), np.cos(ang), 0.0])
            base = len(verts)
            h = height * rng.uniform(0.6, 1.0)
            z0 = rng.uniform(-2, 2)
            for su, sv in ((-1, 0), (1, 0), (1, 1), (-1, 1)):
                p2 = c + d * half * su + nrm_dir[:2] * lean * sv
                verts.append([p2[0], p2[1], z0 + h * sv])
                uvs.append([(su + 1) / 2, 1 - sv])
                normals.append(nrm_dir)
                tangents.append([np.cos(ang), np.sin(ang), 0.0])
                bitangents.append([0.0, 0.0, -1.0])
            tris += [[base, base + 1, base + 2], [base + 2, base + 3, base]]
        v = np.asarray(verts, np.float32)
        model = rf'landscape\grass\{name}.nif'
        material = rf'materials\fake\{name}.bgsm'
        ext = v.max(0) - v.min(0)
        mesh = SourceMesh(
            'synthetic',
            v,
            np.asarray(tris, np.uint32),
            v.min(0),
            v.max(0),
            CardSpec(float(max(ext[0], ext[1])), float(ext[2]), float(v.min(0)[2])),
            np.asarray(uvs, np.float32),
            material,
            '',
            (0, 0),
            (1, 1),
            0,
            None,
            np.asarray(normals, np.float32),
            np.asarray(tangents, np.float32),
            np.asarray(bitangents, np.float32),
        )
        mat = MaterialRecord(
            material,
            'BGSM',
            '',
            rf'textures\fake\{name}_d.dds',
            0,
            0,
            1,
            1,
            1,
            True,
            128,
            True,
            False,
            False,
            rf'textures\fake\{name}_n.dds',
            rf'textures\fake\{name}_s.dds',
        )
        meshes[model] = mesh
        mats[material] = mat
        diffuse.append(mat.diffuse)
    return StagedAssets(meshes, mats, dict(mats), tuple(diffuse))


def write_gid(path: Path, groups, seed: int):
    """groups: list of (model, count, fit_to_slope, uniform_scaling, vertex_lighting)."""
    import re

    cell_x, cell_y = map(int, re.search(r"x(-?\d+)y(-?\d+)\.gid$", path.name, re.I).groups())
    rng = np.random.default_rng(seed)
    data = struct.pack('<I', len(groups))
    for model, count, slope, uniform, lighting in groups:
        blades = np.zeros((count, 16), np.float32)
        # Stored relative to the 12x12-cell cache block (truncating division, as the game does).
        blades[:, 0] = rng.uniform(64, 4032, count) + (cell_x - math.trunc(cell_x / 12) * 12) * 4096.0
        blades[:, 1] = rng.uniform(64, 4032, count) + (cell_y - math.trunc(cell_y / 12) * 12) * 4096.0
        blades[:, 2] = rng.uniform(-300, 900, count)
        blades[:, 3] = rng.uniform(0.5, 1.0, count)
        a = rng.uniform(0, 2 * np.pi, count)
        tilt = rng.uniform(-0.35, 0.35, count) if slope else np.zeros(count)
        ca, sa, ct, st = np.cos(a), np.sin(a), np.cos(tilt), np.sin(tilt)
        # Rz(a) @ Rx(tilt)
        m = np.zeros((count, 3, 3))
        m[:, 0, 0] = ca
        m[:, 0, 1] = -sa * ct
        m[:, 0, 2] = sa * st
        m[:, 1, 0] = sa
        m[:, 1, 1] = ca * ct
        m[:, 1, 2] = -ca * st
        m[:, 2, 0] = 0
        m[:, 2, 1] = st
        m[:, 2, 2] = ct
        blades[:, 4:7] = m[:, 0]
        blades[:, 8:11] = m[:, 1]
        blades[:, 12] = m[:, 2, 0]
        blades[:, 7] = m[:, 2, 1]
        blades[:, 11] = m[:, 2, 2]
        blades[:, 13] = rng.uniform(-0.3, 0.6, count)
        name = model.encode('utf-8') + b'\0'
        data += struct.pack('<I', len(name)) + name
        data += (
            struct.pack('<fI', 0.0, 0x1234) + bytes([int(slope), int(uniform), int(lighting)]) + struct.pack('<I', 1)
        )
        data += struct.pack('<9I', 0, 0, 0, 0, 0, 0, 0, count, 16) + blades.astype('<f2').tobytes()
    path.write_bytes(data)


def write_cells(gid_dir: Path, models, cells: int, seed: int, big: int = 0):
    gid_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    models = list(models)
    for c in range(cells):
        chosen = rng.choice(len(models), size=min(len(models), int(rng.integers(1, 5))), replace=False)
        groups = []
        for k in chosen:
            groups.append(
                (models[k], int(rng.integers(1, 900)), bool(rng.integers(0, 2)), bool(rng.integers(0, 2)), False)
            )
        if c == 0:
            # The same model again with other flags, and a group above the 16-bit split.
            groups.append((models[chosen[0]], 333, True, True, True))
            if big:
                groups.append((models[chosen[0]], big, False, False, False))
        write_gid(gid_dir / f'Commonwealthx{c % 7 - 3:04d}y{c // 7 - 1:04d}.gid', groups, seed * 1000 + c)
