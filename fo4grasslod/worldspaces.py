"""The worldspaces of the load order, and the LOD settings xLODGen builds them with.

Every WRLD record of the plugins: its editor ID, the plugin that defines it, its parent
(WNAM) and what it takes from the parent (PNAM), and whether it has land. A worldspace gets
grass LOD when it has a ``LODSettings\\<editor ID>.LOD`` file: xLODGen builds no other (xEdit's
wbLOD.pas). Its children (the worldspaces whose parent it is, such as Nuka-World's market and
amphitheater) get a grass cache of their own but no LOD.

The LOD settings file gives the south-west cell the LOD blocks are counted from:
xLODGen's block of a cell is ``SW + ((cell - SW) div 4) * 4`` (TwbLodSettings.BlockForCell).
The Commonwealth's is a multiple of 4; Far Harbor's (-73, -59) is not.
"""

from __future__ import annotations

import mmap
import os
import struct
import zlib
from dataclasses import dataclass, field

from .grassgen import COMPRESSED, DELETED, WORLDSPACE, _header, _subrecords, plugin_slots, remap

# WRLD PNAM: what a child worldspace takes from its parent
USE_LAND = 0x1
USE_LOD = 0x2
USE_MAP = 0x4
USE_WATER = 0x8
USE_CLIMATE = 0x10

# Names shown for the game's own worldspaces
KNOWN_NAMES = {
    'commonwealth': 'Commonwealth',
    'dlc03farharbor': 'Far Harbor',
    'nukaworld': 'Nuka-World',
    'sanctuaryhillsworld': 'Sanctuary Hills (pre-war)',
    'dlc03vrworldspace': "DiMA's memories",
    'nukaworldamphitheater': 'Nuka-World Amphitheater',
    'nukaworldmarket': 'Nuka-World Market',
    'diamondcity': 'Diamond City',
}


@dataclass(slots=True)
class World:
    edid: str
    form_id: int
    plugin: str  # file name of the plugin that defines the worldspace
    parent_id: int | None = None
    parent: str | None = None  # the parent's editor ID
    parent_use: int = 0  # PNAM
    has_land: bool = False

    @property
    def key(self) -> str:
        return self.edid.lower()

    @property
    def name(self) -> str:
        return KNOWN_NAMES.get(self.key, self.edid)

    def to_dict(self) -> dict:
        return {
            'edid': self.edid,
            'name': self.name,
            'plugin': self.plugin,
            'parent': self.parent,
            'parent_use': self.parent_use,
            'has_land': self.has_land,
        }


@dataclass(slots=True, frozen=True)
class LodSettings:
    sw_x: int
    sw_y: int
    stride: int
    level_min: int
    level_max: int

    def block(self, cell_x: int, cell_y: int, level: int = 4) -> tuple[int, int]:
        """The south-west cell of the LOD block a cell is in (Delphi's div: toward zero)."""
        return (
            self.sw_x + int((cell_x - self.sw_x) / level) * level,
            self.sw_y + int((cell_y - self.sw_y) / level) * level,
        )


def parse_lod_settings(data: bytes) -> LodSettings | None:
    """A Fallout 4 ``.LOD`` file: int16 SW x, int16 SW y, int32 stride, LOD level min and max."""
    if len(data) < 16:
        return None
    x, y, stride, lo, hi = struct.unpack_from('<hhiii', data)
    if stride <= 0 or lo <= 0 or hi < lo:
        return None
    return LodSettings(x, y, stride, lo, hi)


def lod_settings_resource(edid: str) -> str:
    return f'lodsettings\\{edid.lower()}.lod'


@dataclass(slots=True)
class _Walk:
    worlds: dict[int, World] = field(default_factory=dict)


def _world_record(body: bytes) -> tuple[str, int | None, int]:
    edid, parent, use = '', None, 0
    for t, d in _subrecords(body):
        if t == b'EDID':
            edid = d.rstrip(b'\0').decode('latin-1')
        elif t == b'WNAM' and len(d) >= 4:
            parent = struct.unpack_from('<I', d)[0]
        elif t == b'PNAM' and len(d) >= 1:
            use = d[0]
    return edid, parent, use


def _has_land(mm, start: int, end: int) -> bool:
    """Whether a worldspace's children group holds a LAND record (stops at the first)."""
    pos = start
    while pos + 24 <= end:
        t = mm[pos : pos + 4]
        size = struct.unpack_from('<I', mm, pos + 4)[0]
        if t == b'GRUP':
            pos += 24  # into the group
            continue
        if t == b'LAND' and not struct.unpack_from('<I', mm, pos + 8)[0] & DELETED:
            return True
        pos += 24 + size
    return False


def _read(mm, name: str, table, walk: _Walk) -> None:
    n = len(mm)
    off = 24 + struct.unpack_from('<I', mm, 4)[0]
    while off + 24 <= n:
        if mm[off : off + 4] != b'GRUP':
            break
        gsize = struct.unpack_from('<I', mm, off + 4)[0]
        if gsize < 24:
            break
        end = off + gsize
        if mm[off + 8 : off + 12] == b'WRLD':
            pos = off + 24
            while pos < end:
                rt = mm[pos : pos + 4]
                size = struct.unpack_from('<I', mm, pos + 4)[0]
                if rt == b'GRUP':
                    gtype = struct.unpack_from('<i', mm, pos + 12)[0]
                    if gtype == 1:
                        w = walk.worlds.get(remap(struct.unpack_from('<I', mm, pos + 8)[0], table))
                        if w is not None and not w.has_land:
                            w.has_land = _has_land(mm, pos + 24, pos + size)
                    pos += size
                    continue
                flags, fid = struct.unpack_from('<II', mm, pos + 8)
                fid = remap(fid, table)
                if rt == b'WRLD' and not flags & DELETED:
                    body = mm[pos + 24 : pos + 24 + size]
                    if flags & COMPRESSED:
                        body = zlib.decompress(body[4:])
                    edid, parent, use = _world_record(body)
                    w = walk.worlds.get(fid)
                    if w is None:
                        w = walk.worlds[fid] = World(edid, fid, name)
                    elif edid:
                        w.edid = edid
                    w.parent_id = remap(parent, table) if parent else None
                    w.parent_use = use
                pos += 24 + size
        off = end


def read_worlds(names: list[str], paths: dict[str, str]) -> dict[str, World]:
    """Every worldspace of the load order ``names`` ({lower-case name: file}), later plugins
    winning, by lower-case editor ID."""
    slots = plugin_slots(names, paths)
    walk = _Walk()
    for name in names:
        path = paths[name.lower()]
        _flags, masters = _header(path)
        table = [slots.get(m.lower(), (False, 0xFE)) for m in masters] + [slots[name.lower()]]
        with open(path, 'rb') as f:
            if os.fstat(f.fileno()).st_size == 0:
                continue
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                _read(mm, name, table, walk)
            finally:
                mm.close()
    by_id = walk.worlds
    out: dict[str, World] = {}
    for w in by_id.values():
        if w.parent_id is not None and w.parent_id in by_id:
            w.parent = by_id[w.parent_id].edid
        if w.edid:
            out[w.key] = w
    return out


def children_of(worlds: dict[str, World], parent: str) -> list[World]:
    """The worldspaces whose parent is ``parent`` (editor ID), by editor ID."""
    key = parent.lower()
    return sorted(
        (w for w in worlds.values() if w.parent and w.parent.lower() == key and w.key != key), key=lambda w: w.key
    )


def normalize_selection(value) -> tuple[str, ...]:
    """Editor IDs from a list or a comma-separated string: trimmed, without repeats (the
    first spelling kept), the Commonwealth when nothing is given."""
    if value is None:
        items: list = []
    elif isinstance(value, str):
        items = value.split(',')
    else:
        items = list(value)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        edid = str(item).strip()
        if not edid or edid.lower() in seen:
            continue
        if any(c in edid for c in '\\/:*?"<>|\t\n'):
            raise ValueError(f'not a worldspace editor ID: {edid!r}')
        seen.add(edid.lower())
        out.append(edid)
    return tuple(out) or (WORLDSPACE,)


def detect(fo4edit_exe: str | None = None, *, data_path: str | None = None) -> dict:
    """The worldspaces a build can make grass LOD for, from the game's own load order (no
    xEdit): those with land and a LODSettings file, and the children each brings along.
    ``{'worlds': [...], 'error': ''}``."""
    from . import archives, gamesetup

    setup = gamesetup.discover(fo4edit_exe, data_path=data_path)
    if setup.error:
        return {'worlds': [], 'error': setup.error}
    data = setup.data_path
    names = [n for n in setup.plugins if n.lower().endswith(('.esm', '.esp', '.esl'))]
    paths = {}
    for n in names:
        p = os.path.join(data, n)
        if os.path.isfile(p):
            paths[n.lower()] = p
    names = [n for n in names if n.lower() in paths]
    worlds = read_worlds(names, paths)
    lod: set[str] = set()
    try:
        index = archives.index_archives(setup.containers, suffixes=(b'.lod',), optional=setup.optional)
        lod = {
            k.decode('utf-8', 'replace').rsplit('\\', 1)[-1][:-4]
            for k in index.entries
            if k.startswith(b'lodsettings\\')
        }
    except Exception:  # (the loose files below still count)
        pass
    loose = os.path.join(data, 'LODSettings')
    if os.path.isdir(loose):
        lod |= {f.lower()[:-4] for f in os.listdir(loose) if f.lower().endswith('.lod')}
    out = []
    for w in sorted(worlds.values(), key=lambda w: (w.key != WORLDSPACE.lower(), w.name.lower())):
        if not w.has_land or (w.key not in lod and w.key != WORLDSPACE.lower()):
            continue
        d = w.to_dict()
        # (as the build plans them: a child with no land that takes none from its parent has no grass)
        d['children'] = [
            c.edid for c in children_of(worlds, w.edid) if c.key not in lod and (c.has_land or c.parent_use & USE_LAND)
        ]
        out.append(d)
    return {'worlds': out, 'error': ''}
