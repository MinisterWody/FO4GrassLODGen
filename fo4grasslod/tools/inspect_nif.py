"""Print the header, block table and strings of NIF files (a debugging aid).

usage: python -m fo4grasslod.tools.inspect_nif [--light] FILE.nif [FILE.bto ...]

--light prints only the lighting values of every shader: backlight power and subsurface
rolloff (Advanced > Backlight, Backlight source and Light wrap), glossiness, specular strength
and colour, flags, and the texture the shader uses. On a BTO written by xLODGen it shows whether
those values reached the game's LOD.
"""

import struct
import sys
from pathlib import Path

from fo4grasslod.nif_header import split_blocks
from fo4grasslod.nif_proxy import lighting_shader_values


def light_rows(data: bytes) -> list[dict]:
    """One row per FO4 lighting shader: its first texture, its smooth/spec texture (slot 8),
    backlight power, subsurface rolloff, flags and how many triangles use it."""
    _h, blocks, _end = split_blocks(data)
    by_index = {i: (typ, block) for i, typ, _off, block in blocks}
    triangles: dict[int, int] = {}
    for _i, typ, _off, b in blocks:
        if typ in ('BSTriShape', 'BSSubIndexTriShape', 'BSMeshLODTriShape'):
            extra = struct.unpack_from('<I', b, 4)[0]
            q = 8 + 4 * extra + 4 + 4 + 52 + 4 + 16
            shader = struct.unpack_from('<i', b, q + 4)[0]
            triangles[shader] = triangles.get(shader, 0) + struct.unpack_from('<I', b, q + 20)[0]
    rows = []
    for i, typ, _off, b in blocks:
        if typ != 'BSLightingShaderProperty' or len(b) != 140:
            continue
        v = lighting_shader_values(b)
        slots: list[str] = []
        ts = by_index.get(v['texture_set'])
        if ts and ts[0] == 'BSShaderTextureSet':
            at = 4
            for _k in range(struct.unpack_from('<I', ts[1], 0)[0]):
                n = struct.unpack_from('<I', ts[1], at)[0]
                slots.append(ts[1][at + 4 : at + 4 + n].decode('latin-1'))
                at += 4 + n
        texture = slots[0] if slots else ''
        specular = slots[7] if len(slots) > 7 else ''
        rows.append(
            {'block': i, 'texture': texture, 'specular_texture': specular, 'triangles': triangles.get(i, 0), **v}
        )
    return rows


def print_light(fn: str, data: bytes) -> None:
    print(fn)
    for r in light_rows(data):
        print(
            f"  shader {r['block']:4d}  backlight {r['backlight_power']:.3f}  rolloff {r['subsurface_rolloff']:.3f}  "
            f"gloss {r['glossiness']:g}  specular {r['specular_strength']:g} x "
            f"{'/'.join(f'{c:g}' for c in r['specular_colour'])}  "
            f"flags {r['flags1']:#010x}/{r['flags2']:#x}  {r['triangles']:7d} triangles  {r['texture']}"
            + (f"  smooth/spec {r['specular_texture']}" if r['specular_texture'] else '')
        )


def main(paths: list[str]) -> int:
    light = '--light' in paths
    for fn in (p for p in paths if p != '--light'):
        data = Path(fn).read_bytes()
        if light:
            print_light(fn, data)
            continue
        h, blocks, end = split_blocks(data)
        print(fn, 'len', len(data), 'header', h.block_data_offset, 'end', end, 'trailing', len(data) - end)
        print(
            'ver',
            hex(h.version),
            'uv',
            h.user_version,
            'bsver',
            h.bsver,
            'blocks',
            h.num_blocks,
            'strings',
            len(h.strings),
            'types',
            h.block_types,
        )
        print('author', h.author, 'proc', h.process_script, 'export', h.export_script, 'maxfp', h.max_filepath)
        for i, typ, off, block in blocks:
            print(i, typ, 'off', off, 'size', len(block), 'hex', block[:24].hex())
        print('strings', list(enumerate(h.strings)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
