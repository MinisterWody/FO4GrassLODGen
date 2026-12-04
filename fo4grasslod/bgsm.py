from __future__ import annotations

from dataclasses import dataclass
import struct

from .materials import MaterialRecord, norm_asset


class MaterialParseError(ValueError):
    pass


class _Reader:
    __slots__ = ('data', 'off')

    def __init__(self, data: bytes):
        self.data = memoryview(data)
        self.off = 0

    def _need(self, n: int):
        if self.off + n > len(self.data):
            raise MaterialParseError(f'truncated material at {self.off}: need {n}, size {len(self.data)}')

    def u8(self) -> int:
        self._need(1)
        v = self.data[self.off]
        self.off += 1
        return int(v)

    def u32(self) -> int:
        self._need(4)
        v = struct.unpack_from('<I', self.data, self.off)[0]
        self.off += 4
        return v

    def f32(self) -> float:
        self._need(4)
        v = struct.unpack_from('<f', self.data, self.off)[0]
        self.off += 4
        return float(v)

    def skip(self, n: int):
        self._need(n)
        self.off += n

    def stringz(self) -> str:
        n = self.u32()
        self._need(n)
        raw = bytes(self.data[self.off : self.off + n])
        self.off += n
        if raw.endswith(b'\0'):
            raw = raw[:-1]
        return raw.decode('utf-8', 'replace')


def _material_asset(path: str) -> str:
    s = norm_asset(path)
    if s and not s.startswith('materials\\'):
        s = 'materials\\' + s
    return s


def _texture_asset(path: str) -> str:
    s = norm_asset(path)
    if s and not s.startswith('textures\\'):
        s = 'textures\\' + s
    return s


@dataclass(slots=True, frozen=True)
class ParsedMaterial:
    record: MaterialRecord
    version: int
    bytes_consumed: int


def _read_base(r: _Reader, magic: bytes):
    got = bytes(r.data[:4])
    r.skip(4)
    if got != magic:
        raise MaterialParseError(f'bad material magic {got!r}, expected {magic!r}')
    version = r.u32()
    tile = r.u32()
    uoff, voff, uscale, vscale = r.f32(), r.f32(), r.f32(), r.f32()
    alpha = r.f32()
    # blend mode wire triplet: enabled, source and destination blend factors
    alpha_blend = bool(r.u8())
    r.u32()
    r.u32()
    alpha_ref = r.u8()
    alpha_test = bool(r.u8())
    # z-write, z-test, SSR, wet SSR, decal
    r.skip(5)
    two_sided = bool(r.u8())
    # decal-no-fade, non-occluder, refraction, refraction-falloff
    r.skip(4)
    r.f32()  # refraction power
    if version < 10:
        r.u8()
        r.f32()  # environment mapping + mask scale
    else:
        r.u8()  # depth bias
    r.u8()  # grayscale-to-palette
    if version >= 6:
        r.u8()  # mask-write flags
    return dict(
        version=version,
        tile_u=bool(tile & 2),
        tile_v=bool(tile & 1),
        u_offset=uoff,
        v_offset=voff,
        u_scale=uscale,
        v_scale=vscale,
        alpha=alpha,
        alpha_ref=alpha_ref,
        alpha_test=alpha_test,
        two_sided=two_sided,
        alpha_blend=alpha_blend,
    )


def parse_bgsm_bytes(data: bytes, resource: str = '') -> ParsedMaterial:
    """Parse the FO4/FO76 BGSM fields needed by the billboard stage.

    Layout mirrors ousnius/Material-Editor BaseMaterialFile + BGSM.Deserialize.
    All version-gated fields are consumed so RootMaterialPath is located correctly
    for BGSM versions used by Fallout 4/76 era tools. Dry scalar/UV/alpha state is
    leaf-authored. The six wetness fields retain their ``-1`` inheritance sentinel
    and are resolved through RootMaterialPath by :func:`resolve_material`.
    """
    r = _Reader(data)
    b = _read_base(r, b'BGSM')
    ver = b['version']
    diffuse = r.stringz()
    # FO4 BGSM lighting texture slots: diffuse, normal, smooth/spec, grayscale.
    normal = r.stringz()
    smooth_spec = r.stringz()
    r.stringz()
    if ver > 2:
        # glow, wrinkles, specular, lighting, flow
        for _ in range(5):
            r.stringz()
        if ver >= 17:
            r.stringz()  # distance field alpha
    else:
        # envmap, glow, inner layer, wrinkles, displacement
        for _ in range(5):
            r.stringz()

    r.u8()  # EnableEditorAlphaRef
    backlight_power = 0.0
    back_lighting = False
    subsurface = False
    subsurface_rolloff = 0.0
    if ver >= 8:
        r.skip(3)  # translucency flags
        r.skip(12)  # subsurface color
        r.skip(8)  # transmissive scale + turbulence
    else:
        r.u8()
        r.f32()  # rim + rim power
        backlight_power = r.f32()
        subsurface = bool(r.u8())
        subsurface_rolloff = r.f32()

    specular_enabled = bool(r.u8())
    specular_color = (r.f32(), r.f32(), r.f32())
    specular_multiplier = r.f32()
    smoothness = r.f32()
    fresnel_power = r.f32()
    wetness_spec_scale = r.f32()
    wetness_spec_power_scale = r.f32()
    wetness_spec_minvar = r.f32()
    wetness_env_map_scale = r.f32() if ver < 10 else -1.0
    wetness_fresnel_power = r.f32()
    wetness_metalness = r.f32()
    if ver > 2:
        r.u8()  # PBR
        if ver >= 9:
            r.u8()
            r.f32()  # custom porosity + value

    root = r.stringz()
    # The rest of BGSM is irrelevant to the billboard dependency closure, but consume it
    # to make parser validation strict and catch version drift/corruption.
    r.u8()
    emit = bool(r.u8())  # aniso, emit
    if emit:
        r.skip(12)
    r.f32()
    model_space_normals = bool(r.u8())
    r.u8()  # emittance mult, model-space normals, external emit
    if ver >= 12:
        r.f32()
    if ver >= 13:
        r.u8()
        r.f32()
        r.f32()
        r.f32()
    if ver < 8:
        back_lighting = bool(r.u8())
    r.skip(5)  # receive/hide/cast/dissolve/assume-shadowmask
    r.u8()  # glowmap
    if ver < 7:
        r.skip(2)  # env window/eye
    r.u8()
    r.skip(12)  # hair + tint color
    r.skip(4)  # tree/facegen/skintint/tessellate
    if ver < 3:
        r.skip(20)  # displacement/tessellation floats
    r.f32()  # grayscale palette scale
    if ver >= 1:
        r.u8()  # skew spec alpha
    if ver >= 3:
        terrain = bool(r.u8())
        if terrain:
            if ver == 3:
                r.u32()
            r.f32()
            r.f32()
            r.f32()
    if r.off != len(data):
        raise MaterialParseError(f'BGSM trailing bytes: {len(data) - r.off} (version {ver})')

    rec = MaterialRecord(
        resource=_material_asset(resource),
        kind='BGSM',
        root=_material_asset(root),
        diffuse=_texture_asset(diffuse),
        u_offset=b['u_offset'],
        v_offset=b['v_offset'],
        u_scale=b['u_scale'],
        v_scale=b['v_scale'],
        alpha=b['alpha'],
        alpha_test=b['alpha_test'],
        alpha_ref=b['alpha_ref'],
        two_sided=b['two_sided'],
        tile_u=b['tile_u'],
        tile_v=b['tile_v'],
        normal=_texture_asset(normal),
        specular=_texture_asset(smooth_spec),
        model_space_normals=model_space_normals,
        specular_enabled=specular_enabled,
        specular_color=specular_color,
        specular_multiplier=specular_multiplier,
        smoothness=smoothness,
        fresnel_power=fresnel_power,
        wetness_spec_scale=wetness_spec_scale,
        wetness_spec_power_scale=wetness_spec_power_scale,
        wetness_spec_minvar=wetness_spec_minvar,
        wetness_env_map_scale=wetness_env_map_scale,
        wetness_fresnel_power=wetness_fresnel_power,
        wetness_metalness=wetness_metalness,
        alpha_blend=b['alpha_blend'],
        backlight_power=backlight_power,
        back_lighting=back_lighting,
        subsurface=subsurface,
        subsurface_rolloff=subsurface_rolloff,
    )
    return ParsedMaterial(rec, ver, r.off)


def parse_material_bytes(data: bytes, resource: str = '') -> ParsedMaterial:
    if data[:4] == b'BGSM':
        return parse_bgsm_bytes(data, resource)
    if data[:4] == b'BGEM':
        raise MaterialParseError('BGEM is not used by the current 64-grass corpus; support is intentionally gated')
    raise MaterialParseError(f'unknown material magic {data[:4]!r}')
