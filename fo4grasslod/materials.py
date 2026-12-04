from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True, frozen=True)
class MaterialRecord:
    resource: str
    kind: str
    root: str
    diffuse: str
    u_offset: float
    v_offset: float
    u_scale: float
    v_scale: float
    alpha: float
    alpha_test: bool
    alpha_ref: int
    two_sided: bool
    tile_u: bool
    tile_v: bool
    # FO4 lighting-material texture slots. Appended to preserve compatibility
    # with the older positional constructor used by a few tools/tests.
    normal: str = ''
    specular: str = ''
    model_space_normals: bool = False
    specular_enabled: bool = True
    # FO4 BGSM dry lighting scalars. The source smooth/spec texture is interpreted
    # together with these values by the runtime shader; object LOD normalizes the
    # corresponding shader scalars, so the billboard compiler folds them into R/G.
    specular_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    specular_multiplier: float = 1.0
    smoothness: float = 1.0
    fresnel_power: float = 5.0
    # -1.0 is Fallout 4's "inherit from RootMaterialPath" sentinel for wetness.
    wetness_spec_scale: float = -1.0
    wetness_spec_power_scale: float = -1.0
    wetness_spec_minvar: float = -1.0
    wetness_env_map_scale: float = -1.0
    wetness_fresnel_power: float = -1.0
    wetness_metalness: float = -1.0
    # BGSM alpha blending enabled (the first byte of the blend-mode triplet).
    alpha_blend: bool = False
    # Backlight (light through the leaf from behind): only read for the 3D preview's real
    # grass; the LOD material's comes from the Backlight setting. In the game the power is
    # used whether or not the material's Back Lighting flag is set (seen in captured frames).
    backlight_power: float = 0.0
    back_lighting: bool = False
    # Subsurface rolloff: how far sunlight wraps round the surface (the 3D preview's
    # real grass).
    subsurface: bool = False
    subsurface_rolloff: float = 0.0


def norm_asset(s: str) -> str:
    v = s.strip().replace('/', '\\').lower()
    # FO4 NIFs occasionally contain authored absolute/Data-prefixed paths. xLODGen
    # strips everything through \Data\ before resolving the resource; mirror that.
    marker = '\\data\\'
    i = v.find(marker)
    if i >= 0:
        v = v[i + len(marker) :]
    elif v.startswith('data\\'):
        v = v[5:]
    return v.lstrip('\\')


def resolve_material(resource: str, records: dict[str, MaterialRecord]) -> MaterialRecord:
    """Resolve FO4 RootMaterialPath semantics used by the billboard compiler.

    Texture slots inherit child-first from the root chain. Dry lighting scalars such
    as Smoothness and SpecularMult are authored on the leaf and stay leaf-local. The
    six wetness controls are different: ``-1.0`` is an explicit inheritance sentinel,
    so each unresolved lane walks the same root chain until a concrete value is found.

    Root traversal continues whenever a texture slot or wetness lane still needs a
    value. A leaf can provide all D/N/S slots while still inheriting wetness from
    ``template/…_wet.bgsm``.
    """
    key = norm_asset(resource)
    if key not in records:
        raise KeyError(f'material not staged: {resource}')
    leaf = records[key]
    diffuse = leaf.diffuse
    normal = leaf.normal
    specular = leaf.specular
    wet = [
        leaf.wetness_spec_scale,
        leaf.wetness_spec_power_scale,
        leaf.wetness_spec_minvar,
        leaf.wetness_env_map_scale,
        leaf.wetness_fresnel_power,
        leaf.wetness_metalness,
    ]
    seen = {key}
    cur = leaf
    while cur.root and (not diffuse or not normal or not specular or any(v == -1.0 for v in wet)):
        rk = norm_asset(cur.root)
        if rk in seen:
            # Bethesda's default wet template self-references. Stop at the first
            # repeated resource after consuming all unique parents reached so far.
            break
        seen.add(rk)
        parent = records.get(rk)
        if parent is None:
            raise KeyError(f'root material not staged: {cur.root} (from {cur.resource})')
        if parent.kind != leaf.kind:
            raise ValueError(f'material root kind mismatch {leaf.kind} -> {parent.kind}: {rk}')
        if not diffuse and parent.diffuse:
            diffuse = parent.diffuse
        if not normal and parent.normal:
            normal = parent.normal
        if not specular and parent.specular:
            specular = parent.specular
        parent_wet = (
            parent.wetness_spec_scale,
            parent.wetness_spec_power_scale,
            parent.wetness_spec_minvar,
            parent.wetness_env_map_scale,
            parent.wetness_fresnel_power,
            parent.wetness_metalness,
        )
        for i, value in enumerate(parent_wet):
            if wet[i] == -1.0 and value != -1.0:
                wet[i] = value
        cur = parent
    return MaterialRecord(
        resource=leaf.resource,
        kind=leaf.kind,
        root=leaf.root,
        diffuse=diffuse,
        u_offset=leaf.u_offset,
        v_offset=leaf.v_offset,
        u_scale=leaf.u_scale,
        v_scale=leaf.v_scale,
        alpha=leaf.alpha,
        alpha_test=leaf.alpha_test,
        alpha_ref=leaf.alpha_ref,
        two_sided=leaf.two_sided,
        tile_u=leaf.tile_u,
        tile_v=leaf.tile_v,
        normal=normal,
        specular=specular,
        model_space_normals=leaf.model_space_normals,
        specular_enabled=leaf.specular_enabled,
        specular_color=leaf.specular_color,
        specular_multiplier=leaf.specular_multiplier,
        smoothness=leaf.smoothness,
        fresnel_power=leaf.fresnel_power,
        wetness_spec_scale=wet[0],
        wetness_spec_power_scale=wet[1],
        wetness_spec_minvar=wet[2],
        wetness_env_map_scale=wet[3],
        wetness_fresnel_power=wet[4],
        wetness_metalness=wet[5],
        alpha_blend=leaf.alpha_blend,
        backlight_power=leaf.backlight_power,
        back_lighting=leaf.back_lighting,
        subsurface=leaf.subsurface,
        subsurface_rolloff=leaf.subsurface_rolloff,
    )


def staged_path(root: str | Path, asset: str) -> Path:
    # ResourceCopy preserves the Data-relative directory structure.
    parts = norm_asset(asset).split('\\')
    p = Path(root)
    for x in parts:
        p = p / x
    return p
