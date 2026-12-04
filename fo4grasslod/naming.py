from pathlib import PureWindowsPath
import hashlib
import os
from .gid import WORLDSPACE, CellRef, normalize_model_path
from .quality import VIEW_KEYS

# The grass LOD textures are in xLODGen's object LOD texture folder,
# textures\terrain\<worldspace>\objects\, its atlas named like xLODGen's (commonwealth.objects.dds):
# commonwealth.grass.dds, _n, _s. The proxy meshes xLODGen reads are in
# meshes\fo4grasslod\<worldspace>\cells\. The worldspace being built is set with use_world;
# worker processes started after that inherit it (the environment variable).
_ENV_NAME = 'FO4GRASSLOD_WORLD_FOLDER'
_WORLD = os.environ.get(_ENV_NAME, '').strip().lower() or WORLDSPACE.lower()


def use_world(edid: str) -> None:
    """Build the files of worldspace ``edid`` (editor ID) from here on, in this process and in
    the worker processes it starts."""
    global _WORLD
    _WORLD = (edid or WORLDSPACE).strip().lower()
    os.environ[_ENV_NAME] = _WORLD


def world_folder() -> str:
    """The folder name of the worldspace being built: its editor ID in lower case."""
    return _WORLD


def texture_folder() -> str:
    """The worldspace's grass LOD textures: xLODGen's object LOD texture folder,
    textures\\terrain\\<worldspace>\\objects\\ (with the trailing backslash)."""
    return rf'textures\terrain\{_WORLD}\objects' + '\\'


def stable_stem(model_path: str) -> str:
    norm = normalize_model_path(model_path).lower()
    base = PureWindowsPath(norm).stem
    base = ''.join(c.lower() if c.isalnum() or c in '_-' else '_' for c in base)
    suffix = hashlib.sha256(norm.encode()).hexdigest()[:8]
    return f'{base}_{suffix}'


def runtime_texture_path(model_path: str, view: str | None = None) -> str:
    """Diffuse billboard texture. ``view`` is 'y', 'x', 'd1' or 'd2' when each card plane has its own texture.

    The smooth/spec companion is the same name with ``_s`` appended. The normal map is
    shared by every card (shared_normal_texture()).
    """
    if view is not None and view not in VIEW_KEYS:
        raise ValueError(f'unknown billboard view: {view}')
    suffix = '' if view is None else f'_{view}'
    return rf'{texture_folder()}{stable_stem(model_path)}{suffix}.dds'


def shared_normal_texture() -> str:
    """One normal map serves every grass card: all billboards use the same constant
    tangent-space (0,-1,0) normal, so a 4 x 4 BC5 samples identically to a full-size one. Every
    proxy texture set points its normal slot here."""
    return atlas_texture()[:-4] + '_n.dds'


def atlas_texture() -> str:
    """With Advanced > Build atlas, every billboard of the worldspace in one diffuse texture and
    one smooth/spec texture (same name + _s); see atlas.py."""
    return rf'{texture_folder()}{_WORLD}.grass.dds'


def shared_specular_texture() -> str:
    """When the smooth/spec map is one constant (VisualSettings.shared_specular) every proxy
    texture set points its specular slot at one 4 x 4 BC5: the atlas's smooth/spec name."""
    return atlas_texture()[:-4] + '_s.dds'


# The Commonwealth's names (the worldspace built by default)
ATLAS_TEXTURE = r'textures\terrain\commonwealth\objects\commonwealth.grass.dds'
SHARED_NORMAL_TEXTURE = ATLAS_TEXTURE[:-4] + '_n.dds'
SHARED_SPECULAR_TEXTURE = ATLAS_TEXTURE[:-4] + '_s.dds'


def runtime_normal_texture_path(model_path: str, view: str | None = None) -> str:
    return runtime_texture_path(model_path, view)[:-4] + '_n.dds'


def runtime_specular_texture_path(model_path: str, view: str | None = None) -> str:
    return runtime_texture_path(model_path, view)[:-4] + '_s.dds'


def cells_folder() -> str:
    """Where the worldspace's proxy NIFs are (xLODGen's pass-through mask matches it)."""
    return f'fo4grasslod\\{_WORLD}\\cells\\'


def proxy_archive_path(cell: CellRef, level: int = 4) -> str:
    """A cell's proxy NIF in the build BA2; the LOD8 level's in the lod8 folder under the cells
    folder (so xLODGen's pass-through mask matches it too)."""
    stem = PureWindowsPath(cell.file_name).stem
    sub = '' if level == 4 else f'lod{level}\\'
    return rf'meshes\{cells_folder()}{sub}{stem}.nif'
