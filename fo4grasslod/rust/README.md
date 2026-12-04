# fo4grasslod_rust

FO4GrassLODGen's Rust library, loaded by `fo4grasslod/rust.py`
through ctypes. It is optional: every function here has a Python twin that stays the
reference, and how the build uses it is the Rust code setting (`rust.configure`):
`check` runs both and keeps the Python result, `on` uses this library with the Python as its
fallback, `off` leaves it unused.

| Function | Python twin |
|---|---|
| `fo4gl_name_table` (names.rs) | `archives._names` |
| `fo4gl_thin` (thin.rs) | `thinning._eliminate` |
| `fo4gl_plugin_read` / `_result` / `_free` (plugins.rs) | `grassgen.read_load_order`, `placements.read_placement_data` |
| `fo4gl_libm` (libm.rs) | numpy's hypot, arccos, `x ** p` (for the comparison) |
| `fo4gl_trim_fit` (cardfit.rs) | `cardfit._trimmed_fit` after its first test |
| `fo4gl_resolve` (resolve.rs) | `dds._resolve_any` (sizes that do not divide) |
| `fo4gl_material_maps` (resolve.rs) | `canvas_opt._material_maps` |
| `fo4gl_occlusion` (resolve.rs) | `ao._openness` |
| `fo4gl_alpha_bounds` (resolve.rs) | `canvas_opt._alpha_bounds` |
| `fo4gl_resample` (resolve.rs) | Pillow's `Image.resize(..., BOX)` of one float image (`rust.resample_rule`'s probe) |
| `fo4gl_ao_depths` (aodepth.rs) | `ao._depth_loop`: the 64 depth renders of the AO occluder, with the alpha test of `billboard._alpha_test` |
| `fo4gl_a8_rounds` (look.rs) | `shading._a8_rounds`: A8's twelve brightness rounds (the visible texels' mean, the scale, multiply and clip) |
| `fo4gl_srgb_bytes` (look.rs) | `shading._srgb_bytes`: linear float32 colour to sRGB bytes (A8 and tint), with the C runtime's powf; used only after it matches numpy on test numbers (`libm_report`: powf) |
| `fo4gl_proxy_survey` (proxy.rs) | `pipeline._survey_cells`: `gid.read_gid` and `validate_cell` of every cache file |
| `fo4gl_proxy_start` / `_poll` / `_free` (proxy.rs) | `pipeline._write_proxy_ba2_python`: `geometry.build_proxy`, `nif_proxy.build_proxy_nif`, `ba2.Ba2Writer` |
| `fo4gl_half` (proxy.rs) | numpy's float32 -> float16 (for the comparison) |
| `fo4gl_bleed` (mips.rs) | `dds._bleed_rgb` |
| `fo4gl_mip_chain` (mips.rs) | `dds._mip_chain` |
| `fo4gl_data_chain` (mips.rs) | `dds._bc5_mip_chain`, `normalmap._mip_chain`, `normalmap._smooth_chain` (mode 2) |
| `fo4gl_cull_model` / `_free` / `fo4gl_cull_models` (cull.rs) | a `nifcollision.CollisionModel`, by reference |
| `fo4gl_cull_cell` (cull.rs) | `grasscull._cull_python`: `collisiongrid.build_cell_geometry` and `CellGeometry.cast` |
| `fo4gl_seal_cell` (seal.rs, cull.rs) | `grasscull._seal_pass`'s reference: `collisiongrid.build_cell_geometry(..., margin=margins)` and `sealed.seal(..., margins, sky=...)`, the grid's margins per side (a column of cubes is filled only when a blade, a pocket or a line of the sky test reaches it; the cubes, their tests and the answers open, sealed, undecided or, with the sky test's directions, hidden are the Python's; a cube's lines are counted only until enough have got out) |
| `fo4gl_collision_parse` (collision.rs) | what `nifcollision.read_collision_model` and `hknp` read; `collision_rust` does their arithmetic |
| `fo4gl_lod_read` (gidread.rs) | `thinning.thin_cache`'s read: `gid.read_gid_raw`, `block_positions` |
| `fo4gl_lod_write` (gidwrite.rs) | `thinning.thin_cache`'s write: `gid.read_gid_raw`, `filter_block`, `encode_gid_raw` (a NaN wave period, or a NaN or infinite position in a block it rewrites, goes to Python) |
| `fo4gl_inventory_read` (inventory.rs) | `staging.inventory_gid_models`'s read: `gid.read_gid_raw`, each group's blades and `terrain.brightness_histogram` of their brightness (the names are decoded and merged in Python) |
| `fo4gl_half_to_double` (gidread.rs) | numpy's float16 -> float64 (for the comparison) |

## Rules the code follows

- **numpy's arithmetic, in numpy's order.** Elementwise float64 operations are written as the
  Python writes them (Rust never fuses a multiply and an add). `bincount` and `add.at` sum in the
  order of their inputs, and `ndarray.sum()` is numpy's pairwise sum (`thin::pairwise_sum`).
- **The C runtime numpy uses.** numpy takes hypot, arccos and pow from the C runtime:
  ucrtbase.dll on Windows. `libm.rs` takes them from the same place, and `rust.libm_same`
  compares them with numpy before a port uses them.
- **No BLAS products of its own and no texconv** in here. Card trim is handed numpy's
  `pts @ normals.T` (a BLAS product: its rounding is the CPU kernel's) and the direction tables
  (cos and sin). Culling calls numpy's own BLAS instead: `rust.blas` finds
  `scipy_cblas_dgemm64_` and `scipy_cblas_dgemv64_` in the OpenBLAS numpy ships, checks them
  against numpy's `@` on every shape culling uses, and hands their addresses over; cull.rs calls
  them with the arguments numpy's matmul passes (dgemm RowMajor/NoTrans/Trans for `x @ a.T`,
  lda 4 for the planes' `pl[:, :3]`; dgemv ColMajor/Trans for `n @ pos`).
- **Parsing in Rust, arithmetic in numpy** (collision.rs): the collision of a mesh is
  read into a record of what the Python reads, in its order (pruned scene-graph nodes; per body
  the events of its shape tree with the raw float32 numbers); `collision_rust.py` repeats the
  Python's numpy calls on it. Only the compressed-mesh vertex decode, which is elementwise, is
  done here; a NaN in it, or a file the Python would fail on in another way, goes to Python.
- **Pillow's BOX resample is reproduced** (resolve.rs): `precompute_coeffs` in double,
  the horizontal pass over the rows the vertical pass reads, then the vertical pass, every output
  a double sum of its taps in order from 0.0 stored as a float32, and `_resize`'s crop when the
  box is whole and as large as the output. The planes of one image are resized together, which
  changes no sum. Pillow's BC3 encoder stays in Python. **The pass order**
  differs between Pillow releases: 12.0 and 12.1 always go across first; 12.2 and 12.3
  (`Image.resize`) go down first for images over 100 times as tall as wide whose height shrinks;
  13.0 (`ImagingResampleInner`) goes down first when the height shrinks by more than twice as
  much as the width. resolve.rs has all three (`RULE_*`, `vertical_first`); going down first, it
  reads each row once and keeps the sums of the outputs it is under, each still summed over its
  own rows in order. `rust.resample_rule` resizes five probe images with Pillow and with each
  order once a process, and passes the one that matches; when none does, the three parts run in
  Python.
- **numpy's einsum** (the proxies): `np.einsum('nij,nkj->nki')` of float32 adds the
  three products in order, and its result starts at +0.0, so a sum of -0.0 is +0.0 (the sign
  shows in the half floats of the NIF). Half floats are rounded as numpy rounds them
  (`proxy::f32_to_f16`, the same as numpy for every one of the 2^32 float32 values).
- **What stays in Python because numpy's answer depends on the machine:** A8 and tint use
  numpy's own float32 `exp` and `power` (vector code chosen by the CPU) and `np.convolve`
  (BLAS `sdot`). Functions of 8-bit inputs are looked up in a table numpy filled (Alpha boost;
  the sRGB decode of A8 and tint, `shading._byte_to_linear`). A8's brightness
  rounds (look.rs) are only products, clips and a mean: numpy's mean of an (n, 3)
  float32 array along its first axis in float64 is a running sum per channel, divided by n.
- **The AO depth renders** (aodepth.rs): Python works out every vertex's place in every
  render with the same numpy calls for both twins (a BLAS product), and the loop over directions,
  triangles and texels is here, in the Python's arithmetic: the barycentric weights in double,
  the depth stored as a float32, the alpha test's sample place in float32 and its bilinear
  weights in double (float32 minus int32 is double in numpy). The texture's alpha comes as bytes
  and the texels that could pass as bits (`ao._rust_planes`), so the many samples that stop
  there read 512 KiB, not 4 MiB. floorf is not called: the default x86-64 target has no SSE4.1
  round, so `floor32` floors exactly by truncation (tested against `f32::floor`).
- **No panic leaves the library.** Every export runs under `catch_unwind` and returns an error
  code instead, so the Python runs.
- **Threads:** std's scoped threads. Every piece of work writes only its own part of the result,
  so the result does not depend on the number of threads. The render's parts, the mip chains
  and culling run on one thread: they run in the bake workers, the atlas threads and the cull
  workers, which are the parallelism there. LOD density's read reads its files on threads, in
  order. The proxies build cells on the Workers count of threads and write them in order, with
  only a few cells per thread waiting in memory.

## Under the same setting, not in here

texconv's block reuse (`fo4grasslod/bcreuse.py`) is Python and texconv: every texture's distinct blocks go to texconv once, the atlas's base level comes from the blocks
of the grass textures' own files, and the unchanged blocks keep their bytes when the BC7 check
compresses a texture again. It is under the Rust code setting so that check mode compares it
with texconv's whole-texture result like the parts above.

## Building

On Windows, with Rust installed from rustup.rs:

    cargo build --release

Then copy `target\release\fo4grasslod_rust.dll` to `fo4grasslod\bin\`.

The shipped DLL was cross-compiled on Linux with Rust 1.97 and MinGW-w64 (std rebuilt with
unwinding, so a panic can be caught):

    RUSTC_BOOTSTRAP=1 cargo build --release --target x86_64-pc-windows-gnu -Zbuild-std=std,panic_unwind

It needs only Windows' own libraries (kernel32, ntdll, msvcrt, bcryptprimitives, the synch API
set). Its one dependency is miniz_oxide (zlib's format, in Rust).

`FO4GL_TIMING=1` prints LOD density's and card trim's phase times to stderr.

## ABI

`fo4gl_abi()` returns the ABI version (`ABI` in lib.rs, with what each one added). `rust.py`
loads the library only when it matches its own `ABI`, so an old DLL next to new Python code is
left unused rather than misread.
