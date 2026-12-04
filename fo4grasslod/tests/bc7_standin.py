"""A texconv stand-in that writes real BC7, so the written files can be decoded and checked.

``BC7_UNORM`` output is BC7 mode 6 (one subset, RGBA endpoints, 4-bit indices) with the
block's lowest and highest alpha as exact endpoints; ``BC5_UNORM`` output is a payload
derived from each block's red and green texels. Like texconv, every block's bytes depend on its
own texels alone (BC5 too; before, its payload came from the whole file). Every run is
logged to ``FAKETC_LOG`` as '<format> <files>'.

``FAKETC_LIFT=<n>`` makes it a bad compressor: texels with alpha of at least n come out
fully opaque (n = 0: every texel does, even erased ones).
"""

import sys
import textwrap

SCRIPT = '''\
    import os, struct, sys
    import numpy as np
    args = sys.argv[1:]; fmt = args[args.index('-f') + 1]; out = args[args.index('-o') + 1]
    files = [a for a in args if a.endswith('.dds')]
    with open(os.environ['FAKETC_LOG'], 'a') as log: log.write(f'{fmt} {len(files)}\\n')
    lift = os.environ.get('FAKETC_LIFT', '')
    W = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.int64)

    def bc7(rgba):
        h, w, _ = rgba.shape
        px = rgba.reshape(h // 4, 4, w // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4).astype(np.int64)
        lo, hi = px.min(1), px.max(1)
        p0, p1 = lo[:, 3] & 1, hi[:, 3] & 1          # the p-bits keep both alpha endpoints exact
        e0, e1 = (lo >> 1 << 1) | p0[:, None], (hi >> 1 << 1) | p1[:, None]
        levels = ((64 - W)[None, :] * e0[:, 3:4] + W[None, :] * e1[:, 3:4] + 32) >> 6
        idx = np.abs(px[:, :, 3][:, :, None] - levels[:, None, :]).argmin(2)
        swap = idx[:, 0] >= 8                         # the first index has no top bit
        idx[swap] = 15 - idx[swap]
        e0[swap], e1[swap] = e1[swap].copy(), e0[swap].copy()
        bits = np.zeros((len(px), 128), np.uint8)
        def put(pos, value, n):
            for i in range(n): bits[:, pos + i] = (value >> i) & 1
            return pos + n
        pos = put(0, np.full(len(px), 64), 7)         # mode 6
        for c in range(4):
            pos = put(pos, e0[:, c] >> 1, 7); pos = put(pos, e1[:, c] >> 1, 7)
        pos = put(pos, e0[:, 3] & 1, 1); pos = put(pos, e1[:, 3] & 1, 1)
        pos = put(pos, idx[:, 0], 3)
        for t in range(1, 16): pos = put(pos, idx[:, t], 4)
        assert pos == 128
        return np.packbits(bits, axis=1, bitorder='little').tobytes()

    for f in files:
        b = open(f, 'rb').read(); h, w = struct.unpack_from('<II', b, 12)
        if fmt == 'BC7_UNORM':
            rgba = np.frombuffer(b, np.uint8, offset=128).reshape(h, w, 4).copy()
            if lift != '':
                rgba[..., 3][rgba[..., 3] >= int(lift)] = 255
            payload = bc7(rgba)
        else:
            rgba = np.frombuffer(b, np.uint8, offset=128).reshape(h, w, 4)
            rg = rgba[..., :2].reshape(h // 4, 4, w // 4, 4, 2).transpose(0, 2, 1, 3, 4).reshape(-1, 32)
            words = np.ascontiguousarray(rg).view(np.uint64)  # 4 words per block
            out2 = []
            for salt in (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F):
                k = np.full(len(words), salt, np.uint64)
                for i in range(4):
                    k = (k ^ words[:, i]) * np.uint64(0xFF51AFD7ED558CCD)
                    k ^= k >> np.uint64(33)
                out2.append(k)
            payload = np.stack(out2, 1).astype('<u8').tobytes()
        dxgi = 98 if fmt == 'BC7_UNORM' else 83
        hdr = (b'DDS ' + struct.pack('<7I', 124, 0x1007, h, w, 0, 0, 1) + bytes(44)
               + struct.pack('<8I', 32, 4, struct.unpack('<I', b'DX10')[0], 0, 0, 0, 0, 0)
               + struct.pack('<5I', 0x1000, 0, 0, 0, 0) + struct.pack('<5I', dxgi, 3, 0, 1, 0))
        open(os.path.join(out, os.path.basename(f)), 'wb').write(hdr + payload)
'''


def install(folder, monkeypatch, lift=None):
    """Write the stand-in into ``folder``; returns (its path, the call log's path)."""
    exe = folder / 'texconv'
    exe.write_text(f'#!{sys.executable}\n' + textwrap.dedent(SCRIPT))
    exe.chmod(0o755)
    log = folder / 'texconv_calls.txt'
    log.write_text('')
    monkeypatch.setenv('FAKETC_LOG', str(log))
    if lift is None:
        monkeypatch.delenv('FAKETC_LIFT', raising=False)
    else:
        monkeypatch.setenv('FAKETC_LIFT', str(lift))
    return exe, log
