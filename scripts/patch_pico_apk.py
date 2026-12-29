#!/usr/bin/env python3
"""Reproducible surgical patcher for the PICO 4 Ultra OpenXR client APK.

Applies two exact in-place modifications to an upstream PICO client APK:
1. Moves the OpenXR HUD badge from the upper-middle of the camera frame
   (uv.y=0.23, width=0.78) to a dedicated top header bar (uv.y=0.08, width=0.84)
   with zero overlap on the preview video.
2. Enables Volume+ while recording to send '+' (stop & save) without flashing
   the "waiting to start" banner, while Volume- while recording continues to
   send '-' (repurposed server-side as stop & discard).

Usage:
    python3 scripts/patch_pico_apk.py input_orig.apk output_unsigned.apk
    zipalign -f -p 4 output_unsigned.apk output_aligned.apk
    apksigner sign --ks your.jks --out recorder_app/pico_client.apk output_aligned.apk
"""
import hashlib
from pathlib import Path
import struct
import sys
import zipfile
import zlib

OLD_SHADER = b"vec2 box=(uv-vec2(.5,.23))/vec2(.78,.14)+vec2(.5);"
NEW_SHADER = b"vec2 box=(uv-vec2(.5,.08))/vec2(.84,.14)+vec2(.5);"
assert len(OLD_SHADER) == len(NEW_SHADER)


def patch_so(so_bytes: bytes) -> bytes:
    cnt = so_bytes.count(OLD_SHADER)
    if cnt != 1:
        raise RuntimeError(f"Expected 1 shader match in native library, found {cnt}")
    patched = so_bytes.replace(OLD_SHADER, NEW_SHADER, 1)
    assert len(patched) == len(so_bytes)
    return patched


def patch_dex(dex_bytes: bytes) -> bytes:
    dex = bytearray(dex_bytes)
    base = 0x32CC  # MainActivity.recordingKey insns offset (110 code units)

    def rd16(idx):
        return struct.unpack_from("<H", dex, base + 2 * idx)[0]

    def wr16(idx, val):
        struct.pack_into("<H", dex, base + 2 * idx, val)

    expected = {
        11: (0x0938, 0x0024),  # if-eqz v9 -> @47
        21: (0x0238, 0x0019),  # if-eqz v2 -> @46
        29: (0x0238, 0x0011),  # if-eqz v2 -> @46
        44: (0x023D, 0x0003),  # if-lez v2 -> @47
        46: (0x000E,),         # return-void
        47: (0x0939, 0x0013),  # if-nez v9 -> @66
        65: (0x000E,),         # return-void
        83: (0x0938, 0x0018),  # if-eqz v9 -> @107
    }
    for idx, words in expected.items():
        actual = tuple(rd16(idx + k) for k in range(len(words)))
        if actual != words:
            raise RuntimeError(
                f"DEX mismatch at @{idx}: expected {[hex(x) for x in words]}, got {[hex(x) for x in actual]}"
            )

    wr16(11, 0x0938); wr16(12, 0x0025)  # if-eqz v9 -> @48
    wr16(21, 0x0238); wr16(22, 0x001B)  # if-eqz v2 -> @48
    wr16(29, 0x0238); wr16(30, 0x0024)  # if-eqz v2 -> @65
    wr16(44, 0x023C); wr16(45, 0x0015)  # if-gtz v2 -> @65
    wr16(46, 0x1612)                    # const/4 v6, 1 (START)
    wr16(47, 0x1328)                    # goto @66
    wr16(48, 0x0612)                    # const/4 v6, 0 (STOP-SAVE / STOP-DISCARD)
    wr16(83, 0x0638); wr16(84, 0x0018)  # if-eqz v6 -> @107

    dex[12:32] = hashlib.sha1(dex[32:]).digest()
    struct.pack_into("<I", dex, 8, zlib.adler32(dex[12:]) & 0xFFFFFFFF)
    return bytes(dex)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <orig.apk> <out_unsigned.apk>")
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            if info.filename.startswith("META-INF/"):
                continue
            data = zin.read(info.filename)
            if info.filename.endswith(".so") and OLD_SHADER in data:
                data = patch_so(data)
            elif info.filename == "classes.dex":
                data = patch_dex(data)
            out_info = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            out_info.compress_type = info.compress_type
            out_info.external_attr = info.external_attr
            zout.writestr(out_info, data)
    print(f"Patched unsigned APK written to {dst} ({dst.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
