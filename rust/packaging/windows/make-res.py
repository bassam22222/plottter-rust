"""Turn plottter.ico into plottter.res, which the linker puts into the program: python make-res.py"""
import struct
from pathlib import Path

here = Path(__file__).parent
ico = (here / "plottter.ico").read_bytes()
count = struct.unpack_from("<H", ico, 4)[0]


def entry(kind, name, data):
    ids = struct.pack("<HHHH", 0xFFFF, kind, 0xFFFF, name)
    head = struct.pack("<II", len(data), 32) + ids + struct.pack("<IHHII", 0, 0x1030, 0x409, 0, 0)
    return head + data + b"\0" * (-len(data) % 4)


out = struct.pack("<II", 0, 32) + struct.pack("<HHHH", 0xFFFF, 0, 0xFFFF, 0) + b"\0" * 16
group = struct.pack("<HHH", 0, 1, count)
for i in range(count):
    size, start = struct.unpack_from("<II", ico, 6 + 16 * i + 8)
    out += entry(3, i + 1, ico[start : start + size])
    group += ico[6 + 16 * i : 6 + 16 * i + 12] + struct.pack("<H", i + 1)
(here / "plottter.res").write_bytes(out + entry(14, 1, group))
