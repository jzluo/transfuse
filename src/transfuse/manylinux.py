"""Which glibc a Linux extension module needs, for the manylinux tag of its wheel (PEP 600)."""

from __future__ import annotations

import struct

POLICY_LIBRARIES = frozenset(
    {
        "libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1", "libutil.so.1",
        "libanl.so.1", "libnsl.so.1", "libresolv.so.2", "libmvec.so.1", "libgcc_s.so.1",
        "libstdc++.so.6", "libatomic.so.1", "libz.so.1", "libexpat.so.1", "libGL.so.1",
        "libX11.so.6", "libXext.so.6", "libXrender.so.1", "libICE.so.6", "libSM.so.6",
        "libglib-2.0.so.0", "libgobject-2.0.so.0", "libgthread-2.0.so.0",
    }
)  # fmt: skip
"""The libraries that a manylinux wheel can link to, since every system has them."""
OLDEST = (2, 17)
"""The oldest glibc version for a tag, from manylinux2014."""
_GLIBC_ABI = {"DT_RELR": (2, 36), "DT_X86_64_PLT": (2, 42), "GNU2_TLS": (2, 42)}
"""The glibc versions that introduced features of the dynamic loader."""

_SHT_DYNAMIC, _SHT_DYNSYM, _SHT_VERNEED, _SHT_VERSYM = 6, 11, 0x6FFFFFFE, 0x6FFFFFFF
_DT_NEEDED = 1


def needs(module: bytes) -> tuple[tuple[int, int], str]:
    """The oldest glibc version that an extension module works with, and a symbol that needs it.
    Raises ValueError if the module links to something that the manylinux policy doesn't allow."""
    elf = _Elf(module)
    for library in elf.needed():
        if library not in POLICY_LIBRARIES and not library.startswith("ld-linux"):
            raise ValueError(f"it links to {library}, which not every system has")
    glibc, needed_by = OLDEST, ""
    for library, version, symbol in elf.versions():
        name, _, number = version.partition("_")
        if name != "GLIBC":
            raise ValueError(
                f"it needs {version} from {library}, and transfuse only checks glibc versions"
            )
        if number[:1].isdigit():
            major, minor = number.split(".")[:2]
            wanted = int(major), int(minor)
        else:
            wanted = _GLIBC_ABI.get(number.removeprefix("ABI_"))
        if wanted is None:
            raise ValueError(f"no manylinux policy allows {version}")
        if wanted > glibc:
            glibc, needed_by = wanted, symbol or version
    return glibc, needed_by


class _Elf:
    """The dynamic linking information of a 64-bit little-endian ELF file."""

    def __init__(self, data: bytes):
        if data[:6] != b"\x7fELF\x02\x01":
            raise ValueError("not a 64-bit little-endian ELF file")
        self.data = data
        offset, size, count = struct.unpack_from("<Q10xHH", data, 0x28)
        self.sections = [
            struct.unpack_from("<4xIQQQQIIQQ", data, offset + i * size) for i in range(count)
        ]
        """(type, flags, address, offset, size, link, info, alignment, entry size) of each."""

    def _of_type(self, kind: int) -> tuple | None:
        return next((s for s in self.sections if s[0] == kind), None)

    def _string(self, table: int, at: int) -> str:
        start = self.sections[table][3] + at
        return self.data[start : self.data.index(b"\0", start)].decode()

    def needed(self) -> list[str]:
        dynamic = self._of_type(_SHT_DYNAMIC)
        if dynamic is None:
            return []
        _, _, _, offset, size, link, *_ = dynamic
        entries = struct.iter_unpack("<qQ", self.data[offset : offset + size])
        return [self._string(link, value) for tag, value in entries if tag == _DT_NEEDED]

    def versions(self) -> list[tuple[str, str, str]]:
        """(library, version, one symbol that needs it) for each version that the file needs."""
        verneed = self._of_type(_SHT_VERNEED)
        if verneed is None:
            return []
        _, _, _, offset, _, link, count, *_ = verneed
        found: dict[int, tuple[str, str]] = {}
        for _ in range(count):
            _, entries, file, aux, following = struct.unpack_from("<HHIII", self.data, offset)
            at = offset + aux
            for _ in range(entries):
                _, _, index, name, step = struct.unpack_from("<IHHII", self.data, at)
                found[index] = (self._string(link, file), self._string(link, name))
                at += step
            offset += following
        users: dict[int, str] = {}
        symbols, versym = self._of_type(_SHT_DYNSYM), self._of_type(_SHT_VERSYM)
        if symbols is not None and versym is not None:
            names, start, size = symbols[5], symbols[3], symbols[4]
            indices = struct.unpack_from(f"<{size // 24}H", self.data, versym[3])
            for i, index in enumerate(indices):
                if index & 0x7FFF in found and index & 0x7FFF not in users:
                    name = struct.unpack_from("<I", self.data, start + i * 24)[0]
                    users[index & 0x7FFF] = self._string(names, name)
        return [(library, version, users.get(i, "")) for i, (library, version) in found.items()]
