from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from io import SEEK_CUR, SEEK_SET
from types import TracebackType
from typing import Any, Self


@dataclass
class TopTrajFramePy:
    frame_index: int
    sim_step: int
    sim_time: float
    n_atoms: int
    names: list[str]
    atom_types: list[str]
    charges: list[float]
    masses: list[float]
    bonds: list[tuple[int, int]]


class TopTrajReaderPy:
    def __init__(self, path: str) -> None:
        """
        Create a ``.toptraj`` file reader.

        This class is the old, python implementation.
        """
        self.path = path
        self.__handle = open(path, "rb")  # noqa: SIM115
        self.header = self.__handle.read(8)
        assert self.header == b"\xc0TOPTR\x01\x00"
        self.major_version = 1
        self.minor_version = 0

        header = self.__read_chunk()
        if header is None:
            raise ValueError(
                "No header was found in .toptraj file, therefore it is likely corrupt."
            )

        title_len = header[0]
        (title,) = struct.unpack(f"<{title_len}s", header[1 : 1 + title_len])
        self.title: str = title.decode("utf-8")
        i = 1 + title_len
        (n_init,) = struct.unpack("<I", header[i : i + 4])
        i += 4
        self.initial_molecules: list[tuple[str, int, int]] = []
        for _ in range(n_init):
            name_len = header[i]
            i += 1
            (name,) = struct.unpack(f"<{name_len}s", header[i : i + name_len])
            i += name_len
            (n, n_atoms_per) = struct.unpack("<II", header[i : i + 8])
            i += 8
            self.initial_molecules.append((name.decode("utf-8"), n, n_atoms_per))

        (n_atoms,) = struct.unpack("<I", header[i : i + 4])
        self.n_atoms = n_atoms
        i += 4
        i, self.res_names = self.__read_strings(header, i, n_atoms)
        i, self.res_ids = self.__read_any(header, i, n_atoms, "<I", 4)
        assert i == len(header)
        del header
        self.frame = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
    ) -> None:
        self.close()

    def skip_frame(self) -> bool:
        """
        Skip a single frame.

        :return: True if a frame was skipped, False if already at the end of the file.
        """
        chunk_len_bytes = self.__handle.read(8)
        if len(chunk_len_bytes) == 0:
            return False
        (chunk_len,) = struct.unpack("<Q", chunk_len_bytes)
        self.__handle.seek(8 + chunk_len + 4, SEEK_CUR)
        return True

    def tell(self) -> int:
        """Return the current position in the file."""
        return self.__handle.tell()

    def seek(self, pos: int) -> None:
        """Set the reader to position, as returned by tell()."""
        self.__handle.seek(pos, SEEK_SET)

    def __read_chunk(self) -> bytes | None:
        chunk_len_bytes = self.__handle.read(8)
        if len(chunk_len_bytes) == 0:
            # EOF
            return None
        assert len(chunk_len_bytes) == 8, (
            f"File {self.path} is likely corrupt. Trailing bytes found."
        )
        (chunk_len,) = struct.unpack("<Q", chunk_len_bytes)
        (decompressed_len,) = struct.unpack("<Q", self.__handle.read(8))
        content = zlib.decompress(self.__handle.read(chunk_len))
        assert len(content) == decompressed_len, (
            f"File {self.path} appears to be corrupt. "
            + f"Decompressed length {len(content)} doesn't match {decompressed_len}."
        )
        (crc32,) = struct.unpack("<I", self.__handle.read(4))
        if zlib.crc32(content) != crc32:
            raise ValueError(
                f"File {self.path} appears to be corrupt. Chunk CRC32 {crc32} doesn't match {zlib.crc32(content)}."
            )
        return content

    def __read_strings(
        self, content: bytes, i: int, n_atoms: int
    ) -> tuple[int, list[str]]:
        """Read n pascal strings."""
        res = []
        for _ in range(n_atoms):
            len_ = content[i]
            i += 1
            bytes_: bytes
            (bytes_,) = struct.unpack(f"<{len_}s", content[i : i + len_])
            res.append(bytes_.decode("utf-8"))
            i += len_
        return i, res

    def __read_any(
        self, content: bytes, i: int, n_atoms: int, byte_format: str, n_bytes: int
    ) -> tuple[int, list[Any]]:
        """Read n occurrences of the byte format specified."""
        res = []
        for _ in range(n_atoms):
            res.append(struct.unpack(byte_format, content[i : i + n_bytes])[0])
            i += n_bytes
        return i, res

    def read_frame(self) -> TopTrajFramePy | None:
        """
        Read a frame from the ``toptraj`` file.

        :return: A toptraj frame, or None if finished.
        """
        content = self.__read_chunk()
        if content is None:
            return None

        i = 0
        frame, n_atoms, sim_step, sim_time = struct.unpack("<IIQd", content[i : i + 24])
        i += 24
        i, names = self.__read_strings(content, i, n_atoms)
        i, types = self.__read_strings(content, i, n_atoms)
        i, charges = self.__read_any(content, i, n_atoms, "<f", 4)
        i, masses = self.__read_any(content, i, n_atoms, "<f", 4)
        (n_bonds,) = struct.unpack("<Q", content[i : i + 8])
        bonds = []
        i += 8
        for _ in range(n_bonds):
            bonds.append(struct.unpack("<II", content[i : i + 8]))
            i += 8

        assert i == len(content)
        del content

        return TopTrajFramePy(
            frame,
            sim_step,
            sim_time,
            n_atoms,
            names,
            types,
            charges,
            masses,
            bonds,
        )

    def close(self) -> None:
        self.__handle.close()
