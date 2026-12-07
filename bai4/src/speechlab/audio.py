"""Verify container boundaries before libsndfile decodes a WAV."""
import os
from pathlib import Path
from struct import unpack

import soundfile as sf


def check_wave_container(path):
    with Path(path).open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or header[8:] != b"WAVE":
            raise ValueError("Invalid WAV header")
        magic = header[:4]
        if magic not in (b"RIFF", b"RIFX"):
            raise ValueError("Expected a RIFF or RIFX WAV container")
        order = "<" if magic == b"RIFF" else ">"
        size = unpack(f"{order}I", header[4:8])[0]
        end = size + 8
        if end > os.fstat(stream.fileno()).st_size:
            raise ValueError("Truncated WAV container")
        while stream.tell() + 8 <= end:
            kind, size = unpack(f"{order}4sI", stream.read(8))
            if stream.tell() + size > end:
                raise ValueError("Truncated WAV chunk")
            if kind == b"data":
                return
            stream.seek(size + size % 2, os.SEEK_CUR)
        raise ValueError("WAV has no audio data chunk")


def open_wave(path):
    check_wave_container(path)
    return sf.SoundFile(path)
