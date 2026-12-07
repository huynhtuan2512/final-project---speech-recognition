from speechlab import io


def test_atomic_write_retries_windows_sharing_violation(tmp_path, monkeypatch):
    original = io.os.replace
    attempts = []

    def transient_failure(source, destination):
        attempts.append(destination)
        if len(attempts) == 1:
            error = PermissionError("simulated Windows file sharing violation")
            error.winerror = 32
            raise error
        return original(source, destination)

    monkeypatch.setattr(io.os, "replace", transient_failure)
    monkeypatch.setattr(io, "sleep", lambda _: None)
    path = tmp_path / "cache.npy"
    io.atomic_write(path, lambda stream: stream.write(b"feature bytes"), binary=True)
    assert path.read_bytes() == b"feature bytes"
    assert len(attempts) == 2
