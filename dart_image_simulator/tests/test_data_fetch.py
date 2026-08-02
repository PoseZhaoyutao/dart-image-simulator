"""Unit tests for the first-time download helper (network fully mocked)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from dart_sim.data_fetch import (
    NAIF_DART_SPICE,
    RemoteAsset,
    dart_minimal_assets,
    fetch_assets,
    fetch_dart_spice,
    missing_assets,
    write_local_meta_kernel,
)


def _assets():
    return [
        RemoteAsset("lsk/naif0012.tls", "https://example/lsk/naif0012.tls",
                    kernels_entry="$KERNELS/lsk/naif0012.tls"),
        RemoteAsset("ck/impact.bc", "https://example/ck/impact.bc",
                    kernels_entry="$KERNELS/ck/impact.bc"),
    ]


def _fake_opener(payload: dict[str, bytes]):
    def opener(url: str) -> bytes:
        if url not in payload:
            raise FileNotFoundError(f"404 {url}")
        return payload[url]
    return opener


def test_dart_minimal_assets_are_well_formed():
    assets = dart_minimal_assets()
    assert len(assets) >= 10
    for a in assets:
        assert a.url.startswith("https://")
        assert a.rel_dest and "/" in a.rel_dest
    # DART-specific kernels point at the NAIF DART archive
    assert any(a.url.startswith(NAIF_DART_SPICE) for a in assets)


def test_fetch_assets_downloads_and_is_atomic(tmp_path):
    assets = _assets()
    payload = {a.url: b"KERNEL-BYTES-" + a.rel_dest.encode() for a in assets}
    report = fetch_assets(assets, tmp_path, opener=_fake_opener(payload))
    assert report.ok
    assert len(report.downloaded) == 2
    for a in assets:
        dest = tmp_path / a.rel_dest
        assert dest.is_file()
        assert dest.read_bytes() == payload[a.url]
        assert not dest.with_name(dest.name + ".part").exists()  # tmp cleaned


def test_fetch_assets_skips_existing(tmp_path):
    assets = _assets()
    # pre-create one file
    pre = tmp_path / assets[0].rel_dest
    pre.parent.mkdir(parents=True, exist_ok=True)
    pre.write_bytes(b"already-here")
    payload = {assets[1].url: b"new-bytes"}
    report = fetch_assets(assets, tmp_path, opener=_fake_opener(payload))
    assert len(report.skipped) == 1
    assert len(report.downloaded) == 1
    assert pre.read_bytes() == b"already-here"  # untouched


def test_fetch_assets_records_failure_and_continues(tmp_path):
    assets = _assets()
    # only the second URL is available -> first fails, second succeeds
    payload = {assets[1].url: b"ok"}
    report = fetch_assets(assets, tmp_path, opener=_fake_opener(payload))
    assert not report.ok
    assert len(report.failed) == 1
    assert len(report.downloaded) == 1
    assert report.failed[0].error


def test_fetch_assets_checksum_mismatch_fails(tmp_path):
    good = b"good-bytes"
    a = RemoteAsset("lsk/x.tls", "https://example/x", sha256="deadbeef")
    report = fetch_assets([a], tmp_path, opener=_fake_opener({a.url: good}))
    assert not report.ok
    assert "SHA-256" in report.failed[0].error
    assert not (tmp_path / a.rel_dest).exists()


def test_fetch_assets_checksum_match_ok(tmp_path):
    good = b"good-bytes"
    a = RemoteAsset("lsk/x.tls", "https://example/x",
                    sha256=hashlib.sha256(good).hexdigest())
    report = fetch_assets([a], tmp_path, opener=_fake_opener({a.url: good}))
    assert report.ok and len(report.downloaded) == 1


def test_missing_assets_detection(tmp_path):
    assets = _assets()
    assert len(missing_assets(assets, tmp_path)) == 2
    fetch_assets(assets, tmp_path,
                 opener=_fake_opener({a.url: b"x" for a in assets}))
    assert missing_assets(assets, tmp_path) == []


def test_progress_callback_invoked(tmp_path):
    assets = _assets()
    seen = []
    fetch_assets(
        assets, tmp_path,
        opener=_fake_opener({a.url: b"x" for a in assets}),
        on_progress=lambda i, n, a: seen.append((i, n, a.rel_dest)),
    )
    assert len(seen) == 2
    assert seen[0][1] == 2


def test_write_local_meta_kernel_lists_present_only(tmp_path):
    assets = _assets()
    # download only the first asset
    fetch_assets(assets[:1], tmp_path, opener=_fake_opener({assets[0].url: b"x"}))
    mk = write_local_meta_kernel(tmp_path, assets, only_present=True)
    text = mk.read_text(encoding="utf-8")
    assert "KERNELS_TO_LOAD" in text
    assert "$KERNELS/lsk/naif0012.tls" in text
    assert "$KERNELS/ck/impact.bc" not in text  # not downloaded -> excluded
    assert tmp_path.resolve().as_posix() in text  # PATH_VALUES points at root


def test_fetch_dart_spice_end_to_end_with_fake_opener(tmp_path):
    assets = _assets()
    payload = {a.url: b"bytes-" + a.rel_dest.encode() for a in assets}
    report, mk = fetch_dart_spice(
        tmp_path, assets=assets, opener=_fake_opener(payload)
    )
    assert report.ok
    assert mk is not None and mk.is_file()
    text = mk.read_text(encoding="utf-8")
    assert "$KERNELS/lsk/naif0012.tls" in text
    assert "$KERNELS/ck/impact.bc" in text


def test_fetch_dart_spice_partial_failure_still_writes_meta_kernel(tmp_path):
    assets = _assets()
    payload = {assets[0].url: b"only-first"}  # second 404s
    report, mk = fetch_dart_spice(
        tmp_path, assets=assets, opener=_fake_opener(payload)
    )
    assert not report.ok
    assert mk is not None  # meta-kernel written for the file we did get
    text = mk.read_text(encoding="utf-8")
    assert "$KERNELS/lsk/naif0012.tls" in text
    assert "$KERNELS/ck/impact.bc" not in text
