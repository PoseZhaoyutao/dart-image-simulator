"""First-time download of large / non-redistributable core files.

The bundled DART configuration references SPICE kernels that are too large or
not redistributable to ship inside the package. When those files are missing a
run fails with errors such as::

    [Errno 2] No such file or directory: '.../output/spice_kernels/dart_v04.tm'

This module provides a dedicated first-time-download helper that fetches a
curated minimal DART kernel set from the NAIF PDS archive, verifies optional
checksums, skips files already present, writes a local meta-kernel pointing at
the downloaded files, and reports per-file outcomes.

Network access is injected via the ``opener`` callable so all logic is unit
testable without touching the network. Downloads are written atomically through
a ``.part`` temporary file.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

# Authoritative archive roots.
NAIF_DART_SPICE = (
    "https://naif.jpl.nasa.gov/pub/naif/pds/pds4/dart/dart_spice/spice_kernels"
)
NAIF_GENERIC_KERNELS = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels"

Opener = Callable[[str], bytes]


def _default_opener(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=180) as response:  # noqa: S310
        return response.read()


@dataclass(frozen=True)
class RemoteAsset:
    """A single downloadable core file."""

    rel_dest: str  # destination path relative to the download root, e.g. "lsk/x.tls"
    url: str
    category: str = "spice_kernel"
    # Meta-kernel ``KERNELS_TO_LOAD`` entry for this file, if it belongs in one.
    kernels_entry: str | None = None
    sha256: str | None = None
    size_hint: str = ""
    description: str = ""


@dataclass
class AssetOutcome:
    asset: RemoteAsset
    status: str  # "downloaded" | "skipped" | "failed"
    path: Path
    n_bytes: int = 0
    error: str | None = None


@dataclass
class FetchReport:
    root: Path
    outcomes: list[AssetOutcome] = field(default_factory=list)

    @property
    def downloaded(self) -> list[AssetOutcome]:
        return [o for o in self.outcomes if o.status == "downloaded"]

    @property
    def skipped(self) -> list[AssetOutcome]:
        return [o for o in self.outcomes if o.status == "skipped"]

    @property
    def failed(self) -> list[AssetOutcome]:
        return [o for o in self.outcomes if o.status == "failed"]

    @property
    def ok(self) -> bool:
        return not self.failed

    def summary(self) -> str:
        return (
            f"下载 {len(self.downloaded)} 个，跳过 {len(self.skipped)} 个，"
            f"失败 {len(self.failed)} 个"
        )


def _dart_asset(rel_dest: str, **kwargs) -> RemoteAsset:
    return RemoteAsset(
        rel_dest=rel_dest,
        url=f"{NAIF_DART_SPICE}/{rel_dest}",
        kernels_entry=f"$KERNELS/{rel_dest}",
        **kwargs,
    )


def dart_minimal_assets() -> list[RemoteAsset]:
    """Curated minimal kernel set for the DART terminal / impact reference scene.

    Large planetary ephemerides referenced by the official meta-kernel (de430,
    jupiter satellite kernels) are replaced by the compact ``de432s`` planetary
    SPK so the first-time download stays light (tens of MB rather than > 1 GB).
    """

    return [
        _dart_asset("lsk/naif0012.tls", description="leap seconds"),
        _dart_asset("pck/pck00010.tpc", description="planetary constants"),
        _dart_asset("pck/didymos_system_15.tpc", description="Didymos constants"),
        _dart_asset("fk/dart_010.tf", description="DART frames"),
        _dart_asset("fk/didymos_system_008.tf", description="Didymos frames"),
        _dart_asset("ik/dart_draco_004.ti", description="DRACO instrument"),
        _dart_asset("sclk/dart_sclk_0204.tsc", description="DART spacecraft clock"),
        RemoteAsset(
            rel_dest="spk/de432s.bsp",
            url=f"{NAIF_GENERIC_KERNELS}/spk/planets/de432s.bsp",
            kernels_entry="$KERNELS/spk/de432s.bsp",
            size_hint="~10 MB",
            description="compact planetary ephemeris (replaces de430)",
        ),
        _dart_asset(
            "spk/didymos_barycenter_s205_v01.bsp", description="Didymos barycenter"
        ),
        _dart_asset(
            "spk/didymos_system_s542_v01.bsp", description="Didymos system"
        ),
        _dart_asset("spk/dart_struct_v04.bsp", description="DART structure"),
        _dart_asset(
            "spk/dart_2022_269_2022_269_rec_v03.bsp",
            description="DART reconstructed position, impact day",
        ),
        _dart_asset(
            "ck/dart_2022_246_2022_269_rec_v02.bc",
            description="DART reconstructed attitude, DOY 246-269 (covers terminal approach)",
        ),
        _dart_asset(
            "ck/dart_2022_269_2022_269_spc_v04.bc",
            size_hint="~11 KB",
            description="DART impact-day attitude (CK, near impact)",
        ),
    ]


def missing_assets(
    assets: Sequence[RemoteAsset], root: str | Path
) -> list[RemoteAsset]:
    """Return assets whose destination file is absent or empty under ``root``."""

    root = Path(root)
    out: list[RemoteAsset] = []
    for asset in assets:
        dest = root / asset.rel_dest
        if not dest.exists() or dest.stat().st_size == 0:
            out.append(asset)
    return out


def fetch_assets(
    assets: Sequence[RemoteAsset],
    root: str | Path,
    *,
    opener: Opener = _default_opener,
    skip_existing: bool = True,
    on_progress: Callable[[int, int, RemoteAsset], None] | None = None,
) -> FetchReport:
    """Download ``assets`` under ``root``, skipping existing files.

    Each asset is handled independently: a network or checksum failure on one
    file is recorded and the remaining files are still attempted.
    """

    root = Path(root)
    report = FetchReport(root=root)
    total = len(assets)
    for index, asset in enumerate(assets):
        if on_progress is not None:
            on_progress(index, total, asset)
        dest = root / asset.rel_dest
        if skip_existing and dest.exists() and dest.stat().st_size > 0:
            report.outcomes.append(
                AssetOutcome(asset, "skipped", dest, dest.stat().st_size)
            )
            continue
        try:
            data = opener(asset.url)
            if not data:
                raise ValueError("下载内容为空")
            if asset.sha256 is not None:
                digest = hashlib.sha256(data).hexdigest()
                if digest.lower() != asset.sha256.lower():
                    raise ValueError(
                        f"SHA-256 校验失败：期望 {asset.sha256}，实际 {digest}"
                    )
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)  # atomic publish
            report.outcomes.append(
                AssetOutcome(asset, "downloaded", dest, len(data))
            )
        except Exception as exc:  # graceful per-file failure
            report.outcomes.append(
                AssetOutcome(asset, "failed", dest, 0, str(exc))
            )
    return report


def write_local_meta_kernel(
    root: str | Path,
    assets: Sequence[RemoteAsset],
    *,
    name: str = "dart_local.tm",
    only_present: bool = True,
) -> Path:
    """Write a meta-kernel under ``root`` referencing the downloaded kernels.

    ``PATH_VALUES`` is set to ``root`` (absolute, forward slashes) so SPICE
    resolves ``$KERNELS/...`` to the freshly downloaded files regardless of the
    process working directory.
    """

    root = Path(root)
    entries: list[str] = []
    for asset in assets:
        if asset.kernels_entry is None:
            continue
        if only_present and not (root / asset.rel_dest).exists():
            continue
        entries.append(asset.kernels_entry)
    body = "\n".join(f"                        '{entry}'" for entry in entries)
    text = (
        "KPL/MK\n"
        "\\begindata\n"
        "      PATH_SYMBOLS    = ( 'KERNELS' )\n"
        f"      PATH_VALUES     = ( '{root.resolve().as_posix()}' )\n"
        "      KERNELS_TO_LOAD = (\n"
        f"{body}\n"
        "                       )\n"
        "\\begintext\n"
    )
    mk_path = root / name
    mk_path.parent.mkdir(parents=True, exist_ok=True)
    mk_path.write_text(text, encoding="utf-8")
    return mk_path


def fetch_dart_spice(
    root: str | Path,
    *,
    assets: Sequence[RemoteAsset] | None = None,
    opener: Opener = _default_opener,
    skip_existing: bool = True,
    on_progress: Callable[[int, int, RemoteAsset], None] | None = None,
    write_meta_kernel: bool = True,
    meta_kernel_name: str = "dart_local.tm",
) -> tuple[FetchReport, Path | None]:
    """First-time download of the minimal DART kernel set and a local meta-kernel.

    Returns the fetch report and the path to the written meta-kernel (or ``None``
    if nothing usable was obtained).
    """

    assets = list(assets) if assets is not None else dart_minimal_assets()
    report = fetch_assets(
        assets,
        root,
        opener=opener,
        skip_existing=skip_existing,
        on_progress=on_progress,
    )
    mk_path: Path | None = None
    if write_meta_kernel and (report.downloaded or report.skipped):
        mk_path = write_local_meta_kernel(
            root, assets, name=meta_kernel_name
        )
    return report, mk_path
