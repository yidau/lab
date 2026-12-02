"""Download and verify the public weights used by the offline AudioTrust lab."""

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


VOSK_MODELS = "https://alphacephei.com/vosk/models/"


@dataclass(frozen=True)
class Asset:
    name: str
    url: str
    sha256: str
    archive_member: str = ""
    marker: str = ""


ASSETS = (
    Asset(
        "vosk-model-small-en-us-0.15",
        VOSK_MODELS + "vosk-model-small-en-us-0.15.zip",
        "30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498",
        "vosk-model-small-en-us-0.15", "am/final.mdl",
    ),
    Asset(
        "vosk-model-spk-0.4",
        VOSK_MODELS + "vosk-model-spk-0.4.zip",
        "a74d8f51144484813e16af689bb0f916b7a111e2347f467c4933c1166097b5a7",
        "vosk-model-spk-0.4", "final.ext.raw",
    ),
    Asset(
        "yamnet.tflite",
        "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite",
        "4d8b4a53282dc83ef04e3e7dbc4fbc98082e34e44ed798e16c3a0cdd4c584faf",
    ),
    Asset(
        "pre_trained_DF_LFCC-GMM.mat",
        "https://www.asvspoof.org/asvspoof2021/pre_trained_DF_LFCC-GMM.zip",
        "31bd26044b4081bcab345705a5ff59884f745940348107e904270eb7ef2b0737",
        "pre_trained_DF_LFCC-GMM.mat",
    ),
)


def _download(asset, destination):
    digest = hashlib.sha256()
    request = Request(asset.url, headers={"User-Agent": "AudioTrust-local-lab/1.0"})
    with urlopen(request, timeout=45) as response, destination.open("wb") as output:
        if not response.geturl().startswith("https://"):
            raise ValueError("Unexpected download protocol")
        while block := response.read(1024 * 1024):
            digest.update(block)
            output.write(block)
    if digest.hexdigest() != asset.sha256:
        raise ValueError("Downloaded file failed SHA-256 verification")


def _extract(archive, member, directory):
    root = PurePosixPath(member)
    with ZipFile(archive) as contents:
        selected = []
        for entry in contents.infolist():
            name = PurePosixPath(entry.filename)
            if name.parts[:len(root.parts)] != root.parts:
                continue
            if (name.is_absolute() or ".." in name.parts or "\\" in entry.filename
                    or ":" in entry.filename or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("Unsafe filename in model archive")
            selected.append(entry)
        if not selected:
            raise ValueError("Expected model is absent from the archive")
        contents.extractall(directory, selected)
    return directory / member


def _ready(path, asset):
    if asset.marker:
        return (path / asset.marker).is_file()
    if not path.is_file():
        return False
    if asset.archive_member:
        with path.open("rb") as source:
            return path.stat().st_size > 100_000 and source.read(19) == b"MATLAB 5.0 MAT-file"
    return hashlib.sha256(path.read_bytes()).hexdigest() == asset.sha256


def install_asset(root, asset):
    destination = root / asset.name
    if _ready(destination, asset):
        print(f"Ready: {asset.name}", flush=True)
        return
    if destination.exists():
        raise ValueError(f"Existing model is incomplete: {destination}")
    with tempfile.TemporaryDirectory(prefix=".download-", dir=root) as scratch:
        stage = Path(scratch)
        download = stage / "asset.download"
        for attempt in range(2):
            try:
                _download(asset, download)
                break
            except (URLError, TimeoutError):
                if attempt == 1:
                    raise
        extracted = _extract(download, asset.archive_member, stage) if asset.archive_member else download
        if not _ready(extracted, asset):
            raise ValueError("Downloaded model is incomplete")
        shutil.move(extracted, destination)
    print(f"Installed: {asset.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", default="models", type=Path)
    args = parser.parse_args()
    args.models_dir.mkdir(parents=True, exist_ok=True)
    failed = False
    for asset in ASSETS:
        try:
            install_asset(args.models_dir, asset)
        except (BadZipFile, OSError, URLError, ValueError) as exc:
            failed = True
            print(f"Unavailable: {asset.name} ({exc})", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

