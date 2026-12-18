"""Download the lip-reading model weights (955 MB) into weights/.

Tries the authors' Google Drive link from README.md first. Google often blocks it for a day
when many people download it, so a copy on Hugging Face is used as a backup. Both must
match the same SHA-256 fingerprint, so a damaged or different file is never installed.
"""
import hashlib
import os
import sys

import gdown
import requests
from tqdm import tqdm

NAME = "vsr_trlrs2lrs3vox2avsp_base.pth"
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", NAME)
DRIVE_ID = "1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_"
# Not the authors' account. The link is pinned to one version of the file, and its MD5
# (49f770f2c0d8b8d769347ee47ed1648f) starts with the 49f77 listed in README.md.
BACKUP_URL = ("https://huggingface.co/PLB/vsr_trlrs2lrs3vox2avsp_base/resolve/"
              "0f7944cb1040470642a3401b58aac4e4f68e0bda/" + NAME)
SHA256 = "fbf7cd70ff1c0e694b3030fb779dbb4570f04e4b841d62f9296c229e94878ddb"


def is_valid(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == SHA256


def from_google_drive(path):
    gdown.download(id=DRIVE_ID, output=path)


def from_hugging_face(path):
    with requests.get(BACKUP_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(path, "wb") as f, tqdm(total=int(r.headers.get("Content-Length", 0)), unit="B",
                                         unit_scale=True) as bar:
            for block in r.iter_content(1024 * 1024):
                f.write(block)
                bar.update(len(block))


def main():
    if os.path.isfile(DEST):
        if is_valid(DEST):
            print(f"Already downloaded: {DEST}")
            return
        sys.exit(f"Error: {DEST} is damaged or a different file. Delete it and run this again.")

    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    part = DEST + ".download"
    for source, download in (("Google Drive", from_google_drive), ("Hugging Face", from_hugging_face)):
        print(f"Downloading from {source}...", flush=True)
        try:
            download(part)
            if os.path.isfile(part) and is_valid(part):
                os.replace(part, DEST)
                print(f"Saved to: {DEST}")
                return
            print(f"The file from {source} is incomplete or damaged.", file=sys.stderr)
        except Exception as e:  # any failure means: try the next source
            print(f"{source} did not work: {str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__}",
                  file=sys.stderr)
        if os.path.isfile(part):
            os.remove(part)
    sys.exit("Error: the model could not be downloaded. Check your internet connection and try again.")


if __name__ == "__main__":
    main()
