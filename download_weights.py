"""Download the lip-reading model weights (955 MB) listed in README.md into weights/."""
import hashlib
import os
import sys

import gdown

FILE_ID = "1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_"
MD5_PREFIX = "49f77"  # from the "Model zoo" table in README.md
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "vsr_trlrs2lrs3vox2avsp_base.pth")


def md5_ok(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest().startswith(MD5_PREFIX)


def main():
    if os.path.isfile(DEST):
        if md5_ok(DEST):
            print(f"Already downloaded: {DEST}")
            return
        sys.exit(f"Error: {DEST} is damaged or a different file. Delete it and run this again.")

    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    part = DEST + ".download"
    try:
        result = gdown.download(id=FILE_ID, output=part)
    except Exception as e:
        sys.exit(f"Error: download failed: {e}")
    if not result or not md5_ok(part):
        if os.path.exists(part):
            os.remove(part)
        sys.exit("Error: the download is incomplete or damaged. Try again, or use the link in README.md.")
    os.replace(part, DEST)
    print(f"Saved to: {DEST}")


if __name__ == "__main__":
    main()
