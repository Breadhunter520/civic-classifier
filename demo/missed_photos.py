"""
Saves a photo where YOLO found no vehicle, but only after the visitor pressed the "Send this photo" button.

The photo goes to a PRIVATE Hugging Face dataset, because Render's free server loses its files at every restart.
Needs one secret on the server: PHOTO_TOKEN (a Hugging Face key that can write to that one dataset only).
No PHOTO_TOKEN = the button never appears and nothing can be saved.

What is saved: the same pixels YOLO looked at, as PNG, so the miss can be repeated exactly on the laptop.
Not saved: the photo's hidden details (location, phone, date taken) and its file name.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
from collections import deque
from datetime import datetime, timedelta, timezone

from PIL import Image

PHOTO_REPO = os.environ.get("PHOTO_REPO", "Breadhunter/civic-missed-photos")   # private Hugging Face dataset
MAX_PER_DAY = 50         # nobody can fill the storage
WAIT_SECONDS = 120       # Hugging Face has no time limit of its own, so a stuck upload is given up after this
MALAYSIA = timezone(timedelta(hours=8))

_missed = deque(maxlen=200)      # fingerprints (not photos) of the last photos where no vehicle was found
_day, _saved_today = None, 0


def is_on():
    return bool(os.environ.get("PHOTO_TOKEN"))


def fingerprint(data):
    """A short code calculated from the file. The same file always gives the same code,
    but the photo can't be rebuilt from it."""
    return hashlib.sha256(data).hexdigest()


def remember(data):
    """Called when YOLO found nothing: from now on this photo, and no other file, may be sent."""
    _missed.append(fingerprint(data))


def was_missed(data):
    return fingerprint(data) in _missed


def write_png(data, img):
    """Copy only the pixels into a new, empty picture (location, phone model, date and comments stay behind)
    and write it to a temporary PNG file. Returns the file's path."""
    clean = Image.new("RGB", img.size)
    clean.paste(img)
    path = os.path.join(tempfile.gettempdir(), fingerprint(data)[:16] + ".png")
    clean.save(path, "PNG", compress_level=1)      # 1 = fastest; PNG is always lossless
    return path


def _log(text):
    print("Missed photo NOT saved:", text, flush=True)        # only in Render's log


def upload(data, path):
    """Send the PNG file to the private dataset. True = saved. False = not saved, the reason is in Render's log."""
    global _day, _saved_today
    now, code = datetime.now(MALAYSIA), fingerprint(data)
    if now.date() != _day:
        _day, _saved_today = now.date(), 0
    if _saved_today >= MAX_PER_DAY:
        _log(f"already {MAX_PER_DAY} photos today")
        return False
    name = f"no_vehicle_found/{now:%Y-%m-%d_%H-%M-%S}_{code[:8]}.png"
    try:      # a second, short program does the upload: when it ends, its memory is free again (the free server has only 512 MB)
        done = subprocess.run([sys.executable, os.path.abspath(__file__), path, name], timeout=WAIT_SECONDS,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except subprocess.TimeoutExpired:
        _log(f"no answer from Hugging Face after {WAIT_SECONDS} seconds")
        return False
    if done.returncode != 0:                        # wrong key, no internet, storage full, ...
        _log(done.stdout.strip()[-300:])
        return False
    _saved_today += 1
    if code in _missed:
        _missed.remove(code)                        # a second press can't save it twice
    return True


if __name__ == "__main__":                          # the second program:  python missed_photos.py <png file> <name in the dataset>
    from huggingface_hub import HfApi
    key = os.environ["PHOTO_TOKEN"]
    api = HfApi(token=True if key == "laptop" else key)      # "laptop" = the login saved on this computer, only for testing at home
    if not api.dataset_info(PHOTO_REPO, timeout=20).private:
        sys.exit(f"{PHOTO_REPO} is PUBLIC. Set it to private; photos are not saved until then.")
    api.upload_file(path_or_fileobj=sys.argv[1], path_in_repo=sys.argv[2], repo_id=PHOTO_REPO, repo_type="dataset",
                    commit_message="Photo where no vehicle was found")
