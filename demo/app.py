"""
Civic checker web server (FastAPI).

    GET  /                    -> the drag-and-drop page (index.html)
    POST /predict             -> photo in, a ticket number out; the photo is then checked beside the website
    GET  /progress/<ticket>   -> how far that photo is (the page asks this every 1.5 seconds), and at the end the answer:
                                 every vehicle's box + Civic score (and the whole-photo score)
    GET  /dinov3-licence      -> Meta's licence for DINOv3
    GET  /health              -> "ok" (the host checks this to know the server is alive)

Run on the laptop:   MODEL_DIR=onnx uvicorn app:app --port 8000
On Render:           models are downloaded from the private Hugging Face page with the HF_TOKEN secret.
Photos are processed in memory and never saved.
"""
import ctypes
import io
import os
import secrets
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

try:      # Render (Linux): memory that is free again goes straight back to the computer, instead of being kept for later. Without this a 12 megapixel photo needed 620 MB
    _libc = ctypes.CDLL("libc.so.6")
    _libc.mallopt(-3, 131072)                                # every piece over 128 KB goes back as soon as it is free
    _libc.mallopt(-8, 1)                                     # one memory pool for the whole program, not one per thread
except (OSError, AttributeError):
    pass                                                     # Windows: not needed

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from PIL import Image, ImageOps

import pipeline as P

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BYTES = 15 * 1024 * 1024
MAX_PHOTOS = 4                                               # being checked or waiting at the same time: more could fill the free server's memory
KEEP_SECONDS = 600                                           # an answer is forgotten after 10 minutes
app = FastAPI(title="Civic checker")
_worker = ThreadPoolExecutor(max_workers=1)                  # one photo at a time: the free server has very little memory and CPU
_jobs = {}                                                   # ticket number -> how far the photo is, and its answer


@app.get("/")
def page():
    return FileResponse(os.path.join(HERE, "index.html"))


@app.get("/health")
def health():
    return PlainTextResponse("ok")


@app.get("/dinov3-licence")
def licence():
    return FileResponse(os.path.join(HERE, "DINOV3_LICENSE.md"), media_type="text/plain; charset=utf-8")


def check(job, data):
    """Everything for one photo. Runs beside the website, so the page can ask how far it is, and /health can answer
    (Render restarts a website that is silent for 60 seconds)."""
    try:
        job["step"] = "detecting"
        try:
            img = Image.open(io.BytesIO(data))
            img.draft("RGB", (3000, 3000))                  # a very big JPEG (48 megapixel or more) is opened at half its size, to save memory
            img.load()
            ImageOps.exif_transpose(img, in_place=True)     # respect phone rotation
            if img.mode != "RGB":
                img = img.convert("RGB")
        except Exception:
            job["error"] = "That file is not a photo I can read."
            return
        box = [img]
        del img                                             # hand the photo over: nothing here holds on to it
        (width, height), cars, whole = P.check_photo(box.pop(), lambda car, cars: job.update(step="checking", car=car, cars=cars))
        job["answer"] = {
            "width": width, "height": height,
            "cars": [{"box": [round(v, 1) for v in c["box"]], "yolo": c["yolo"], "yolo_conf": round(c["yolo_conf"], 3),
                      "civic": round(c["civic"], 4)} for c in cars],
            "whole_photo_civic": None if whole is None else round(whole, 4),
            "seconds": round(time.time() - job["start"], 2),
        }
    except Exception:
        traceback.print_exc()                               # visible in Render's logs
        job["error"] = "Something went wrong with this photo. Please try again."
    finally:
        job["end"] = time.time()


@app.post("/predict")
async def predict(photo: UploadFile = File(...)):
    data = await photo.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Photo too large (max 15 MB).")
    now = time.time()
    for old in [t for t, j in _jobs.items() if now - j.get("end", now) > KEEP_SECONDS]:
        del _jobs[old]
    if sum("end" not in j for j in _jobs.values()) >= MAX_PHOTOS:
        raise HTTPException(503, "Many photos are being checked right now. Please try again in a minute.")
    ticket = secrets.token_urlsafe(9)
    _jobs[ticket] = {"step": "waiting", "start": now}
    _worker.submit(check, _jobs[ticket], data)
    return {"ticket": ticket}


@app.get("/progress/{ticket}")
async def progress(ticket: str):
    job = _jobs.get(ticket)
    if job is None:
        raise HTTPException(404, "The server was restarted. Please drop the photo again.")
    return {k: job[k] for k in ("step", "car", "cars", "answer", "error") if k in job}
