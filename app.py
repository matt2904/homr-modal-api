import base64
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

MAX_BODY_BYTES = 20 * 1024 * 1024
MAX_PAGES = 8
RENDER_DPI = 300
MAX_IMAGE_LONG_EDGE = 3600

app = modal.App("homr-modal-api")


def _predownload_homr_models() -> None:
    import numpy as np
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="homr-warmup-") as tmpdir:
        blank = Path(tmpdir) / "warmup.png"
        Image.fromarray(np.full((400, 800, 3), 255, dtype=np.uint8)).save(blank)
        subprocess.run(["homr", str(blank)], cwd=tmpdir, capture_output=True, timeout=300)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1")
    .pip_install(
        "fastapi[standard]",
        "homr==1.0.0",
        "pymupdf",
        "pillow",
        "numpy",
        "opencv-python-headless",
    )
    .run_function(_predownload_homr_models, timeout=600)
)


def _normalize_image_bytes(raw_bytes: bytes) -> bytes:
    import io
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            if w < 64 or h < 64:
                raise ValueError("invalid_sheet_music")
            long_edge = max(w, h)
            if long_edge > MAX_IMAGE_LONG_EDGE:
                scale = MAX_IMAGE_LONG_EDGE / float(long_edge)
                img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("invalid_sheet_music") from exc


def _extract_page_pngs(body: bytes, content_type: str) -> list[bytes]:
    ct = (content_type or "").split(";")[0].strip().lower()

    if ct == "application/pdf" or body[:5] == b"%PDF-":
        import pymupdf

        try:
            doc = pymupdf.open(stream=body, filetype="pdf")
        except Exception as exc:
            raise ValueError("invalid_sheet_music") from exc
        try:
            if doc.page_count == 0:
                raise ValueError("invalid_sheet_music")
            if doc.page_count > MAX_PAGES:
                raise ValueError("too_many_pages")
            pages: list[bytes] = []
            for i in range(doc.page_count):
                pix = doc[i].get_pixmap(dpi=RENDER_DPI)
                pages.append(pix.tobytes("png"))
            return pages
        finally:
            doc.close()

    if ct == "application/json":
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception as exc:
            raise ValueError("invalid_sheet_music") from exc
        raw_pages = payload.get("pages")
        if not isinstance(raw_pages, list) or len(raw_pages) == 0:
            raise ValueError("invalid_sheet_music")
        if len(raw_pages) > MAX_PAGES:
            raise ValueError("too_many_pages")
        out: list[bytes] = []
        for entry in raw_pages:
            if not isinstance(entry, str) or not entry:
                raise ValueError("invalid_sheet_music")
            try:
                img_bytes = base64.b64decode(entry, validate=True)
            except Exception as exc:
                raise ValueError("invalid_sheet_music") from exc
            out.append(_normalize_image_bytes(img_bytes))
        return out

    if ct.startswith("image/") or ct == "application/octet-stream":
        return [_normalize_image_bytes(body)]

    raise ValueError("invalid_sheet_music")


def _run_homr_on_png(png_bytes: bytes) -> str:
    ram_root = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
    with tempfile.TemporaryDirectory(prefix="homr-ram-", dir=ram_root) as tmpdir:
        tmp = Path(tmpdir)
        in_path = tmp / "page.png"
        in_path.write_bytes(png_bytes)
        proc = subprocess.run(
            ["homr", str(in_path)],
            cwd=str(tmp),
            capture_output=True,
            text=True,
            timeout=150,
        )
        xml_path = in_path.with_suffix(".musicxml")
        if proc.returncode != 0 or not xml_path.exists():
            raise ValueError("no_notes")
        return xml_path.read_text(encoding="utf-8", errors="replace")


@app.cls(
    image=image,
    cpu=4.0,
    memory=8192,
    min_containers=0,
    max_containers=8,
    scaledown_window=30,
    timeout=180,
)
class OmrPageWorker:
    @modal.method()
    def recognize_page(self, png_bytes: bytes) -> str:
        return _run_homr_on_png(png_bytes)


@app.cls(
    image=image,
    cpu=4.0,
    memory=8192,
    min_containers=0,
    max_containers=8,
    scaledown_window=30,
    timeout=180,
)
class OmrService:
    @modal.asgi_app(requires_proxy_auth=True)
    def web(self) -> Any:
        from fastapi import FastAPI, Request
        from fastapi.responses import JSONResponse

        api = FastAPI(docs_url=None, redoc_url=None)
        no_store = {"Cache-Control": "private, no-store"}

        @api.post("/warmup")
        async def warmup() -> JSONResponse:
            return JSONResponse({"status": "ok"}, headers=no_store)

        @api.post("/omr")
        async def recognize(request: Request) -> JSONResponse:
            t0 = time.monotonic()
            body = await request.body()
            if not body:
                return JSONResponse({"error": {"code": "invalid_sheet_music"}}, status_code=400, headers=no_store)
            if len(body) > MAX_BODY_BYTES:
                return JSONResponse({"error": {"code": "too_large"}}, status_code=413, headers=no_store)

            content_type = request.headers.get("content-type", "")
            try:
                page_pngs = _extract_page_pngs(body, content_type)
            except ValueError as err:
                code = str(err)
                status = 422 if code == "too_many_pages" else 400
                return JSONResponse({"error": {"code": code}}, status_code=status, headers=no_store)

            try:
                if len(page_pngs) == 1:
                    xml_pages = [_run_homr_on_png(page_pngs[0])]
                else:
                    worker = OmrPageWorker()
                    xml_pages = list(worker.recognize_page.map(page_pngs))
            except ValueError as err:
                code = str(err)
                status = 422 if code in ("no_notes", "too_many_pages") else 400
                return JSONResponse({"error": {"code": code}}, status_code=status, headers=no_store)

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            return JSONResponse(
                {"pages": xml_pages},
                status_code=200,
                headers={
                    **no_store,
                    "X-OMR-Pages": str(len(page_pngs)),
                    "X-OMR-Elapsed-Ms": str(elapsed_ms),
                },
            )

        return api
