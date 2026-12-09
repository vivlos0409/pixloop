"""ComfyUI HTTP + WebSocket client for prompt submission, image upload, and download."""

from __future__ import annotations

import json
import logging
import mimetypes
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx
import websocket

from pixloop.config import ComfyUIConfig

logger = logging.getLogger(__name__)


class ComfyUIError(RuntimeError):
    """Raised when ComfyUI API communication or execution fails."""


@dataclass(frozen=True)
class ComfyImageRef:
    filename: str
    subfolder: str
    image_type: str
    node_id: str


@dataclass(frozen=True)
class GenerationOutput:
    prompt_id: str
    image_path: Path
    image_ref: ComfyImageRef
    elapsed_seconds: float


class ComfyUIClient:
    """Thin synchronous client for local ComfyUI HTTP + WebSocket API."""

    def __init__(
        self,
        config: ComfyUIConfig,
        client_id: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")
        self.client_id = client_id or uuid.uuid4().hex
        self._owns_http = http_client is None
        self._http = http_client or httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(30.0, read=max(30.0, config.timeout_seconds)),
        )

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> ComfyUIClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def ws_url(self) -> str:
        parsed = urlparse(self.base_url)
        scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{scheme}://{parsed.netloc}/ws?clientId={self.client_id}"

    def check_health(self) -> dict[str, Any]:
        """Verify ComfyUI server reachability via /system_stats."""
        try:
            resp = self._http.get("/system_stats", timeout=10.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            raise ComfyUIError(f"Cannot reach ComfyUI at {self.base_url}: {exc}") from exc

    def upload_image(
        self,
        image_path: Path,
        subfolder: str = "",
        image_type: str = "input",
        overwrite: bool = True,
    ) -> str:
        """Upload a local image to ComfyUI /upload/image and return its LoadImage name."""
        if not image_path.exists():
            raise FileNotFoundError(f"Image to upload not found: {image_path}")

        mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
        files = {"image": (image_path.name, image_path.read_bytes(), mime_type)}
        data = {
            "type": image_type,
            "overwrite": "true" if overwrite else "false",
        }
        if subfolder:
            data["subfolder"] = subfolder

        try:
            resp = self._http.post("/upload/image", files=files, data=data, timeout=60.0)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            raise ComfyUIError(f"Failed to upload image '{image_path}' to ComfyUI: {exc}") from exc

        name = payload.get("name")
        if not name:
            raise ComfyUIError(f"ComfyUI /upload/image response missing 'name': {payload}")

        returned_sub = payload.get("subfolder") or ""
        return f"{returned_sub}/{name}" if returned_sub else str(name)

    def queue_prompt(self, workflow: dict[str, Any]) -> str:
        """Submit an API-format workflow to /prompt and return prompt_id."""
        payload = {"prompt": workflow, "client_id": self.client_id}
        try:
            resp = self._http.post("/prompt", json=payload, timeout=30.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise ComfyUIError(f"Failed to submit workflow to ComfyUI: {exc}") from exc

        if "error" in data and data["error"]:
            raise ComfyUIError(f"ComfyUI rejected workflow: {data['error']}")
        if "node_errors" in data and data["node_errors"]:
            raise ComfyUIError(f"ComfyUI node validation errors: {data['node_errors']}")

        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise ComfyUIError(f"ComfyUI response missing prompt_id: {data}")
        return str(prompt_id)

    def get_history(self, prompt_id: str) -> dict[str, Any] | None:
        """Fetch /history/{prompt_id} entry if available."""
        resp = self._http.get(f"/history/{prompt_id}", timeout=20.0)
        resp.raise_for_status()
        data = resp.json()
        return data.get(prompt_id)

    def extract_image_refs(self, history_entry: dict[str, Any]) -> list[ComfyImageRef]:
        """Extract all output image references from a ComfyUI history entry."""
        outputs = history_entry.get("outputs", {})
        refs: list[ComfyImageRef] = []
        for node_id, node_output in outputs.items():
            if not isinstance(node_output, dict):
                continue
            for img in node_output.get("images", []):
                refs.append(
                    ComfyImageRef(
                        filename=str(img["filename"]),
                        subfolder=str(img.get("subfolder", "")),
                        image_type=str(img.get("type", "output")),
                        node_id=str(node_id),
                    )
                )
        refs.sort(key=lambda r: 0 if r.image_type == "output" else 1)
        return refs

    def download_image(self, image_ref: ComfyImageRef, dest_path: Path) -> Path:
        """Download a generated image from /view and save to dest_path."""
        params = {
            "filename": image_ref.filename,
            "subfolder": image_ref.subfolder,
            "type": image_ref.image_type,
        }
        try:
            resp = self._http.get("/view", params=params, timeout=60.0)
            resp.raise_for_status()
        except Exception as exc:
            raise ComfyUIError(
                f"Failed to download image '{image_ref.filename}' from ComfyUI: {exc}"
            ) from exc

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(resp.content)
        return dest_path

    def _poll_history_until_done(self, prompt_id: str, deadline: float) -> dict[str, Any]:
        while time.monotonic() < deadline:
            entry = self.get_history(prompt_id)
            if entry is not None:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyUIError(f"ComfyUI execution failed for {prompt_id}: {status}")
                if entry.get("outputs"):
                    return entry
            time.sleep(self.config.poll_interval_seconds)
        raise ComfyUIError(
            f"Timed out waiting for ComfyUI prompt {prompt_id} after {self.config.timeout_seconds}s."
        )

    def _wait_ws(
        self,
        ws: websocket.WebSocket,
        prompt_id: str,
        deadline: float,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> bool:
        """Listen on an open WebSocket until execution completes."""
        ws.settimeout(2.0)
        while time.monotonic() < deadline:
            try:
                raw_msg = ws.recv()
            except websocket.WebSocketTimeoutException:
                entry = self.get_history(prompt_id)
                if entry and entry.get("outputs"):
                    return True
                continue
            except websocket.WebSocketException as exc:
                logger.warning("ComfyUI WebSocket interrupted (%s); falling back to HTTP polling.", exc)
                return False

            if isinstance(raw_msg, bytes):
                continue

            try:
                msg = json.loads(raw_msg)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")
            data = msg.get("data", {})

            if msg_type == "progress":
                if data.get("prompt_id") in (None, prompt_id):
                    val = int(data.get("value", 0))
                    max_val = int(data.get("max", 0))
                    if on_progress and max_val > 0:
                        on_progress(val, max_val)
            elif msg_type == "executing":
                if data.get("prompt_id") == prompt_id and data.get("node") is None:
                    return True
            elif msg_type == "execution_error":
                if data.get("prompt_id") == prompt_id:
                    node_type = data.get("node_type", "unknown")
                    exc_msg = data.get("exception_message", "execution error")
                    raise ComfyUIError(
                        f"ComfyUI execution error in node {data.get('node_id')} ({node_type}): {exc_msg}"
                    )
            elif msg_type == "execution_interrupted":
                if data.get("prompt_id") == prompt_id:
                    raise ComfyUIError(f"ComfyUI execution interrupted for prompt {prompt_id}.")

        raise ComfyUIError(
            f"Timed out waiting for ComfyUI prompt {prompt_id} after {self.config.timeout_seconds}s."
        )

    def generate(
        self,
        workflow: dict[str, Any],
        dest_path: Path,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> GenerationOutput:
        """Submit workflow, wait for completion via WS (with HTTP poll fallback), and save image."""
        start = time.monotonic()
        deadline = start + self.config.timeout_seconds

        ws: websocket.WebSocket | None = None
        try:
            ws = websocket.create_connection(self.ws_url, timeout=10.0)
        except Exception as exc:
            logger.warning("Could not open ComfyUI WebSocket (%s); using HTTP polling.", exc)

        try:
            prompt_id = self.queue_prompt(workflow)
            logger.info("Submitted ComfyUI prompt_id=%s", prompt_id)

            if ws is not None:
                self._wait_ws(ws, prompt_id, deadline, on_progress=on_progress)

            history_entry = self._poll_history_until_done(prompt_id, deadline)
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

        image_refs = self.extract_image_refs(history_entry)
        if not image_refs:
            raise ComfyUIError(f"Prompt {prompt_id} completed but produced no output images.")

        chosen_ref = image_refs[0]
        saved_path = self.download_image(chosen_ref, dest_path)
        elapsed = time.monotonic() - start
        logger.info("Downloaded ComfyUI image to %s (%.2fs)", saved_path, elapsed)

        return GenerationOutput(
            prompt_id=prompt_id,
            image_path=saved_path,
            image_ref=chosen_ref,
            elapsed_seconds=elapsed,
        )
