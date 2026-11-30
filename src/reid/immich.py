"""The Immich client: one module wrapping the Immich API.

Used by the pipeline (read-scoped key) and, in later tickets, by write-back.
Auth goes through `x-api-key` headers with a fine-grained, read-scoped key.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

import httpx
import numpy as np

from .head_detector import (
    HeadDetector,
    HeadDetectorConfig,
    HeadDetectorError,
    map_crop_box_to_full_image,
)

_log = logging.getLogger("reid.immich")


def isoformat_z(dt: datetime) -> str:
    """Format a datetime as ISO 8601 with a 'Z' suffix when UTC.

    Immich uses ISO 8601 with 'Z' suffix for UTC (e.g., 2026-11-10T17:00:00.000Z).
    Python's isoformat() uses +00:00 for UTC, which differs in string comparison,
    so UTC instants are rendered with millisecond precision and a Z suffix;
    non-UTC values keep their standard isoformat rendering.
    """
    if dt.tzinfo is not None and dt.tzinfo.utcoffset(dt) == timedelta(0):
        return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return dt.isoformat()


class ImmichError(Exception):
    """An Immich API request failed."""

    def __init__(self, status: int, message: str) -> None:
        self.status = status
        self.message = message
        super().__init__(f"Immich API returned {status}: {message}")


@dataclass(frozen=True)
class Asset:
    """The asset fields the pipeline needs from the checkpointed feed."""

    id: str
    created_at: datetime
    captured_at: datetime  # capture time: EXIF when present, else upload time
    original_file_name: str


@dataclass(frozen=True)
class Face:
    """One Immich face detection on an asset, with its person label if any.

    `person_id` is set only when Immich assigned a person (the appearance
    is then already labeled); `person_name` is the person's name and is
    the anchor material when non-empty. Unassigned detections have both
    as None.
    """

    asset_id: str
    left: float
    top: float
    right: float
    bottom: float
    person_id: str | None
    person_name: str | None


@dataclass(frozen=True)
class Person:
    """One Immich person (for autocomplete in the confirmation UI)."""

    id: str
    name: str


@dataclass(frozen=True)
class CreatedPerson:
    """A person created via POST /people."""

    id: str
    name: str


@dataclass(frozen=True)
class CreatedFace:
    """A face created via POST /faces."""

    id: str
    asset_id: str
    person_id: str


@dataclass(frozen=True)
class Tag:
    """One Immich tag."""

    id: str
    name: str


# Prefix for tags this tool writes, so they never clash with the user's own
# tags: a person named "Jones" is tagged "person:Jones".
PERSON_TAG_PREFIX = "person:"


class ImmichClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        page_size: int,
        timeout: float,
        head_detector_cfg: HeadDetectorConfig | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._page_size = page_size
        self._timeout = timeout
        self._headers = {"x-api-key": api_key, "accept": "application/json"}
        self._head_detector: HeadDetector | None = None
        if head_detector_cfg is not None:
            self._head_detector = HeadDetector(head_detector_cfg)
        # asset_id -> (original_width, original_height) and (asset_id, source)
        # -> (source_width, source_height); cached per client.
        self._orig_dims_cache: dict[str, tuple[int, int]] = {}
        self._src_dims_cache: dict[tuple[str, str], tuple[int, int]] = {}

    def fetch_new_assets(self, created_after: str | None = None) -> list[Asset]:
        """Fetch photo assets created strictly after the given checkpoint.

        Reads every page before returning, so a failure mid-feed surfaces as
        an exception and the caller keeps its previous checkpoint.
        """
        assets: list[Asset] = []
        page = 1
        while True:
            body = self._search_page(created_after, page)
            payload = body["assets"]
            for item in payload["items"]:
                assets.append(
                    Asset(
                        id=item["id"],
                        created_at=datetime.fromisoformat(item["createdAt"]),
                        captured_at=_capture_time(item),
                        original_file_name=item.get("originalFileName") or "",
                    )
                )
            next_page = payload.get("nextPage")
            if next_page is None:
                return assets
            page = int(next_page)

    def fetch_pixels(self, asset_id: str, source: str = "preview") -> bytes:
        """Fetch one asset's pixels (JPEG bytes) from Immich.

        The default source is Immich's preview thumbnail (~1440px), which
        the pipeline detects on and crops from; "original" is the fallback
        knob. Boxes in this space must be scaled via to_original_space() before
        they are compared with Immich face boxes or sent to POST /faces.
        """
        path = f"/api/assets/{asset_id}/thumbnail?size=preview"
        if source == "original":
            path = f"/api/assets/{asset_id}/original"
        response = httpx.get(
            f"{self._base_url}{path}",
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code >= 400:
            raise ImmichError(response.status_code, _error_message(response))
        return response.content

    def fetch_asset_name(self, asset_id: str) -> str | None:
        """The asset's original file name, for human-readable review UIs."""
        response = httpx.get(
            f"{self._base_url}/api/assets/{asset_id}",
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code >= 400:
            raise ImmichError(response.status_code, _error_message(response))
        name = _parse_json(response).get("originalFileName")
        return name if isinstance(name, str) and name else None

    def fetch_asset_dims(self, asset_id: str) -> tuple[int, int]:
        """Original image dimensions (exifInfo.imageWidth/Height).

        Immich face boxes — both what GET /faces returns and what POST /faces
        expects — are in ORIGINAL-image pixel space, which can be much larger
        than the preview thumbnail our detections ran on. When exifInfo has
        no dimensions (some formats omit them), fall back to decoding the
        original file itself; the result is cached per client.
        """
        if asset_id in self._orig_dims_cache:
            return self._orig_dims_cache[asset_id]
        response = httpx.get(
            f"{self._base_url}/api/assets/{asset_id}",
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code >= 400:
            raise ImmichError(response.status_code, _error_message(response))
        exif = _parse_json(response).get("exifInfo") or {}
        width, height = exif.get("imageWidth"), exif.get("imageHeight")
        if isinstance(width, (int, float)) and isinstance(height, (int, float)):
            dims = (max(1, int(width)), max(1, int(height)))
        else:
            # No EXIF dims: measure the original file directly (write path
            # only, so the extra download is fine).
            _log.debug("asset %s: no exifInfo dims, decoding original", asset_id)
            image = self._decode_pixels(self.fetch_pixels(asset_id, source="original"))
            img_h, img_w = image.shape[:2]
            dims = (max(1, int(img_w)), max(1, int(img_h)))
        self._orig_dims_cache[asset_id] = dims
        return dims

    def _source_dims(self, asset_id: str, source: str) -> tuple[int, int]:
        """Dimensions of the pixel source (preview/original) we detect on."""
        key = (asset_id, source)
        if key in self._src_dims_cache:
            return self._src_dims_cache[key]
        image = self._decode_pixels(self.fetch_pixels(asset_id, source=source))
        height, width = image.shape[:2]
        dims = (max(1, int(width)), max(1, int(height)))
        self._src_dims_cache[key] = dims
        return dims

    def to_original_space(
        self, asset_id: str, box: tuple[float, float, float, float], source: str
    ) -> tuple[float, float, float, float]:
        """Scale a box from pixel-source space to original-image space, clamped
        to the original bounds. Both axes share the scale only when the source
        keeps the aspect ratio (Immich thumbnails do)."""
        orig_w, orig_h = self.fetch_asset_dims(asset_id)
        src_w, src_h = self._source_dims(asset_id, source)
        sx, sy = orig_w / src_w, orig_h / src_h
        left, top, right, bottom = box
        left, right = left * sx, right * sx
        top, bottom = top * sy, bottom * sy
        left = max(0.0, min(float(orig_w), float(left)))
        right = max(0.0, min(float(orig_w), float(right)))
        top = max(0.0, min(float(orig_h), float(top)))
        bottom = max(0.0, min(float(orig_h), float(bottom)))
        return (float(left), float(top), float(right), float(bottom))

    def fetch_faces(self, asset_id: str) -> list[Face]:
        """Fetch every face detection on one asset, assigned or not.

        `GET /faces?id=<assetId>` returns all detections including
        unassigned ones (person null) — the anchoring material.
        """
        response = httpx.get(
            f"{self._base_url}/api/faces",
            params={"id": asset_id},
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code >= 400:
            raise ImmichError(response.status_code, _error_message(response))
        body: Any = _parse_json(response)
        faces: list[Face] = []
        for item in body:
            person = item.get("person")
            person_id: str | None = None
            person_name: str | None = None
            if isinstance(person, dict):
                raw_id = person.get("id")
                if isinstance(raw_id, str) and raw_id:
                    person_id = raw_id
                raw_name = person.get("name")
                if isinstance(raw_name, str) and raw_name.strip():
                    person_name = raw_name.strip()
            faces.append(
                Face(
                    asset_id=asset_id,
                    left=float(item["boundingBoxX1"]),
                    top=float(item["boundingBoxY1"]),
                    right=float(item["boundingBoxX2"]),
                    bottom=float(item["boundingBoxY2"]),
                    person_id=person_id,
                    person_name=person_name,
                )
            )
        return faces

    def fetch_people(self) -> list[Person]:
        """Fetch all people from Immich for the name autocomplete.

        Uses `GET /api/people` with pagination (size=1000) to retrieve all people.
        """
        people: list[Person] = []
        page = 1
        while True:
            response = httpx.get(
                f"{self._base_url}/api/people",
                params={"page": page, "size": 1000},
                headers=self._headers,
                timeout=self._timeout,
            )
            if response.status_code >= 400:
                raise ImmichError(response.status_code, _error_message(response))
            body: dict[str, Any] = _parse_json(response)
            for item in body.get("people", []):
                person_id = item.get("id")
                person_name = item.get("name")
                if (
                    isinstance(person_id, str)
                    and person_id
                    and isinstance(person_name, str)
                    and person_name.strip()
                ):
                    people.append(Person(id=person_id, name=person_name.strip()))
            if not body.get("hasNextPage", False):
                break
            page += 1
        return people

    def find_person_by_name(self, name: str) -> Person | None:
        """Find an existing Immich person by exact name match (case-insensitive)."""
        people = self.fetch_people()
        name_lower = name.strip().lower()
        for person in people:
            if person.name.lower() == name_lower:
                return person
        return None

    def create_person(self, name: str) -> CreatedPerson:
        """Create a new person in Immich via POST /people."""
        response = httpx.post(
            f"{self._base_url}/api/people",
            json={"name": name.strip()},
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code >= 400:
            raise ImmichError(response.status_code, _error_message(response))
        if not response.text.strip():
            # 2xx with an empty body: person created, no payload — the write
            # ledger only needs a stable id, so synthesize one.
            _log.warning("POST /people returned an empty body for %s", name)
            return CreatedPerson(id=f"local-person-{name.strip()}", name=name.strip())
        body: dict[str, Any] = _parse_json(response)
        person_id = body.get("id")
        person_name = body.get("name")
        if (
            not isinstance(person_id, str)
            or not person_id
            or not isinstance(person_name, str)
            or not person_name.strip()
        ):
            raise ImmichError(response.status_code, "invalid person creation response")
        return CreatedPerson(id=person_id, name=person_name.strip())

    def create_face(
        self,
        asset_id: str,
        person_id: str,
        box: tuple[float, float, float, float],
    ) -> CreatedFace:
        """Create a face entry via POST /faces.

        `box` is in ORIGINAL-image pixel space (the same space GET /faces
        reports). Immich's AssetFaceCreateDto requires integer x/y/width/
        height plus imageWidth/imageHeight, and validates the box against
        those dimensions — floats or the old boundingBoxX1..Y2 field names
        get a 400 "Validation failed".
        """
        orig_w, orig_h = self.fetch_asset_dims(asset_id)
        left, top, right, bottom = box
        x = max(0, min(orig_w, int(left)))
        y = max(0, min(orig_h, int(top)))
        width = max(1, min(orig_w - x, round(right - left)))
        height = max(1, min(orig_h - y, round(bottom - top)))
        response = httpx.post(
            f"{self._base_url}/api/faces",
            json={
                "assetId": asset_id,
                "personId": person_id,
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "imageWidth": orig_w,
                "imageHeight": orig_h,
            },
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code >= 400:
            raise ImmichError(response.status_code, _error_message(response))
        if not response.text.strip():
            # 2xx with an empty body: the face was created, no payload. The
            # ledger only needs asset+person, so synthesize a local id.
            _log.warning("asset %s: POST /faces returned an empty body", asset_id)
            return CreatedFace(
                id=f"local-{asset_id}-{person_id}",
                asset_id=asset_id,
                person_id=person_id,
            )
        body: dict[str, Any] = _parse_json(response)
        face_id = body.get("id")
        if not isinstance(face_id, str) or not face_id:
            raise ImmichError(response.status_code, "invalid face creation response")
        return CreatedFace(id=face_id, asset_id=asset_id, person_id=person_id)

    def upsert_tag(self, name: str) -> Tag:
        """Create a tag by name if missing (PUT /tags upsert) and return it."""
        response = httpx.put(
            f"{self._base_url}/api/tags",
            json={"tags": [name.strip()]},
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code >= 400:
            raise ImmichError(response.status_code, _error_message(response))
        if not response.text.strip():
            raise ImmichError(response.status_code, "tag upsert returned an empty body")
        body = _parse_json(response)
        tags = body if isinstance(body, list) else body.get("tags", [])
        for t in tags:
            if isinstance(t, dict) and t.get("name") == name.strip():
                tag_id = t.get("id")
                if isinstance(tag_id, str) and tag_id:
                    return Tag(id=tag_id, name=name.strip())
        raise ImmichError(response.status_code, "tag upsert returned no matching tag")

    def tag_assets(self, asset_ids: list[str], tag_ids: list[str]) -> int:
        """Assign tags to assets (PUT /tags/assets). Returns the tagged count."""
        if not asset_ids or not tag_ids:
            return 0
        response = httpx.put(
            f"{self._base_url}/api/tags/assets",
            json={"assetIds": asset_ids, "tagIds": tag_ids},
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code >= 400:
            raise ImmichError(response.status_code, _error_message(response))
        if not response.text.strip():
            _log.warning("PUT /tags/assets returned an empty body")
            return len(asset_ids)
        body: dict[str, Any] = _parse_json(response)
        count = body.get("count")
        return int(count) if isinstance(count, (int, float)) else len(asset_ids)

    def tag_asset_with_person(self, asset_id: str, person_name: str) -> Tag:
        """Fallback write when no head box exists: tag the asset person:<name>."""
        tag = self.upsert_tag(f"{PERSON_TAG_PREFIX}{person_name.strip()}")
        self.tag_assets([asset_id], [tag.id])
        return tag

    def resolve_head_box(
        self,
        asset_id: str,
        person_box: tuple[float, float, float, float],
        min_containment: float = 0.5,
        pixel_source: str = "preview",
    ) -> tuple[float, float, float, float] | None:
        """Resolve a head box for the given person box on the asset.

        `person_box` is in pixel-source space (where detection ran); the
        returned box is in ORIGINAL-image space, which is what POST /faces
        validates against. Immich's own face detections are already in
        original space, so the person box is scaled up for the comparison.

        Prefers Immich's own unassigned face detections that are contained
        in the person box (intersection / face-area >= min_containment).
        Falls back to SCRFD-500M on the person crop if no suitable Immich
        face exists. Returns the best match's box in original-image
        coordinates, or None if no head is found from either source.
        """
        # 1. Try Immich's unassigned face detections first (original space)
        person_box_orig = self.to_original_space(asset_id, person_box, pixel_source)
        faces = self.fetch_faces(asset_id)
        best_face: Face | None = None
        best_ratio = -1.0
        for face in faces:
            # Only consider unassigned (person_id is None) face detections
            if face.person_id is not None:
                continue
            ratio = self._face_person_overlap(person_box_orig, face)
            if ratio >= min_containment and ratio > best_ratio:
                best_face, best_ratio = face, ratio
        if best_face is not None:
            return (best_face.left, best_face.top, best_face.right, best_face.bottom)

        # 2. Fallback to SCRFD on the person crop (pixel-source space, scaled up)
        if self._head_detector is None:
            return None

        try:
            # Fetch the person crop pixels
            payload = self.fetch_pixels(asset_id, source=pixel_source)
            image = self._decode_pixels(payload)
            crop = self._crop_person(image, person_box)
            if crop.size == 0:
                _log.debug("asset %s: person crop is empty", asset_id)
                return None

            # Detect face on the crop
            face_det = self._head_detector.detect(crop)
            if face_det is None:
                _log.debug("asset %s: SCRFD found no face in person crop", asset_id)
                return None

            # Expand face box to head box in crop coordinates
            head_box_crop = self._head_detector.expand_face_to_head(
                face_det, crop.shape[:2]
            )

            # Map back to full pixel-source image coordinates, then scale to
            # original-image space for the write.
            full_shape = image.shape[:2]
            head_box_src = map_crop_box_to_full_image(
                head_box_crop, person_box, crop.shape[:2], full_shape
            )
            head_box_orig = self.to_original_space(asset_id, head_box_src, pixel_source)
            _log.debug(
                "asset %s: SCRFD fallback head box (original space) = %s",
                asset_id,
                head_box_orig,
            )
            return head_box_orig

        except HeadDetectorError as exc:
            # Expected SCRFD errors (model load, decode, etc.)
            _log.warning("asset %s: SCRFD head detection failed: %s", asset_id, exc)
            return None
        except ImmichError as exc:
            # Unexpected Immich API error during fallback
            _log.error(
                "asset %s: Immich error during SCRFD fallback: %s", asset_id, exc
            )
            return None
        except Exception:  # noqa: BLE001
            # Catch-all for truly unexpected errors (OOM, etc.) — log and continue
            _log.exception("asset %s: unexpected error in SCRFD fallback", asset_id)
            return None

    @staticmethod
    def _decode_pixels(payload: bytes) -> np.ndarray:
        """Decode an asset's image bytes into the BGR array the models expect."""
        import cv2

        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HeadDetectorError("pixels are not a decodable image")
        return image

    @staticmethod
    def _crop_person(
        image: np.ndarray, person_box: tuple[float, float, float, float]
    ) -> np.ndarray:
        """The full-person crop: source pixels clamped to the image bounds."""
        height, width = image.shape[:2]
        left = max(0, int(person_box[0]))
        top = max(0, int(person_box[1]))
        right = min(width, int(person_box[2]))
        bottom = min(height, int(person_box[3]))
        return image[top:bottom, left:right]

    @staticmethod
    def _face_person_overlap(
        person_box: tuple[float, float, float, float],
        face: Face,
    ) -> float:
        """How much of the face box sits inside the person box: intersection / face area."""
        left = max(person_box[0], face.left)
        top = max(person_box[1], face.top)
        right = min(person_box[2], face.right)
        bottom = min(person_box[3], face.bottom)
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        face_area = max(0.0, face.right - face.left) * max(0.0, face.bottom - face.top)
        return intersection / face_area if face_area > 0.0 else 0.0

    def check_existing_faces(
        self,
        asset_id: str,
        person_box: tuple[float, float, float, float],
        target_person_id: str,
        conflict_containment: float = 0.5,
        pixel_source: str = "preview",
    ) -> tuple[bool, bool]:
        """Check an asset's existing faces for conflicts and already-labeled status.

        `person_box` is in pixel-source space; Immich face boxes are in
        original-image space, so the person box is scaled up first.

        Returns (has_conflict, already_labeled):
        - has_conflict: True if there's a face assigned to a DIFFERENT person
          whose box overlaps the person box (intersection / face-area >= conflict_containment)
        - already_labeled: True if there's a face assigned to the target person
          (regardless of box overlap)
        """
        person_box_orig = self.to_original_space(asset_id, person_box, pixel_source)
        faces = self.fetch_faces(asset_id)
        has_conflict = False
        already_labeled = False
        for face in faces:
            if face.person_id is None:
                continue
            if face.person_id == target_person_id:
                already_labeled = True
            else:
                ratio = self._face_person_overlap(person_box_orig, face)
                if ratio >= conflict_containment:
                    has_conflict = True
        return has_conflict, already_labeled

    def _search_page(self, created_after: str | None, page: int) -> dict[str, Any]:
        request_body: dict[str, Any] = {
            "type": "IMAGE",
            "order": "asc",
            "size": self._page_size,
            "page": page,
        }
        if created_after is not None:
            request_body["createdAfter"] = created_after
        response = httpx.post(
            f"{self._base_url}/api/search/metadata",
            json=request_body,
            headers=self._headers,
            timeout=self._timeout,
        )
        if response.status_code >= 400:
            raise ImmichError(response.status_code, _error_message(response))
        body: dict[str, Any] = _parse_json(response)
        return body


def _capture_time(item: dict[str, Any]) -> datetime:
    """The asset's capture time: EXIF when present, upload time otherwise."""
    exif = item.get("exifInfo")
    if isinstance(exif, dict):
        date_time_original = exif.get("dateTimeOriginal")
        if isinstance(date_time_original, str) and date_time_original:
            return datetime.fromisoformat(date_time_original)
    return datetime.fromisoformat(item["createdAt"])


def _parse_json(response: httpx.Response) -> Any:
    """Parse a JSON response body, raising ImmichError on non-JSON bodies.

    Immich (or a proxy in front of it) can answer 2xx with an empty or
    non-JSON body; response.json() would raise JSONDecodeError, which is not
    an ImmichError and used to crash the whole write request with a 500.
    """
    try:
        return response.json()
    except ValueError as exc:
        snippet = response.text[:200].strip() or "<empty body>"
        raise ImmichError(
            response.status_code, f"non-JSON response ({exc}): {snippet}"
        ) from exc


def _error_message(response: httpx.Response) -> str:
    try:
        payload: object = response.json()
    except ValueError:
        return response.text[:500] or response.reason_phrase or "unknown error"
    message = payload.get("message") if isinstance(payload, dict) else None
    return (
        str(message)
        if message
        else response.text[:500] or response.reason_phrase or "unknown error"
    )
