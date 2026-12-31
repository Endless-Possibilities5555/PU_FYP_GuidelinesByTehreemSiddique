"""Google Drive access through a service account."""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import Settings, get_secret
from utils import DriveError

SUPPORTED = {".pdf", ".docx", ".txt"}
FOLDER_MIME = "application/vnd.google-apps.folder"


@dataclass(frozen=True)
class DriveFile:
    id: str
    name: str
    modified_time: str
    md5: str
    mime_type: str

    @property
    def supported(self) -> bool:
        return (Path(self.name).suffix.lower() in SUPPORTED
                and not self.mime_type.startswith("application/vnd.google-apps"))


def _service_account_info() -> dict[str, Any]:
    raw = get_secret("GOOGLE_SERVICE_ACCOUNT_JSON")
    if raw:
        return json.loads(raw)
    path = get_secret("GOOGLE_SERVICE_ACCOUNT_FILE")
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        import streamlit as st
        names = list(st.secrets.keys())
        if "google_service_account" in names:
            return dict(st.secrets["google_service_account"])
    except Exception as exc:
        raise DriveError(f"Streamlit Secrets could not be read ({type(exc).__name__}).") from exc
    raise DriveError(f"Google key not found. Secret names visible to the app: {names}")


class DriveClient:
    def __init__(self, settings: Settings, service: Any = None) -> None:
        self.settings = settings
        if service is None:
            try:
                from google.oauth2 import service_account
                from googleapiclient.discovery import build

                # Write scope is needed only to update the optional index snapshot.
                # A service account can still see only what has been shared with it.
                scope = "drive" if settings.snapshot_file_id else "drive.readonly"
                creds = service_account.Credentials.from_service_account_info(
                    _service_account_info(),
                    scopes=[f"https://www.googleapis.com/auth/{scope}"])
                service = build("drive", "v3", credentials=creds, cache_discovery=False)
            except DriveError:
                raise
            except Exception as exc:
                raise DriveError("Invalid Google Drive credentials. Check the service account key.") from exc
        self.service = service

    def _run(self, request: Any, action: str) -> Any:
        try:
            return request.execute(num_retries=3)
        except Exception as exc:
            raise DriveError(f"Google Drive could not {action} ({type(exc).__name__}). "
                             "Check the credentials, folder sharing and network.") from exc

    def find_folder(self) -> dict[str, str]:
        if self.settings.folder_id:
            meta = self._run(self.service.files().get(
                fileId=self.settings.folder_id, fields="id,name,mimeType,trashed",
                supportsAllDrives=True), "open the configured folder")
            if meta.get("mimeType") != FOLDER_MIME or meta.get("trashed"):
                raise DriveError("DRIVE_FOLDER_ID does not point to an active folder.")
            return meta
        name = self.settings.folder_name.replace("\\", "\\\\").replace("'", "\\'")
        found = self._run(self.service.files().list(
            q=f"name = '{name}' and mimeType = '{FOLDER_MIME}' and trashed = false",
            fields="files(id,name)", supportsAllDrives=True,
            includeItemsFromAllDrives=True), "search for the folder").get("files", [])
        if len(found) != 1:
            raise DriveError(f"Expected one folder named {self.settings.folder_name}, found {len(found)}. "
                             "Share it with the service account and set DRIVE_FOLDER_ID.")
        return found[0]

    def list_files(self, folder_id: str) -> list[DriveFile]:
        files: list[DriveFile] = []
        token: str | None = None
        while True:
            page = self._run(self.service.files().list(
                q=f"'{folder_id}' in parents and trashed = false",
                fields="nextPageToken, files(id,name,mimeType,modifiedTime,md5Checksum)",
                pageSize=1000, pageToken=token, supportsAllDrives=True,
                includeItemsFromAllDrives=True), "list the folder")
            files += [DriveFile(f["id"], f["name"], f.get("modifiedTime", ""),
                                f.get("md5Checksum", ""), f.get("mimeType", ""))
                      for f in page.get("files", [])]
            token = page.get("nextPageToken")
            if not token:
                return files

    def download(self, file_id: str) -> bytes:
        from googleapiclient.http import MediaIoBaseDownload

        buffer = io.BytesIO()
        try:
            request = self.service.files().get_media(fileId=file_id, supportsAllDrives=True)
            downloader = MediaIoBaseDownload(buffer, request)
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=3)
        except Exception as exc:
            raise DriveError(f"Download failed ({type(exc).__name__}).") from exc
        return buffer.getvalue()

    def upload(self, file_id: str, data: bytes) -> None:
        """Replace the content of an existing file (service accounts have no own storage)."""
        from googleapiclient.http import MediaIoBaseUpload

        media = MediaIoBaseUpload(io.BytesIO(data), mimetype="application/zip")
        self._run(self.service.files().update(
            fileId=file_id, media_body=media, supportsAllDrives=True), "save the index snapshot")
