from __future__ import annotations

import ctypes
import logging
import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path
from typing import IO

import numpy as np

if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

DEFAULT_MIN_DISK_HEADROOM: int = 128 * 1024 * 1024  # 128 MB
LOCK_FILENAME: str = ".anicrop.lock"


def _resolve_optimal_temp_dir() -> str | None:
    """Detecta se /dev/shm está disponível no Linux com espaço livre suficiente (>512MB)."""
    shm_path = Path("/dev/shm")
    if shm_path.exists() and shm_path.is_dir() and os.access(shm_path, os.W_OK):
        try:
            usage = shutil.disk_usage(shm_path)
            if usage.free >= 512 * 1024 * 1024:
                return str(shm_path)
        except OSError as exc:
            logger.debug("Falha ao checar uso de disco em %s: %s", shm_path, exc)
    return None


def _format_bytes(num_bytes: float | int) -> str:
    """Formata bytes em representação legível (MB ou GB)."""
    if num_bytes >= 1024**3:
        return f"{num_bytes / (1024**3):.2f} GB"
    return f"{num_bytes / (1024**2):.1f} MB"


def _acquire_lock_file(lock_path: Path) -> IO[bytes] | None:
    """Adquire lock exclusivo não-bloqueante sobre lock_path; retorna o handle ou None se ocupado."""
    try:
        handle = open(lock_path, "a+b")
    except OSError:
        return None

    try:
        if os.name == "nt":
            handle.seek(0)
            if not handle.read(1):
                handle.write(b"\x00")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except OSError:
        try:
            handle.close()
        except OSError:
            pass
        return None


def _release_lock_file(handle: IO[bytes] | None) -> None:
    """Libera e fecha o handle de lock de forma segura."""
    if handle is None:
        return
    try:
        if os.name == "nt":
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        try:
            handle.close()
        except OSError:
            pass


def _is_workspace_locked(workspace_dir: Path) -> bool | None:
    """Verifica se o workspace possui lock ativo via arquivo; retorna None se não houver arquivo de lock."""
    lock_path = workspace_dir / LOCK_FILENAME
    if not lock_path.exists():
        return None
    handle = _acquire_lock_file(lock_path)
    if handle is None:
        return True
    _release_lock_file(handle)
    return False


def _is_pid_alive(pid: int) -> bool:
    """Verifica se um processo com o PID informado está em execução (cross-platform)."""
    if pid <= 0:
        return False

    if os.name == "nt":
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            process_query_limited_info = 0x1000
            synchronize = 0x00100000
            handle = windll.kernel32.OpenProcess(
                process_query_limited_info | synchronize, False, pid
            )
            if handle:
                windll.kernel32.CloseHandle(handle)
                return True
            return False
        return True

    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _cleanup_stale_workspaces(base_dir: str | Path | None) -> None:
    """Remove pastas temporárias anicrop_scratch_* órfãs usando lock de arquivo (fallback por PID)."""
    if base_dir is None:
        return
    base_path = Path(base_dir)
    if not base_path.exists() or not base_path.is_dir():
        return
    try:
        for item in base_path.glob("anicrop_scratch_*"):
            if not item.is_dir():
                continue

            lock_state = _is_workspace_locked(item)
            if lock_state is True:
                continue
            if lock_state is False:
                shutil.rmtree(item, ignore_errors=True)
                continue

            parts = item.name.split("_")
            if len(parts) >= 3 and parts[2].isdigit():
                owner_pid = int(parts[2])
                if not _is_pid_alive(owner_pid):
                    shutil.rmtree(item, ignore_errors=True)
            elif len(parts) >= 4 and parts[3].isdigit():
                owner_pid = int(parts[3])
                if not _is_pid_alive(owner_pid):
                    shutil.rmtree(item, ignore_errors=True)
    except Exception as exc:
        logger.debug("Falha ao limpar workspaces órfãos em %s: %s", base_path, exc)


class ScratchDiskManager:
    """Gerenciador preguiçoso (lazy) de arquivos temporários em /dev/shm com fallback para disco."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self._base_dir_arg: str | None = str(base_dir) if base_dir is not None else None
        self._init_lock = threading.Lock()
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._workspace_path: Path | None = None
        self._lock_handle: IO[bytes] | None = None
        self._disk_fallback_dir: tempfile.TemporaryDirectory[str] | None = None
        self._disk_fallback_lock: IO[bytes] | None = None
        self.min_disk_headroom: int = DEFAULT_MIN_DISK_HEADROOM

    def _ensure_workspace(self) -> Path:
        """Cria o diretório temporário sob demanda de forma thread-safe."""
        if self._workspace_path is not None:
            return self._workspace_path

        with self._init_lock:
            if self._workspace_path is not None:
                return self._workspace_path

            resolved_base = (
                self._base_dir_arg
                if self._base_dir_arg is not None
                else _resolve_optimal_temp_dir()
            )
            _cleanup_stale_workspaces(resolved_base)
            pid = os.getpid()
            temp_dir = tempfile.TemporaryDirectory(
                prefix=f"anicrop_scratch_{pid}_", dir=resolved_base
            )
            ws_path = Path(temp_dir.name)
            self._lock_handle = _acquire_lock_file(ws_path / LOCK_FILENAME)
            self._temp_dir = temp_dir
            self._workspace_path = ws_path
            return ws_path

    @property
    def workspace_path(self) -> Path:
        """Retorna o caminho do workspace temporário, inicializando-o sob demanda."""
        return self._ensure_workspace()

    def check_disk_space(
        self,
        target_dir: Path,
        required_bytes: int,
        headroom_bytes: int | None = None,
    ) -> None:
        """Valida se há espaço livre suficiente no diretório antes de alocar um buffer."""
        if required_bytes <= 0:
            return
        headroom = (
            self.min_disk_headroom if headroom_bytes is None else headroom_bytes
        )
        try:
            usage = shutil.disk_usage(target_dir)
        except OSError:
            return

        available_bytes = usage.free
        total_needed = required_bytes + headroom
        if total_needed > available_bytes:
            req_str = _format_bytes(required_bytes)
            free_str = _format_bytes(available_bytes)
            headroom_str = _format_bytes(headroom)
            raise OSError(
                f"Espaço insuficiente em disco: a operação requer {req_str} "
                f"(com margem de segurança de {headroom_str}), mas restam apenas "
                f"{free_str} disponíveis em '{target_dir}'."
            )

    def get_temp_file_path(self, required_bytes: int = 0) -> Path:
        """Gera um caminho para arquivo temporário no workspace, validando espaço prévio."""
        ws_path = self.workspace_path
        headroom = self.min_disk_headroom
        total_needed = required_bytes + headroom

        # 1. Tenta usar o workspace_path primário (frequentemente /dev/shm)
        primary_free: float = float("inf")
        try:
            primary_free = float(shutil.disk_usage(ws_path).free)
        except OSError:
            pass

        if required_bytes <= 0 or total_needed <= primary_free:
            return ws_path / f"mmap_{uuid.uuid4().hex}.raw"

        # 2. Se o primário não tiver espaço suficiente (ex: /dev/shm pequeno), tenta o disco temporário padrão
        disk_temp = Path(tempfile.gettempdir())
        disk_free: float = 0.0
        try:
            disk_free = float(shutil.disk_usage(disk_temp).free)
        except OSError:
            pass

        if total_needed <= disk_free:
            with self._init_lock:
                if self._disk_fallback_dir is None:
                    _cleanup_stale_workspaces(disk_temp)
                    pid = os.getpid()
                    fallback_dir = tempfile.TemporaryDirectory(
                        prefix=f"anicrop_scratch_disk_{pid}_", dir=str(disk_temp)
                    )
                    self._disk_fallback_lock = _acquire_lock_file(
                        Path(fallback_dir.name) / LOCK_FILENAME
                    )
                    self._disk_fallback_dir = fallback_dir
                fallback_path = Path(self._disk_fallback_dir.name)
            return fallback_path / f"mmap_{uuid.uuid4().hex}.raw"

        # 3. Nem o primário nem o disco suportam a alocação: rejeita preventivamente
        best_dir = ws_path if primary_free >= disk_free else disk_temp
        best_free = max(primary_free, disk_free)
        req_str = _format_bytes(required_bytes)
        free_str = _format_bytes(best_free)
        headroom_str = _format_bytes(headroom)
        raise OSError(
            f"Espaço insuficiente em disco: a operação requer {req_str} "
            f"(com margem de segurança de {headroom_str}), mas restam apenas "
            f"{free_str} disponíveis em '{best_dir}'."
        )

    def save_array(self, array: np.ndarray) -> str:
        ws_path = self.workspace_path
        self.check_disk_space(ws_path, int(array.nbytes))
        file_id = f"{uuid.uuid4().hex}.npy"
        file_path = ws_path / file_id

        np.save(file_path, array)
        return file_id

    def _resolve_safe_path(self, file_id: str) -> Path:
        """Valida que file_id resolve estritamente dentro do diretório do workspace."""
        ws_root = self.workspace_path.resolve()
        candidate = (ws_root / file_id).resolve()
        if not candidate.is_relative_to(ws_root):
            raise ValueError(
                f"Invalid file_id '{file_id}': path escapes workspace directory."
            )
        return candidate

    def load_array(self, file_id: str) -> np.ndarray:
        file_path = self._resolve_safe_path(file_id)
        if not file_path.exists():
            raise FileNotFoundError(f"Array {file_id} já foi limpo ou perdido.")

        return np.load(file_path)

    def delete_array(self, file_id: str) -> None:
        if self._workspace_path is None:
            return
        file_path = self._resolve_safe_path(file_id)
        if file_path.exists():
            file_path.unlink()

    def cleanup_session(self) -> None:
        with self._init_lock:
            _release_lock_file(self._disk_fallback_lock)
            self._disk_fallback_lock = None
            if self._disk_fallback_dir is not None:
                self._disk_fallback_dir.cleanup()
                self._disk_fallback_dir = None

            _release_lock_file(self._lock_handle)
            self._lock_handle = None
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None
            self._workspace_path = None

    def __del__(self) -> None:
        _release_lock_file(getattr(self, "_disk_fallback_lock", None))
        _release_lock_file(getattr(self, "_lock_handle", None))


manager_global = ScratchDiskManager()
