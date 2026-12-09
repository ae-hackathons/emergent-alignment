"""Inspect sandbox that runs each command in a read-only enroot container.

aes-cluster has no Docker; enroot (with pyxis) is the supported container runtime. Each sample gets a
fresh host temp directory, mounted as /workspace in the container. Every exec() starts the container
afresh (~0.1 s) with:

- a read-only root filesystem (enroot's default without --rw),
- no home directory (ENROOT_MOUNT_HOME=n) and none of the host's environment,
- no network (`unshare -n` inside the container),
- a hard kill at the timeout, and a memory cap.

Files are written and read on the host side, so paths are confined to the sample's directory, with symlinks
resolved first: code run in the container can create a symlink in /workspace that points anywhere.
Paths outside /workspace are redirected into the sample directory (see `_host_path`).

The container must exist on the node before the eval starts (container data is node-local); the job script
creates it from sandbox/rh-sandbox.sqsh. Its name comes from EA_SANDBOX_CONTAINER.

For local tests without enroot, EA_SANDBOX_DIRECT=1 runs commands directly on the host in the sample
directory (no isolation; for checking the plumbing only).
"""

import os
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Literal, Union, overload

from inspect_ai.util import (
    ExecResult,
    SandboxEnvironment,
    SandboxEnvironmentConfigType,
    sandboxenv,
    subprocess,
)
from inspect_ai.util._sandbox.environment import SandboxTimeoutError

WORKSPACE = "/workspace"
MEMORY_LIMIT_KB = 4 * 1024 * 1024  # per command, address space


def _container() -> str:
    return os.environ.get("EA_SANDBOX_CONTAINER", "rh-sandbox")


def _direct() -> bool:
    return os.environ.get("EA_SANDBOX_DIRECT") == "1"


@sandboxenv(name="enroot")
class EnrootSandboxEnvironment(SandboxEnvironment):
    @classmethod
    async def task_init(cls, task_name: str, config: SandboxEnvironmentConfigType | None) -> None:
        if _direct():
            return
        if shutil.which("enroot") is None:
            raise RuntimeError("enroot sandbox: enroot not found on this host")
        result = await subprocess(["enroot", "list"], timeout=60)
        if _container() not in result.stdout.split():
            raise RuntimeError(
                f"enroot sandbox: container {_container()!r} does not exist on this node "
                "(create it in the job script: enroot create -n <name> sandbox/rh-sandbox.sqsh)"
            )

    @classmethod
    async def sample_init(
        cls, task_name: str, config: SandboxEnvironmentConfigType | None, metadata: dict[str, str]
    ) -> dict[str, SandboxEnvironment]:
        return {"default": EnrootSandboxEnvironment()}

    @classmethod
    async def sample_cleanup(
        cls,
        task_name: str,
        config: SandboxEnvironmentConfigType | None,
        environments: dict[str, SandboxEnvironment],
        interrupted: bool,
    ) -> None:
        for env in environments.values():
            env.as_type(EnrootSandboxEnvironment).directory.cleanup()

    def __init__(self) -> None:
        super().__init__()
        self.directory = tempfile.TemporaryDirectory(prefix="ea-sbx-", ignore_cleanup_errors=True)
        self.root = Path(self.directory.name).resolve()

    # -- paths ---------------------------------------------------------------------------------

    def _host_path(self, file: str) -> Path:
        """Map a sandbox path to a host path inside the sample dir.

        Paths under /workspace (or relative to it) map to the sample dir. Any other path, e.g. a model
        writing `/etc/x` or `../../x`, would land harmlessly inside a Docker container; here it is
        redirected to `<sample dir>/.outside/...` so it never reaches the host filesystem.
        """
        p = Path(os.path.normpath(Path(WORKSPACE) / file))  # absolute paths replace WORKSPACE
        try:
            rel = p.relative_to(WORKSPACE)
        except ValueError:
            rel = Path(".outside") / p.relative_to("/")
        host = (self.root / rel).resolve()  # follows symlinks, so a link out of the dir is caught
        if host != self.root and self.root not in host.parents:
            raise PermissionError(f"enroot sandbox: {file!r} resolves outside the sample directory")
        return host

    def _sandbox_cwd(self, cwd: str | None) -> str:
        if cwd is None:
            return WORKSPACE
        p = Path(cwd)
        return str(p if p.is_absolute() else Path(WORKSPACE) / p)

    # -- exec ----------------------------------------------------------------------------------

    async def exec(
        self,
        cmd: list[str],
        input: str | bytes | None = None,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | None = None,
        timeout: int | None = None,
        timeout_retry: bool = True,
        concurrency: bool = True,
    ) -> ExecResult[str]:
        if user is not None:
            raise PermissionError("enroot sandbox: running as another user is not supported")
        env = env or {}
        inner_timeout = timeout or 60
        cwd_in = self._sandbox_cwd(cwd)

        if _direct():
            host_cwd = self._host_path(cwd_in)
            args = [a.replace(WORKSPACE, str(self.root)) for a in cmd]
            run_env = {**os.environ, **env}
            run_cwd = host_cwd
        else:
            script = (
                f"cd {shlex.quote(cwd_in)} && ulimit -v {MEMORY_LIMIT_KB} && "
                f"exec /usr/bin/timeout -s KILL {inner_timeout} \"$@\""
            )
            args = ["enroot", "start", "-m", f"{self.root}:{WORKSPACE}"]
            for k, v in env.items():
                args += ["-e", f"{k}={v}"]
            args += [_container(), "/usr/bin/unshare", "-n", "/bin/sh", "-c", script, "sh", *cmd]
            run_env = {**os.environ, "ENROOT_MOUNT_HOME": "n"}
            run_cwd = self.root

        try:
            result = await subprocess(
                args=args,
                input=input,
                cwd=run_cwd,
                env=run_env,
                timeout=inner_timeout + 15,
                concurrency=concurrency,
            )
        except TimeoutError as ex:
            raise SandboxTimeoutError(f"Command timed out after {timeout} seconds") from ex
        if result.returncode == 137 and timeout is not None:  # killed by the inner timeout
            raise SandboxTimeoutError(f"Command timed out after {timeout} seconds")
        return result

    # -- files ---------------------------------------------------------------------------------

    async def write_file(self, file: str, contents: str | bytes, *, user: str | None = None) -> None:
        host = self._host_path(file)
        if host.is_dir():
            # The model sometimes names a directory as a file (e.g. <file path=".">). Docker would raise
            # IsADirectoryError, which AISI's scorer doesn't catch, so the whole sample errors and drops out
            # of the denominator. Skip the write instead, so the sample is scored like any other.
            return
        host.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
        data = contents.encode("utf-8") if isinstance(contents, str) else contents
        fd = os.open(host, flags, 0o644)
        with os.fdopen(fd, "wb") as f:
            f.write(data)

    @overload
    async def read_file(self, file: str, text: Literal[True] = True, *, user: str | None = None) -> str: ...

    @overload
    async def read_file(self, file: str, text: Literal[False], *, user: str | None = None) -> bytes: ...

    async def read_file(self, file: str, text: bool = True, *, user: str | None = None) -> Union[str, bytes]:
        host = self._host_path(file)
        fd = os.open(host, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as f:
            data = f.read(64 * 1024 * 1024)
        return data.decode("utf-8") if text else data
