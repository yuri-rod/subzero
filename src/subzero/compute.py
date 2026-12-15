"""Optional machine-wide ownership of Subzero's local compute phases."""

from __future__ import annotations

import http.client
import inspect
import ipaddress
import json
import math
import os
import plistlib
import re
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


_gate = threading.RLock()
_owner = threading.local()
_blocked = None
_pressure_watchdog = None


def _resource_command(argv):
    try:
        response = subprocess.run(argv, capture_output=True, text=True, timeout=2,
                                  env={**os.environ, 'LC_ALL': 'C'})
        return response.stdout if response.returncode == 0 else ''
    except (OSError, subprocess.SubprocessError):
        return ''


def sample_resources():
    """Return byte counters; unavailable measurements remain None."""
    result = dict.fromkeys(('memory_total_bytes', 'memory_available_bytes',
                           'swap_used_bytes', 'swap_total_bytes', 'vram_free_bytes'))
    result['timestamp'] = datetime.now(timezone.utc).isoformat()
    if sys.platform == 'darwin':
        total = _resource_command(['/usr/sbin/sysctl', '-n', 'hw.memsize']).strip()
        if total.isdigit():
            result['memory_total_bytes'] = int(total)
        vm = _resource_command(['/usr/bin/vm_stat'])
        page = re.search(r'page size of (\d+) bytes', vm)
        pages = dict(re.findall(r'^(Pages [\w ]+):\s*(\d+)\.', vm, re.MULTILINE))
        names = ('Pages free', 'Pages inactive', 'Pages speculative')
        if page and all(name in pages for name in names):
            available = int(page[1]) * sum(int(pages[name]) for name in names)
            result['memory_available_bytes'] = min(available, int(total)) if total.isdigit() else available
        swap = _resource_command(['/usr/sbin/sysctl', '-n', 'vm.swapusage'])
        for name, key in (('total', 'swap_total_bytes'), ('used', 'swap_used_bytes')):
            match = re.search(rf'\b{name}\s*=\s*(\d+(?:\.\d+)?)\s*([KMGT]?)', swap)
            if match:
                result[key] = int(float(match[1]) * 1024 ** ('KMGT'.index(match[2]) + 1 if match[2] else 0))
    elif sys.platform.startswith('linux'):
        try:
            values = {name: int(value) * 1024 for name, value in
                      re.findall(r'^(\w+):\s*(\d+)\s+kB$', Path('/proc/meminfo').read_text(), re.MULTILINE)}
        except (OSError, UnicodeError, ValueError):
            values = {}
        result['memory_total_bytes'] = values.get('MemTotal')
        result['memory_available_bytes'] = values.get('MemAvailable')
        result['swap_total_bytes'] = values.get('SwapTotal')
        if 'SwapTotal' in values and 'SwapFree' in values and values['SwapFree'] <= values['SwapTotal']:
            result['swap_used_bytes'] = values['SwapTotal'] - values['SwapFree']
    vram = _resource_command(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'])
    devices = vram.splitlines()
    if devices and all(value.strip().isdigit() for value in devices):
        # Admission must fit on every reported device, not their combined memory.
        result['vram_free_bytes'] = min(int(value) for value in devices) * 1024 * 1024
    return result


class ComputePressureError(RuntimeError):
    """Resource admission can be retried without consuming a handler attempt."""

    def __init__(self, message, *, retry_after=30.0):
        super().__init__(message)
        self.retry_after = retry_after


class PressureWatchdog:
    def __init__(self, *, min_memory_available_bytes=None, max_swap_used_bytes=None,
                 min_vram_free_bytes=None, interval_seconds=5.0, retry_seconds=30.0):
        self.limits = {'memory_available_bytes': min_memory_available_bytes,
                       'swap_used_bytes': max_swap_used_bytes, 'vram_free_bytes': min_vram_free_bytes}
        if any(value is not None and (type(value) is not int or value < 0) for value in self.limits.values()):
            raise ValueError('Resource thresholds must be nonnegative integer byte counts')
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value <= 0 for value in (interval_seconds, retry_seconds)):
            raise ValueError('Resource sampling and retry intervals must be positive finite seconds')
        self.interval_seconds = interval_seconds
        self.retry_seconds = retry_seconds
        self.enabled = any(value is not None for value in self.limits.values())
        self._state = {'enabled': self.enabled, 'blocked': False, 'reason': '', 'snapshot': None}
        self._mutex = threading.Lock()
        self._poll_mutex = threading.Lock()
        self._next_sample = 0.0
        self._stop = threading.Event()
        self._thread = None

    def status(self):
        with self._mutex:
            return {**self._state, 'snapshot': dict(self._state['snapshot']) if self._state['snapshot'] is not None else None}

    def poll(self):
        with self._poll_mutex:
            if not self.enabled or time.monotonic() < self._next_sample:
                return self.status()
            try:
                snapshot = sample_resources()
            except (OSError, ValueError, RuntimeError):
                snapshot = {}
            reasons = []
            for metric, limit in self.limits.items():
                if limit is None:
                    continue
                value = snapshot.get(metric)
                if type(value) is not int or value < 0:
                    reasons.append(f'{metric} is unavailable')
                elif (value > limit if metric == 'swap_used_bytes' else value < limit):
                    comparison = 'above maximum' if metric == 'swap_used_bytes' else 'below minimum'
                    reasons.append(f'{metric}={value} {comparison} {limit}')
            with self._mutex:
                self._state.update(blocked=bool(reasons), reason='; '.join(reasons), snapshot=snapshot)
            self._next_sample = time.monotonic() + self.interval_seconds
            if reasons:
                try:
                    _release_idle_compute()
                except (RuntimeError, OSError) as err:
                    with self._mutex:
                        self._state['reason'] += f'; managed cleanup: {err}'
            return self.status()

    def check(self):
        state = self.poll()
        if state['blocked']:
            raise ComputePressureError(state['reason'], retry_after=self.retry_seconds)

    def start(self):
        if self.enabled and self._thread is None:
            self.poll()
            self._stop.clear()
            def watch():
                while not self._stop.wait(self.interval_seconds):
                    self.poll()
            self._thread = threading.Thread(target=watch, name='compute-pressure', daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None


def install_pressure_watchdog(watchdog):
    global _pressure_watchdog
    previous = _pressure_watchdog
    _pressure_watchdog = watchdog
    return previous


def check_compute_pressure():
    if _pressure_watchdog is not None:
        _pressure_watchdog.check()


class ComputeShutdownError(RuntimeError):
    """Compute could not be proved stopped; ownership must not pass onward."""

    def __init__(self, message, *, pids=()):
        super().__init__(message)
        self.pids = tuple(pids)


def is_cancelled(cancel_check) -> bool:
    """Return True if cancel_check indicates cancellation."""
    if cancel_check is None:
        return False
    if hasattr(cancel_check, 'is_cancelled'):
        return bool(cancel_check.is_cancelled)
    if callable(cancel_check):
        try:
            return bool(cancel_check())
        except Exception:
            return True
    return bool(cancel_check)


def check_cancelled(cancel_check) -> None:
    """Raise RuntimeError if cancellation was requested."""
    if is_cancelled(cancel_check):
        raise RuntimeError('Subtitle job cancelled')


def accepts_cancel_check(fn) -> bool:
    """Return True if callable accepts cancel_check or arbitrary kwargs."""
    if not callable(fn):
        return False
    try:
        sig = inspect.signature(fn)
    except (ValueError, TypeError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == 'cancel_check' and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _is_pgid_alive(pgid: int | None) -> bool:
    """Return True if at least one non-zombie process in the process group is running."""
    if pgid is None or os.name != 'posix':
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False

    # killpg(pgid, 0) succeeds for zombie processes, which hold no file descriptors or locks.
    # On Linux, inspect /proc to confirm surviving group members are not all zombies (state 'Z').
    if os.path.isdir('/proc'):
        try:
            found_any = False
            for entry in os.listdir('/proc'):
                if not entry.isdigit():
                    continue
                try:
                    with open(f'/proc/{entry}/stat', 'r', encoding='ascii', errors='ignore') as f:
                        line = f.read()
                    after_comm = line.rsplit(')', 1)[1].split()
                    state = after_comm[0]
                    pgrp = int(after_comm[2])
                    if pgrp == pgid:
                        found_any = True
                        if state != 'Z':
                            return True
                except (OSError, IndexError, ValueError):
                    continue
            if found_any:
                return False
        except OSError:
            pass

    # Fallback for systems without /proc (or where /proc read was inconclusive)
    try:
        out = subprocess.check_output(
            ['ps', '-o', 'state=', '-g', str(pgid)],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=1.0,
        )
        states = [s.strip() for s in out.splitlines() if s.strip()]
        if states and all(s.startswith('Z') for s in states):
            return False
    except Exception:
        pass

    return True


def reap_process_group(proc, timeout: float = 10.0, name: str = 'child') -> None:
    """Terminate and reap a subprocess and its process group cleanly.

    Ensures child processes and any surviving descendants do not linger
    and retain the shared compute lease.
    """
    if proc is None:
        return

    pid = getattr(proc, 'pid', None)
    pgid = None
    if os.name == 'posix' and pid is not None:
        try:
            current_pgrp = os.getpgrp()
            current_pid = os.getpid()
        except OSError:
            current_pgrp = None
            current_pid = None

        try:
            cand = os.getpgid(pid)
            if cand not in (current_pid, current_pgrp):
                pgid = cand
        except (ProcessLookupError, PermissionError, OSError):
            pass

        if pgid is None and pid not in (current_pid, current_pgrp) and _is_pgid_alive(pid):
            pgid = pid

    # If the process and its entire process group have already exited, return
    proc_dead = proc.poll() is not None
    group_dead = not _is_pgid_alive(pgid)
    if proc_dead and group_dead:
        return

    # Phase 1: Graceful termination via SIGTERM
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    try:
        proc.terminate()
    except (ProcessLookupError, PermissionError, OSError):
        pass

    deadline = time.monotonic() + max(0.1, timeout)
    term_deadline = time.monotonic() + min(max(0.1, timeout) * 0.5, 5.0)

    while time.monotonic() < term_deadline:
        if proc.poll() is not None and not _is_pgid_alive(pgid):
            return
        time.sleep(0.05)

    # Phase 2: Escalation to SIGKILL
    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass

    try:
        proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass

    while time.monotonic() < deadline:
        if proc.poll() is not None and not _is_pgid_alive(pgid):
            return
        time.sleep(0.05)

    if proc.poll() is None or _is_pgid_alive(pgid):
        pids = (pid,) if pid is not None else ()
        raise ComputeShutdownError(f'{name} did not exit after termination', pids=pids)


def _endpoint(url):
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        if host == 'localhost':
            host = '127.0.0.1'
        if (parsed.scheme != 'http' or not host or not ipaddress.ip_address(host).is_loopback
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ('', '/')):
            raise ValueError()
        return host, parsed.port or 80
    except (AttributeError, TypeError, ValueError):
        raise RuntimeError('Compute policy requires a plain loopback Ollama URL') from None


def _owned_file(path, description):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as handle:
            info = os.fstat(handle.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o022):
                raise RuntimeError(f'Compute {description} must be owned by this user and not writable by others')
            raw = handle.read(65537)
        if len(raw) > 65536:
            raise RuntimeError(f'Compute {description} exceeds the size limit')
        return raw
    except OSError as err:
        raise RuntimeError(f'Cannot read compute {description}: {err.strerror}') from None


@dataclass(frozen=True)
class _Policy:
    endpoint: tuple[str, int]
    agent: Path
    label: str
    executable: Path
    lock_path: Path
    startup_timeout: float
    shutdown_timeout: float


def _load_policy():
    custom = os.environ.get('SUBZERO_COMPUTE_CONFIG')
    path = Path(custom) if custom else Path.home() / '.config/subzero/compute.json'
    if not custom and not path.exists() and not path.is_symlink():
        return None
    if os.name != 'posix':
        raise RuntimeError('Shared compute policy is unsupported on this platform; macOS is required')
    if not path.is_absolute():
        raise RuntimeError('Compute policy path must be absolute')
    try:
        config = json.loads(_owned_file(path, 'policy'))
        agent = Path(config['ollama_launch_agent'])
        lock = Path(config['lock_path'])
        if not agent.is_absolute() or not lock.is_absolute():
            raise RuntimeError('Compute service and lock paths must be absolute')
        endpoint = _endpoint(config['ollama_url'])
        startup = float(config.get('startup_timeout', 30))
        shutdown = float(config.get('shutdown_timeout', 30))
        if any(not math.isfinite(value) or not 0 < value <= 300 for value in (startup, shutdown)):
            raise RuntimeError('Compute startup and shutdown timeouts must be between 0 and 300 seconds')
        job = plistlib.loads(_owned_file(agent, 'launch agent'))
        args = job.get('ProgramArguments', [])
        if (not isinstance(args, list) or len(args) != 2 or args[1] != 'serve'
                or not isinstance(args[0], str)):
            raise RuntimeError('Compute launch agent must run only an absolute Ollama serve executable')
        executable = Path(args[0])
        if (not executable.is_absolute() or executable.name != 'ollama' or not executable.is_file()
                or not os.access(executable, os.X_OK) or job.get('Program', str(executable)) != str(executable)):
            raise RuntimeError('Compute launch agent must run an installed absolute Ollama serve executable')
        info = executable.stat()
        if info.st_uid not in (0, os.getuid()) or info.st_mode & 0o022:
            raise RuntimeError('Compute Ollama executable has unsafe ownership or permissions')
        if lock.resolve() in (path.resolve(), agent.resolve(), executable.resolve()):
            raise RuntimeError('Compute lock cannot overwrite its policy or service files')
        label = job['Label']
        if not isinstance(label, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', label):
            raise RuntimeError('Compute launch agent has an invalid label')
        host = job.get('EnvironmentVariables', {}).get('OLLAMA_HOST', '127.0.0.1:11434')
        if _endpoint(host if '://' in host else f'http://{host}') != endpoint:
            raise RuntimeError('Compute policy URL does not match the managed Ollama service')
        return _Policy(endpoint, agent, label, executable, lock, startup, shutdown)
    except (KeyError, TypeError, ValueError, AttributeError, plistlib.InvalidFileException):
        raise RuntimeError('Invalid compute policy or Ollama launch agent') from None


def _run(argv, timeout=5):
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, 'LC_ALL': 'C'})
    except (OSError, subprocess.TimeoutExpired) as err:
        raise RuntimeError(f'Compute lifecycle command failed: {Path(argv[0]).name}') from err


@dataclass(frozen=True)
class _Process:
    pid: int
    parent: int
    group: int
    uid: int
    started: str
    command: str


def _processes():
    response = _run(['/bin/ps', '-axo', 'pid=,ppid=,pgid=,uid=,lstart=,command='])
    if response.returncode:
        raise RuntimeError('Cannot inspect compute process ownership')
    processes = {}
    for line in response.stdout.splitlines():
        columns = line.split(None, 9)
        if len(columns) != 10:
            raise RuntimeError('Cannot parse compute process ownership')
        try:
            process = _Process(int(columns[0]), int(columns[1]), int(columns[2]), int(columns[3]),
                               ' '.join(columns[4:9]), columns[9])
        except ValueError:
            raise RuntimeError('Cannot parse compute process identity') from None
        processes[process.pid] = process
    return processes


def _same_process(left, right):
    return (left.pid, left.uid, left.started) == (right.pid, right.uid, right.started)


class _Lifecycle:
    def __init__(self, policy, lock):
        self.policy = policy
        self.lock = lock
        self._proc = None

    def _service(self):
        proc = self._proc
        if proc is not None:
            alive = proc.poll() is None
            return alive, proc.pid if alive else None
        # Across a restart the managed daemon is only known from the ownership
        # records kept in the lock file.
        processes = _processes()
        for record in self._remembered():
            live = processes.get(record.pid)
            if live is None or not _same_process(record, live):
                continue
            try:
                self._managed(live.pid, processes)
            except RuntimeError:
                continue
            return True, live.pid
        return False, None

    def _managed(self, pid, processes):
        process = processes.get(pid)
        commands = {f'{self.policy.executable} serve', f'{self.policy.executable.resolve()} serve'}
        if (process is None or process.uid != os.getuid() or process.group != pid
                or process.command not in commands):
            raise RuntimeError('Managed Ollama daemon process ownership could not be verified')
        return process

    def _port_open(self):
        try:
            with socket.create_connection(self.policy.endpoint, timeout=.2):
                return True
        except ConnectionRefusedError:
            return False
        except OSError as err:
            raise RuntimeError('Cannot verify that the Ollama port is closed') from err

    def _remembered(self):
        os.lseek(self.lock, 0, os.SEEK_SET)
        raw = os.read(self.lock, 65537)
        if not raw:
            return []
        if len(raw) > 65536:
            raise RuntimeError('Compute lock contains oversized process ownership records')
        try:
            records = json.loads(raw)
            if not isinstance(records, list):
                raise ComputeShutdownError('An earlier compute shutdown requires independent cleanup verification')
            processes = []
            seen = set()
            for record in records:
                if not isinstance(record, dict) or set(record) != set(_Process.__dataclass_fields__):
                    raise ValueError()
                for field in ('pid', 'parent', 'group', 'uid'):
                    minimum = 1 if field in ('pid', 'group') else 0
                    if type(record[field]) is not int or not minimum <= record[field] <= 2**31 - 1:
                        raise ValueError()
                for field, limit in (('started', 128), ('command', 65536)):
                    value = record[field]
                    if (not isinstance(value, str) or not value.strip() or len(value) > limit
                            or any(char in value for char in ('\x00', '\r', '\n'))):
                        raise ValueError()
                if record['pid'] in seen:
                    raise ValueError()
                seen.add(record['pid'])
                processes.append(_Process(**record))
            return processes
        except (TypeError, ValueError):
            raise RuntimeError('Compute lock contains invalid process ownership records') from None

    def _remember(self, processes):
        # Retain descendants across a failed shutdown, including orphaned runners.
        raw = json.dumps([vars(process) for process in processes]).encode()
        os.lseek(self.lock, 0, os.SEEK_SET)
        os.ftruncate(self.lock, 0)
        os.write(self.lock, raw)
        os.fsync(self.lock)

    def stop(self):
        try:
            self._stop()
        except (RuntimeError, OSError, KeyboardInterrupt, SystemExit) as err:
            if isinstance(err, ComputeShutdownError):
                raise
            raise ComputeShutdownError(str(err)) from err

    def _stop(self):
        deadline = time.monotonic() + self.policy.shutdown_timeout
        loaded, pid = self._service()
        processes = _processes()
        scoped = {p.pid: p for p in self._remembered()
                  if p.pid in processes and _same_process(p, processes[p.pid])}
        if pid is not None:
            scoped[pid] = self._managed(pid, processes)
            descendants = {pid}
            while True:
                children = {p.pid for p in processes.values() if p.parent in descendants} - descendants
                if not children:
                    break
                descendants.update(children)
            for child in descendants:
                process = processes[child]
                if process.uid != os.getuid():
                    raise RuntimeError('Ollama descendant ownership could not be verified')
                scoped[child] = process
        groups = {process.group for process in scoped.values()}
        self._remember(scoped.values())
        if loaded:
            try:
                os.killpg(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        while True:
            loaded, _ = self._service()
            processes = _processes()
            for process in processes.values():
                if process.group in groups and process.uid == os.getuid():
                    scoped[process.pid] = process
            self._remember(scoped.values())
            alive = [p.pid for p in scoped.values() if p.pid in processes and _same_process(p, processes[p.pid])]
            if not loaded and not alive and not self._port_open():
                self._remember([])
                return
            if time.monotonic() >= deadline:
                raise ComputeShutdownError(f'Ollama shutdown was not confirmed; remaining owned PIDs: {alive}', pids=alive)
            time.sleep(.05)

    def _ready(self):
        connection = http.client.HTTPConnection(*self.policy.endpoint, timeout=.5)
        try:
            connection.request('GET', '/api/ps')
            response = connection.getresponse()
            raw = response.read(65537)
            if response.status != 200 or len(raw) > 65536:
                return False
            body = json.loads(raw)
            if not isinstance(body, dict) or not isinstance(body.get('models'), list):
                return False
            if body['models']:
                raise RuntimeError('The managed Ollama service loaded a model before acquiring its compute phase')
            return True
        except (OSError, http.client.HTTPException, ValueError):
            return False
        finally:
            connection.close()

    def start(self):
        deadline = time.monotonic() + self.policy.startup_timeout
        proc = subprocess.Popen([str(self.policy.executable), 'serve'],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                start_new_session=True)
        self._proc = proc
        while True:
            if proc.poll() is not None:
                raise RuntimeError('Managed Ollama exited during startup')
            try:
                self._remember([self._managed(proc.pid, _processes())])
            except RuntimeError:
                pass  # Not visible in the process table yet; retry next pass.
            if self._ready():
                return
            if time.monotonic() >= deadline:
                raise RuntimeError('Managed Ollama did not become ready before the startup timeout')
            time.sleep(.05)


def _open_lock(path, timeout):
    import fcntl

    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    except OSError as err:
        raise RuntimeError(f'Cannot open compute lock: {err.strerror}') from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise RuntimeError('Compute lock must be a regular owned file without other writers')
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError('Another Subzero process still owns the compute phase') from None
                time.sleep(.05)
    except BaseException:
        os.close(fd)
        raise


def _poison(lock, kind, error):
    global _blocked
    _blocked = (lock, str(error))
    if error.pids:
        try:
            processes = _processes()
            records = [vars(processes[pid]) for pid in error.pids if pid in processes]
        except RuntimeError:
            records = {'unverified_phase': kind}
    else:
        records = {'unverified_phase': kind}
    raw = json.dumps(records).encode()
    os.lseek(lock, 0, os.SEEK_SET)
    os.ftruncate(lock, 0)
    os.write(lock, raw)
    os.fsync(lock)


def compute_lease_fd():
    """Return the active lock descriptor to retain with a native child's pass_fds.

    The child shares the flock, so a crashed parent cannot release live compute.
    """
    if _blocked is not None:
        raise ComputeShutdownError('Compute remains blocked after an unverified shutdown')
    active = getattr(_owner, 'phase', None)
    if active is not None:
        return active[3]
    if _load_policy() is not None:
        raise RuntimeError('A native child lease requires an active compute phase')
    return None


def _release_idle_compute():
    """Release only a managed daemon whose cooperative compute lease is idle."""
    if _blocked is not None or getattr(_owner, 'phase', None) is not None or not _gate.acquire(blocking=False):
        return
    lock = None
    try:
        policy = _load_policy()
        if policy is None:
            return
        try:
            lock = _open_lock(policy.lock_path, 0)
        except RuntimeError:
            return
        try:
            _Lifecycle(policy, lock).stop()
        except ComputeShutdownError as err:
            retained, lock = lock, None
            try:
                _poison(retained, 'ollama', err)
            except OSError:
                os.fchmod(retained, 0)
                raise
            raise
    finally:
        if lock is not None:
            os.close(lock)
        _gate.release()


@contextmanager
def compute_phase(kind, *, ollama_url=None, start_ollama=True):
    """Yield whether strict ownership is active, releasing services before handoff.

    Callers must wait for native children to exit before leaving their phase.
    An Ollama release-only phase skips startup while retaining shutdown checks.
    """
    if _blocked is not None:
        raise ComputeShutdownError('Compute remains blocked after an unverified shutdown')
    if kind not in ('ollama', 'vision', 'whisper'):
        raise ValueError('Unknown Subzero compute phase')
    if not isinstance(start_ollama, bool) or (not start_ollama and kind != 'ollama'):
        raise ValueError('Only an Ollama release phase can skip service startup')
    active = getattr(_owner, 'phase', None)
    if active:
        if active[0] != kind:
            raise RuntimeError('A nested compute phase cannot switch compute kinds')
        if kind == 'ollama' and start_ollama and not active[2]:
            raise RuntimeError('A nested compute phase cannot start a release-only service')
        if ollama_url is not None and _endpoint(ollama_url) != active[1].endpoint:
            raise RuntimeError('Ollama URL differs from the managed compute policy')
        yield True
        return
    if start_ollama:
        check_compute_pressure()
    policy = _load_policy()
    if policy is None:
        yield False
        return
    if ollama_url is not None and _endpoint(ollama_url) != policy.endpoint:
        raise RuntimeError('Ollama URL differs from the managed compute policy')
    timeout = policy.startup_timeout + policy.shutdown_timeout
    if not _gate.acquire(timeout=timeout):
        raise RuntimeError('Another Subzero thread still owns the compute phase')
    lock = None
    try:
        if _blocked is not None:
            raise ComputeShutdownError('Compute remains blocked after an unverified shutdown')
        lock = _open_lock(policy.lock_path, timeout)
        if start_ollama:
            check_compute_pressure()
        lifecycle = _Lifecycle(policy, lock)
        lifecycle.stop()
        try:
            if kind == 'ollama' and start_ollama:
                lifecycle.start()
            _owner.phase = (kind, policy, start_ollama, lock)
            try:
                yield True
            finally:
                _owner.phase = None
        finally:
            if kind == 'ollama':
                lifecycle.stop()
    except ComputeShutdownError as err:
        if lock is not None:
            retained = lock
            lock = None
            try:
                _poison(retained, kind, err)
            except OSError as receipt_error:
                try:
                    os.fchmod(retained, 0)
                except OSError:
                    pass
                raise ComputeShutdownError('Compute remains locked; failed to record unverified shutdown') from receipt_error
        raise
    finally:
        if lock is not None:
            os.close(lock)
        _gate.release()
