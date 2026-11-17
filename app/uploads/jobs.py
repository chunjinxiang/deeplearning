"""Serialize heavyweight inference; cancel running decoders/models out of process."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import threading
from courtvision.uploads.storage import ROOT, Store, read

ACTIVE = {'receiving', 'queued', 'preparing', 'running', 'cancelling'}


class Jobs:
    def __init__(self, store=None):
        self.store = store or Store()
        self.store.root.mkdir(parents=True, exist_ok=True)
        self.owner = (self.store.root / 'manager.lock').open('a+b')
        try:
            if os.name == 'nt':
                import msvcrt
                if self.owner.seek(0, 2) == 0:
                    self.owner.write(b'0'); self.owner.flush()
                self.owner.seek(0)
                msvcrt.locking(self.owner.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.owner.close()
            raise ValueError('Another dashboard owns this upload store. Stop it, or start with a different --upload-store.') from exc
        self.lock = threading.RLock()
        self.processes = {}
        self.pending = set()
        self.closed = False
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='upload-job')
        # Do not call this against another running server's storage directory.
        for kind in ('uploads', 'runs'):
            for item in self.store.list(kind):
                if item['state'] in ACTIVE:
                    self.store.status(self.store.path(kind, item['id']), 'interrupted',
                                      error='The previous server stopped. Create a new upload/run; partial results were not published.')

    def submit(self, kind, key):
        with self.lock:
            if self.closed:
                raise ValueError('Server is shutting down. Restart and try again.')
            self.pending.add((kind, key))
            self.store.status(self.store.path(kind, key), 'queued', stage='Waiting for local worker', fraction=0)
            self.executor.submit(self._work, kind, key)

    def _work(self, kind, key):
        folder = self.store.path(kind, key)
        try:
            with self.lock:
                if self.closed or (folder / 'cancel').exists():
                    self.store.status(folder, 'cancelled')
                    return
                log = (folder / 'worker.log').open('wb')
                try:
                    process = subprocess.Popen([sys.executable, '-m', 'courtvision.uploads.worker', str(self.store.root), kind, key, '--parent-pid', str(os.getpid())],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
                    self.processes[(kind, key)] = process
                except Exception:
                    log.close()
                    raise
            code = process.wait()
            log.close()
            with self.lock:
                if (folder / 'cancel').exists():
                    self.store.status(folder, 'cancelled', stage='Cancelled; original upload retained')
                elif code or read(folder / 'manifest.json')['state'] in ACTIVE:
                    self.store.status(folder, 'failed', error='Worker exited unexpectedly. Inspect worker.log and available memory; retry with --device cpu.')
        except Exception as exc:
            self.store.status(folder, 'failed', error=str(exc))
        finally:
            with self.lock:
                self.processes.pop((kind, key), None)
                self.pending.discard((kind, key))

    def cancel(self, kind, key):
        with self.lock:
            folder = self.store.path(kind, key)
            info = read(folder / 'manifest.json')
            if info['state'] not in ACTIVE:
                return info
            (folder / 'cancel').touch()
            process = self.processes.get((kind, key))
            if process and process.poll() is None:
                # Windows venv launchers may own a second Python process. Stop
                # the complete job tree, including a model call in that child.
                import psutil
                try:
                    children = psutil.Process(process.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    children = []
                for child in reversed(children):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
                process.terminate()
                process.wait(timeout=10)
                _, alive = psutil.wait_procs(children, timeout=3)
                for child in alive:
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
            return self.store.status(folder, 'cancelled', stage='Cancelled; original upload retained')

    def shutdown(self):
        with self.lock:
            self.closed = True
            for kind, key in list(self.pending):
                self.cancel(kind, key)
        self.executor.shutdown(wait=True, cancel_futures=True)
        if not self.owner.closed:
            self.owner.close()
