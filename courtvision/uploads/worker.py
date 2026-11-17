"""One cancellable process per preparation or analysis job."""
import argparse
import os
from pathlib import Path
import traceback
import sys
import threading
import time
from .storage import Store, read, sha


class Cancelled(Exception):
    pass


def execute(store, kind, key):
    folder = store.path(kind, key)
    cache = store.root / 'runtime_cache'
    cache.mkdir(exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(cache / 'ultralytics'))
    os.environ.setdefault('MPLCONFIGDIR', str(cache / 'matplotlib'))
    def check():
        if (folder / 'cancel').exists():
            raise Cancelled()
    def progress(**fields):
        check()
        store.status(folder, 'preparing' if kind == 'uploads' else 'running', **fields)
    try:
        check()
        if kind == 'uploads':
            from .media import prepare
            info = read(folder / 'manifest.json')
            progress(stage='Opening video')
            media = prepare(folder / info['source_file'], folder, progress, check)
            check()
            store.status(folder, 'ready', media=media, fraction=1, stage='Ready for setup')
        else:
            from .pipeline import run_analysis
            run_analysis(store, folder, progress, check)
            check()
            store.status(folder, 'completed', fraction=1, stage='Ready to review',
                         checksums_sha256=sha(folder / 'checksums.json'))
    except Cancelled:
        store.status(folder, 'cancelled', stage='Cancelled; original upload retained')
    except Exception as exc:
        (folder / 'error.log').write_text(traceback.format_exc(), encoding='utf-8')
        store.status(folder, 'failed', error=str(exc), stage='Could not complete; correct the settings/assets and create a new run')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root')
    parser.add_argument('kind', choices=['uploads', 'runs'])
    parser.add_argument('key')
    parser.add_argument('--parent-pid', type=int)
    args = parser.parse_args()
    if args.parent_pid is not None:
        # psutil checks process identity as well as PID reuse. Avoid stdin-pipe
        # monitoring: Windows launcher/stdio combinations can stall startup.
        import psutil
        try:
            parent = psutil.Process(args.parent_pid)
        except psutil.NoSuchProcess:
            os._exit(3)
        def parent_closed():
            while True:
                if not parent.is_running():
                    os._exit(3)
                time.sleep(.5)
        threading.Thread(target=parent_closed, daemon=True).start()
    execute(Store(Path(args.root)), args.kind, args.key)


if __name__ == '__main__':
    main()
