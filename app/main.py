"""Run the local shooting dashboard: python -m app.main --port 8766."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description='CourtVision recorded review, uploaded video analysis and live shooting')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    parser.add_argument('--upload-store', help='Optional isolated upload/run folder (default outputs/upload_workflow_v1).')
    args = parser.parse_args()
    cache = Path(__file__).resolve().parents[1] / 'outputs/runtime_cache'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(cache / 'ultralytics'))
    os.environ.setdefault('MPLCONFIGDIR', str(cache / 'matplotlib'))
    import uvicorn
    from app.recorded.server import create_app
    from courtvision.uploads.storage import Store
    print(f'Open http://127.0.0.1:{args.port} — choose Recorded review, Upload video or Live camera on Shooting analysis.')
    uvicorn.run(create_app(device=args.device, upload_store=Store(args.upload_store) if args.upload_store else None), host='127.0.0.1', port=args.port)


if __name__ == "__main__":
    main()
