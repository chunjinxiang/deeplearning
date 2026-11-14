"""Run the local recorded review: python -m app.main --port 8766."""
import argparse


def main():
    parser = argparse.ArgumentParser(description='CourtVision saved recorded-video review')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    import uvicorn
    from app.recorded.server import create_app
    print(f'Open http://127.0.0.1:{args.port} — saved results only; no model inference.')
    uvicorn.run(create_app(), host='127.0.0.1', port=args.port)


if __name__ == "__main__":
    main()
