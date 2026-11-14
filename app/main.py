"""Run the local shooting dashboard: python -m app.main --port 8766."""
import argparse


def main():
    parser = argparse.ArgumentParser(description='CourtVision recorded review and live shooting')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    args = parser.parse_args()
    import uvicorn
    from app.recorded.server import create_app
    print(f'Open http://127.0.0.1:{args.port} — choose Recorded or Live camera on Shooting analysis.')
    uvicorn.run(create_app(device=args.device), host='127.0.0.1', port=args.port)


if __name__ == "__main__":
    main()
