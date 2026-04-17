"""
main.py — Entry Point
----------------------
Launches the Gradio app. This is the only file you run.

Usage:
    python main.py
    python main.py --share          # public gradio.live URL
    python main.py --port 7861      # custom port
"""

import argparse
from gradio_app import build_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AdaIN Style Transfer App")
    parser.add_argument("--share",  action="store_true", help="Create public gradio.live URL")
    parser.add_argument("--port",   type=int, default=7860, help="Port to run on (default: 7860)")
    args = parser.parse_args()

    demo = build_app()
    demo.launch(share=args.share, server_port=args.port)
