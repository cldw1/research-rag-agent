"""python -m web --port 8000; one loopback process owns its workspace."""

import argparse
from pathlib import Path


def main():
    import uvicorn
    from dotenv import load_dotenv
    from web.app import create_app

    load_dotenv(Path(__file__).resolve().parents[1]/'.env',override=False)
    parser=argparse.ArgumentParser(description='Research RAG Agent 科研工作台')
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--data-dir',type=Path)
    args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error('端口应为 1024–65535')
    uvicorn.run(create_app(args.data_dir),host='127.0.0.1',port=args.port,log_level='warning',access_log=False)


if __name__=='__main__':
    main()
