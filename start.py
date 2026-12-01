"""Start the local workspace without installing packages or changing secrets."""

import argparse
import threading
import webbrowser
from urllib.request import urlopen


def main():
    parser=argparse.ArgumentParser(description='启动 Research RAG Agent 网页工作台')
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--data-dir', help='指定独立工作区数据目录，不影响现有文献与会话')
    args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error('端口应为 1024–65535')
    url=f'http://127.0.0.1:{args.port}'
    if not args.no_browser:
        def open_when_ready():
            import time
            for _ in range(80):
                try:
                    with urlopen(url+'/api/status',timeout=0.4) as response:
                        if response.status==200:
                            webbrowser.open(url);return
                except OSError:time.sleep(0.25)
        threading.Thread(target=open_when_ready,daemon=True).start()
    print('Research RAG Agent · 科研文献工作台')
    print(f'打开 {url} ，按 Ctrl+C 停止服务。',flush=True)
    import sys
    sys.argv=['web','--port',str(args.port)]
    if args.data_dir:
        sys.argv.extend(['--data-dir', args.data_dir])
    from web.__main__ import main as serve
    serve()


if __name__=='__main__':
    main()
