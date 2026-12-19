from pathlib import Path
import os, sys, argparse, subprocess, socket, time, webbrowser
import httpx
ROOT=Path(__file__).resolve().parent

def ensure_free(port):
    with socket.socket() as s: s.bind(('127.0.0.1',port))

def wait_http(url,proc,seconds=90):
    deadline=time.monotonic()+seconds
    with httpx.Client(timeout=2,trust_env=False) as client:
        while time.monotonic()<deadline:
            if proc.poll() is not None: raise RuntimeError('Service exited; inspect terminal')
            try:
                if client.get(url).status_code==200: return
            except httpx.HTTPError: pass
            time.sleep(.4)
    raise RuntimeError('Local startup timed out')

def stop(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=8)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=8)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=ROOT/'data'); p.add_argument('--no-browser',action='store_true'); args=p.parse_args()
    data=args.data_dir.resolve()
    if not (data/'biomed.db').is_file(): p.error('biomed.db missing; use --data-dir or make_demo_data.py')
    try: ensure_free(8014); ensure_free(8505)
    except OSError: p.error('Port 8014 or 8505 is busy. Stop previous studio with Ctrl+C first.')
    env={**os.environ,'BIOMED_DATA_DIR':str(data),'BIOMED_DEMO_MODE':'1' if (data/'DEMO_ONLY').exists() else '0','PYTHONUTF8':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'}
    backend=frontend=None
    try:
        backend=subprocess.Popen([sys.executable,'-m','uvicorn','release_api:create_app','--factory','--host','127.0.0.1','--port','8014'],cwd=ROOT,env=env)
        wait_http('http://127.0.0.1:8014/ready',backend)
        frontend=subprocess.Popen([sys.executable,'-m','streamlit','run',str(ROOT/'frontend/studio.py'),'--server.address=127.0.0.1','--server.port=8505','--server.headless=true','--browser.gatherUsageStats=false'],cwd=ROOT/'frontend',env=env)
        wait_http('http://127.0.0.1:8505/_stcore/health',frontend)
        print('BioMed AI Studio RC: http://127.0.0.1:8505 (Ctrl+C to stop)',flush=True)
        if not args.no_browser: webbrowser.open('http://127.0.0.1:8505')
        while backend.poll() is None and frontend.poll() is None: time.sleep(.5)
        raise RuntimeError('A service stopped unexpectedly')
    except KeyboardInterrupt: pass
    finally: stop(frontend); stop(backend)

if __name__=='__main__': main()
