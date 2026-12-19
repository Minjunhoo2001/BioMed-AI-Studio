"""Synthetic example records, not PubMed records or scientific evidence."""
from pathlib import Path
import sqlite3
from contextlib import closing

def create_demo(data):
    data=Path(data); data.mkdir(parents=True,exist_ok=True); path=data/'biomed.db'
    with path.open('xb'): pass  # never overwrite an existing database
    with closing(sqlite3.connect(path)) as conn:
        conn.execute('CREATE TABLE papers(pmid TEXT PRIMARY KEY,title TEXT,abstract TEXT,journal TEXT,year INTEGER,doi TEXT,url TEXT,updated_at TEXT)')
        rows=[('900000001','Synthetic oral microbiome example','This is a synthetic example of oral microbiome measurements, not a scientific finding.','Synthetic teaching data',2025,None,None,'2025-01-01'),('900000002','Synthetic colorectal cancer example','This fictional example concerns colorectal cancer and microbiome sampling.','Synthetic teaching data',2025,None,None,'2025-01-01'),('900000003','Synthetic diabetes example','This fictional example concerns diabetes and metabolic health.','Synthetic teaching data',2025,None,None,'2025-01-01')]
        conn.executemany('INSERT INTO papers VALUES(?,?,?,?,?,?,?,?)',rows); conn.commit()
    (data/'DEMO_ONLY').write_text('Synthetic data only\n',encoding='utf-8')
    return path

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=Path,default=Path(__file__).resolve().parent/'demo_data'); args=p.parse_args()
    print(create_demo(args.data_dir))
