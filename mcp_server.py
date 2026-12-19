from pathlib import Path
from contextlib import closing
import os, sqlite3
from mcp.server.fastmcp import FastMCP
mcp=FastMCP('BioMed AI Studio Release')
DB=Path(os.environ['BIOMED_DATA_DIR']).resolve()/'biomed.db'

def connect():
    conn=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True,timeout=5)
    conn.row_factory=sqlite3.Row; conn.execute('PRAGMA query_only=ON'); return conn

@mcp.tool()
def count_papers()->dict:
    with closing(connect()) as conn:
        return {'paper_count':int(conn.execute('SELECT COUNT(*) FROM papers').fetchone()[0]),'table':'papers'}

@mcp.tool()
def get_paper_details(pmid:str)->dict:
    with closing(connect()) as conn:
        row=conn.execute('SELECT pmid,title,abstract,journal,year,doi,url FROM papers WHERE pmid=?',(pmid,)).fetchone()
        return dict(row) if row else {'error':'paper_not_found','pmid':pmid}

if __name__=='__main__': mcp.run(transport='stdio')
