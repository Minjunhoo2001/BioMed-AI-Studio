
# Execute in a fresh Python process to avoid Windows notebook event-loop conflicts.
import asyncio, json, os, sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main(server, name, args):
    params=StdioServerParameters(command=sys.executable,args=[server],env={**os.environ,"PYTHONIOENCODING":"utf-8","PYTHONUNBUFFERED":"1"})
    with open(Path(__file__).resolve().parent.parent / "mcp_server.log","a",encoding="utf-8") as log:
        async with stdio_client(params,errlog=log) as (reader,writer):
            async with ClientSession(reader,writer) as session:
                await session.initialize()
                names=[t.name for t in (await session.list_tools()).tools]
                if name=="__list__": return {"tools":names}
                if name not in names: raise ValueError("Tool not advertised")
                result=await session.call_tool(name,args)
                if result.isError: raise RuntimeError("MCP call failed")
                structured=getattr(result,"structuredContent",None)
                if isinstance(structured,dict):
                    return structured
                texts=[x.text for x in result.content if getattr(x,"type",None)=="text"]
                if len(texts)==1: return json.loads(texts[0])
                raise ValueError("Unexpected MCP result")

if __name__=="__main__":
    server,name=sys.argv[1:3]
    args=json.loads(sys.stdin.read())
    output=asyncio.run(main(server,name,args))
    print(json.dumps(output,ensure_ascii=True))
