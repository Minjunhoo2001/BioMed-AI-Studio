import time
import httpx

class AgentResponseError(ValueError):
    pass

class DiagnosticAgent:
    model = "qwen3:4b"
    def __init__(self, variant="candidate", transport=None):
        if variant not in {"baseline", "candidate"}:
            raise ValueError("Unknown variant")
        self.variant, self.transport = variant, transport
        self.events = []
        self.turn = 0

    def chat(self, messages, tools):
        self.turn += 1
        # Baseline reproduces the lesson 04 provider settings exactly.
        budgets = [768] if self.variant == "baseline" else [2048, 4096]
        for i, budget in enumerate(budgets, 1):
            event = {"turn":self.turn,"attempt":i,"num_predict":budget,
                     "n_messages":len(messages),"last_role":messages[-1].get("role"),
                     "http_status":None,"status":"error"}
            start = time.perf_counter()
            try:
                with httpx.Client(timeout=120, trust_env=False, transport=self.transport) as client:
                    r = client.post("http://127.0.0.1:11434/api/chat", json={
                        "model":self.model,"messages":messages,"tools":tools,
                        "stream":False,"think":False,
                        "options":{"temperature":0,"num_ctx":8192,"num_predict":budget}})
                    event["http_status"] = r.status_code
                    r.raise_for_status()
                    data = r.json()
                if not isinstance(data, dict):
                    raise AgentResponseError("Non-object response")
                reason = data.get("done_reason")
                event["done_reason"] = reason if reason in ("stop", "length", "load", "unload", None) else "other"
                for key in ("eval_count","prompt_eval_count"):
                    if type(data.get(key)) is int: event[key] = data[key]
                msg = data.get("message")
                if isinstance(msg, dict):
                    event["content_chars"] = len(str(msg.get("content") or ""))
                    event["thinking_chars"] = len(str(msg.get("thinking") or ""))
                    calls = msg.get("tool_calls") or []
                    event["n_tool_calls"] = len(calls) if isinstance(calls,list) else None
                if reason == "length":
                    event["status"] = "truncated"
                    if i < len(budgets):
                        continue  # Same model turn; no tool has been executed.
                    raise AgentResponseError("Truncated model response")
                if not isinstance(msg, dict): raise AgentResponseError("Invalid message")
                if self.variant == "candidate":
                    if msg.get("role", "assistant") != "assistant":
                        raise AgentResponseError("Invalid assistant role")
                    if not isinstance(msg.get("tool_calls") or [], list):
                        raise AgentResponseError("Invalid tool call list")
                    if msg.get("content") is not None and not isinstance(msg["content"], str):
                        raise AgentResponseError("Invalid assistant content")
                    msg = {**msg, "role":"assistant", "content":msg.get("content") or ""}
                    if not msg.get("tool_calls") and not msg["content"].strip():
                        raise AgentResponseError("Empty assistant response")
                event["status"] = "ok"
                return msg
            except Exception as exc:
                event["error_type"] = type(exc).__name__
                if isinstance(exc, AgentResponseError): event["reason"] = str(exc)
                raise
            finally:
                event["seconds"] = round(time.perf_counter()-start,3)
                self.events.append(event)
        raise AgentResponseError("No complete response")
