
from fastapi import HTTPException
from .schemas import RAGRequest, RAGResponse
from .provider import ModelTimeoutError, ModelUnavailableError, InvalidModelOutputError

def register_rag_route(app, rag_service):
    @app.post(
        "/api/v1/rag/answer",
        response_model=RAGResponse,
        tags=["RAG"],
        summary="Answer a biomedical research question using retrieved literature",
    )
    def rag_answer(request: RAGRequest):
        try:
            return rag_service.answer(request)
        except ModelTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except InvalidModelOutputError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"RAG pipeline unavailable ({type(exc).__name__}). Check local service logs.",
            ) from exc
    return app
