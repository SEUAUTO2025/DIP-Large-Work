from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import AgentChatRequest
from app.services.retrieval_service import retrieval_service


router = APIRouter()


@router.post("/chat")
def chat(request: AgentChatRequest, db: Session = Depends(get_db)) -> dict:
    return retrieval_service.agent_chat(
        db,
        request.message,
        top_k=request.top_k,
        clip_model=request.clip_model,
        clip_model_dir=request.clip_model_dir,
    )
