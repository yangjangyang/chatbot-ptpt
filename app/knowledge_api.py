from fastapi import APIRouter
from pydantic import BaseModel
from datetime import datetime

from app.database import (
    get_connection,
    get_all_knowledge_db,
    export_knowledge_to_txt,
    import_knowledge_from_txt,
    get_chat_history,
    delete_chat,
    delete_all_chats,
    get_visitor_history,
    delete_visitor,
    delete_all_chats,

    get_unknown_questions,
    delete_unknown,
    delete_all_unknown,
    get_analytics
)

router = APIRouter()


class Knowledge(BaseModel):
    content: str


@router.get("/api/knowledge")
def get_knowledge():

    return get_all_knowledge_db()


@router.post("/api/knowledge/add")
def add_knowledge(item: Knowledge):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO knowledge(content, created_at)
        VALUES (?, ?)
        """,
        (
            item.content.strip(),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )

    conn.commit()
    conn.close()

    return {
        "success": True
    }
@router.put("/api/knowledge/{knowledge_id}")
def update_knowledge(knowledge_id: int, item: Knowledge):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        UPDATE knowledge
        SET content = ?
        WHERE id = ?
        """,
        (
            item.content.strip(),
            knowledge_id
        )
    )

    conn.commit()
    conn.close()

    return {
        "success": True
    }
@router.delete("/api/knowledge/{knowledge_id}")
def delete_knowledge(knowledge_id: int):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM knowledge
        WHERE id = ?
        """,
        (knowledge_id,)
    )

    conn.commit()
    conn.close()

    return {
        "success": True
    }

import os

@router.post("/api/knowledge/export")
def export_knowledge():

    base_dir = os.path.dirname(__file__)

    file_path = os.path.join(
        base_dir,
        "knowledge.txt"
    )

    print("EXPORT FILE =", file_path)

    export_knowledge_to_txt(file_path)

    return {
        "success": True
    }

@router.post("/api/knowledge/import")
def import_knowledge():

    import_knowledge_from_txt("app/knowledge.txt")

    return {
        "success": True
    }

@router.get("/api/chat-history")
def chat_history():

    return get_chat_history()

@router.delete("/api/chat-history/{chat_id}")
def delete_chat_history(chat_id: int):

    delete_chat(chat_id)

    return {
        "success": True
    }

@router.delete("/api/chat-history")
def delete_all_chat_history():

    delete_all_chats()

    return {
        "success": True
    }

@router.get("/api/visitors")
def visitors():

    return get_visitor_history()


@router.delete("/api/visitors/{visitor_id}")
def remove_visitor(visitor_id: int):

    delete_visitor(visitor_id)

    return {
        "success": True
    }


@router.delete("/api/visitors")
def remove_all_visitors():

    delete_all_visitors()

    return {
        "success": True
    }

@router.get("/api/unknown")
def unknown_list():

    return get_unknown_questions()


@router.delete("/api/unknown/{question_id}")
def delete_unknown_question(question_id: int):

    delete_unknown(question_id)

    return {
        "success": True
    }


@router.delete("/api/unknown")
def delete_all_unknown_questions():

    delete_all_unknown()

    return {
        "success": True
    }

@router.get("/api/analytics")
def analytics():

    return get_analytics()