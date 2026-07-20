import sqlite3
from datetime import datetime

DATABASE = "chatbot.db"


def get_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_database():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS visitors(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ip TEXT,
            visit_time TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_message TEXT,
            bot_reply TEXT,
            message_time TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS unknown_questions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT,
            created_at TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS admin_logs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            action TEXT,
            created_at TEXT
        )
    """)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS knowledge(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        content TEXT NOT NULL,

        created_at TEXT

    )
""")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS admin(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        username TEXT UNIQUE NOT NULL,

        password TEXT NOT NULL

    )
    """)

    cursor.execute(
        "SELECT COUNT(*) FROM admin"
    )

    count = cursor.fetchone()[0]

    if count == 0:

        cursor.execute(
           """
           INSERT INTO admin(
               username,
               password
           )
           VALUES(?, ?)
           """,
           (
               
              "admin",

              "123456"
           )
        )




    conn.commit()
    conn.close()


def add_visitor(ip):
    print("Visitor:", ip)

    conn = get_connection()
    cursor = conn.cursor()

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("Time:", now)

    cursor.execute(
        """
        INSERT INTO visitors(ip, visit_time)
        VALUES (?, ?)
        """,
        (ip, now)
    )

    conn.commit()
    conn.close()


def get_total_visitors():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM visitors")
    total = cursor.fetchone()[0]

    conn.close()

    return total

def get_visitor_history():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            ip,
            visit_time
        FROM visitors
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return [
        {
            "id": row["id"],
            "ip": row["ip"],
            "visit_time": row["visit_time"]
        }
        for row in rows
    ]

def save_message(user_message, bot_reply):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO messages(user_message, bot_reply, message_time)
        VALUES (?, ?, ?)
        """,
        (
            user_message,
            bot_reply,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )

    conn.commit()

    conn.close()


def get_total_messages():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM messages")

    total = cursor.fetchone()[0]

    conn.close()

    return total
def save_unknown_question(question):

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute(
        """
        INSERT INTO unknown_questions(question, created_at)
        VALUES (?, ?)
        """,
        (
            question,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
    )

    conn.commit()

    conn.close()


def get_total_unknown():

    conn = get_connection()

    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM unknown_questions")

    total = cursor.fetchone()[0]

    conn.close()

    return total


def import_knowledge_from_txt(file_path):

    conn = get_connection()
    cursor = conn.cursor()

    # ລຶບຂໍ້ມູນເກົ່າ
    cursor.execute("DELETE FROM knowledge")

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    items = text.split("===")

    for item in items:

        content = item.strip()

        if content == "":
            continue

        cursor.execute(
            """
            INSERT INTO knowledge(content, created_at)
            VALUES (?, ?)
            """,
            (
                content,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
        )

    conn.commit()
    conn.close()

def get_all_knowledge_db():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, content
        FROM knowledge
        ORDER BY id
    """)

    rows = cursor.fetchall()

    conn.close()

    return [
        {
            "id": row["id"],
            "content": row["content"]
        }
        for row in rows
    ]
def get_knowledge_texts():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT content
        FROM knowledge
        ORDER BY id
    """)

    rows = cursor.fetchall()

    conn.close()

    return [
        row["content"]
        for row in rows
    ]

def export_knowledge_to_txt(file_path):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT content
        FROM knowledge
        ORDER BY id
    """)

    rows = cursor.fetchall()

    conn.close()

    with open(file_path, "w", encoding="utf-8") as f:

        for i, row in enumerate(rows):

            f.write(row["content"].strip())

            if i != len(rows) - 1:
                f.write("\n\n===\n\n")

def get_chat_history():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            user_message,
            bot_reply,
            message_time
        FROM messages
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return [
        {
            "id": row["id"],
            "user_message": row["user_message"],
            "bot_reply": row["bot_reply"],
            "message_time": row["message_time"]
        }
        for row in rows
    ]

def delete_chat(chat_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM messages
        WHERE id = ?
        """,
        (chat_id,)
    )

    conn.commit()
    conn.close()

def delete_all_chats():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM messages
    """)

    conn.commit()
    conn.close()

def delete_visitor(visitor_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM visitors
        WHERE id = ?
        """,
        (visitor_id,)
    )

    conn.commit()
    conn.close()


def delete_all_visitors():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM visitors
    """)

    conn.commit()
    conn.close()

def get_unknown_questions():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            id,
            question,
            created_at
        FROM unknown_questions
        ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    conn.close()

    return [
        {
            "id": row["id"],
            "question": row["question"],
            "created_at": row["created_at"]
        }
        for row in rows
    ]


def delete_unknown(question_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        DELETE FROM unknown_questions
        WHERE id = ?
        """,
        (question_id,)
    )

    conn.commit()
    conn.close()


def delete_all_unknown():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        DELETE FROM unknown_questions
    """)

    conn.commit()
    conn.close()

def get_analytics():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM visitors")
    visitors = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM messages")
    messages = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM unknown_questions")
    unknown = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM knowledge")
    knowledge = cursor.fetchone()[0]

    conn.close()

    return {
        "visitors": visitors,
        "messages": messages,
        "unknown": unknown,
        "knowledge": knowledge
    }

def update_admin_password(old_password, new_password):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM admin
        WHERE password = ?
        """,
        (old_password,)
    )

    admin = cursor.fetchone()

    if admin is None:

        conn.close()

        return False

    cursor.execute(
        """
        UPDATE admin
        SET password = ?
        WHERE id = ?
        """,
        (
            new_password,
            admin["id"]
        )
    )

    conn.commit()
    conn.close()

    return True

def check_admin_login(username, password):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT *
        FROM admin
        WHERE username = ?
        AND password = ?
        """,
        (
            username,
            password
        )
    )

    admin = cursor.fetchone()

    conn.close()

    return admin is not None