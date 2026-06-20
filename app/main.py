"""
Chatbot ພຕພ — v13 Clean Rewrite
=================================
GOAL: ຕອບແຕ່ block ທີ່ຖາມ, ບໍ່ຕອບ block ອື່ນທີ່ຄ້າຍກັນ

knowledge.txt format:
  ຄຳຖາມ (optional)

  ຄຳຕອບ...

  ===

  ─────── (separator ພາຍໃນ passage → split ອອກ)
"""
import os, re
import faiss
import numpy as np
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI()
BASE_DIR = os.path.dirname(__file__)

# ════════════════════════════════
# 1. SYNONYMS
# ════════════════════════════════
SYNONYMS = {
    "ເປັນແນວໃດ":"ແມ່ນຫຍັງ","ຄືຫຍັງ":"ແມ່ນຫຍັງ",
    "ເປັນຫຍັງ":"ແມ່ນຫຍັງ","ຫຍັງຄື":"ແມ່ນຫຍັງ",
    "ຍ້ອງໃດ":"ແມ່ນຫຍັງ","ຢ້ອງໃດ":"ແມ່ນຫຍັງ","ຈັ່ງໃດ":"ແມ່ນຫຍັງ",
    "ຫ່ຍັງ":"ຫຍັງ",
    "ຊີເຮັດ":"ຄວນເຮັດ","ຄວນປິ່ນປົວ":"ປິ່ນປົວ",
    "ວິທິ":"ວິທີ","ວີທີ":"ວິທີ",
    "ວິທີຮັກສາ":"ຮັກສາ","ວິທີປ້ອງກັນ":"ປ້ອງກັນ","ວິທີປິ່ນປົວ":"ປິ່ນປົວ",
    "ຕິດແລ້ວ":"ຄວນເຮັດຫຼັງຕິດ","ຖ້າຕິດ":"ຄວນເຮັດຫຼັງຕິດ",
    "ຊີຟີລິກ":"ຊີຟີລິດ","ຊິຟີລິດ":"ຊີຟີລິດ","ຊີຟິລິດ":"ຊີຟີລິດ",
    "ຕ່ມນໍ້າໃສ":"ຕຸ່ມນໍ້າໃສ","ຕ່ມນໍ້ານ":"ຕຸ່ມນໍ້າໃສ","ຕຸ້ມນໍ້າໃສ":"ຕຸ່ມນໍ້າໃສ",
    "ຫອນໄກ່":"ຫູດຫອນໄກ່","ຫອນໄກ້":"ຫູດຫອນໄກ່",
    "syphilis":"ຊີຟີລິດ","gonorrhea":"ໜອງໃນ","chlamydia":"ໜອງໃນທຽມ",
    "herpes":"ຕຸ່ມນໍ້າໃສ","hpv":"ຫູດຫອນໄກ່","scabies":"ໂລກຫິດ",
    "chancroid":"ແຜຮີມອ່ອນ","candidiasis":"ພະຍາດອັກເສບຊ່ອງຄອດ",
    "trichomonas":"ທຣີໂກໂມນັດ","pubic lice":"ເຫົາໂລນ",
    "ເອດ":"HIV","ເຮດ":"HIV","hiv aids":"HIV/AIDs","aids":"HIV/AIDs",
}

def normalize(t):
    return t.strip().replace("ໍາ","ຳ").replace("ຫລ","ຫຼ")

def apply_synonyms(t):
    for w, r in SYNONYMS.items():
        t = re.sub(re.escape(w), r, t, flags=re.IGNORECASE)
    return t

def is_gibberish(t):
    s = t.strip()
    if len(s) < 2: return True
    return len(re.findall(r'[\u0E80-\u0EFFa-zA-Z0-9]', s)) / max(len(s),1) < 0.40

# ════════════════════════════════
# 2. LOAD KNOWLEDGE
# ════════════════════════════════
DIVIDER = re.compile(r'─{5,}')

def extract_qa(raw: str):
    """
    ຮອງຮັບ:
    A) "ຄຳຖາມ\n\nຄຳຕອບ..."  → embed=Q+A, answer=A
    B) "[kw][kw]\nA"         → embed=A, answer=A  (strip keyword)
    C) "A..."                 → embed=A, answer=A  (answer only)
    """
    p = raw.strip()
    if not p: return None, None

    # B: keyword line
    if re.match(r'^\[.+\]\[.+\]', p.split('\n')[0].strip()):
        rest = '\n'.join(p.split('\n')[1:]).strip()
        return rest or None, rest or None

    lines = p.split('\n')
    fi = next((i for i,l in enumerate(lines) if l.strip()), None)
    if fi is None: return p, p
    first = lines[fi].strip()

    # ກວດ blank line ຫຼັງ first → Q+A format
    has_blank = any(
        not lines[i].strip()
        for i in range(fi+1, min(fi+5, len(lines)))
    )
    if not has_blank: return p, p

    ai = fi+1
    while ai < len(lines) and not lines[ai].strip(): ai += 1
    answer = '\n'.join(lines[ai:]).strip()
    if not answer: return p, p

    Q_END = ["ຫຍັງ","ໃດ","ບໍ","ບໍ່","ຊະນິດ","ປະເພດ","ໄດ","ແນວ"]
    T_OK  = len(first)<=50 and '('not in first and ':'not in first
    Q_OK  = len(first)<=60 and '('not in first[:25] and not first.startswith('-') \
            and any(first.endswith(e) or e in first[-10:] for e in Q_END)

    if Q_OK or T_OK:
        return first+'\n'+answer, answer
    return p, p

def load_knowledge(path):
    with open(path, encoding='utf-8') as f:
        raw = f.read()

    embeds, answers = [], []

    if '###' in raw and raw.count('###') > raw.count('==='):
        for block in [b.strip() for b in raw.split('###') if b.strip()]:
            q=a=''; mode=''
            for line in block.splitlines():
                line=line.strip()
                if not line: continue
                up=line.upper()
                if up.startswith('ANSWER'):   mode='a'; continue
                if up.startswith('QUESTION'): mode='q'; continue
                if up.startswith('TITLE'):    mode='t'; continue
                if mode=='q': q+=line+'\n'
                elif mode=='a': a+=line+'\n'
            if a.strip():
                ans=normalize(a.strip())
                q1=normalize(q.strip().split('\n')[0]) if q.strip() else ''
                embeds.append((q1+'\n'+ans) if q1 else ans)
                answers.append(ans)
        print(f"Loaded {len(embeds)} passages (### format)")
        return embeds, answers

    # === format
    for raw_p in raw.split('==='):
        raw_p = raw_p.strip()
        if not raw_p: continue
        # split ─────── ພາຍໃນ passage
        for sub in [s.strip() for s in DIVIDER.split(raw_p) if s.strip()]:
            emb, ans = extract_qa(sub)
            if ans:
                embeds.append(normalize(emb))
                answers.append(normalize(ans))

    print(f"Loaded {len(embeds)} passages (=== format)")
    return embeds, answers

embed_texts, answer_texts = load_knowledge(os.path.join(BASE_DIR,'knowledge.txt'))

# ════════════════════════════════
# 3. FAISS INDEX
# ════════════════════════════════
print("Loading BAAI/bge-m3...")
model = SentenceTransformer("BAAI/bge-m3")
vecs = model.encode(
    embed_texts, normalize_embeddings=True,
    batch_size=32, show_progress_bar=False
).astype('float32')
index = faiss.IndexFlatIP(vecs.shape[1])
index.add(vecs)
print(f"FAISS ready: {index.ntotal} vectors")

THRESHOLD = 0.50

# intent → keywords ທີ່ຕ້ອງຢູ່ໃນ embed ຂອງ passage ທີ່ຕອບ
INTENT_SYNONYMS = {
    "ໃຊ້ຊ້ຳ":   ["ໃຊ້ຊ້ຳ","ໃຊ້ຄືນ","ຊ້ຳ","ຊໍ້າ"],
    "ໃຊ້ຊໍ້າ":  ["ໃຊ້ຊ້ຳ","ໃຊ້ຄືນ","ຊ້ຳ","ຊໍ້າ"],
    "ວິທີໃຊ້":  ["ວິທີໃຊ້","ຂັ້ນຕອນ","ກວດ","ແກະ","ໃສ່","ຖອດ"],
    "ແມ່ນຫຍັງ": ["ແມ່ນ","ໝາຍ","ຄຳນິຍາມ","ໝາຍຄວາມ","ຄື","human","stis","std"],
    # ລົບ "ໜອງ","ເຈັບ" ອອກ ຍ້ອນ ອາດຢູ່ໃນ passage ທຸກຊະນິດ
    "ອາການ":    ["ອາການ","ສະແດງ","ຫຼັງຕິດ","ໄຂ້","ຍ່ຽວແສບ","ຍ່ຽວຂັດ"],
    "ຮັກສາ":    ["ຮັກສາ","ຄວນເຮັດ","ໄປພົບ","ກິນຢາ","arv"],
    "ປ້ອງກັນ":  ["ປ້ອງກັນ","ຫຼີກ","ຫຼຸດ","ສັກ"],
    "ສາເຫດ":    ["ສາເຫດ","ເກີດຈາກ","ເຊື້ອ","bacteria","virus"],
    "ຕິດຕໍ່":   ["ຕິດຕໍ່","ຜ່ານ","ທາງ","ເສັ້ນທາງ"],
    "ປິ່ນປົວ":  ["ປິ່ນປົວ","mg","ຢາ","ສັກ","ກິນ"],
    "ຄວນເຮັດ":  ["ຄວນ","ໄປພົບ","ກວດ","ຮັກສາ"],
    "ຄວນເຮັດຫຼັງຕິດ": ["ຄວນ","ໄປພົບ","ກວດ","ຮັກສາ"],
    "ບໍ່ຄວນ":   ["ບໍ່ຄວນ","ຫ້າມ","ຢ່າ"],
    "ຮ້າຍແຮງ":  ["ຮ້າຍ","ອັນຕະ","ສ່ຽງ"],
    "ຮັກສາໄດ້ບໍ": ["ຮັກສາ","ຫາຍ","ຂາດ"],
    "ຄວາມແຕກຕ່າງ": ["ຕ່າງ","ຕ່າງຈາກ","ຄວາມແຕກ"],
    "ມີຈັກປະເພດ": ["ປະເພດ","ຊະນິດ","ຈຳນວນ","ຈັກ"],
    "ມີຈັກຊະນິດ": ["ປະເພດ","ຊະນິດ","ຈຳນວນ","ຈັກ"],
}

def _get_query_intent(query: str) -> str:
    ql = query.lower()
    for intent in sorted(INTENT_SYNONYMS, key=len, reverse=True):
        if intent in ql: return intent
    return ""

def _is_good_match(query: str, embed: str, score: float) -> bool:
    """
    ກວດວ່າ passage ນີ້ match ກັບ query ຈິງໆ:
    1. score >= THRESHOLD
    2. ຖ້ານ query ມີ intent → embed ຕ້ອງ contain intent synonym
    """
    if score < THRESHOLD: return False
    intent = _get_query_intent(query)
    if not intent: return True          # ບໍ່ມີ intent → trust score
    emb_lower = embed.lower()
    syns = INTENT_SYNONYMS.get(intent, [intent])
    return any(s.lower() in emb_lower for s in syns)

def retrieve_one(query: str):
    """
    ຄືນ (score, answer) ທີ່ match ສູງສຸດ
    ຖ້ານ ບໍ່ match → return (0, None)
    """
    q_tokens = [w for w in query.lower().split() if len(w) >= 3]
    qv = model.encode([query], normalize_embeddings=True).astype('float32')
    scores, ids = index.search(qv, 8)

    best_score, best_ans = 0.0, None
    for score, idx in zip(scores[0], ids[0]):
        sc = float(score)
        if sc < THRESHOLD: continue
        ans = answer_texts[int(idx)]
        emb = embed_texts[int(idx)]
        # keyword boost
        overlap = sum(1 for t in q_tokens if t in emb.lower())
        sc += min(overlap * 0.03, 0.12)
        # strict intent check — block passage ທີ່ "ຄ້າຍ" ແຕ່ ບໍ່ match intent
        if not _is_good_match(query, emb, float(score)):
            print(f"  BLOCKED sc={score:.3f} | {repr(emb[:50])}")
            continue
        if sc > best_score:
            best_score, best_ans = sc, ans

    if best_ans:
        print(f"  PASS sc={best_score:.3f} | Q={repr(query)[:45]}")
    else:
        print(f"  NO MATCH | Q={repr(query)[:45]}")
    return best_score, best_ans

# ════════════════════════════════
# 4. QUERY SPLITTER
# ════════════════════════════════
TOPICS = [
    "HIV","AIDs","HIV/AIDs","ຊີຟີລິດ","ຕຸ່ມນໍ້າໃສ","Herpes",
    "ໜອງໃນແທ້","ໜອງໃນທຽມ","ໜອງໃນ","HPV","ຫູດຫອນໄກ່",
    "ແຜຮີມອ່ອນ","ໂລກຫິດ","ເຫົາໂລນ","ພະຍາດອັກເສບຊ່ອງຄອດ",
    "ທຣີໂກໂມນັດ","ພຕພ","ຖົງຢາງ",
]

INTENTS = sorted([
    "ມີຈັກປະເພດ","ມີຈັກຊະນິດ","ຈັກປະເພດ","ຈັກຊະນິດ",
    "ແມ່ນຫຍັງ","ຮັກສາໄດ້ບໍ","ຖ້າບໍ່ຮັກສາ","ຄວນເຮັດຫຼັງຕິດ",
    "ຄວາມແຕກຕ່າງ","ຮ້າຍແຮງ","ຄວນເຮັດ","ຕ່າງ","ບໍ່ຄວນ",
    "ໃຊ້ຊ້ຳ","ໃຊ້ຊໍ້າ","ວິທີໃຊ້","ໃຊ້ໄດ້ບໍ","ໃຊ້ຄືນ",
    "ອາການ","ສາເຫດ","ຕິດຕໍ່","ປ້ອງກັນ","ຮັກສາ","ປິ່ນປົວ",
], key=len, reverse=True)

NOISE = ["ຖ້າເປັນ","ຖ້າຕິດ","ຖ້າ","ທີ່ຖ"]

def find_spans(text, terms):
    tl = text.lower(); spans = []
    for term in terms:
        tl_t = term.lower(); i = 0
        while True:
            p = tl.find(tl_t, i)
            if p == -1: break
            e = p + len(term)
            if not any(p < s[1] and e > s[0] for s in spans):
                spans.append((p, e, term))
            i = p + 1
    return sorted(spans, key=lambda x: x[0])

def get_topic(text):
    tl = text.lower()
    for t in sorted(TOPICS, key=len, reverse=True):
        if t.lower() in tl: return t
    return ""

def _get_trailing_intent(text: str):
    """ຄືນ intent ທ້າຍ ຖ້ານ ຢູ່ຫຼັງ 40% ຂອງ text"""
    spans = find_spans(text, INTENTS)
    if not spans: return None
    last_s, _, last_ph = spans[-1]
    return last_ph if last_s > len(text) * 0.4 else None

def _has_intent(text: str) -> bool:
    return bool(find_spans(text, INTENTS))

def split_query(text: str) -> list[str]:
    """
    "ພຕພ ແມ່ນຫຍັງ ມີຈັກປະເພດ"     → ["ພຕພ ແມ່ນຫຍັງ", "ພຕພ ມີຈັກປະເພດ"]
    "ພຕພ ແມ່ນຫຍັງ ອາການ ໜອງໃນ"    → ["ພຕພ ແມ່ນຫຍັງ", "ໜອງໃນ ອາການ"]
    "ໜ ແມ່ນຫຍັງ ອາການ ຊ ແມ່ນຫຍັງ" → ["ໜ+def","ໜ+ອາການ","ຊ+def"]
    """
    segments = [s.strip() for s in re.split(r'\s*ແລະ\s*', text, flags=re.IGNORECASE) if s.strip()]
    raw = []

    for seg in segments:
        topic_spans = find_spans(seg, TOPICS)
        if len(topic_spans) >= 2:
            prev=0; first=True; first_t=""; segs_info=[]
            for s, e, t in topic_spans:
                if first: first=False; first_t=t; continue
                chunk = seg[prev:s].strip()
                if chunk: segs_info.append((chunk, _get_trailing_intent(chunk), first_t))
                first_t=t; prev=s
            tail = seg[prev:].strip()
            if tail: segs_info.append((tail, _get_trailing_intent(tail), first_t))

            for i, (chunk, trailing, topic) in enumerate(segs_info):
                # split chunk ດ້ວຍ intents ກ່ອນ
                raw.extend(_split_by_intents(chunk))
                # ຖ້ານ trailing intent → ໃສ່ version ກັບ topic ຕໍ່ໄປ
                if trailing and i+1 < len(segs_info):
                    next_topic = segs_info[i+1][2]
                    q = (next_topic+" "+trailing).strip()
                    if q not in raw: raw.append(q)
        else:
            raw.extend(_split_by_intents(seg))

    # post-process: ລົບ bare-topic ຖ້ານ intent-version ຢູ່ແລ້ວ
    topics_with_intent = {get_topic(q).lower() for q in raw if get_topic(q) and _has_intent(q)}
    result = [q for q in raw if not (get_topic(q) and not _has_intent(q)
                                     and get_topic(q).lower() in topics_with_intent)]
    return [r for r in result if r] or [text]

def _split_by_intents(seg: str) -> list[str]:
    """split "ພຕພ ແມ່ນຫຍັງ ມີຈັກ" → ["ພຕພ ແມ່ນຫຍັງ", "ພຕພ ມີຈັກ"]"""
    spans = find_spans(seg, INTENTS)
    if len(spans) < 2: return [seg]

    topic = get_topic(seg)
    prefix = topic + " " if topic else ""
    result = []

    for i, (s, e, phrase) in enumerate(spans):
        next_s = spans[i+1][0] if i+1 < len(spans) else len(seg)
        if i == 0:
            section = seg[0:next_s].strip()
            # strip noise suffix (ຖ້າເປັນ, ຖ້າຕິດ...)
            sl = section.lower()
            for noise in NOISE:
                ni = sl.rfind(noise)
                if ni > len(section)//2:
                    section = section[:ni].strip(); break
        else:
            section = seg[s:next_s].strip()
            if topic and topic.lower() not in section.lower():
                section = (prefix + section).strip()
        if section: result.append(section)

    return result if len(result) > 1 else [seg]

# ════════════════════════════════
# 5. CHAT ENDPOINT
# ════════════════════════════════
class Chat(BaseModel):
    message: str

# ════ Context Memory ════
# ຈື່ topic ລ່າສຸດ ຕໍ່ session (key=client IP ຫຼື simple global)
_last_topic: dict = {}  # session_id → topic

def _inject_context(query: str, session_id: str) -> str:
    """
    ຖ້ານ query ບໍ່ມີ topic → inject topic ຈາກ session ກ່ອນ
    ຕົວຢ່າງ: user ຖາມ "ຫູດຫອນໄກ່ ແມ່ນຫຍັງ" ແລ້ວຖາມ "ອາການ"
    → inject: "ຫູດຫອນໄກ່ ອາການ"
    """
    topic = get_topic(query)
    if topic:
        # query ມີ topic → update session
        _last_topic[session_id] = topic
        return query
    # query ບໍ່ມີ topic → inject topic ກ່ອນ
    prev = _last_topic.get(session_id, "")
    if prev:
        injected = prev + " " + query
        print(f"  CONTEXT inject: {repr(query)} → {repr(injected)}")
        return injected
    return query

@app.post("/chat")
def chat(req: Chat):
    msg = req.message.strip()
    if not msg: return {"reply":"ກະລຸນາພິມຄຳຖາມ"}

    ql = normalize(msg).lower()
    if ql in ["hi","hello","ສະບາຍດີ"]:
        return {"reply":"ສະບາຍດີ 😊 ຂ້ອຍແມ່ນ Chatbot ຕອບຄຳຖາມ ພຕພ"}
    if is_gibberish(msg):
        return {"reply":"ຂໍອະໄພ 🙏 ຂ້ອຍບໍ່ເຂົ້າໃຈ ກະລຸນາຖາມໃໝ່"}

    # session id = simple per-process (single user) ຫຼື expand ໄດ້
    session_id = "default"

    clean = apply_synonyms(normalize(msg))
    print(f"\n{'='*50}\nUSER: {repr(msg)}\nCLEAN: {repr(clean)}")

    # inject context ກ່ອນ split
    clean = _inject_context(clean, session_id)

    queries = split_query(clean)
    print(f"  queries={queries}")

    # update last topic ຈາກ queries
    for q in queries:
        t = get_topic(q)
        if t: _last_topic[session_id] = t

    parts = []; seen = set()
    for q in queries:
        sc, ans = retrieve_one(q)
        if ans is None: continue
        key = ans[:80]
        if key in seen: continue
        seen.add(key)
        parts.append(ans)

    if not parts: return {"reply":"ຂໍອະໄພ 🙏 ຂ້ອຍຍັງບໍ່ມີຂໍ້ມູນນີ້"}
    return {"reply":"\n\n─────────────────\n\n".join(parts)}

# ════════════════════════════════
# 6. STATIC FILES
# ════════════════════════════════
app.mount("/", StaticFiles(directory=os.path.join(BASE_DIR,"static"), html=True), name="static")