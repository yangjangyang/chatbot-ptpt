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
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from fastapi.responses import FileResponse
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from app.database import (
    init_database,
    add_visitor,
    get_total_visitors,
    save_message,
    get_total_messages,
    save_unknown_question,
    get_total_unknown,
    get_all_knowledge_db,
    import_knowledge_from_txt,
)
from app.knowledge_api import router as knowledge_router
from app.auth import router as auth_router

app = FastAPI()

app.add_middleware(
    SessionMiddleware,
    secret_key="my_super_secret_key_2026"
)

app.include_router(knowledge_router)
app.include_router(auth_router)
BASE_DIR = os.path.dirname(__file__)
templates = Jinja2Templates(directory="app/templates")
init_database()

import_knowledge_from_txt(
    os.path.join(BASE_DIR, "knowledge.txt")
)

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
    "ເອດ":"HIV/AIDs","ເຮດ":"HIV/AIDs",
}

def normalize(t):
    return t.strip().replace("ໍາ","ຳ").replace("ຫລ","ຫຼ")

def apply_synonyms(t):
    """
    ແທນຄຳ synonym ທັງໝົດ — ປ້ອງກັນ self-duplication ໂດຍອັດຕະໂນມັດ
    (ກໍລະນີ value ມີ key ເປັນ substring ຢູ່ແລ້ວ ເຊັ່ນ "ຫອນໄກ່"→"ຫູດຫອນໄກ່"
     ຖ້ານ text ມີ "ຫູດຫອນໄກ່" ຢູ່ແລ້ວ ບໍ່ຄວນ replace ຄືນເປັນ "ຫູດຫູດຫອນໄກ່")
    ວິທີ: ຖ້ານ text ມີ value (ຄຳແທນ) ຢູ່ແລ້ວ ໃນຕຳແໜ່ງດຽວກັນ → skip
    """
    for w, r in SYNONYMS.items():
        if w.lower() == r.lower():
            continue
        pattern = re.compile(re.escape(w), re.IGNORECASE)
        def _safe_replace(m, _r=r):
            start = m.start()
            # ກວດ: ຖ້ານ ຕຳແໜ່ງກ່ອນ match ມີ ສ່ວນທ້າຍຂອງ _r ຢູ່ແລ້ວ (overlap) → skip
            # ຫຼື ຖ້ານ _r ຄຸມ match ນີ້ຢູ່ແລ້ວ (substring relationship) → skip
            context_before = t[max(0, start - len(_r)):start]
            if context_before.lower().endswith(_r[:len(_r)-len(m.group())].lower()) and len(_r) > len(m.group()):
                return m.group()  # ບໍ່ replace, ມັນເປັນ substring ຂອງ pattern ທີ່ຖືກຕ້ອງຢູ່ແລ້ວ
            return _r
        t = pattern.sub(_safe_replace, t)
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
    A) "ຄຳຖາມ\n\nຄຳຕອບ..."  → embed=Q+A, answer=A  (blank line ຄັ່ນ)
    B) "[kw][kw]\nA"         → embed=A, answer=A  (strip keyword)
    C) "A..."                 → embed=A, answer=A  (answer only / definition)
    D) "ຄຳຖາມ:\nຄຳຕອບ..."    → embed=Q+A, answer=A  (1 newline, title ລົງທ້າຍ "ບໍ:"/"ໃດ:"/...)
    """
    p = raw.strip()
    if not p: return None, None

    lines = p.split('\n')

    # B: keyword line
    if re.match(r'^\[.+\]\[.+\]', lines[0].strip()):
        rest = '\n'.join(lines[1:]).strip()
        return rest or None, rest or None

    fi = next((i for i,l in enumerate(lines) if l.strip()), None)
    if fi is None: return p, p
    first = lines[fi].strip()

    # D: ຄຳຖາມ ລົງທ້າຍ pattern ຄຳຖາມ + ":" (ບໍ່ມີ blank line, ມີ \n ດຽວ)
    Q_MARKERS = ["ບໍ:","ໄດ້ບໍ:","ແນວໃດ:","ຫຍັງ:","ຕອນໃດ:","ໃສ:","ໃດ:"]
    is_q_colon = (
        len(first) <= 80
        and first.endswith(':')
        and any(first.endswith(m) for m in Q_MARKERS)
    )
    if is_q_colon and fi+1 < len(lines):
        ai = fi+1
        while ai < len(lines) and not lines[ai].strip(): ai += 1
        answer = '\n'.join(lines[ai:]).strip()
        if answer:
            return first + '\n' + answer, answer

    # A: blank line ຫຼັງ first → Q+A format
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
    is_short_title_with_paren = bool(re.match(r'^[^()]{2,40}\([A-Za-z][^()]{1,30}\)', first)) and len(first) <= 70
    T_OK  = len(first)<=50 and '('not in first and ':'not in first
    Q_OK  = (len(first)<=70
             and (is_short_title_with_paren or '(' not in first[:25])
             and not first.startswith('-')
             and any(first.endswith(e) or e in first[-10:] for e in Q_END))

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
    "ສາເຫດ":    ["ສາເຫດ"],  # specific ── ລົບ "ເກີດຈາກ","ເຊື້ອ" ອອກ ຍ້ອນ ຢູ່ໃນ definition ດ້ວຍ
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
    "ກິນເຫຼົ້າ": ["ກິນເຫຼົ້າ","ດື່ມເຫຼົ້າ","ເຫຼົ້າ"],
    "ດື່ມເຫຼົ້າ": ["ກິນເຫຼົ້າ","ດື່ມເຫຼົ້າ","ເຫຼົ້າ"],
}

# negative keywords — ຖ້ານ passage contain ຄຳນີ້ → block ທັນທີ ເຖິງ intent synonym match
# (ປ້ອງກັນ passage "ຄວາມແຕກຕ່າງ" ຫຼື "ນິຍາມ" mention intent keyword ໂດຍບັງເອີນ)
NEGATIVE_KEYWORDS = {
    "ອາການ":   ["ຄວາມແຕກຕ່າງ","ຕ່າງຈາກ"],
    "ສາເຫດ":   ["ຄວາມແຕກຕ່າງ","ຕ່າງຈາກ"],
    "ການຮັກສາ ": ["ຄວາມແຕກຕ່າງ","ຕ່າງຈາກ"],
    "ປ້ອງກັນ": ["ຄວາມແຕກຕ່າງ","ຕ່າງຈາກ"],
    "ຕິດຕໍ່":  ["ຄວາມແຕກຕ່າງ","ຕ່າງຈາກ"],
}

def _get_query_intent(query: str) -> str:
    """
    ຊອກ intent ໃນ query — ໃຊ້ find_spans() ເຊິ່ງມີ fuzzy fallback ໃນຕົວແລ້ວ
    (ຮັບ typo ເຊັ່ນ 'ກີນເຫຼົ້າ' → 'ກິນເຫຼົ້າ' ໂດຍບໍ່ຕ້ອງເພີ່ມ SYNONYMS ທຸກຄຳ)
    ດັ່ງນັ້ນ ບໍ່ຕ້ອງແກ້ໂຄດ ເມື່ອເພີ່ມ intent/topic ໃໝ່ ໃນ knowledge.txt
    """
    all_keys = sorted(INTENT_SYNONYMS, key=len, reverse=True)
    spans = find_spans(query, all_keys)
    if not spans: return ""
    # ເອົາ intent ທີ່ຍາວສຸດ (specific ສຸດ) ຖ້ານ ມີຫຼາຍ match
    return max(spans, key=lambda s: len(s[2]))[2]

def _is_good_match(query: str, embed: str, score: float) -> bool:
    """
    ກວດວ່າ passage ນີ້ match ກັບ query ຈິງໆ:
    1. score >= THRESHOLD
    2. ຖ້ານ embed ມີ negative keyword (ເຊັ່ນ "ຄວາມແຕກຕ່າງ") → block ທັນທີ
    3. ຖ້ານ query ມີ intent → embed ຕ້ອງ contain intent synonym
    """
    if score < THRESHOLD: return False
    intent = _get_query_intent(query)
    if not intent: return True          # ບໍ່ມີ intent → trust score
    emb_lower = embed.lower()

    # negative check ກ່ອນ — block passage ທີ່ "ຄວາມແຕກຕ່າງ" ໂດຍບໍ່ສົນ synonym match
    negs = NEGATIVE_KEYWORDS.get(intent, [])
    if any(n.lower() in emb_lower for n in negs):
        return False

    syns = INTENT_SYNONYMS.get(intent, [intent])
    return any(s.lower() in emb_lower for s in syns)

def retrieve_one(query: str):
    """
    ຄືນ (score, answer) ທີ່ match ສູງສຸດ
    ຖ້ານ ບໍ່ match → return (0, None)

    Safety checks:
    1. score >= THRESHOLD
    2. _is_good_match(): intent keyword ຕ້ອງຢູ່ໃນ embed (ຖ້ານ intent ຮູ້ຈັກ) + negative keyword block
    """
    q_tokens = [w for w in query.lower().split() if len(w) >= 3]
    qv = model.encode([query], normalize_embeddings=True).astype('float32')
    scores, ids = index.search(qv, 8)

    best_score, best_ans = 0.0, None
    for score, idx in zip(scores[0], ids[0]):
        raw_sc = float(score)
        if raw_sc < THRESHOLD: continue
        ans = answer_texts[int(idx)]
        emb = embed_texts[int(idx)]

        if not _is_good_match(query, emb, raw_sc):
            print(f"  BLOCKED(intent) sc={raw_sc:.3f} | {repr(emb[:50])}")
            continue

        overlap = sum(1 for t in q_tokens if t in emb.lower())
        boosted = raw_sc + min(overlap * 0.03, 0.12)
        if boosted > best_score:
            best_score, best_ans = boosted, ans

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
    "ກິນເຫຼົ້າ","ດື່ມເຫຼົ້າ",
    "ອາການ","ສາເຫດ","ຕິດຕໍ່","ປ້ອງກັນ","ຮັກສາ","ປິ່ນປົວ",
], key=len, reverse=True)

NOISE = ["ຖ້າເປັນ","ຖ້າຕິດ","ຖ້າ","ທີ່ຖ"]

def _lev_ratio(a: str, b: str) -> float:
    """Levenshtein similarity 0-100 (ຄ້າຍ rapidfuzz.fuzz.ratio, ບໍ່ຕ້ອງ install library)"""
    la, lb = len(a), len(b)
    if la == 0 and lb == 0: return 100.0
    if la == 0 or lb == 0:  return 0.0
    dp = [[0]*(lb+1) for _ in range(la+1)]
    for i in range(la+1): dp[i][0] = i
    for j in range(lb+1): dp[0][j] = j
    for i in range(1, la+1):
        for j in range(1, lb+1):
            dp[i][j] = dp[i-1][j-1] if a[i-1]==b[j-1] else 1+min(dp[i-1][j],dp[i][j-1],dp[i-1][j-1])
    return (1 - dp[la][lb]/max(la,lb)) * 100

FUZZY_THRESHOLD = 69  # ≥69% ຄ້າຍ → ຍອມຮັບເປັນ typo (ກວດແລ້ວ HIV vs HPV=67 ບໍ່ confuse)

def find_spans(text, terms):
    """
    ຊອກ exact match ກ່ອນ (ໄວ) → ຖ້ານ ບໍ່ມີ exact ໃດ → fuzzy match (ຮັບ typo)

    ໃຊ້ substring sliding-window (ບໍ່ອີງ word boundary/space) ຍ້ອນພາສາລາວ
    ບໍ່ມີ space ລະຫວ່າງຄຳ — word-level fuzzy ຈະ fail ກັບປະໂຫຍກຍາວຕິດກັນ
    ເຊັ່ນ "ໂລກຫິດກິນເຫຼົ້າໄດ້ບໍ່" (ໝົດປະໂຫຍກນັບເປັນ 1 "word" ບໍ່ມີ space)
    ດັ່ງນັ້ນ ບໍ່ຕ້ອງແກ້ໂຄດ ເມື່ອເພີ່ມ topic/intent ໃໝ່ ໃນ knowledge.txt — fuzzy ຈັດການເອງ

    ສຳຄັນ: sort terms ຕາມຄວາມຍາວ (ຍາວ→ສັ້ນ) ກ່ອນ exact-match scan
    ເພື່ອປ້ອງກັນ substring ສັ້ນ (ເຊັ່ນ "HIV") ແຍ່ງ slot ກ່ອນ substring ຍາວ
    ທີ່ກວມເອົາມັນຢູ່ (ເຊັ່ນ "HIV/AIDs") ເຮັດໃຫ້ໄດ້ 2 topics ແທນ 1
    """
    terms_sorted = sorted(terms, key=len, reverse=True)
    tl = text.lower(); spans = []
    for term in terms_sorted:
        tl_t = term.lower(); i = 0
        while True:
            p = tl.find(tl_t, i)
            if p == -1: break
            e = p + len(term)
            if not any(p < s[1] and e > s[0] for s in spans):
                spans.append((p, e, term))
            i = p + 1

    if spans:
        return sorted(spans, key=lambda x: x[0])

    # ── ບໍ່ມີ exact match ໃດເລີຍ → fuzzy ດ້ວຍ substring sliding-window ──
    for term in terms_sorted:
        tlen = len(term)
        best = None
        for wlen in range(max(1, tlen-2), tlen+3):
            for i in range(len(tl) - wlen + 1):
                window = tl[i:i+wlen]
                score = _lev_ratio(window, term.lower())
                if score >= FUZZY_THRESHOLD and (best is None or score > best[1]):
                    best = (i, i+wlen, score)
        if best:
            p, e, score = best
            if not any(p < s[1] and e > s[0] for s in spans):
                spans.append((p, e, term))

    return sorted(spans, key=lambda x: x[0])

def get_topic(text):
    tl = text.lower()
    for t in sorted(TOPICS, key=len, reverse=True):
        if t.lower() in tl: return t
    return ""

# topics ທີ່ "ບໍ່ນັບ" ສຳລັບ context override — ເປັນວິທີການ (method) ບໍ່ແມ່ນ "ໂລກ"
# ໃຊ້ກັບ _inject_context() ເພື່ອບໍ່ໃຫ້ "ຖົງຢາງ" ໃນຄຳຖາມ override topic ໂລກທີ່ກຳລັງລົມກັນຢູ່
NON_DISEASE_TOPICS = {"ຖົງຢາງ"}

def get_disease_topic(text):
    """ຄືກັນ get_topic() ແຕ່ ບໍ່ນັບ NON_DISEASE_TOPICS (ເຊັ່ນ 'ຖົງຢາງ')"""
    tl = text.lower()
    for t in sorted(TOPICS, key=len, reverse=True):
        if t in NON_DISEASE_TOPICS: continue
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

        # ຖ້ານ topic ທຳອິດ = disease ແລະ topic ທີ 2 = NON_DISEASE_TOPIC (ຖົງຢາງ)
        # → ບໍ່ split, ຍ້ອນ "ຖົງຢາງ" ໃນກໍລະນີນີ້ແມ່ນວິທີການ ບໍ່ແມ່ນ topic ໃໝ່
        # ເຊັ່ນ "ເຫົາໂລນ ໃຊ້ຖົງຢາງປ້ອງກັນໄດ້ບໍ່" ບໍ່ຄວນ split ທີ່ "ຖົງຢາງ"
        if len(topic_spans) >= 2 and topic_spans[0][2] not in NON_DISEASE_TOPICS \
           and all(t in NON_DISEASE_TOPICS for _, _, t in topic_spans[1:]):
            raw.extend(_split_by_intents(seg))
            continue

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
    ຖ້ານ query ບໍ່ມີ "disease topic" → inject topic ຈາກ session ກ່ອນ
    ຕົວຢ່າງ: user ຖາມ "ຫູດຫອນໄກ່ ແມ່ນຫຍັງ" ແລ້ວຖາມ "ອາການ"
    → inject: "ຫູດຫອນໄກ່ ອາການ"

    ໝາຍເຫດ 1: "ຖົງຢາງ" ບໍ່ນັບເປັນ "disease topic" ສຳລັບການ override context
    ຍ້ອນ "ຖົງຢາງ" ເປັນວິທີການ (method) ບໍ່ແມ່ນ "ໂລກ" — ຄຳຖາມ
    "ໃຊ້ຖົງຢາງປ້ອງກັນໄດ້ບໍ່" ຫຼັງຖາມເລື່ອງ "ເຫົາໂລນ" ກ່ອນ ຄວນຍັງໝາຍເຖິງ
    "ຖົງຢາງປ້ອງກັນເຫົາໂລນໄດ້ບໍ່" ບໍ່ແມ່ນປ່ຽນໄປຖາມ "ຖົງຢາງ" ທົ່ວໄປ

    ໝາຍເຫດ 2: ແຕ່ຖ້ານ query ມີ "ຖົງຢາງ" + intent ກ່ຽວວິທີການ (ວິທີໃຊ້, ໃຊ້ຊ້ຳ)
    ຮ່ວມກັນ → ຖືວ່າ query ນີ້ສົມບູນແລ້ວ (ກ່ຽວ "ວິທີໃຊ້ຖົງຢາງ" ໂດຍກົງ ບໍ່ກ່ຽວ disease)
    → ບໍ່ inject disease topic ຈາກ context (ກັນ "ວິທີໃຊ້ຖົງຢາງ" ກາຍເປັນ
    "ຊີຟີລິດ ວິທີໃຊ້ຖົງຢາງ" ທີ່ດຶງ passage ຜິດ)
    """
    SELF_CONTAINED_METHOD_INTENTS = {"ວິທີໃຊ້", "ໃຊ້ຊ້ຳ", "ໃຊ້ຊໍ້າ", "ໃຊ້ໄດ້ບໍ", "ໃຊ້ຄືນ"}

    topic = get_disease_topic(query)
    if topic:
        _last_topic[session_id] = topic
        return query

    # ກວດ self-contained: "ຖົງຢາງ" + method intent ຮ່ວມກັນ → ບໍ່ inject
    has_togyang = "ຖົງຢາງ" in query
    intent = _get_query_intent(query)
    if has_togyang and intent in SELF_CONTAINED_METHOD_INTENTS:
        return query

    prev = _last_topic.get(session_id, "")
    if prev:
        injected = prev + " " + query
        print(f"  CONTEXT inject: {repr(query)} → {repr(injected)}")
        return injected
    return query

@app.post("/chat")
def chat(req: Chat, request: Request):
    msg = req.message.strip()
    if not msg: return {"reply":"ກະລຸນາພິມຄຳຖາມ"}

    ql = normalize(msg).lower()
    if ql in ["hi","hello","ສະບາຍດີ"]:
        return {"reply":"ສະບາຍດີ 😊 ຂ້ອຍແມ່ນ Chatbot ໃຫ້ຄໍາປືກສາຂັ້ນພື້ນຖານກ່ຽວກັບ ພຕພ ມີຫຍັງໃຫ້ຂ້ອຍຊ່ວຍບໍ່😊"}
    if is_gibberish(msg):
        return {"reply":"ຂໍອະໄພ 🙏 ຂ້ອຍບໍ່ເຂົ້າໃຈ ກະລຸນາຖາມໃໝ່"}

    # session id = client IP (ແຍກ context ຕໍ່ຄົນ, ສຳຄັນຕອນມີ user ຫຼາຍຄົນພ້ອມກັນ)
    session_id = request.client.host if request.client else "default"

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

    if not parts:
        reply = "ຂໍອະໄພ 🙏 ຂ້ອຍຍັງບໍ່ມີຂໍ້ມູນນີ້"
        save_message(msg, reply)
        save_unknown_question(msg)
        return {"reply": reply}

    reply = "\n\n─────────────────\n\n".join(parts)

    save_message(msg, reply)

    return {"reply": reply}

# ════════════════════════════════
# 6. STATIC FILES
# ════════════════════════════════
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(BASE_DIR,"static")),
    name="static"
)

@app.get("/")
def home(request: Request):

    ip = request.client.host

    add_visitor(ip)

    return FileResponse(
        os.path.join(BASE_DIR, "static", "index.html")
    )
from fastapi.responses import JSONResponse


@app.get("/api/dashboard")
def dashboard_api():

    return JSONResponse({
        "visitors": get_total_visitors(),
        "messages": get_total_messages(),
        "knowledge": len(get_all_knowledge_db()),
        "unknown": get_total_unknown()
    })

from fastapi.responses import RedirectResponse


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):

    if not request.session.get("admin"):

        return RedirectResponse(
            "/login",
            status_code=302
        )

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={}
    )

@app.get("/chat-history", response_class=HTMLResponse)
async def chat_history(request: Request):

    if not request.session.get("admin"):

        return RedirectResponse(
            "/login",
            status_code=302
        )

    return templates.TemplateResponse(
        request=request,
        name="chat_history.html",
        context={}
    )

@app.get("/visitor-history", response_class=HTMLResponse)
async def visitor_history_page(request: Request):

    if not request.session.get("admin"):

        return RedirectResponse(
            "/login",
            status_code=302
        )

    return templates.TemplateResponse(
        request=request,
        name="visitor_history.html",
        context={}
    )

@app.get("/unknown-questions", response_class=HTMLResponse)
async def unknown_questions_page(request: Request):

    if not request.session.get("admin"):
        return RedirectResponse(
            "/login",
            status_code=302
        )

    return templates.TemplateResponse(
        request=request,
        name="unknown_questions.html",
        context={}
    )

@app.get("/analytics", response_class=HTMLResponse)
async def analytics_page(request: Request):

    if not request.session.get("admin"):
        return RedirectResponse(
            "/login",
            status_code=302
        )

    return templates.TemplateResponse(
        request=request,
        name="analytics.html",
        context={}
    )

@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):

    if not request.session.get("admin"):
        return RedirectResponse(
            "/login",
            status_code=302
        )

    return templates.TemplateResponse(
        request=request,
        name="settings.html",
        context={}
    )