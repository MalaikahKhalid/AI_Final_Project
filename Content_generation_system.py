# ==========================================================
# AI Content Generation System (Colab-Ready, No API Key)
# ==========================================================
import re
from collections import Counter
from typing import List, Dict, Tuple  
# -------------------------
# Configuration
# -------------------------
TOPICS_FILE = "natural_english_10topics_rag_clean.txt"

TARGET_WORDS = {
    "essay": 1000,
    "summary": 400,
    "paragraph": 150,
}

# Abstractive mode for summary/paragraph
ABSTRACTIVE_FOR_SUMMARY_PARAGRAPH = True
ABSTRACTIVE_MODEL_NAME = "sshleifer/distilbart-cnn-12-6"

# Minimal offline stopwords
STOPWORDS = {
    "a","an","the","and","or","but","if","then","else","when","while","where","which","who","whom","whose",
    "to","of","in","on","at","by","for","from","with","about","as","into","through","over","under","between",
    "is","are","was","were","be","been","being","am",
    "do","does","did","doing",
    "have","has","had","having",
    "can","could","may","might","must","shall","should","will","would",
    "this","that","these","those","it","its","they","them","their","we","our","you","your","i","me","my",
    "not","no","nor","so","very","more","most","less","least",
    "also","than","too","such","both","each","some","any","all","many","much","few",
    "there","here","what","why","how","up","down","out","off","again","further",
}

# -------------------------
# Basic Helpers
# -------------------------
def normalize_space(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def tokenize_words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z']+", text.lower())

def word_count(text: str) -> int:
    return len(tokenize_words(text))

def clamp(n: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, n))

def split_sentences(text: str) -> List[str]:
    text = normalize_space(text)
    if not text:
        return []
    sents = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sents if len(s.strip()) > 2]

# -------------------------
# Data Loading
# -------------------------
def load_topics(path: str) -> Dict[str, str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
    except FileNotFoundError:
        return {}

    topics: Dict[str, str] = {}
    parts = re.split(r"^###\s*Topic:\s*", raw, flags=re.MULTILINE)

    for chunk in parts[1:]:
        lines = chunk.splitlines()
        if not lines:
            continue
        topic_name = lines[0].strip()
        content = normalize_space("\n".join(lines[1:]).strip())
        if topic_name and content:
            topics[topic_name] = content

    return topics

# -------------------------
# Extractive Summarization
# -------------------------
def build_word_freq(text: str) -> Counter:
    words = tokenize_words(text)
    words = [w for w in words if w not in STOPWORDS and len(w) > 2]
    return Counter(words)

def sentence_score(sent: str, freq: Counter) -> float:
    words = tokenize_words(sent)
    words = [w for w in words if w not in STOPWORDS and len(w) > 2]
    if not words:
        return 0.0
    raw = sum(freq.get(w, 0) for w in words)
    return raw / (len(words) ** 0.75)

def extractive_summarise(text: str, target_words: int, crux_bias: bool = True) -> str:
    sents = split_sentences(text)
    if not sents:
        return ""
    if target_words >= word_count(text):
        return text

    freq = build_word_freq(text)
    scored: List[Tuple[int, float, str]] = []
    for idx, s in enumerate(sents):
        sc = sentence_score(s, freq)
        if crux_bias and len(sents) >= 6:
            intro_penalty = 1.0 - (0.15 * max(0, (3 - idx)) / 3)
            sc *= intro_penalty
        scored.append((idx, sc, s))

    scored_sorted = sorted(scored, key=lambda x: x[1], reverse=True)
    chosen: List[Tuple[int, str]] = []
    total = 0

    for idx, sc, s in scored_sorted:
        w = word_count(s)
        if w < 6: continue
        if total + w <= target_words or total < int(0.70 * target_words):
            chosen.append((idx, s))
            total += w
        if total >= target_words: break

    chosen_sorted = [s for _, s in sorted(chosen, key=lambda x: x[0])]
    out = normalize_space(" ".join(chosen_sorted))
    words = out.split()
    if len(words) > target_words:
        out = " ".join(words[:target_words]).rstrip(" ,;:-") + "."
    return out

# -------------------------
# Abstractive Summarization
# -------------------------
_SUMMARIZER_PIPE = None

def _lazy_load_summarizer():
    from transformers import pipeline
    return pipeline("summarization", model=ABSTRACTIVE_MODEL_NAME)

def _chunk_text_for_model(text: str, chunk_word_limit: int = 750) -> List[str]:
    sents = split_sentences(text)
    chunks, buf = [], []
    buf_words = 0
    for s in sents:
        w = word_count(s)
        if buf and (buf_words + w > chunk_word_limit):
            chunks.append(" ".join(buf))
            buf, buf_words = [], 0
        buf.append(s)
        buf_words += w
    if buf: chunks.append(" ".join(buf))
    return chunks

def abstractive_summarise(text: str, target_words: int) -> str:
    global _SUMMARIZER_PIPE
    if target_words >= word_count(text): return text
    if _SUMMARIZER_PIPE is None: _SUMMARIZER_PIPE = _lazy_load_summarizer()

    chunks = _chunk_text_for_model(text)
    max_len = max(60, int(target_words * 1.25))
    min_len = max(40, int(target_words * 0.65))
    
    partial = []
    for ch in chunks:
        if word_count(ch) < 80:
            partial.append(ch)
            continue
        out = _SUMMARIZER_PIPE(ch, min_length=min_len, max_length=max_len, do_sample=False)[0]["summary_text"]
        partial.append(out.strip())

    merged = normalize_space(" ".join(partial))
    words = merged.split()
    if len(words) > target_words:
        merged = " ".join(words[:target_words]).rstrip(" ,;:-") + "."
    return merged

# -------------------------
# Logic & UI
# -------------------------
def generate_response(topic_text: str, mode: str, detail: str = "normal") -> str:
    base = TARGET_WORDS[mode]
    original = word_count(topic_text)
    if detail == "elaborate":
        target = clamp(int(base * 1.35), 80, original)
    elif detail == "concise":
        target = clamp(int(base * 0.70), 60, base)
    else:
        target = base

    if mode in ("summary", "paragraph") and ABSTRACTIVE_FOR_SUMMARY_PARAGRAPH:
        try:
            return abstractive_summarise(topic_text, target_words=target)
        except Exception:
            return extractive_summarise(topic_text, target, crux_bias=True)
    return extractive_summarise(topic_text, target, crux_bias=False)

def choose_topic(topics: Dict[str, str]) -> str:
    names = list(topics.keys())
    print("\nAvailable Topics:")
    for i, t in enumerate(names, 1):
        print(f"{i}. {t}")
    choice = input("\nChoose topic (number or name): ").strip()
    if choice.isdigit():
        idx = int(choice)
        return names[idx - 1] if 1 <= idx <= len(names) else ""
    return {k.lower(): k for k in names}.get(choice.lower(), "")

def choose_mode() -> str:
    print("\nChoose output type:\n1) Essay\n2) Summary\n3) Paragraph")
    choice = input("Enter choice (1/2/3): ").strip()
    return {"1": "essay", "2": "summary", "3": "paragraph"}.get(choice, "")

def main():
    print("=== AI Content Generation System ===")
    topics = load_topics(TOPICS_FILE)
    if not topics:
        print(f"Error: {TOPICS_FILE} not found or empty.")
        print("Ensure the .txt file is in the same folder as this script.")
        return

    topic_name = choose_topic(topics)
    if not topic_name: return
    
    mode = choose_mode()
    if not mode: return

    print("\nProcessing... (This may take a moment if downloading ML model)")
    output = generate_response(topics[topic_name], mode)
    print(f"\n--- RESPONSE ---\n\n{output}\n")

    while True:
        cmd = input("Command (elaborate/concise/exit): ").strip().lower()
        if cmd == "exit": break
        if cmd in ("elaborate", "concise"):
            print(f"\n--- {cmd.upper()} ---\n{generate_response(topics[topic_name], mode, cmd)}\n")

if __name__ == "__main__":
    main()
