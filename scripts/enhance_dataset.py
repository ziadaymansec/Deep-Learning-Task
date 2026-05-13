import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "full_dataset.csv"
OUTPUT_PATH = ROOT / "full_dataset_enhanced_with_splits.csv"
SUMMARY_PATH = ROOT / "enhancement_summary.txt"


SUBJECT_KEYWORDS = [
    ("web_development", [
        "web development", "html", "css", "javascript", "react", "angular",
        "node", "wordpress", "website", "frontend", "backend", "php",
    ]),
    ("graphic_design", [
        "graphic design", "photoshop", "illustrator", "logo", "typography",
        "drawing", "painting", "photography", "design", "ui design", "ux",
    ]),
    ("musical_instruments", [
        "musical instruments", "music", "piano", "guitar", "harmonica", "jazz",
        "singing", "instrument", "musical",
    ]),
    ("artificial_intelligence", [
        "artificial intelligence", " ai ", "agent", "agents", "search", "heuristic",
        "minimax", "alpha-beta", "constraint satisfaction", "csp", "knowledge base",
        "logic", "planning", "probabilistic", "bayes", "markov", "reinforcement",
        "neural", "machine learning", "deep learning", "perceptron", "nlp",
        "natural language", "computer vision", "robot", "turing", "hebbian",
    ]),
    ("programming_development", [
        "python", "java", "sql", "database",
        "android", "ios", "software", "programming", "coding",
        "developer", "excel", "wordpress", "app development", "data structures",
    ]),
    ("business_finance", [
        "business", "finance", "accounting", "bookkeeping", "tax", "forex",
        "trading", "stock", "option", "investment", "marketing", "sales",
        "entrepreneur", "management", "retirement", "uber", "lyft",
    ]),
    ("math_statistics", [
        "math", "algebra", "calculus", "geometry", "equation", "statistics",
        "probability", "linear", "matrix", "vector", "graph", "numeric",
    ]),
    ("science", [
        "physics", "chemistry", "biology", "science", "cell", "atom", "energy",
        "force", "molecule", "genetic", "anatomy", "medicine", "medical",
    ]),
    ("language_humanities", [
        "english", "language", "writing", "grammar", "history", "philosophy",
        "literature", "psychology", "communication", "spanish", "french",
    ]),
    ("health_lifestyle", [
        "health", "fitness", "nutrition", "yoga", "meditation", "diet",
        "cooking", "lifestyle", "personal development",
    ]),
]


QUESTION_TYPE_PATTERNS = [
    ("course_subject_lookup", [r"which subject does .* belong to"]),
    ("course_level_lookup", [r"what is the level of"]),
    ("course_price_lookup", [r"what is the price of"]),
    ("course_enrollment_lookup", [r"how many students are enrolled"]),
    ("course_free_paid_lookup", [r"free or paid"]),
    ("beginner_suitability", [r"suitable for beginners"]),
    ("definition", [r"^what is ", r"^what are ", r"^define ", r"meaning of"]),
    ("person_or_entity", [r"^who ", r"^which person", r"^which organization"]),
    ("reasoning_explanation", [r"^why ", r"^how ", r"explain", r"describe"]),
    ("comparison", [r"difference between", r"compare", r"versus", r" vs "]),
    ("fact_recall", [r"^when ", r"^where ", r"^which ", r"^what "]),
]


def clean_text(value):
    return re.sub(r"\s+", " ", (value or "").strip())


def slug(value):
    return re.sub(r"[^a-z0-9]+", " ", clean_text(value).lower()).strip()


def normalize_subject(value):
    text = slug(value)
    if not text:
        return "general_education"

    exact_map = {
        "business finance": "business_finance",
        "web development": "web_development",
        "development": "programming_development",
        "it software": "programming_development",
        "office productivity": "programming_development",
        "musical instruments": "musical_instruments",
        "music": "musical_instruments",
        "graphic design": "graphic_design",
        "design": "graphic_design",
        "photography": "graphic_design",
        "health fitness": "health_lifestyle",
        "personal development": "health_lifestyle",
        "lifestyle": "health_lifestyle",
        "teaching academics": "general_education",
        "language": "language_humanities",
    }
    if text in exact_map:
        return exact_map[text]

    padded = f" {text} "
    for subject, keywords in SUBJECT_KEYWORDS:
        if any(keyword in padded or keyword in text for keyword in keywords):
            return subject
    return "general_education"


def extract_course_title(question):
    q = clean_text(question)
    patterns = [
        r"course\s+(.+?)\s+belong to\?",
        r"course\s+(.+?)\s+free or paid\?",
        r"course\s+(.+?)\s+suitable for beginners\?",
        r"course\s+(.+?)\?",
        r"enrolled in\s+(.+?)\?",
        r"^Is\s+(.+?)\s+suitable for beginners\?",
        r"^Is\s+(.+?)\s+free or paid\?",
    ]
    for pattern in patterns:
        match = re.search(pattern, q, flags=re.IGNORECASE)
        if match:
            return clean_text(match.group(1).strip(" \"'"))
    return ""


def map_level_to_difficulty(level):
    text = slug(level)
    if "beginner" in text:
        return "easy"
    if "intermediate" in text:
        return "medium"
    if "expert" in text or "advanced" in text:
        return "hard"
    if "all levels" in text or text == "all":
        return "mixed"
    return ""


def infer_question_type(question):
    q = slug(question)
    for label, patterns in QUESTION_TYPE_PATTERNS:
        if any(re.search(pattern, q) for pattern in patterns):
            return label
    return "general_qa"


def infer_subject(question, answer, course_subjects):
    question_clean = clean_text(question)
    answer_clean = clean_text(answer)
    q_slug = slug(question_clean)

    if "which subject does" in q_slug and "belong to" in q_slug:
        return normalize_subject(answer_clean)

    course_title = extract_course_title(question_clean)
    if course_title:
        mapped = course_subjects.get(slug(course_title))
        if mapped:
            return mapped

    return normalize_subject(f"{question_clean} {answer_clean}")


def infer_difficulty(question, answer, course_levels):
    question_clean = clean_text(question)
    answer_clean = clean_text(answer)
    q_slug = slug(question_clean)
    a_slug = slug(answer_clean)

    if "what is the level of" in q_slug:
        mapped = map_level_to_difficulty(answer_clean)
        if mapped:
            return mapped

    if "suitable for beginners" in q_slug:
        if a_slug in {"yes", "true"}:
            return "easy"
        if a_slug in {"no", "false"}:
            return "medium"

    course_title = extract_course_title(question_clean)
    if course_title:
        mapped = course_levels.get(slug(course_title))
        if mapped:
            return mapped

    length = len(question_clean.split()) + len(answer_clean.split())
    if infer_question_type(question_clean) in {
        "course_price_lookup", "course_enrollment_lookup", "course_free_paid_lookup",
        "course_subject_lookup", "course_level_lookup", "beginner_suitability",
        "person_or_entity",
    }:
        return "easy"
    if length <= 18:
        return "easy"
    if length <= 55:
        return "medium"
    return "hard"


def tutoring_strategy(question_type, difficulty):
    if question_type.startswith("course_"):
        return "direct_lookup"
    if question_type == "beginner_suitability":
        return "recommendation_guidance"
    if question_type == "definition":
        return "explain_concept"
    if question_type == "reasoning_explanation":
        return "step_by_step_explanation" if difficulty in {"medium", "hard"} else "explain_concept"
    if question_type == "comparison":
        return "compare_and_contrast"
    if difficulty == "hard":
        return "detailed_explanation"
    return "concise_answer"


def stable_sort_key(row_id, question, answer):
    text = f"{row_id}|{question}|{answer}".encode("utf-8", errors="ignore")
    return hashlib.md5(text).hexdigest()


def assign_splits(partial_rows):
    buckets = defaultdict(list)
    for row in partial_rows:
        buckets[(row["subject"], row["difficulty"])].append(row)

    split_by_id = {}
    for bucket_rows in buckets.values():
        ordered = sorted(
            bucket_rows,
            key=lambda row: stable_sort_key(row["row_id"], row["input"], row["target"]),
        )
        count = len(ordered)
        validation_cutoff = int(count * 0.8)
        test_cutoff = int(count * 0.9)
        for position, row in enumerate(ordered):
            if position < validation_cutoff:
                split = "train"
            elif position < test_cutoff:
                split = "validation"
            else:
                split = "test"
            split_by_id[row["row_id"]] = split
    return split_by_id


def read_rows():
    with INPUT_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_course_maps(rows):
    subjects = {}
    levels = {}
    for row in rows:
        question = clean_text(row.get("input", ""))
        answer = clean_text(row.get("target", ""))
        q_slug = slug(question)
        course_title = extract_course_title(question)
        if not course_title:
            continue
        key = slug(course_title)
        if "which subject does" in q_slug and "belong to" in q_slug:
            subjects[key] = normalize_subject(answer)
        elif "what is the level of" in q_slug:
            mapped = map_level_to_difficulty(answer)
            if mapped:
                levels[key] = mapped
    return subjects, levels


def main():
    rows = read_rows()
    course_subjects, course_levels = build_course_maps(rows)

    partial_rows = []
    for idx, row in enumerate(rows, start=1):
        question = clean_text(row.get("input", ""))
        answer = clean_text(row.get("target", ""))
        subject = infer_subject(question, answer, course_subjects)
        difficulty = infer_difficulty(question, answer, course_levels)

        partial_rows.append({
            "row_id": idx,
            "input": question,
            "target": answer,
            "subject": subject,
            "difficulty": difficulty,
        })

    split_by_id = assign_splits(partial_rows)
    enhanced_rows = []
    for row in partial_rows:
        enhanced = dict(row)
        enhanced["data_split"] = split_by_id[row["row_id"]]
        enhanced_rows.append(enhanced)

    fieldnames = [
        "row_id", "input", "target", "subject", "difficulty", "data_split",
    ]
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(enhanced_rows)

    counters = {
        "rows": len(enhanced_rows),
        "subjects": Counter(row["subject"] for row in enhanced_rows),
        "difficulty": Counter(row["difficulty"] for row in enhanced_rows),
        "data_split": Counter(row["data_split"] for row in enhanced_rows),
    }
    lines = [f"Enhanced dataset: {OUTPUT_PATH.name}", f"Rows: {counters['rows']}", ""]
    for name in ["subjects", "difficulty", "data_split"]:
        lines.append(name.replace("_", " ").title() + ":")
        for key, count in counters[name].most_common():
            lines.append(f"  {key}: {count}")
        lines.append("")
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
