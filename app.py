import json
import os
import random
import re

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

load_dotenv()

app = Flask(__name__)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_RETRIES = 2  # extra attempts if the model returns invalid output

SYSTEM_PROMPT = """You are a quiz writer for the training team of a property \
(real estate) group in Indonesia. You write multiple-choice quizzes for \
employees such as property agents, sales staff and marketing staff.

Rules:
1. Write every question about the given topic and make it relevant to the \
Indonesian property industry (Jakarta, KPR/mortgage, SHM/HGB titles, BPHTB, \
developers, agents) whenever the topic allows it.
2. Each question has exactly 4 options and exactly ONE correct option.
3. Wrong options must be plausible, not silly or obviously false.
4. Test understanding and judgement, not only memorised trivia. Mix easy, \
medium and hard questions according to the requested difficulty.
5. Never invent specific statistics, laws, prices or dates. If you are not \
sure of a number, write the question about the concept instead.
6. Give a one or two sentence explanation for why the correct answer is right.
7. Write in the requested language.
8. Do not repeat the same idea across questions.
Return only JSON that matches the schema."""

USER_PROMPT_TEMPLATE = """Create a quiz.
Topic: {topic}
Number of questions: {n}
Difficulty: {difficulty}
Language: {language}"""

# Schema passed to Gemini so the response is structured JSON.
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "title": {"type": "STRING"},
        "questions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "question": {"type": "STRING"},
                    "options": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "correct_index": {"type": "INTEGER"},
                    "explanation": {"type": "STRING"},
                },
                "required": ["question", "options", "correct_index", "explanation"],
            },
        },
    },
    "required": ["title", "questions"],
}

DIFFICULTIES = {"easy", "medium", "hard", "mixed"}
LANGUAGES = {"Indonesian", "English"}


class QuizError(Exception):
    """Raised when a quiz cannot be produced."""


def validate_quiz(data, expected_n):
    """Check the model output and fix small problems. Raises QuizError if unusable."""
    if not isinstance(data, dict):
        raise QuizError("Output is not a JSON object")
    questions = data.get("questions")
    if not isinstance(questions, list) or not questions:
        raise QuizError("No questions in output")

    clean = []
    seen = set()
    for i, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            raise QuizError(f"Question {i} is not an object")
        text = str(q.get("question", "")).strip()
        options = q.get("options")
        idx = q.get("correct_index")
        if not text:
            raise QuizError(f"Question {i} is empty")
        if not isinstance(options, list) or len(options) != 4:
            raise QuizError(f"Question {i} must have exactly 4 options")
        options = [str(o).strip() for o in options]
        if any(not o for o in options) or len(set(o.lower() for o in options)) != 4:
            raise QuizError(f"Question {i} has empty or duplicate options")
        if not isinstance(idx, int) or isinstance(idx, bool) or not 0 <= idx <= 3:
            raise QuizError(f"Question {i} has an invalid correct_index")
        key = re.sub(r"\W+", " ", text.lower()).strip()
        if key in seen:
            continue  # drop duplicate questions
        seen.add(key)
        clean.append(
            {
                "question": text,
                "options": options,
                "correct_index": idx,
                "explanation": str(q.get("explanation", "")).strip(),
            }
        )

    if len(clean) < max(1, expected_n - 2):
        raise QuizError(f"Only {len(clean)} valid questions, expected {expected_n}")
    return {"title": str(data.get("title", "Quiz")).strip() or "Quiz", "questions": clean[:expected_n]}


def shuffle_options(quiz):
    """Models tend to put the right answer in the same slot, so shuffle server-side."""
    for q in quiz["questions"]:
        correct = q["options"][q["correct_index"]]
        random.shuffle(q["options"])
        q["correct_index"] = q["options"].index(correct)
    return quiz


def call_gemini(topic, n, difficulty, language):
    """Single call to Gemini. Returns the raw text of the response."""
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise QuizError("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=USER_PROMPT_TEMPLATE.format(topic=topic, n=n, difficulty=difficulty, language=language),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0.7,
        ),
    )
    return response.text


def generate_quiz(topic, n, difficulty, language, caller=call_gemini):
    """Generate, validate and retry. `caller` is injectable so it can be tested without an API key."""
    last_error = None
    for _ in range(MAX_RETRIES + 1):
        try:
            raw = caller(topic, n, difficulty, language)
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
            quiz = validate_quiz(json.loads(raw), n)
            return shuffle_options(quiz)
        except (json.JSONDecodeError, QuizError) as exc:
            last_error = exc
            if isinstance(exc, QuizError) and "GEMINI_API_KEY" in str(exc):
                raise
    raise QuizError(f"Could not get a valid quiz after {MAX_RETRIES + 1} attempts: {last_error}")

@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/generate")
def api_generate():
    body = request.get_json(silent=True) or {}
    topic = str(body.get("topic", "")).strip()
    if len(topic) < 3:
        return jsonify(error="Please enter a topic (at least 3 characters)."), 400
    if len(topic) > 200:
        return jsonify(error="Topic is too long (max 200 characters)."), 400

    try:
        n = int(body.get("num_questions", 10))
    except (TypeError, ValueError):
        n = 10
    n = max(3, min(n, 20))
    difficulty = body.get("difficulty", "mixed")
    language = body.get("language", "Indonesian")
    if difficulty not in DIFFICULTIES:
        difficulty = "mixed"
    if language not in LANGUAGES:
        language = "Indonesian"

    try:
        quiz = generate_quiz(topic, n, difficulty, language)
    except QuizError as exc:
        return jsonify(error=str(exc)), 502
    except Exception as exc:  
        return jsonify(error=f"Gemini request failed: {exc}"), 502
    return jsonify(quiz)


if __name__ == "__main__":
    app.run(debug=True, port=int(os.getenv("PORT", 5000)))
