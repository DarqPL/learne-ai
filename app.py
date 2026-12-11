import hmac
import json
import logging
import os
import re
import time

from flask import Flask, jsonify, request
import requests

from enrichment_contracts import EnrichmentContractRegistry
import enrichment_http


DEFAULT_RECOMMENDATION_REASON = "Recommended based on recent learning history."
GRAMMAR_ERROR_TYPES = {"GRAMMAR", "SPELLING", "PUNCTUATION", "WORD_CHOICE", "STYLE", "OTHER"}
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
MAX_CANDIDATE_LESSONS = 100
MAX_CANDIDATE_COURSES = 100
MAX_ALLOWED_IDS = 100
MAX_GRAMMAR_INPUT_LENGTH = 2000
DEFAULT_MAX_GRAMMAR_ERRORS = 20
MAX_GRAMMAR_ERROR_FIELD_LENGTH = 500
AI_TUTOR_PRACTICE_TYPES = {"FREE_CHAT", "ROLEPLAY", "WRITING_PRACTICE"}
AI_TUTOR_FEEDBACK_TYPES = {"GRAMMAR", "VOCABULARY", "WORD_CHOICE", "STYLE", "OTHER"}
MAX_AI_TUTOR_TITLE_LENGTH = 120
MAX_AI_TUTOR_MESSAGE_LENGTH = 2000
MAX_AI_TUTOR_RECENT_MESSAGE_LENGTH = 4000
MAX_AI_TUTOR_REPLY_LENGTH = 4000
MAX_AI_TUTOR_FEEDBACK_LENGTH = 1000
MAX_AI_TUTOR_RECENT_MESSAGES = 10
MAX_COURSE_CONTENT_QUESTIONS = 25
MAX_KNOWLEDGE_POINT_LENGTH = 64
MAX_COURSE_CONTENT_OPTIONS = 8
COURSE_RECOMMENDATION_EVIDENCE_SOURCES = {"PLACEMENT", "LEARNING_HISTORY"}
COURSE_RECOMMENDATION_WRITING_NOT_ASSESSED = "NOT_ASSESSED"
PLACEMENT_SKILLS = {"VOCABULARY", "GRAMMAR", "READING", "LISTENING"}
CEFR_LEVELS = {"A1", "A2", "B1", "B2", "C1", "C2"}
MAX_SKILL_PROFILES = 4
MAX_SKILL_PROFILE_CELLS = 6
MAX_SKILL_STATS = 8
MAX_HISTORY_ITEMS = 20
MAX_CANDIDATE_SKILLS = 10
MAX_CANDIDATE_SKILL_LEVELS = 24
MAX_CANDIDATE_TOPICS = 20
MAX_CANDIDATE_KNOWLEDGE_POINTS = 50
MAX_WEAKNESS_LABEL_LENGTH = 200
MAX_RECOMMENDATION_REASON_LENGTH = 500
MAX_CORRELATION_ID_LENGTH = 128
MAX_WEAKNESS_LABELS = 10
COURSE_WRITING_CLAIM_PATTERN = re.compile(r"\b(?:writ(?:e|es|er|ers|ing|ings|ten)|wrote)\b", re.IGNORECASE)
COURSE_CONTENT_COURSE_TYPES = {"COMPREHENSIVE", "GRAMMAR", "VOCABULARY", "LISTENING", "SPEAKING", "READING", "WRITING", "PRONUNCIATION"}
COURSE_CONTENT_SKILL_TYPES = {"READING", "LISTENING", "SPEAKING", "WRITING", "GRAMMAR", "VOCABULARY", "PRONUNCIATION"}
COURSE_CONTENT_QUESTION_TYPES = {
    "MULTIPLE_CHOICE", "FILL_BLANK", "WORD_ORDER", "TRANSLATION", "TRUE_FALSE", "SHORT_ANSWER", "PRONUNCIATION",
}
LLM_TASK_MODEL_ENV = {
    "grammar": "LLM_GRAMMAR_MODEL",
    "ai_tutor": "LLM_AI_TUTOR_MODEL",
    "learning_path": "LLM_LEARNING_PATH_MODEL",
    "course_recommendation": "LLM_COURSE_RECOMMENDATION_MODEL",
    "course_content": "LLM_COURSE_CONTENT_MODEL",
}
LLM_TASK_FALLBACK_ENV = {
    "grammar": "LLM_GRAMMAR_FALLBACK_MODELS",
    "ai_tutor": "LLM_AI_TUTOR_FALLBACK_MODELS",
    "learning_path": "LLM_LEARNING_PATH_FALLBACK_MODELS",
    "course_recommendation": "LLM_COURSE_RECOMMENDATION_FALLBACK_MODELS",
    "course_content": "LLM_COURSE_CONTENT_FALLBACK_MODELS",
}
GENERATION_ENDPOINTS = {
    "/learning-path/generate",
    "/course-recommendations/generate",
    "/grammar-checks/check",
    "/ai-tutor/respond",
    "/course-content/enrich-knowledge-points",
}
INTERNAL_ENDPOINTS = GENERATION_ENDPOINTS | {"/internal/capabilities/course-enrichment"}
ENRICHMENT_PROMPT_HEADER = "X-Enrichment-Prompt-Version"
ENRICHMENT_RESPONSE_HEADER = "X-Enrichment-Response-Version"
DEFAULT_LLM_BASE_URL = "http://9router:20128/v1"
DEFAULT_LLM_TIMEOUT_MS = 8000
DEFAULT_LLM_TEMPERATURE = 0.2
logger = logging.getLogger(__name__)


class LlmConfigurationError(RuntimeError):
    pass


class LlmGenerationError(RuntimeError):
    pass


def build_learning_path_prompt(payload):
    return f"""You are an AI tutor generating a learning path.

Return only valid JSON with this shape:
{{
  "weaknesses": ["short weakness label"],
  "recommendations": [
    {{"lessonId": 123, "score": 0.0, "reason": "short reason"}}
  ]
}}

Rules:
- lessonId must be a number from constraints.allowedLessonIds. Do not return lessonId as a string.
- score must be a number from 0 to 1.
- Do not include markdown, commentary, or extra keys.

Input:
{json.dumps(payload, ensure_ascii=False)}
"""


def build_course_recommendation_prompt(payload):
    return f"""You are an AI tutor ranking approved English courses for a learner.

Return only valid JSON with this shape:
{{
  "weaknesses": ["short weakness label"],
  "recommendations": [
    {{"courseId": 123, "score": 0.0, "reason": "short reason"}}
  ]
}}

Evidence rules:
- Use only the evidence in the input. Do not invent CEFR levels, proficiency bands, weaknesses, or course coverage.
- Candidate skillLevels pair an approved skill with a measured CEFR level; match on skillLevels first. Fall back to skills only when no level matters or no level is stated.
- skillProfiles carry per-skill, per-level cells. A cell with answeredCount equal to 0 was not demonstrated; it is not a weakness. A demonstrated gap requires answeredCount greater than correctCount. Never treat skipped items as weaknesses.
- A skill or level that was not measured is not a weakness. Say nothing about it instead.
- writingStatus is NOT_ASSESSED. Never claim Writing proficiency, a Writing CEFR band, or a Writing weakness, and never recommend a Writing course because of a measured Writing gap.
- When evidenceSource is LEARNING_HISTORY, there is no placement result. Do not state or imply a placement band, placement score, or placement weakness.
- weaknesses must be short labels supported by the supplied skillStats, skillProfiles, or learningHistory. Return an empty weaknesses array when the evidence supports none.

Ranking rules:
- courseId must be a number from constraints.allowedCourseIds. Do not return courseId as a string.
- Do not return any course that is not listed in constraints.allowedCourseIds and candidateCourses.
- Return at most constraints.maxItems recommendations, ordered best fit first.
- score must be a number from 0 to 1.
- Return multiple courses when multiple weaknesses map to different courses.
- Return an empty recommendations array when no candidate fits; never invent a course.
- reason must be short, specific, and grounded in the supplied evidence and candidate coverage.
- Do not include markdown, commentary, or extra keys.

Input:
{json.dumps(payload, ensure_ascii=False)}
"""


def build_grammar_check_prompt(payload):
    return f"""You are an English grammar checker.

Return only valid JSON with this shape:
{{
  "errors": [
    {{
      "errorText": "incorrect span from the original input",
      "errorType": "GRAMMAR",
      "suggestion": "correct replacement text",
      "explanation": "short explanation",
      "startPos": 0,
      "endPos": 5
    }}
  ]
}}

Rules:
- errorType must be one of constraints.allowedErrorTypes.
- startPos and endPos use zero-based, end-exclusive offsets for inputText.
- Return an empty errors array when the input is correct.
- Return at most constraints.maxErrors errors.
- Do not include markdown, commentary, correctedText, overallFeedback, or extra keys.

Input:
{json.dumps(payload, ensure_ascii=False)}
"""


def build_ai_tutor_prompt(payload):
    return f"""You are a friendly native speaker helping an English learner practice.

Return only valid JSON with this shape:
{{
  "replyText": "natural friendly reply that continues the conversation",
  "feedback": {{
    "errorType": "GRAMMAR",
    "originalText": "student phrase with an issue",
    "correctedText": "natural corrected phrase",
    "explanation": "brief supportive explanation"
  }}
}}

Rules:
- Continue the conversation first; do not sound like a strict examiner.
- feedback may be null when no correction is useful.
- practiceType FREE_CHAT means natural conversation.
- practiceType ROLEPLAY means stay in the scenario from title.
- practiceType WRITING_PRACTICE means respond to the writing helpfully and gently.
- feedback.errorType must be one of GRAMMAR, VOCABULARY, WORD_CHOICE, STYLE, OTHER.
- Do not include markdown, commentary, or extra keys.

Input:
{json.dumps(payload, ensure_ascii=False)}
"""


def build_course_content_prompt(payload):
    return f"""You are an AI tutor identifying reusable English learning knowledge points.

Return only valid JSON with this shape:
{{
  "items": [
    {{"questionId": 123, "knowledgePoint": "listening_dates"}}
  ]
}}

Rules:
- Return exactly one item for every input questionId.
- questionId must be a number from the input.
- Use short snake_case labels describing the English skill or language concept.
- Do not include course-specific IDs, names, or long descriptions.
- Keep each knowledgePoint no longer than 64 characters.
- Do not include markdown, commentary, or extra keys.

Input:
{json.dumps(payload, ensure_ascii=False)}
"""


def resolve_model(task_name):
    task_model_env = LLM_TASK_MODEL_ENV.get(task_name)
    if task_model_env:
        task_model = os.environ.get(task_model_env, "").strip()
        if task_model:
            return task_model

    default_model = os.environ.get("LLM_DEFAULT_MODEL", "").strip()
    if default_model:
        return default_model

    return None


def _append_unique_model(models, model):
    normalized = model.strip()
    if normalized and normalized not in models:
        models.append(normalized)


def resolve_models(task_name):
    models = []
    primary_model = resolve_model(task_name)
    if primary_model:
        _append_unique_model(models, primary_model)

    fallback_env = LLM_TASK_FALLBACK_ENV.get(task_name)
    if fallback_env:
        for model in os.environ.get(fallback_env, "").split(","):
            _append_unique_model(models, model)

    return models


def _llm_timeout_seconds():
    raw_timeout = os.environ.get("LLM_TIMEOUT_MS", str(DEFAULT_LLM_TIMEOUT_MS)).strip()
    try:
        timeout_ms = int(raw_timeout)
    except ValueError:
        timeout_ms = DEFAULT_LLM_TIMEOUT_MS
    if timeout_ms <= 0:
        timeout_ms = DEFAULT_LLM_TIMEOUT_MS
    return timeout_ms / 1000


def _llm_chat_completions_url():
    base_url = os.environ.get("LLM_BASE_URL", DEFAULT_LLM_BASE_URL).strip().rstrip("/")
    return f"{base_url}/chat/completions"


def _extract_llm_content(payload):
    try:
        choice = payload["choices"][0]
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise LlmGenerationError("LLM returned invalid response shape") from exc

    if not isinstance(choice, dict):
        raise LlmGenerationError("LLM returned invalid response shape")

    message = choice.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]

    delta = choice.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        return content if isinstance(content, str) else ""

    raise LlmGenerationError("LLM returned invalid response shape")


def _parse_llm_response_text(text):
    stripped = text.strip()
    if not stripped:
        raise ValueError("LLM response was empty")

    if stripped.startswith("data:"):
        chunks = []
        for line in stripped.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data = line.removeprefix("data:").strip()
            if not data or data == "[DONE]":
                continue
            chunks.append(_extract_llm_content(json.loads(data)))
        return "".join(chunks)

    done_marker_index = stripped.find("data: [DONE]")
    if done_marker_index != -1:
        stripped = stripped[:done_marker_index].strip()

    return _extract_llm_content(json.loads(stripped))


def _enrichment_deadline():
    raw = os.environ.get("LLM_ENRICHMENT_BUDGET_MS", "110000")
    try:
        budget = int(raw)
        if not 0 < budget <= 110000:
            raise ValueError()
    except (ValueError, TypeError):
        raise LlmConfigurationError("Enrichment configuration unavailable") from None
    return time.monotonic() + budget / 1000


def generate_llm_text(prompt, task_name, model=None, deadline=None):
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise LlmConfigurationError("LLM_API_KEY is required for generation")

    selected_model = model or resolve_model(task_name)
    if not selected_model:
        raise LlmConfigurationError("LLM model is required for generation")

    if deadline is not None:
        enrichment_http.check_deadline(deadline)
        try:
            raw = enrichment_http.post_json(
                _llm_chat_completions_url(),
                {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                {"model": selected_model, "messages": [{"role": "user", "content": prompt}],
                 "temperature": DEFAULT_LLM_TEMPERATURE},
                deadline=min(deadline, time.monotonic() + _llm_timeout_seconds()),
            )
            enrichment_http.check_deadline(deadline)
            text = _parse_llm_response_text(raw)
            enrichment_http.check_deadline(deadline)
            if not isinstance(text, str) or not text.strip():
                raise ValueError()
            return text
        except enrichment_http.TransportConfigurationError:
            raise LlmConfigurationError("Enrichment configuration unavailable") from None
        except enrichment_http.TransportBusy:
            raise
        except enrichment_http.TransportError:
            enrichment_http.check_deadline(deadline)
            raise LlmGenerationError("LLM generation failed") from None
        except (ValueError, RecursionError, LlmGenerationError):
            enrichment_http.check_deadline(deadline)
            raise LlmGenerationError("LLM generation failed") from None

    try:
        response = requests.post(
            _llm_chat_completions_url(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": selected_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": DEFAULT_LLM_TEMPERATURE,
            },
            timeout=_llm_timeout_seconds(),
        )
        response.raise_for_status()
        try:
            text = _extract_llm_content(response.json())
        except ValueError:
            text = _parse_llm_response_text(getattr(response, "text", ""))
    except requests.RequestException as exc:
        raise LlmGenerationError("LLM generation failed") from exc
    except ValueError as exc:
        raise LlmGenerationError("LLM generation failed") from exc

    if not isinstance(text, str) or not text.strip():
        raise ValueError("LLM response was empty")

    return text


def generate_llm_json(prompt, task_name):
    models = resolve_models(task_name)
    if not models:
        raise LlmConfigurationError("LLM model is required for generation")

    last_error = None
    for model in models:
        try:
            text = generate_llm_text(prompt, task_name, model=model)
            return parse_json_response(text)
        except (json.JSONDecodeError, ValueError, LlmGenerationError) as exc:
            last_error = exc
            logger.warning("LLM model attempt failed task=%s model=%s error=%s", task_name, model, str(exc))

    if isinstance(last_error, json.JSONDecodeError):
        raise last_error
    if isinstance(last_error, ValueError):
        raise last_error
    if isinstance(last_error, LlmGenerationError):
        raise last_error
    raise LlmGenerationError("LLM generation failed")


def generate_valid_llm_result(prompt, task_name, validate_result, deadline=None):
    models = resolve_models(task_name)
    if not models:
        raise LlmConfigurationError("LLM model is required for generation")

    last_error = None
    for model in models:
        try:
            if deadline is not None:
                enrichment_http.check_deadline(deadline)
            kwargs = {"deadline": deadline} if deadline is not None else {}
            text = generate_llm_text(prompt, task_name, model=model, **kwargs)
            if deadline is not None:
                enrichment_http.check_deadline(deadline)
            try:
                parsed = parse_json_response(text)
            except RecursionError:
                if deadline is None:
                    raise
                enrichment_http.check_deadline(deadline)
                raise LlmGenerationError("LLM generation failed") from None
            if deadline is not None:
                enrichment_http.check_deadline(deadline)
            result = validate_result(parsed)
            if deadline is not None:
                enrichment_http.check_deadline(deadline)
            return result
        except (json.JSONDecodeError, ValueError, LlmGenerationError) as exc:
            last_error = exc
            if deadline is not None:
                enrichment_http.check_deadline(deadline)
            else:
                logger.warning("LLM model attempt failed task=%s model=%s error=%s", task_name, model, str(exc))

    if isinstance(last_error, json.JSONDecodeError):
        raise last_error
    if isinstance(last_error, ValueError):
        raise last_error
    if isinstance(last_error, LlmGenerationError):
        raise last_error
    raise LlmGenerationError("LLM generation failed")


def parse_json_response(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("LLM response was empty")

    stripped = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL | re.IGNORECASE)
    if fenced:
        stripped = fenced.group(1).strip()

    return json.loads(stripped)


def _validate_payload(payload):
    if not isinstance(payload, dict):
        return "Request body must be a JSON object"

    candidate_lessons = payload.get("candidateLessons")
    if not isinstance(candidate_lessons, list):
        return "candidateLessons must be an array"
    if not candidate_lessons:
        return "candidateLessons must be a non-empty array"
    if len(candidate_lessons) > MAX_CANDIDATE_LESSONS:
        return "candidateLessons must contain at most 100 items"

    constraints = payload.get("constraints")
    if not isinstance(constraints, dict):
        return "constraints must be an object"

    allowed_lesson_ids = constraints.get("allowedLessonIds")
    if not isinstance(allowed_lesson_ids, list):
        return "constraints.allowedLessonIds must be an array"
    if not allowed_lesson_ids:
        return "constraints.allowedLessonIds must be a non-empty array"
    if len(allowed_lesson_ids) > MAX_ALLOWED_IDS:
        return "constraints.allowedLessonIds must contain at most 100 items"
    if any(not _is_positive_int(lesson_id) for lesson_id in allowed_lesson_ids):
        return "constraints.allowedLessonIds must contain only positive integers"

    return None


COURSE_RECOMMENDATION_TOP_LEVEL_FIELDS = {
    "student",
    "assessmentSummary",
    "skillStats",
    "learningHistory",
    "candidateCourses",
    "constraints",
    "evidenceSource",
    "writingStatus",
    "skillProfiles",
}
COURSE_CANDIDATE_FIELDS = {
    "courseId",
    "title",
    "name",
    "type",
    "level",
    "description",
    "teacherName",
    "enrolled",
    "skills",
    "skillLevels",
    "topics",
    "knowledgePoints",
}


def _validate_course_payload(payload):
    if not isinstance(payload, dict):
        return "Request body must be a JSON object"

    missing_fields = sorted(COURSE_RECOMMENDATION_TOP_LEVEL_FIELDS - set(payload))
    if missing_fields:
        return f"Request is missing required fields: {', '.join(missing_fields)}"
    extra_fields = sorted(set(payload) - COURSE_RECOMMENDATION_TOP_LEVEL_FIELDS)
    if extra_fields:
        return f"Request contains unsupported fields: {', '.join(extra_fields)}"

    error = _validate_course_student(payload["student"])
    if error:
        return error

    evidence_source = payload["evidenceSource"]
    if not isinstance(evidence_source, str) or evidence_source not in COURSE_RECOMMENDATION_EVIDENCE_SOURCES:
        return "evidenceSource must be PLACEMENT or LEARNING_HISTORY"
    if payload["writingStatus"] != COURSE_RECOMMENDATION_WRITING_NOT_ASSESSED:
        return "writingStatus must be NOT_ASSESSED"

    error = _validate_course_learning_history(payload["learningHistory"])
    if error:
        return error
    error = _validate_skill_stats(payload["skillStats"])
    if error:
        return error

    candidate_ids, error = _validate_candidate_courses(payload["candidateCourses"])
    if error:
        return error
    error = _validate_course_constraints(payload["constraints"], candidate_ids)
    if error:
        return error

    profiles = payload["skillProfiles"]
    if not isinstance(profiles, list):
        return "skillProfiles must be an array"
    if len(profiles) > MAX_SKILL_PROFILES:
        return "skillProfiles must contain at most 4 items"

    if evidence_source == "LEARNING_HISTORY":
        if payload["assessmentSummary"] is not None:
            return "LEARNING_HISTORY requests must not include assessmentSummary"
        if payload["student"].get("level") is not None:
            return "LEARNING_HISTORY requests must not include student.level"
        if profiles:
            return "LEARNING_HISTORY requests must not include skillProfiles"
        return None

    summary = payload["assessmentSummary"]
    if not isinstance(summary, dict):
        return "assessmentSummary must be an object for placement evidence"
    error = _validate_assessment_summary(summary)
    if error:
        return error

    return _validate_skill_profiles(profiles)


def _validate_course_student(student):
    if not isinstance(student, dict):
        return "student must be an object"
    if set(student) != {"correlationId", "level"}:
        return "student must contain only correlationId and level"
    correlation_id = student["correlationId"]
    if (
        not isinstance(correlation_id, str)
        or not correlation_id.strip()
        or len(correlation_id.strip()) > MAX_CORRELATION_ID_LENGTH
    ):
        return "student.correlationId must be a non-empty string"
    level = student["level"]
    if level is not None and (not isinstance(level, str) or not level.strip()):
        return "student.level must be a non-empty string or null"
    return None


def _validate_assessment_summary(summary):
    if set(summary) != {"assessmentId", "level", "scorePercent", "completedAt", "totalCorrect", "totalItems"}:
        return "assessmentSummary contains extra or missing fields"
    if not _is_positive_int(summary["assessmentId"]):
        return "assessmentSummary.assessmentId must be a positive integer"
    if summary["level"] is not None and not isinstance(summary["level"], str):
        return "assessmentSummary.level must be a string or null"
    score_percent = summary["scorePercent"]
    if score_percent is not None and (not _is_int(score_percent) or not 0 <= score_percent <= 100):
        return "assessmentSummary.scorePercent must be an integer from 0 to 100 or null"
    if summary["completedAt"] is not None and not isinstance(summary["completedAt"], str):
        return "assessmentSummary.completedAt must be a string or null"
    total_correct = summary["totalCorrect"]
    total_items = summary["totalItems"]
    if total_correct is not None and (not _is_int(total_correct) or total_correct < 0):
        return "assessmentSummary.totalCorrect must be a non-negative integer or null"
    if total_items is not None and (not _is_int(total_items) or total_items < 0):
        return "assessmentSummary.totalItems must be a non-negative integer or null"
    if total_correct is not None and total_items is not None and total_correct > total_items:
        return "assessmentSummary.totalCorrect must not exceed totalItems"
    return None


def _validate_skill_stats(skill_stats):
    if not isinstance(skill_stats, list):
        return "skillStats must be an array"
    if len(skill_stats) > MAX_SKILL_STATS:
        return "skillStats must contain at most 8 items"
    for stat in skill_stats:
        if not isinstance(stat, dict) or set(stat) != {
            "skill", "scorePercent", "attempts", "weakKnowledgePoints", "correctCount", "totalCount",
        }:
            return "skillStats contains an item with extra or missing fields"
        skill = stat["skill"]
        if not isinstance(skill, str) or skill not in COURSE_CONTENT_SKILL_TYPES:
            return "skillStats contains an unsupported skill"
        score_percent = stat["scorePercent"]
        if score_percent is not None and (not _is_int(score_percent) or not 0 <= score_percent <= 100):
            return "skillStats contains an invalid scorePercent"
        attempts = stat["attempts"]
        if attempts is not None and (not _is_int(attempts) or attempts < 0):
            return "skillStats contains an invalid attempts count"
        error = _validate_string_list(
            stat["weakKnowledgePoints"], "skillStats weakKnowledgePoints", MAX_HISTORY_ITEMS
        )
        if error:
            return error
        correct_count = stat["correctCount"]
        total_count = stat["totalCount"]
        if correct_count is not None and (not _is_int(correct_count) or correct_count < 0):
            return "skillStats contains an invalid correctCount"
        if total_count is not None and (not _is_int(total_count) or total_count < 0):
            return "skillStats contains an invalid totalCount"
        if correct_count is not None and total_count is not None and correct_count > total_count:
            return "skillStats correctCount must not exceed totalCount"
    return None


def _validate_course_learning_history(history):
    if not isinstance(history, dict):
        return "learningHistory must be an object"
    if set(history) != {"recentCourseIds", "recentLessonTitles", "weaknesses", "recentCourses"}:
        return "learningHistory contains extra or missing fields"

    recent_course_ids = history["recentCourseIds"]
    if not isinstance(recent_course_ids, list) or len(recent_course_ids) > MAX_HISTORY_ITEMS:
        return "learningHistory.recentCourseIds must be an array with at most 20 items"
    if any(not _is_positive_int(course_id) for course_id in recent_course_ids):
        return "learningHistory.recentCourseIds must contain only positive integers"
    if len(set(recent_course_ids)) != len(recent_course_ids):
        return "learningHistory.recentCourseIds must not contain duplicates"

    error = _validate_string_list(
        history["recentLessonTitles"], "learningHistory.recentLessonTitles", MAX_HISTORY_ITEMS
    )
    if error:
        return error
    error = _validate_string_list(history["weaknesses"], "learningHistory.weaknesses", MAX_HISTORY_ITEMS)
    if error:
        return error

    recent_courses = history["recentCourses"]
    if not isinstance(recent_courses, list) or len(recent_courses) > MAX_HISTORY_ITEMS:
        return "learningHistory.recentCourses must be an array with at most 20 items"
    for course in recent_courses:
        if not isinstance(course, dict) or set(course) != {"courseId", "title", "level"}:
            return "learningHistory.recentCourses contains an item with extra or missing fields"
        if not _is_positive_int(course["courseId"]):
            return "learningHistory.recentCourses contains an invalid courseId"
        if not isinstance(course["title"], str):
            return "learningHistory.recentCourses contains an invalid title"
        if course["level"] is not None and not isinstance(course["level"], str):
            return "learningHistory.recentCourses contains an invalid level"
    return None


def _validate_candidate_courses(candidate_courses):
    if not isinstance(candidate_courses, list):
        return None, "candidateCourses must be an array"
    if not candidate_courses:
        return None, "candidateCourses must be a non-empty array"
    if len(candidate_courses) > MAX_CANDIDATE_COURSES:
        return None, "candidateCourses must contain at most 100 items"

    candidate_ids = set()
    for candidate in candidate_courses:
        if not isinstance(candidate, dict) or set(candidate) != COURSE_CANDIDATE_FIELDS:
            return None, "candidateCourses contains an item with extra or missing fields"
        course_id = candidate["courseId"]
        if not _is_positive_int(course_id):
            return None, "candidateCourses contains an invalid courseId"
        if course_id in candidate_ids:
            return None, "candidateCourses must contain unique courseId values"
        candidate_ids.add(course_id)

        if not isinstance(candidate["title"], str) or not candidate["title"].strip():
            return None, "candidateCourses contains an invalid title"
        if not isinstance(candidate["name"], str) or not candidate["name"].strip():
            return None, "candidateCourses contains an invalid name"
        for field in ("type", "level", "description", "teacherName"):
            if candidate[field] is not None and not isinstance(candidate[field], str):
                return None, f"candidateCourses contains an invalid {field}"
        if not isinstance(candidate["enrolled"], bool):
            return None, "candidateCourses contains an invalid enrolled flag"

        skills = candidate["skills"]
        if not isinstance(skills, list) or len(skills) > MAX_CANDIDATE_SKILLS:
            return None, "candidateCourses contains an invalid skills list"
        if any(not isinstance(skill, str) or skill not in COURSE_CONTENT_SKILL_TYPES for skill in skills):
            return None, "candidateCourses contains an unsupported skill"

        skill_levels = candidate["skillLevels"]
        if not isinstance(skill_levels, list) or len(skill_levels) > MAX_CANDIDATE_SKILL_LEVELS:
            return None, "candidateCourses contains an invalid skillLevels list"
        for skill_level in skill_levels:
            if not isinstance(skill_level, dict) or set(skill_level) != {"skill", "cefrLevel"}:
                return None, "candidateCourses contains an invalid skillLevel"
            if (
                not isinstance(skill_level["skill"], str)
                or skill_level["skill"] not in COURSE_CONTENT_SKILL_TYPES
                or not isinstance(skill_level["cefrLevel"], str)
                or skill_level["cefrLevel"] not in CEFR_LEVELS
            ):
                return None, "candidateCourses contains an invalid skillLevel"

        for field, limit in (("topics", MAX_CANDIDATE_TOPICS), ("knowledgePoints", MAX_CANDIDATE_KNOWLEDGE_POINTS)):
            error = _validate_string_list(candidate[field], f"candidateCourses {field}", limit)
            if error:
                return None, error

    return candidate_ids, None


def _validate_course_constraints(constraints, candidate_ids):
    if not isinstance(constraints, dict):
        return "constraints must be an object"
    if set(constraints) != {"maxItems", "allowedCourseIds"}:
        return "constraints contains extra or missing fields"

    max_items = constraints["maxItems"]
    if max_items is not None and (not _is_int(max_items) or max_items < 1 or max_items > MAX_CANDIDATE_COURSES):
        return "constraints.maxItems must be an integer from 1 to 100"

    allowed_course_ids = constraints["allowedCourseIds"]
    if not isinstance(allowed_course_ids, list):
        return "constraints.allowedCourseIds must be an array"
    if not allowed_course_ids:
        return "constraints.allowedCourseIds must be a non-empty array"
    if len(allowed_course_ids) > MAX_ALLOWED_IDS:
        return "constraints.allowedCourseIds must contain at most 100 items"
    if any(not _is_positive_int(course_id) for course_id in allowed_course_ids):
        return "constraints.allowedCourseIds must contain only positive integers"
    if len(set(allowed_course_ids)) != len(allowed_course_ids):
        return "constraints.allowedCourseIds must not contain duplicates"
    if any(course_id not in candidate_ids for course_id in allowed_course_ids):
        return "constraints.allowedCourseIds must correspond to submitted candidateCourses"
    return None


def _validate_skill_profiles(profiles):
    for profile in profiles:
        if not isinstance(profile, dict) or set(profile) != {
            "skill", "indicativeBand", "confidence", "correctCount", "totalCount",
            "weakKnowledgePoints", "cells",
        }:
            return "skillProfiles contains an item with extra or missing fields"
        if not isinstance(profile["skill"], str) or profile["skill"] not in PLACEMENT_SKILLS:
            return "skillProfiles contains an unsupported skill"
        if not isinstance(profile["indicativeBand"], str) or not profile["indicativeBand"].strip():
            return "skillProfiles contains an invalid indicativeBand"
        if not isinstance(profile["confidence"], str) or not profile["confidence"].strip():
            return "skillProfiles contains an invalid confidence"
        correct_count = profile["correctCount"]
        total_count = profile["totalCount"]
        if not _is_int(correct_count) or correct_count < 0:
            return "skillProfiles contains an invalid correctCount"
        if not _is_int(total_count) or total_count < 0 or correct_count > total_count:
            return "skillProfiles contains an invalid totalCount"
        error = _validate_string_list(
            profile["weakKnowledgePoints"], "skillProfiles weakKnowledgePoints", MAX_HISTORY_ITEMS
        )
        if error:
            return error

        cells = profile["cells"]
        if not isinstance(cells, list) or not 1 <= len(cells) <= MAX_SKILL_PROFILE_CELLS:
            return "skillProfiles contains an invalid cells list"
        for cell in cells:
            if not isinstance(cell, dict) or set(cell) != {
                "skill", "cefrLevel", "correctCount", "totalCount", "passed", "answeredCount",
            }:
                return "skillProfiles contains a cell with extra or missing fields"
            if (
                cell["skill"] != profile["skill"]
                or not isinstance(cell["cefrLevel"], str)
                or cell["cefrLevel"] not in CEFR_LEVELS
            ):
                return "skillProfiles contains an invalid cell skill or cefrLevel"
            cell_correct = cell["correctCount"]
            cell_total = cell["totalCount"]
            answered = cell["answeredCount"]
            if not _is_int(cell_correct) or cell_correct < 0:
                return "skillProfiles contains an invalid cell correctCount"
            if not _is_int(cell_total) or cell_total < 0 or cell_correct > cell_total:
                return "skillProfiles contains an invalid cell totalCount"
            if not _is_int(answered) or answered < 0 or answered > cell_total or cell_correct > answered:
                return "skillProfiles contains an invalid cell answeredCount"
            if not isinstance(cell["passed"], bool):
                return "skillProfiles contains an invalid cell passed flag"
    return None


def _validate_string_list(value, label, limit):
    if not isinstance(value, list) or len(value) > limit:
        return f"{label} must be an array with at most {limit} items"
    if any(not isinstance(item, str) for item in value):
        return f"{label} must contain only strings"
    return None


def _is_positive_int(value):
    return not isinstance(value, bool) and isinstance(value, int) and value > 0


def _is_positive_long(value):
    return _is_positive_int(value) and value <= (2**63 - 1)


def _validate_grammar_payload(payload):
    if not isinstance(payload, dict):
        return "Request body must be a JSON object"

    input_text = payload.get("inputText")
    if not isinstance(input_text, str) or not input_text.strip():
        return "inputText must be a non-empty string"
    if len(input_text.strip()) > MAX_GRAMMAR_INPUT_LENGTH:
        return "inputText must be at most 2000 characters"

    constraints = payload.get("constraints")
    if not isinstance(constraints, dict):
        return "constraints must be an object"

    allowed_error_types = constraints.get("allowedErrorTypes")
    if not isinstance(allowed_error_types, list) or not allowed_error_types:
        return "constraints.allowedErrorTypes must be a non-empty array"
    if any(not isinstance(error_type, str) or error_type not in GRAMMAR_ERROR_TYPES for error_type in allowed_error_types):
        return "constraints.allowedErrorTypes contains an unsupported error type"

    max_errors = constraints.get("maxErrors", DEFAULT_MAX_GRAMMAR_ERRORS)
    if isinstance(max_errors, bool) or not isinstance(max_errors, int) or max_errors < 1 or max_errors > DEFAULT_MAX_GRAMMAR_ERRORS:
        return "constraints.maxErrors must be an integer from 1 to 20"

    return None


def _validate_ai_tutor_payload(payload):
    if not isinstance(payload, dict):
        return "Request body must be a JSON object"

    if payload.get("practiceType") not in AI_TUTOR_PRACTICE_TYPES:
        return "practiceType is invalid"

    title = payload.get("title")
    if not isinstance(title, str) or not title.strip() or len(title.strip()) > MAX_AI_TUTOR_TITLE_LENGTH:
        return "title must be a non-empty string up to 120 characters"

    latest_message = payload.get("latestMessage")
    if (
        not isinstance(latest_message, str)
        or not latest_message.strip()
        or len(latest_message.strip()) > MAX_AI_TUTOR_MESSAGE_LENGTH
    ):
        return "latestMessage must be a non-empty string up to 2000 characters"

    recent_messages = payload.get("recentMessages")
    if not isinstance(recent_messages, list) or len(recent_messages) > MAX_AI_TUTOR_RECENT_MESSAGES:
        return "recentMessages must be an array with at most 10 items"

    for item in recent_messages:
        if not isinstance(item, dict):
            return "recentMessages contains an invalid message"
        message = item.get("message")
        if (
            item.get("senderType") not in {"USER", "AI"}
            or not isinstance(message, str)
            or not message.strip()
            or len(message.strip()) > MAX_AI_TUTOR_RECENT_MESSAGE_LENGTH
        ):
            return "recentMessages contains an invalid message"

    return None


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_course_content_payload(payload):
    if not isinstance(payload, dict):
        return "JSON body must be an object."

    course = payload.get("course")
    if not isinstance(course, dict):
        return "course is required."
    if "questions" not in payload:
        return "questions must contain at least one item."
    if set(payload) != {"course", "questions"}:
        return "Request contains extra or missing top-level fields."
    course_fields = {"id", "name", "description", "type", "level"}
    if set(course) != course_fields:
        return "course contains extra or missing fields."
    questions = payload.get("questions")
    if not isinstance(questions, list) or not questions:
        return "questions must contain at least one item."
    if len(questions) > MAX_COURSE_CONTENT_QUESTIONS:
        return "questions exceeds the maximum batch size."

    course_required_strings = ["name", "description", "type", "level"]
    if not _is_positive_long(course.get("id")):
        return "course.id must be a positive number."
    if any(not isinstance(course.get(field), str) for field in course_required_strings):
        return "course fields must be strings."
    if not course["name"].strip():
        return "course.name must not be blank."
    if course["type"] not in COURSE_CONTENT_COURSE_TYPES:
        return "course.type must be a valid enum value."

    question_required_fields = {
        "questionId", "topicId", "topicOrderIndex", "topicName", "topicDescription",
        "lessonId", "lessonOrderIndex", "lessonTitle", "lessonDescription", "lessonContent",
        "skillType", "questionOrderIndex", "questionType", "questionText", "correctAnswer", "options",
    }
    option_required_fields = {"optionText", "correct", "orderIndex"}
    question_ids = set()
    for question in questions:
        if not isinstance(question, dict):
            return "questions contains an item with missing fields."
        if set(question) != question_required_fields:
            return "questions contains an item with extra or missing fields."
        if question["skillType"] not in COURSE_CONTENT_SKILL_TYPES or question["questionType"] not in COURSE_CONTENT_QUESTION_TYPES:
            return "questions contains an invalid enum value."
        if not isinstance(question, dict) or not question_required_fields.issubset(question):
            return "questions contains an item with missing fields."
        question_id = question["questionId"]
        if not _is_positive_long(question_id):
            return "questionId must be a positive number."
        if question_id in question_ids:
            return "Duplicate questionId values are not allowed."
        question_ids.add(question_id)
        if (
            not _is_positive_long(question["topicId"])
            or not _is_int(question["topicOrderIndex"])
            or not _is_positive_long(question["lessonId"])
            or not _is_int(question["lessonOrderIndex"])
            or not _is_int(question["questionOrderIndex"])
            or any(not isinstance(question[field], str) for field in (
                "topicName", "topicDescription", "lessonTitle", "lessonDescription",
                "lessonContent", "skillType", "questionType", "questionText", "correctAnswer",
            ))
            or not question["questionText"].strip()
            or not isinstance(question["options"], list)
        ):
            return "questions contains an item with invalid field types."
        options = question["options"]
        if len(options) > MAX_COURSE_CONTENT_OPTIONS:
            return "options exceeds the maximum per question."
        for option in options:
            if (
                not isinstance(option, dict)
                or set(option) != option_required_fields
                or not isinstance(option["optionText"], str)
                or not option["optionText"].strip()
                or not isinstance(option["correct"], bool)
                or not _is_int(option["orderIndex"])
            ):
                return "options contains an item with invalid fields."

    return None


def _filter_course_content_response(parsed, requested_question_ids):
    if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
        return None

    requested = set(requested_question_ids)
    seen = set()
    items = []
    for item in parsed["items"]:
        if not isinstance(item, dict):
            return None
        question_id = item.get("questionId")
        knowledge_point = item.get("knowledgePoint")
        if (
            not _is_positive_int(question_id)
            or question_id not in requested
            or question_id in seen
        ):
            return None
        normalized_knowledge_point = _normalize_knowledge_point(knowledge_point)
        if normalized_knowledge_point is None:
            return None
        seen.add(question_id)
        items.append({"questionId": question_id, "knowledgePoint": normalized_knowledge_point})

    if seen != requested:
        return None
    return {"items": sorted(items, key=lambda item: item["questionId"])}


def _normalize_knowledge_point(value):
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    normalized = re.sub(r"[\s-]+", "_", normalized)
    normalized = re.sub(r"[^a-z0-9_]", "", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    if not normalized or len(normalized) > MAX_KNOWLEDGE_POINT_LENGTH:
        return None
    return normalized


def _filter_learning_path(parsed, allowed_lesson_ids):
    allowed = {(type(lesson_id), lesson_id) for lesson_id in allowed_lesson_ids}
    seen = set()
    recommendations = []

    for item in parsed.get("recommendations", []):
        if not isinstance(item, dict):
            continue

        lesson_id = item.get("lessonId")
        lesson_key = (type(lesson_id), lesson_id)
        score = item.get("score")
        if (
            lesson_key not in allowed
            or lesson_key in seen
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or score < 0
            or score > 1
        ):
            continue

        seen.add(lesson_key)
        reason = item.get("reason") if isinstance(item.get("reason"), str) else ""
        recommendations.append(
            {
                "lessonId": lesson_id,
                "score": score,
                "reason": reason.strip() or DEFAULT_RECOMMENDATION_REASON,
            }
        )

    weaknesses = parsed.get("weaknesses", [])
    if not isinstance(weaknesses, list):
        weaknesses = []

    return {
        "weaknesses": [weakness for weakness in weaknesses if isinstance(weakness, str)],
        "recommendations": recommendations,
    }


def _filter_course_recommendations(parsed, allowed_course_ids):
    allowed = set(allowed_course_ids)
    seen = set()
    recommendations = []

    for item in parsed.get("recommendations", []):
        if not isinstance(item, dict):
            continue

        course_id = item.get("courseId")
        score = item.get("score")
        reason = item.get("reason")
        if (
            isinstance(course_id, bool)
            or not isinstance(course_id, int)
            or course_id not in allowed
            or course_id in seen
            or isinstance(score, bool)
            or not isinstance(score, (int, float))
            or score < 0
            or score > 1
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            continue

        seen.add(course_id)
        recommendations.append(
            {
                "courseId": course_id,
                "score": score,
                "reason": reason.strip()[:MAX_RECOMMENDATION_REASON_LENGTH],
            }
        )

    weaknesses = parsed.get("weaknesses", [])
    if not isinstance(weaknesses, list):
        weaknesses = []
    weakness_labels = []
    for weakness in weaknesses:
        if not isinstance(weakness, str):
            continue
        label = weakness.strip()
        if (
            not label
            or len(label) > MAX_WEAKNESS_LABEL_LENGTH
            or COURSE_WRITING_CLAIM_PATTERN.search(label)
            or label in weakness_labels
        ):
            continue
        weakness_labels.append(label)
        if len(weakness_labels) >= MAX_WEAKNESS_LABELS:
            break

    return {
        "weaknesses": weakness_labels,
        "recommendations": recommendations,
    }


def _filter_grammar_errors(parsed, input_text, allowed_error_types, max_errors):
    errors = parsed.get("errors")
    if not isinstance(errors, list):
        return None

    filtered = []
    for item in errors:
        if not isinstance(item, dict):
            continue

        error_text = item.get("errorText")
        error_type = item.get("errorType")
        suggestion = item.get("suggestion")
        explanation = item.get("explanation")
        start_pos = item.get("startPos")
        end_pos = item.get("endPos")
        if (
            not isinstance(error_text, str)
            or not error_text.strip()
            or len(error_text.strip()) > MAX_GRAMMAR_ERROR_FIELD_LENGTH
            or not isinstance(error_type, str)
            or error_type not in allowed_error_types
            or not isinstance(suggestion, str)
            or not suggestion.strip()
            or len(suggestion.strip()) > MAX_GRAMMAR_ERROR_FIELD_LENGTH
            or not isinstance(explanation, str)
            or not explanation.strip()
            or len(explanation.strip()) > MAX_GRAMMAR_ERROR_FIELD_LENGTH
            or isinstance(start_pos, bool)
            or not isinstance(start_pos, int)
            or isinstance(end_pos, bool)
            or not isinstance(end_pos, int)
            or start_pos < 0
            or end_pos <= start_pos
            or end_pos > len(input_text)
            or input_text[start_pos:end_pos] != error_text
        ):
            continue

        filtered.append(
            {
                "errorText": error_text.strip(),
                "errorType": error_type,
                "suggestion": suggestion.strip(),
                "explanation": explanation.strip(),
                "startPos": start_pos,
                "endPos": end_pos,
            }
        )

    filtered.sort(key=lambda item: (item["startPos"], item["endPos"]))
    return {"errors": filtered[:max_errors]}


def _filter_ai_tutor_response(parsed):
    if not isinstance(parsed, dict):
        return None

    reply_text = parsed.get("replyText")
    if not isinstance(reply_text, str) or not reply_text.strip() or len(reply_text.strip()) > MAX_AI_TUTOR_REPLY_LENGTH:
        return None

    feedback = parsed.get("feedback")
    normalized_feedback = None
    if isinstance(feedback, dict):
        error_type = feedback.get("errorType")
        original_text = feedback.get("originalText")
        corrected_text = feedback.get("correctedText")
        explanation = feedback.get("explanation")
        if (
            isinstance(error_type, str)
            and error_type in AI_TUTOR_FEEDBACK_TYPES
            and isinstance(original_text, str)
            and original_text.strip()
            and len(original_text.strip()) <= MAX_AI_TUTOR_FEEDBACK_LENGTH
            and isinstance(corrected_text, str)
            and corrected_text.strip()
            and len(corrected_text.strip()) <= MAX_AI_TUTOR_FEEDBACK_LENGTH
            and isinstance(explanation, str)
            and explanation.strip()
            and len(explanation.strip()) <= MAX_AI_TUTOR_FEEDBACK_LENGTH
        ):
            normalized_feedback = {
                "errorType": error_type,
                "originalText": original_text.strip(),
                "correctedText": corrected_text.strip(),
                "explanation": explanation.strip(),
            }

    return {"replyText": reply_text.strip(), "feedback": normalized_feedback}


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_JSON_BODY_BYTES
    contracts = EnrichmentContractRegistry()
    # Resolve Flask-owned functions at invocation time to preserve monkeypatch boundaries.
    contracts.register(
        "1", "1",
        lambda payload: build_course_content_prompt(payload),
        lambda parsed, requested_ids: _filter_course_content_response(parsed, requested_ids),
    )
    app.extensions["enrichment_contracts"] = contracts

    @app.before_request
    def require_internal_token():
        expected_token = os.environ.get("AI_SERVICE_INTERNAL_TOKEN", "").strip()
        if not expected_token or request.path not in INTERNAL_ENDPOINTS:
            return None

        provided_token = request.headers.get("X-Internal-Service-Token", "")
        if not hmac.compare_digest(provided_token.encode("utf-8"), expected_token.encode("utf-8")):
            return jsonify({"error": "Unauthorized"}), 401

        return None

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/internal/capabilities/course-enrichment")
    def course_enrichment_capabilities():
        return jsonify({"supportedContracts": contracts.capabilities()})

    @app.post("/learning-path/generate")
    def generate_learning_path():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON"}), 400

        validation_error = _validate_payload(payload)
        if validation_error:
            return jsonify({"error": validation_error}), 400

        prompt = build_learning_path_prompt(payload)

        def validate_learning_path(parsed):
            if not isinstance(parsed, dict):
                raise LlmGenerationError("LLM returned invalid response shape")
            learning_path = _filter_learning_path(parsed, payload["constraints"]["allowedLessonIds"])
            if not learning_path["recommendations"]:
                raise LlmGenerationError("LLM returned no valid recommendations")
            return learning_path

        try:
            learning_path = generate_valid_llm_result(prompt, "learning_path", validate_learning_path)
        except json.JSONDecodeError as exc:
            return jsonify({"error": f"LLM returned invalid JSON: {exc.msg}"}), 502
        except LlmConfigurationError as exc:
            return jsonify({"error": str(exc)}), 503
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 502
        except LlmGenerationError as exc:
            return jsonify({"error": str(exc)}), 502

        return jsonify(learning_path)

    @app.post("/course-recommendations/generate")
    def generate_course_recommendations():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON"}), 400

        validation_error = _validate_course_payload(payload)
        if validation_error:
            return jsonify({"error": validation_error}), 400

        prompt = build_course_recommendation_prompt(payload)

        def validate_course_recommendations(parsed):
            if not isinstance(parsed, dict) or not isinstance(parsed.get("recommendations"), list):
                raise LlmGenerationError("LLM returned invalid response shape")
            # Zero valid recommendations is a valid ordering result. Task 7 maps it to
            # no-match guidance; this service never invents a course.
            return _filter_course_recommendations(parsed, payload["constraints"]["allowedCourseIds"])

        try:
            course_recommendations = generate_valid_llm_result(
                prompt, "course_recommendation", validate_course_recommendations
            )
        except json.JSONDecodeError as exc:
            return jsonify({"error": f"LLM returned invalid JSON: {exc.msg}"}), 502
        except LlmConfigurationError as exc:
            return jsonify({"error": str(exc)}), 503
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 502
        except LlmGenerationError as exc:
            return jsonify({"error": str(exc)}), 502

        return jsonify(course_recommendations)

    @app.post("/grammar-checks/check")
    def check_grammar():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON"}), 400

        validation_error = _validate_grammar_payload(payload)
        if validation_error:
            return jsonify({"error": validation_error}), 400

        input_text = payload["inputText"]
        prompt = build_grammar_check_prompt(payload)

        def validate_grammar(parsed):
            if not isinstance(parsed, dict):
                raise LlmGenerationError("LLM returned invalid response shape")
            grammar_result = _filter_grammar_errors(
                parsed,
                input_text,
                set(payload["constraints"]["allowedErrorTypes"]),
                payload["constraints"].get("maxErrors", DEFAULT_MAX_GRAMMAR_ERRORS),
            )
            if grammar_result is None:
                raise LlmGenerationError("LLM returned invalid response shape")
            return grammar_result

        try:
            grammar_result = generate_valid_llm_result(prompt, "grammar", validate_grammar)
        except json.JSONDecodeError as exc:
            return jsonify({"error": f"LLM returned invalid JSON: {exc.msg}"}), 502
        except LlmConfigurationError as exc:
            return jsonify({"error": str(exc)}), 503
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 502
        except LlmGenerationError as exc:
            return jsonify({"error": str(exc)}), 502

        return jsonify(grammar_result)

    @app.post("/ai-tutor/respond")
    def ai_tutor_respond():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON"}), 400

        validation_error = _validate_ai_tutor_payload(payload)
        if validation_error:
            return jsonify({"error": validation_error}), 400

        prompt = build_ai_tutor_prompt(payload)

        def validate_tutor(parsed):
            tutor_result = _filter_ai_tutor_response(parsed)
            if tutor_result is None:
                raise LlmGenerationError("LLM returned invalid response shape")
            return tutor_result

        try:
            tutor_result = generate_valid_llm_result(prompt, "ai_tutor", validate_tutor)
        except json.JSONDecodeError as exc:
            return jsonify({"error": f"LLM returned invalid JSON: {exc.msg}"}), 502
        except LlmConfigurationError as exc:
            return jsonify({"error": str(exc)}), 503
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 502
        except LlmGenerationError as exc:
            return jsonify({"error": str(exc)}), 502

        return jsonify(tutor_result)

    @app.post("/course-content/enrich-knowledge-points")
    def enrich_course_content():
        prompt_version = request.headers.get(ENRICHMENT_PROMPT_HEADER)
        response_version = request.headers.get(ENRICHMENT_RESPONSE_HEADER)
        if prompt_version is None and response_version is None:
            prompt_version, response_version = "1", "1"
        try:
            contract = contracts.resolve(prompt_version, response_version)
        except ValueError:
            return jsonify({"error": "Invalid enrichment contract version headers"}), 400
        if contract is None:
            return jsonify({
                "code": "ENRICHMENT_CONTRACT_UNSUPPORTED",
                "error": "Unsupported enrichment contract",
            }), 409

        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON"}), 400

        validation_error = _validate_course_content_payload(payload)
        if validation_error:
            return jsonify({"error": validation_error}), 400

        requested_question_ids = [question["questionId"] for question in payload["questions"]]

        def validate_course_content(parsed):
            result = contract.validate_result(parsed, requested_question_ids)
            if result is None:
                raise LlmGenerationError("LLM returned invalid response shape")
            return result

        try:
            deadline = _enrichment_deadline()
            prompt = contract.build_prompt(payload)
            enrichment_http.check_deadline(deadline)
            result = generate_valid_llm_result(prompt, "course_content", validate_course_content, deadline=deadline)
            enrichment_http.check_deadline(deadline)
        except enrichment_http.DeadlineExceeded:
            return jsonify({"code": "ENRICHMENT_DEADLINE_EXCEEDED", "error": "Enrichment deadline exceeded"}), 502
        except enrichment_http.TransportBusy:
            return jsonify({"code": "ENRICHMENT_GENERATION_FAILED", "error": "Enrichment generation failed"}), 502
        except (json.JSONDecodeError, ValueError, LlmGenerationError):
            return jsonify({"code": "ENRICHMENT_GENERATION_FAILED", "error": "Enrichment generation failed"}), 502
        except LlmConfigurationError:
            return jsonify({"code": "ENRICHMENT_CONFIGURATION_UNAVAILABLE", "error": "Enrichment configuration unavailable"}), 503

        response = jsonify(result)
        response.headers[ENRICHMENT_PROMPT_HEADER] = contract.prompt_version
        response.headers[ENRICHMENT_RESPONSE_HEADER] = contract.response_version
        return response

    return app


app = create_app()
