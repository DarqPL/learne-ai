import json

import pytest

import app as ai_app
from app import build_learning_path_prompt, create_app, parse_json_response


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("AI_SERVICE_INTERNAL_TOKEN", raising=False)
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


@pytest.fixture()
def exported_internal_token(monkeypatch):
    monkeypatch.setenv("AI_SERVICE_INTERNAL_TOKEN", "external-token")


@pytest.fixture()
def client_with_exported_internal_token(exported_internal_token, client):
    return client


def test_health_returns_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


GENERATION_ENDPOINTS = [
    "/learning-path/generate",
    "/course-recommendations/generate",
    "/grammar-checks/check",
    "/ai-tutor/respond",
    "/course-content/enrich-knowledge-points",
]


@pytest.mark.parametrize("endpoint", GENERATION_ENDPOINTS)
def test_internal_token_required_when_env_set(client, monkeypatch, endpoint):
    monkeypatch.setenv("AI_SERVICE_INTERNAL_TOKEN", "secret-token")

    response = client.post(endpoint, data="not-json")

    assert response.status_code == 401
    assert response.get_json() == {"error": "Unauthorized"}


@pytest.mark.parametrize("endpoint", GENERATION_ENDPOINTS)
def test_internal_token_rejects_wrong_token(client, monkeypatch, endpoint):
    monkeypatch.setenv("AI_SERVICE_INTERNAL_TOKEN", "secret-token")

    response = client.post(endpoint, data="not-json", headers={"X-Internal-Service-Token": "wrong-token"})

    assert response.status_code == 401
    assert response.get_json() == {"error": "Unauthorized"}


@pytest.mark.parametrize("endpoint", GENERATION_ENDPOINTS)
def test_internal_token_rejects_wrong_non_ascii_token(client, monkeypatch, endpoint):
    monkeypatch.setenv("AI_SERVICE_INTERNAL_TOKEN", "secret-token")

    response = client.post(endpoint, data="not-json", headers={"X-Internal-Service-Token": "wrong-token-é"})

    assert response.status_code == 401
    assert response.get_json() == {"error": "Unauthorized"}


@pytest.mark.parametrize("endpoint", GENERATION_ENDPOINTS)
def test_internal_token_correct_token_proceeds_past_auth(client, monkeypatch, endpoint):
    monkeypatch.setenv("AI_SERVICE_INTERNAL_TOKEN", "secret-token")

    response = client.post(endpoint, data="not-json", headers={"X-Internal-Service-Token": "secret-token"})

    assert response.status_code == 400
    assert "JSON" in response.get_json()["error"]


def test_health_does_not_require_internal_token(client, monkeypatch):
    monkeypatch.setenv("AI_SERVICE_INTERNAL_TOKEN", "secret-token")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


@pytest.mark.parametrize("env_value", [None, "", "   "])
def test_internal_token_unset_or_blank_preserves_dev_behavior(client, monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv("AI_SERVICE_INTERNAL_TOKEN", raising=False)
    else:
        monkeypatch.setenv("AI_SERVICE_INTERNAL_TOKEN", env_value)

    response = client.post("/learning-path/generate", data="not-json")

    assert response.status_code == 400
    assert "JSON" in response.get_json()["error"]


def test_default_client_fixture_ignores_exported_internal_token(client_with_exported_internal_token):
    response = client_with_exported_internal_token.post("/learning-path/generate", data="not-json")

    assert response.status_code == 400
    assert "JSON" in response.get_json()["error"]


def _course_content_payload():
    return {
        "course": {
            "id": 1,
            "name": "English A2 Listening",
            "description": "Numbers and dates",
            "type": "COMPREHENSIVE",
            "level": "A2",
        },
        "questions": [
            {
                "questionId": 101,
                "topicId": 10,
                "topicOrderIndex": 1,
                "topicName": "Numbers",
                "topicDescription": "",
                "lessonId": 20,
                "lessonOrderIndex": 1,
                "lessonTitle": "Listening for dates",
                "lessonDescription": "",
                "lessonContent": "Listen for dates in short conversations.",
                "skillType": "LISTENING",
                "questionOrderIndex": 1,
                "questionType": "MULTIPLE_CHOICE",
                "questionText": "What date does the speaker mention?",
                "correctAnswer": "",
                "options": [
                    {"optionText": "June 3", "correct": False, "orderIndex": 1},
                    {"optionText": "June 13", "correct": True, "orderIndex": 2},
                ],
            }
        ],
    }


def test_course_content_rejects_missing_json(client):
    response = client.post("/course-content/enrich-knowledge-points", data="not-json")

    assert response.status_code == 400
    assert "JSON" in response.get_json()["error"]


def test_course_content_rejects_missing_questions(client):
    payload = _course_content_payload()
    payload.pop("questions")

    response = client.post("/course-content/enrich-knowledge-points", json=payload)

    assert response.status_code == 400
    assert "questions" in response.get_json()["error"]


def test_course_content_rejects_duplicate_question_ids(client):
    payload = _course_content_payload()
    payload["questions"].append(dict(payload["questions"][0]))

    response = client.post("/course-content/enrich-knowledge-points", json=payload)

    assert response.status_code == 400
    assert "Duplicate" in response.get_json()["error"]


def test_course_content_rejects_blank_course_name(client):
    payload = _course_content_payload()
    payload["course"]["name"] = "   "

    response = client.post("/course-content/enrich-knowledge-points", json=payload)

    assert response.status_code == 400
    assert "course.name" in response.get_json()["error"]


def test_course_content_rejects_extra_question_fields(client):
    payload = _course_content_payload()
    payload["questions"][0]["extra"] = "not allowed"

    response = client.post("/course-content/enrich-knowledge-points", json=payload)

    assert response.status_code == 400
    assert "extra" in response.get_json()["error"]


def test_course_content_rejects_invalid_enum_values(client):
    payload = _course_content_payload()
    payload["course"]["type"] = "NOT_A_TYPE"

    response = client.post("/course-content/enrich-knowledge-points", json=payload)

    assert response.status_code == 400
    assert "enum" in response.get_json()["error"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload["course"].update(id=2**63),
        lambda payload: payload["questions"][0].update(questionId=2**63),
        lambda payload: payload["questions"][0].update(topicId=2**63),
        lambda payload: payload["questions"][0].update(lessonId=2**63),
        lambda payload: payload["questions"][0].update(questionText="   "),
    ],
)
def test_course_content_rejects_out_of_range_ids_and_blank_question_text(client, mutate):
    payload = _course_content_payload()
    mutate(payload)

    response = client.post("/course-content/enrich-knowledge-points", json=payload)

    assert response.status_code == 400


def test_course_content_returns_valid_knowledge_points(client, monkeypatch):
    payload = _course_content_payload()
    response_text = json.dumps({"items": [{"questionId": 101, "knowledgePoint": "Listening Dates"}]})
    _mock_llm_text(monkeypatch, response_text, "course_content")

    response = client.post("/course-content/enrich-knowledge-points", json=payload)

    assert response.status_code == 200
    assert response.get_json() == {"items": [{"questionId": 101, "knowledgePoint": "listening_dates"}]}


@pytest.mark.parametrize(
    "llm_payload",
    [
        {"items": []},
        {"items": [{"questionId": 999, "knowledgePoint": "listening_dates"}]},
        {"items": [{"questionId": 101, "knowledgePoint": ""}]},
        {"items": [{"questionId": "101", "knowledgePoint": "listening_dates"}]},
        {"items": [{"questionId": 101, "knowledgePoint": "x" * 65}]},
    ],
)
def test_course_content_rejects_invalid_llm_result(client, monkeypatch, llm_payload):
    _mock_llm_text(monkeypatch, json.dumps(llm_payload), "course_content")

    response = client.post("/course-content/enrich-knowledge-points", json=_course_content_payload())

    assert response.status_code == 502


def test_course_content_uses_module_specific_model(monkeypatch):
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "default-model")
    monkeypatch.setenv("LLM_COURSE_CONTENT_MODEL", "course-content-model")

    assert ai_app.resolve_model("course_content") == "course-content-model"


def test_create_app_sets_json_body_size_limit():
    app = create_app()

    assert app.config["MAX_CONTENT_LENGTH"] == 1 * 1024 * 1024


def test_generate_rejects_missing_json(client):
    response = client.post("/learning-path/generate", data="not-json")

    assert response.status_code == 400
    assert "JSON" in response.get_json()["error"]


def test_parse_json_response_strips_fenced_json():
    payload = parse_json_response(
        """```json
        {"weaknesses": ["loops"], "recommendations": []}
        ```"""
    )

    assert payload == {"weaknesses": ["loops"], "recommendations": []}


def test_prompt_requires_numeric_lesson_id():
    prompt = build_learning_path_prompt({"constraints": {"allowedLessonIds": [12]}})

    assert '"lessonId": 123' in prompt
    assert "Do not return lessonId as a string" in prompt


def _mock_llm_text(monkeypatch, response_text, expected_task=None, prompt_assertion=None):
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "test-model")

    def fake_generate_llm_text(prompt, task_name, model=None, deadline=None):
        if task_name == "course_content":
            assert deadline is not None
        else:
            assert deadline is None
        if expected_task is not None:
            assert task_name == expected_task
        if prompt_assertion is not None:
            prompt_assertion(prompt)
        return response_text

    monkeypatch.setattr("app.generate_llm_text", fake_generate_llm_text)


def test_resolve_model_uses_module_specific_model(monkeypatch):
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "default-model")
    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "grammar-model")

    assert ai_app.resolve_model("grammar") == "grammar-model"


def test_resolve_model_falls_back_to_default_model(monkeypatch):
    monkeypatch.delenv("LLM_AI_TUTOR_MODEL", raising=False)
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "default-model")

    assert ai_app.resolve_model("ai_tutor") == "default-model"


def test_resolve_model_returns_none_when_no_task_or_default_model(monkeypatch):
    monkeypatch.delenv("LLM_LEARNING_PATH_MODEL", raising=False)
    monkeypatch.delenv("LLM_DEFAULT_MODEL", raising=False)

    assert ai_app.resolve_model("learning_path") is None


def test_resolve_models_includes_primary_and_fallbacks_without_duplicates(monkeypatch):
    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "oc/ling-3.0-flash-fin-free")
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "oc/default")
    monkeypatch.setenv(
        "LLM_GRAMMAR_FALLBACK_MODELS",
        " oc/mimo-v2.5-free, oc/ling-3.0-flash-fin-free,, oc/muse-spark-1.3-contributor-free ",
    )

    assert ai_app.resolve_models("grammar") == [
        "oc/ling-3.0-flash-fin-free",
        "oc/mimo-v2.5-free",
        "oc/muse-spark-1.3-contributor-free",
    ]


def test_resolve_models_uses_default_before_fallbacks_when_primary_missing(monkeypatch):
    monkeypatch.delenv("LLM_AI_TUTOR_MODEL", raising=False)
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "oc/default")
    monkeypatch.setenv("LLM_AI_TUTOR_FALLBACK_MODELS", "oc/mimo-v2.5-free")

    assert ai_app.resolve_models("ai_tutor") == ["oc/default", "oc/mimo-v2.5-free"]


def test_resolve_models_returns_empty_when_no_primary_default_or_fallback(monkeypatch):
    monkeypatch.delenv("LLM_LEARNING_PATH_MODEL", raising=False)
    monkeypatch.delenv("LLM_DEFAULT_MODEL", raising=False)
    monkeypatch.delenv("LLM_LEARNING_PATH_FALLBACK_MODELS", raising=False)

    assert ai_app.resolve_models("learning_path") == []


def test_generate_llm_text_posts_openai_compatible_payload(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "{\"ok\": true}"}}]}

    def fake_post(url, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setenv("LLM_BASE_URL", "http://9router:20128/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "grammar-model")
    monkeypatch.setenv("LLM_TIMEOUT_MS", "1234")
    monkeypatch.setattr("app.requests.post", fake_post)

    result = ai_app.generate_llm_text("Return JSON", "grammar")

    assert result == "{\"ok\": true}"
    assert captured["url"] == "http://9router:20128/v1/chat/completions"
    assert captured["headers"] == {"Authorization": "Bearer test-key", "Content-Type": "application/json"}
    assert captured["json"] == {
        "model": "grammar-model",
        "messages": [{"role": "user", "content": "Return JSON"}],
        "temperature": 0.2,
    }
    assert captured["timeout"] == 1.234


def test_generate_llm_text_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "default-model")

    with pytest.raises(ai_app.LlmConfigurationError, match="LLM_API_KEY"):
        ai_app.generate_llm_text("Return JSON", "grammar")


def test_generate_llm_text_rejects_missing_model(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.delenv("LLM_GRAMMAR_MODEL", raising=False)
    monkeypatch.delenv("LLM_DEFAULT_MODEL", raising=False)

    with pytest.raises(ai_app.LlmConfigurationError, match="LLM model"):
        ai_app.generate_llm_text("Return JSON", "grammar")


def test_generate_llm_text_rejects_empty_response(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "   "}}]}

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "default-model")

    def fake_post(*args, **kwargs):
        return FakeResponse()

    monkeypatch.setattr("app.requests.post", fake_post)

    with pytest.raises(ValueError, match="LLM response was empty"):
        ai_app.generate_llm_text("Return JSON", "grammar")


def test_generate_llm_text_extracts_sse_delta_content(monkeypatch):
    class FakeResponse:
        text = """data: {"choices":[{"delta":{"content":"{\\\"errors\\\":["},"finish_reason":null}]}

data: {"choices":[{"delta":{"content":"]}"},"finish_reason":null}]}

data: [DONE]
"""

        def raise_for_status(self):
            return None

        def json(self):
            raise ValueError("not json")

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "grammar-model")
    monkeypatch.setattr("app.requests.post", lambda *args, **kwargs: FakeResponse())

    assert ai_app.generate_llm_text("Return JSON", "grammar") == '{"errors":[]}'


def test_generate_llm_text_skips_streaming_chunks_without_content(monkeypatch):
    class FakeResponse:
        text = """data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}

data: {"choices":[{"delta":{"content":" world"},"finish_reason":null}]}

data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

data: [DONE]
"""

        def raise_for_status(self):
            return None

        def json(self):
            raise ValueError("not json")

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "grammar-model")
    monkeypatch.setattr("app.requests.post", lambda *args, **kwargs: FakeResponse())

    assert ai_app.generate_llm_text("Return JSON", "grammar") == "Hello world"


def test_generate_llm_text_extracts_json_before_done_marker(monkeypatch):
    class FakeResponse:
        text = '{"choices":[{"message":{"content":"{\\"errors\\": []}"}}]}data: [DONE]'

        def raise_for_status(self):
            return None

        def json(self):
            raise ValueError("extra data")

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "grammar-model")
    monkeypatch.setattr("app.requests.post", lambda *args, **kwargs: FakeResponse())

    assert ai_app.generate_llm_text("Return JSON", "grammar") == '{"errors": []}'


def test_generate_llm_text_uses_explicit_model(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "{\"ok\": true}"}}]}

    def fake_post(url, headers, json, timeout):
        captured["model"] = json["model"]
        return FakeResponse()

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "primary-model")
    monkeypatch.setattr("app.requests.post", fake_post)

    assert ai_app.generate_llm_text("Return JSON", "grammar", model="fallback-model") == "{\"ok\": true}"
    assert captured["model"] == "fallback-model"


def test_generate_llm_json_tries_fallback_after_generation_error(monkeypatch):
    attempts = []

    def fake_generate_llm_text(prompt, task_name, model=None):
        attempts.append(model)
        if model == "primary-model":
            raise ai_app.LlmGenerationError("LLM generation failed")
        return "{\"errors\": []}"

    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "primary-model")
    monkeypatch.setenv("LLM_GRAMMAR_FALLBACK_MODELS", "fallback-model")
    monkeypatch.setattr("app.generate_llm_text", fake_generate_llm_text)

    assert ai_app.generate_llm_json("Return JSON", "grammar") == {"errors": []}
    assert attempts == ["primary-model", "fallback-model"]


def test_generate_llm_json_tries_fallback_after_invalid_json(monkeypatch):
    attempts = []

    def fake_generate_llm_text(prompt, task_name, model=None):
        attempts.append(model)
        return "not-json" if model == "primary-model" else "{\"errors\": []}"

    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "primary-model")
    monkeypatch.setenv("LLM_GRAMMAR_FALLBACK_MODELS", "fallback-model")
    monkeypatch.setattr("app.generate_llm_text", fake_generate_llm_text)

    assert ai_app.generate_llm_json("Return JSON", "grammar") == {"errors": []}
    assert attempts == ["primary-model", "fallback-model"]


def test_course_recommendation_prompt_requires_numeric_course_id_and_multiple_courses():
    prompt = ai_app.build_course_recommendation_prompt({"constraints": {"allowedCourseIds": [10, 11]}})

    assert '"courseId": 123' in prompt
    assert "courseId must be a number from constraints.allowedCourseIds" in prompt
    assert "Do not return courseId as a string" in prompt
    assert "Return multiple courses when multiple weaknesses map to different courses" in prompt
    assert "Do not include markdown, commentary, or extra keys" in prompt


def test_generate_rejects_invalid_candidate_payload(client):
    response = client.post(
        "/learning-path/generate",
        json={"candidateLessons": "bad", "constraints": {"allowedLessonIds": ["l1"]}},
    )

    assert response.status_code == 400
    assert "candidateLessons" in response.get_json()["error"]


def test_generate_course_recommendations_rejects_invalid_payload(client):
    payload = _course_recommendation_payload()
    payload["candidateCourses"] = []

    response = client.post("/course-recommendations/generate", json=payload)

    assert response.status_code == 400
    assert "candidateCourses" in response.get_json()["error"]


def test_generate_course_recommendations_rejects_non_numeric_allowed_ids(client):
    payload = _course_recommendation_payload()
    payload["constraints"]["allowedCourseIds"] = ["10"]

    response = client.post("/course-recommendations/generate", json=payload)

    assert response.status_code == 400
    assert "constraints.allowedCourseIds" in response.get_json()["error"]


@pytest.mark.parametrize("invalid_id", [{"id": 1}, -1, 0, True, "1", 1.5, [1]])
def test_generate_rejects_invalid_allowed_lesson_id_before_prompt(client, monkeypatch, invalid_id):
    def fail_prompt(_payload):
        raise AssertionError("prompt should not be built for invalid allowedLessonIds")

    monkeypatch.setattr("app.build_learning_path_prompt", fail_prompt)

    response = client.post(
        "/learning-path/generate",
        json={"candidateLessons": [{"id": 1}], "constraints": {"allowedLessonIds": [invalid_id]}},
    )

    assert response.status_code == 400
    assert "constraints.allowedLessonIds" in response.get_json()["error"]


@pytest.mark.parametrize("invalid_id", [{"id": 1}, -1, 0, True, "1", 1.5, [1]])
def test_generate_course_recommendations_rejects_invalid_allowed_course_id_before_prompt(
    client, monkeypatch, invalid_id
):
    def fail_prompt(_payload):
        raise AssertionError("prompt should not be built for invalid allowedCourseIds")

    monkeypatch.setattr("app.build_course_recommendation_prompt", fail_prompt)

    payload = _course_recommendation_payload()
    payload["constraints"]["allowedCourseIds"] = [invalid_id]

    response = client.post("/course-recommendations/generate", json=payload)

    assert response.status_code == 400
    assert "constraints.allowedCourseIds" in response.get_json()["error"]


def test_generate_rejects_too_many_candidate_lessons_before_prompt(client, monkeypatch):
    def fail_prompt(_payload):
        raise AssertionError("prompt should not be built for oversized candidateLessons")

    monkeypatch.setattr("app.build_learning_path_prompt", fail_prompt)

    response = client.post(
        "/learning-path/generate",
        json={
            "candidateLessons": [{"id": lesson_id} for lesson_id in range(1, 102)],
            "constraints": {"allowedLessonIds": [1]},
        },
    )

    assert response.status_code == 400
    assert "candidateLessons" in response.get_json()["error"]


def test_generate_course_recommendations_rejects_too_many_candidate_courses_before_prompt(client, monkeypatch):
    def fail_prompt(_payload):
        raise AssertionError("prompt should not be built for oversized candidateCourses")

    monkeypatch.setattr("app.build_course_recommendation_prompt", fail_prompt)

    payload = _course_recommendation_payload()
    payload["candidateCourses"] = [_course_candidate(course_id) for course_id in range(1, 102)]
    payload["constraints"] = {"maxItems": 3, "allowedCourseIds": [1]}

    response = client.post("/course-recommendations/generate", json=payload)

    assert response.status_code == 400
    assert "candidateCourses" in response.get_json()["error"]


@pytest.mark.parametrize(
    ("endpoint", "expected_error"),
    [
        ("/learning-path/generate", "constraints.allowedLessonIds"),
        ("/course-recommendations/generate", "constraints.allowedCourseIds"),
    ],
)
def test_generate_rejects_too_many_allowed_ids_before_prompt(client, monkeypatch, endpoint, expected_error):
    monkeypatch.setattr(
        "app.build_learning_path_prompt",
        lambda _payload: (_ for _ in ()).throw(AssertionError("prompt should not be built")),
    )
    monkeypatch.setattr(
        "app.build_course_recommendation_prompt",
        lambda _payload: (_ for _ in ()).throw(AssertionError("prompt should not be built")),
    )

    if endpoint == "/learning-path/generate":
        payload = {"candidateLessons": [{"id": 1}], "constraints": {"allowedLessonIds": list(range(1, 102))}}
    else:
        payload = _course_recommendation_payload()
        payload["constraints"] = {"maxItems": 3, "allowedCourseIds": list(range(1, 102))}

    response = client.post(endpoint, json=payload)

    assert response.status_code == 400
    assert expected_error in response.get_json()["error"]


@pytest.mark.parametrize(
    ("payload", "expected_error"),
    [
        ({"constraints": {"allowedLessonIds": ["l1"]}}, "candidateLessons"),
        ({"candidateLessons": [], "constraints": {"allowedLessonIds": ["l1"]}}, "candidateLessons"),
        ({"candidateLessons": [{"id": "l1"}], "constraints": {}}, "constraints.allowedLessonIds"),
        (
            {"candidateLessons": [{"id": "l1"}], "constraints": {"allowedLessonIds": []}},
            "constraints.allowedLessonIds",
        ),
    ],
)
def test_generate_rejects_missing_or_empty_required_arrays(client, payload, expected_error):
    response = client.post("/learning-path/generate", json=payload)

    assert response.status_code == 400
    assert expected_error in response.get_json()["error"]


def test_generate_filters_invalid_and_duplicate_recommendations(client, monkeypatch):
    response_text = json.dumps(
        {
            "weaknesses": ["arrays"],
            "recommendations": [
                {"lessonId": 12, "score": 0.8, "reason": "Practice arrays"},
                {"lessonId": "12", "score": 0.75, "reason": "Stringified numeric ID"},
                {"lessonId": 13, "score": 0.7, "reason": "Not allowed"},
                {"lessonId": 12, "score": 0.6, "reason": "Duplicate"},
                {"lessonId": 14, "score": 2, "reason": "Bad score"},
                {"lessonId": 15, "score": 0.5},
                {"lessonId": 16, "score": 0.4, "reason": "   "},
            ],
        }
    )

    _mock_llm_text(monkeypatch, response_text, "learning_path")

    response = client.post(
        "/learning-path/generate",
        json={
            "candidateLessons": [
                {"id": 12, "title": "Arrays"},
                {"id": 13, "title": "Loops"},
                {"id": 14, "title": "Functions"},
                {"id": 15, "title": "Objects"},
                {"id": 16, "title": "Classes"},
            ],
            "constraints": {"allowedLessonIds": [12, 15, 16]},
        },
    )

    assert response.status_code == 200
    response_json = response.get_json()
    assert isinstance(response_json["recommendations"][0]["lessonId"], int)
    assert response_json == {
        "weaknesses": ["arrays"],
        "recommendations": [
            {"lessonId": 12, "score": 0.8, "reason": "Practice arrays"},
            {
                "lessonId": 15,
                "score": 0.5,
                "reason": "Recommended based on recent learning history.",
            },
            {
                "lessonId": 16,
                "score": 0.4,
                "reason": "Recommended based on recent learning history.",
            },
        ],
    }


def test_learning_path_falls_back_when_primary_has_no_valid_recommendations(client, monkeypatch):
    responses = iter(
        [
            json.dumps({"weaknesses": ["tense"], "recommendations": [{"lessonId": 999, "score": 0.9, "reason": "bad"}]}),
            json.dumps({"weaknesses": ["tense"], "recommendations": [{"lessonId": 12, "score": 0.8, "reason": "Practice tense"}]}),
        ]
    )
    attempts = []

    def fake_generate_llm_text(prompt, task_name, model=None):
        attempts.append(model)
        return next(responses)

    monkeypatch.setenv("LLM_LEARNING_PATH_MODEL", "primary-model")
    monkeypatch.setenv("LLM_LEARNING_PATH_FALLBACK_MODELS", "fallback-model")
    monkeypatch.setattr("app.generate_llm_text", fake_generate_llm_text)

    response = client.post(
        "/learning-path/generate",
        json={"candidateLessons": [{"lessonId": 12}], "constraints": {"allowedLessonIds": [12]}},
    )

    assert response.status_code == 200
    assert response.get_json()["recommendations"][0]["lessonId"] == 12
    assert attempts == ["primary-model", "fallback-model"]


def test_generate_course_recommendations_filters_invalid_and_duplicate_courses(client, monkeypatch):
    response_text = json.dumps(
        {
            "weaknesses": ["present simple"],
            "recommendations": [
                {"courseId": 10, "score": 0.94, "reason": "Grammar fit"},
                {"courseId": "10", "score": 0.9, "reason": "Wrong type"},
                {"courseId": 10, "score": 0.8, "reason": "Duplicate"},
                {"courseId": 11, "score": 2, "reason": "Bad score"},
                {"courseId": 12, "score": 0.7, "reason": "Not allowed"},
            ],
        }
    )

    _mock_llm_text(monkeypatch, response_text, "course_recommendation")

    response = client.post(
        "/course-recommendations/generate",
        json=_course_recommendation_payload(),
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "weaknesses": ["present simple"],
        "recommendations": [{"courseId": 10, "score": 0.94, "reason": "Grammar fit"}],
    }


@pytest.mark.parametrize("recommendations", [None, {"courseId": 10}, "bad"])
def test_generate_course_recommendations_returns_bad_gateway_for_malformed_recommendations(
    client, monkeypatch, recommendations
):
    _mock_llm_text(
        monkeypatch,
        json.dumps({"weaknesses": ["present simple"], "recommendations": recommendations}),
        "course_recommendation",
    )

    response = client.post(
        "/course-recommendations/generate",
        json=_course_recommendation_payload(),
    )

    assert response.status_code == 502
    assert response.get_json() == {"error": "LLM returned invalid response shape"}


def test_generate_returns_bad_gateway_when_filtering_removes_all_recommendations(client, monkeypatch):
    response_text = json.dumps(
        {
            "weaknesses": ["arrays"],
            "recommendations": [
                {"lessonId": "l2", "score": 0.8, "reason": "Not allowed"},
                {"lessonId": 1, "score": 2, "reason": "Bad score"},
            ],
        }
    )

    _mock_llm_text(monkeypatch, response_text, "learning_path")

    response = client.post(
        "/learning-path/generate",
        json={
            "candidateLessons": [{"id": 1, "title": "Arrays"}],
            "constraints": {"allowedLessonIds": [1]},
        },
    )

    assert response.status_code == 502
    assert "valid recommendations" in response.get_json()["error"]


def test_generate_hides_raw_llm_exception_details(client, monkeypatch):
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "test-model")

    def fake_generate_llm_text(prompt, task_name, model=None):
        raise ai_app.LlmGenerationError("LLM generation failed")

    monkeypatch.setattr("app.generate_llm_text", fake_generate_llm_text)

    response = client.post(
        "/learning-path/generate",
        json={
            "candidateLessons": [{"id": 1, "title": "Arrays"}],
            "constraints": {"allowedLessonIds": [1]},
        },
    )

    assert response.status_code == 502
    assert response.get_json() == {"error": "LLM generation failed"}


def test_generate_returns_bad_gateway_when_llm_json_is_not_object(client, monkeypatch):
    _mock_llm_text(monkeypatch, '[{"lessonId": "l1", "score": 0.8}]', "learning_path")

    response = client.post(
        "/learning-path/generate",
        json={
            "candidateLessons": [{"id": 1, "title": "Arrays"}],
            "constraints": {"allowedLessonIds": [1]},
        },
    )

    assert response.status_code == 502
    assert response.get_json() == {"error": "LLM returned invalid response shape"}


def test_grammar_check_rejects_missing_json(client):
    response = client.post("/grammar-checks/check", data="not-json")

    assert response.status_code == 400
    assert "JSON" in response.get_json()["error"]


def test_grammar_check_rejects_blank_input(client):
    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "   ", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 400
    assert "inputText" in response.get_json()["error"]


def test_grammar_check_requires_api_key(client, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "default-model")

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "I want order pizza.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 503
    assert "LLM_API_KEY" in response.get_json()["error"]


def test_grammar_check_rejects_invalid_constraints(client):
    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "I want order pizza.", "constraints": {"allowedErrorTypes": ["BAD_TYPE"], "maxErrors": 20}},
    )

    assert response.status_code == 400
    assert "allowedErrorTypes" in response.get_json()["error"]


def test_grammar_check_returns_valid_errors(client, monkeypatch):
    def assert_prompt(prompt):
        assert "Do not include markdown" in prompt
        assert "correctedText" in prompt
        assert "overallFeedback" in prompt

    response_text = json.dumps(
        {
            "errors": [
                {
                    "errorText": "want order",
                    "errorType": "GRAMMAR",
                    "suggestion": "want to order",
                    "explanation": "After want, use to plus verb.",
                    "startPos": 2,
                    "endPos": 12,
                }
            ]
        }
    )

    _mock_llm_text(monkeypatch, response_text, "grammar", assert_prompt)

    response = client.post(
        "/grammar-checks/check",
        json={
            "inputText": "I want order pizza.",
            "constraints": {"allowedErrorTypes": ["GRAMMAR", "SPELLING"], "maxErrors": 20},
        },
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "errors": [
            {
                "errorText": "want order",
                "errorType": "GRAMMAR",
                "suggestion": "want to order",
                "explanation": "After want, use to plus verb.",
                "startPos": 2,
                "endPos": 12,
            }
        ]
    }


def test_grammar_check_accepts_empty_errors(client, monkeypatch):
    _mock_llm_text(monkeypatch, json.dumps({"errors": []}), "grammar")

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "This sentence is correct.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 200
    assert response.get_json() == {"errors": []}


def test_grammar_empty_errors_does_not_fallback(client, monkeypatch):
    attempts = []

    def fake_generate_llm_text(prompt, task_name, model=None):
        attempts.append(model)
        return json.dumps({"errors": []})

    monkeypatch.setenv("LLM_GRAMMAR_MODEL", "primary-model")
    monkeypatch.setenv("LLM_GRAMMAR_FALLBACK_MODELS", "fallback-model")
    monkeypatch.setattr("app.generate_llm_text", fake_generate_llm_text)

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "This is correct.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 200
    assert response.get_json() == {"errors": []}
    assert attempts == ["primary-model"]


def test_grammar_check_accepts_fenced_json(client, monkeypatch):
    _mock_llm_text(
        monkeypatch,
        """```json
        {"errors": []}
        ```""",
        "grammar",
    )

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "This sentence is correct.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 200
    assert response.get_json() == {"errors": []}


def test_grammar_check_filters_invalid_items_sorts_and_limits(client, monkeypatch):
    response_text = json.dumps(
        {
            "errors": [
                {
                    "errorText": "pizza yesterday",
                    "errorType": "GRAMMAR",
                    "suggestion": "pizza yesterday?",
                    "explanation": "Question punctuation is missing.",
                    "startPos": 13,
                    "endPos": 28,
                },
                {"errorText": "bad", "errorType": "BAD_TYPE", "suggestion": "x", "explanation": "x", "startPos": 0, "endPos": 3},
                {"errorText": "bad", "errorType": "GRAMMAR", "suggestion": "x", "explanation": "x", "startPos": -1, "endPos": 3},
                {"errorText": "bad", "errorType": "GRAMMAR", "suggestion": "x", "explanation": "x", "startPos": 0, "endPos": 99},
                {"errorText": "bad", "errorType": "GRAMMAR", "suggestion": "x", "explanation": "x", "startPos": True, "endPos": 3},
                {"errorText": "want order", "errorType": "GRAMMAR", "suggestion": "want to order", "explanation": "Use to.", "startPos": 2, "endPos": 12},
            ]
        }
    )

    _mock_llm_text(monkeypatch, response_text, "grammar")

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "I want order pizza yesterday.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 1}},
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "errors": [
            {
                "errorText": "want order",
                "errorType": "GRAMMAR",
                "suggestion": "want to order",
                "explanation": "Use to.",
                "startPos": 2,
                "endPos": 12,
            }
        ]
    }


def test_grammar_check_filters_oversized_explanation(client, monkeypatch):
    response_text = json.dumps(
        {
            "errors": [
                {
                    "errorText": "want order",
                    "errorType": "GRAMMAR",
                    "suggestion": "want to order",
                    "explanation": "x" * 501,
                    "startPos": 2,
                    "endPos": 12,
                }
            ]
        }
    )

    _mock_llm_text(monkeypatch, response_text, "grammar")

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "I want order pizza.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 200
    assert response.get_json() == {"errors": []}


def test_grammar_check_filters_oversized_error_text_and_suggestion(client, monkeypatch):
    response_text = json.dumps(
        {
            "errors": [
                {
                    "errorText": "x" * 501,
                    "errorType": "GRAMMAR",
                    "suggestion": "y",
                    "explanation": "Too long original span.",
                    "startPos": 0,
                    "endPos": 501,
                },
                {
                    "errorText": "bad",
                    "errorType": "GRAMMAR",
                    "suggestion": "x" * 501,
                    "explanation": "Too long suggestion.",
                    "startPos": 502,
                    "endPos": 505,
                },
            ]
        }
    )

    _mock_llm_text(monkeypatch, response_text, "grammar")

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": f"{'x' * 501} bad", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 200
    assert response.get_json() == {"errors": []}


def test_grammar_check_rejects_too_long_input(client):
    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "x" * 2001, "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 400
    assert "inputText" in response.get_json()["error"]


@pytest.mark.parametrize("errors", [None, {"errorText": "bad"}, "bad"])
def test_grammar_check_returns_bad_gateway_for_missing_or_malformed_errors(client, monkeypatch, errors):
    _mock_llm_text(monkeypatch, json.dumps({} if errors is None else {"errors": errors}), "grammar")

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "I want order pizza.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 502
    assert response.get_json() == {"error": "LLM returned invalid response shape"}


def test_grammar_check_returns_bad_gateway_when_llm_generation_fails(client, monkeypatch):
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "test-model")

    def fake_generate_llm_text(prompt, task_name, model=None):
        raise ai_app.LlmGenerationError("LLM generation failed")

    monkeypatch.setattr("app.generate_llm_text", fake_generate_llm_text)

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "I want order pizza.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 502
    assert response.get_json() == {"error": "LLM generation failed"}


def test_grammar_check_rejects_unhashable_allowed_error_type(client):
    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "I want order pizza.", "constraints": {"allowedErrorTypes": [{}], "maxErrors": 20}},
    )

    assert response.status_code == 400
    assert "allowedErrorTypes" in response.get_json()["error"]


def test_grammar_check_filters_unhashable_and_non_string_llm_error_types(client, monkeypatch):
    response_text = json.dumps(
        {
            "errors": [
                {"errorText": "bad", "errorType": {}, "suggestion": "x", "explanation": "x", "startPos": 0, "endPos": 3},
                {"errorText": "bad", "errorType": 123, "suggestion": "x", "explanation": "x", "startPos": 0, "endPos": 3},
                {
                    "errorText": "want order",
                    "errorType": "GRAMMAR",
                    "suggestion": "want to order",
                    "explanation": "Use to.",
                    "startPos": 2,
                    "endPos": 12,
                },
            ]
        }
    )

    _mock_llm_text(monkeypatch, response_text, "grammar")

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "I want order pizza.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "errors": [
            {
                "errorText": "want order",
                "errorType": "GRAMMAR",
                "suggestion": "want to order",
                "explanation": "Use to.",
                "startPos": 2,
                "endPos": 12,
            }
        ]
    }


def test_grammar_check_preserves_leading_space_offsets(client, monkeypatch):
    def assert_prompt(prompt):
        assert '"inputText": "  I want order pizza."' in prompt

    response_text = json.dumps(
        {
            "errors": [
                {
                    "errorText": "want order",
                    "errorType": "GRAMMAR",
                    "suggestion": "want to order",
                    "explanation": "Use to.",
                    "startPos": 4,
                    "endPos": 14,
                }
            ]
        }
    )

    _mock_llm_text(monkeypatch, response_text, "grammar", assert_prompt)

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "  I want order pizza.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "errors": [
            {
                "errorText": "want order",
                "errorType": "GRAMMAR",
                "suggestion": "want to order",
                "explanation": "Use to.",
                "startPos": 4,
                "endPos": 14,
            }
        ]
    }


def test_grammar_check_filters_mismatched_error_text_and_span(client, monkeypatch):
    response_text = json.dumps(
        {
            "errors": [
                {
                    "errorText": "want order",
                    "errorType": "GRAMMAR",
                    "suggestion": "want to order",
                    "explanation": "Use to.",
                    "startPos": 0,
                    "endPos": 10,
                },
                {
                    "errorText": "order",
                    "errorType": "GRAMMAR",
                    "suggestion": "to order",
                    "explanation": "Use to.",
                    "startPos": 7,
                    "endPos": 12,
                },
            ]
        }
    )

    _mock_llm_text(monkeypatch, response_text, "grammar")

    response = client.post(
        "/grammar-checks/check",
        json={"inputText": "I want order pizza.", "constraints": {"allowedErrorTypes": ["GRAMMAR"], "maxErrors": 20}},
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "errors": [
            {
                "errorText": "order",
                "errorType": "GRAMMAR",
                "suggestion": "to order",
                "explanation": "Use to.",
                "startPos": 7,
                "endPos": 12,
            }
        ]
    }


def _ai_tutor_payload(**overrides):
    payload = {
        "practiceType": "FREE_CHAT",
        "title": "Free talk",
        "latestMessage": "Hello",
        "recentMessages": [],
        "constraints": {"maxReplyLength": 4000, "maxFeedbackItems": 1, "feedbackStyle": "GENTLE"},
    }
    payload.update(overrides)
    return payload


def _mock_ai_tutor_model(monkeypatch, response_text, prompt_assertion=None):
    _mock_llm_text(monkeypatch, response_text, "ai_tutor", prompt_assertion)


def test_ai_tutor_rejects_missing_json(client):
    response = client.post("/ai-tutor/respond", data="not-json")

    assert response.status_code == 400
    assert "JSON" in response.get_json()["error"]


def test_ai_tutor_rejects_invalid_practice_type(client):
    response = client.post("/ai-tutor/respond", json=_ai_tutor_payload(practiceType="BAD"))

    assert response.status_code == 400
    assert "practiceType" in response.get_json()["error"]


@pytest.mark.parametrize(
    ("field", "value", "expected_error"),
    [
        ("title", "   ", "title"),
        ("title", "x" * 121, "title"),
        ("latestMessage", "   ", "latestMessage"),
        ("latestMessage", "x" * 2001, "latestMessage"),
    ],
)
def test_ai_tutor_rejects_invalid_title_and_latest_message(client, field, value, expected_error):
    response = client.post("/ai-tutor/respond", json=_ai_tutor_payload(**{field: value}))

    assert response.status_code == 400
    assert expected_error in response.get_json()["error"]


def test_ai_tutor_requires_api_key(client, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_DEFAULT_MODEL", "default-model")

    response = client.post("/ai-tutor/respond", json=_ai_tutor_payload())

    assert response.status_code == 503
    assert "LLM_API_KEY" in response.get_json()["error"]


def test_ai_tutor_returns_reply_and_feedback(client, monkeypatch):
    def assert_prompt(prompt):
        assert "friendly native speaker" in prompt
        assert "Return only valid JSON" in prompt
        assert "ROLEPLAY means stay in the scenario from title" in prompt
        assert "Do not include markdown, commentary, or extra keys" in prompt

    _mock_ai_tutor_model(
        monkeypatch,
        json.dumps(
            {
                "replyText": " Sure, what kind of pizza would you like? ",
                "feedback": {
                    "errorType": "GRAMMAR",
                    "originalText": " I want order pizza. ",
                    "correctedText": " I want to order a pizza. ",
                    "explanation": " Use want to before the verb. ",
                },
            }
        ),
        assert_prompt,
    )

    response = client.post(
        "/ai-tutor/respond",
        json=_ai_tutor_payload(
            practiceType="ROLEPLAY",
            title=" At the restaurant ",
            latestMessage=" I want order pizza. ",
        ),
    )

    assert response.status_code == 200
    assert response.get_json() == {
        "replyText": "Sure, what kind of pizza would you like?",
        "feedback": {
            "errorType": "GRAMMAR",
            "originalText": "I want order pizza.",
            "correctedText": "I want to order a pizza.",
            "explanation": "Use want to before the verb.",
        },
    }


def test_ai_tutor_accepts_null_feedback(client, monkeypatch):
    _mock_ai_tutor_model(monkeypatch, json.dumps({"replyText": "That sounds great. Tell me more.", "feedback": None}))

    response = client.post("/ai-tutor/respond", json=_ai_tutor_payload())

    assert response.status_code == 200
    assert response.get_json() == {"replyText": "That sounds great. Tell me more.", "feedback": None}


def test_ai_tutor_accepts_fenced_json(client, monkeypatch):
    _mock_ai_tutor_model(
        monkeypatch,
        """```json
        {"replyText": "Nice answer. What happened next?", "feedback": null}
        ```""",
    )

    response = client.post("/ai-tutor/respond", json=_ai_tutor_payload())

    assert response.status_code == 200
    assert response.get_json() == {"replyText": "Nice answer. What happened next?", "feedback": None}


@pytest.mark.parametrize("response_text", ["not-json", json.dumps([{"replyText": "Hello"}]), json.dumps({"replyText": "   "})])
def test_ai_tutor_returns_bad_gateway_for_invalid_or_malformed_response(client, monkeypatch, response_text):
    _mock_ai_tutor_model(monkeypatch, response_text)

    response = client.post("/ai-tutor/respond", json=_ai_tutor_payload())

    assert response.status_code == 502
    assert response.get_json()["error"] in {
        "LLM returned invalid response shape",
        "LLM returned invalid JSON: Expecting value",
    }


def test_ai_tutor_filters_invalid_feedback_to_null(client, monkeypatch):
    _mock_ai_tutor_model(
        monkeypatch,
        json.dumps(
            {
                "replyText": "I understand. Try saying it one more time.",
                "feedback": {
                    "errorType": "BAD",
                    "originalText": "I want order pizza.",
                    "correctedText": "I want to order a pizza.",
                    "explanation": "Use want to before the verb.",
                },
            }
        ),
    )

    response = client.post("/ai-tutor/respond", json=_ai_tutor_payload())

    assert response.status_code == 200
    assert response.get_json() == {"replyText": "I understand. Try saying it one more time.", "feedback": None}


def test_ai_tutor_accepts_recent_ai_message_longer_than_latest_message_limit(client, monkeypatch):
    _mock_ai_tutor_model(monkeypatch, json.dumps({"replyText": "Thanks for the context. What would you like to say next?", "feedback": None}))

    response = client.post(
        "/ai-tutor/respond",
        json=_ai_tutor_payload(recentMessages=[{"senderType": "AI", "message": "x" * 3000}]),
    )

    assert response.status_code == 200
    assert response.get_json() == {"replyText": "Thanks for the context. What would you like to say next?", "feedback": None}


def test_ai_tutor_rejects_recent_message_longer_than_prompt_guard(client):
    response = client.post(
        "/ai-tutor/respond",
        json=_ai_tutor_payload(recentMessages=[{"senderType": "AI", "message": "x" * 4001}]),
    )

    assert response.status_code == 400
    assert "recentMessages" in response.get_json()["error"]


def test_ai_tutor_rejects_too_many_recent_messages(client):
    response = client.post(
        "/ai-tutor/respond",
        json=_ai_tutor_payload(recentMessages=[{"senderType": "USER", "message": "Hello"}] * 11),
    )

    assert response.status_code == 400
    assert "recentMessages" in response.get_json()["error"]


def test_ai_tutor_rejects_invalid_recent_message_shape(client):
    response = client.post(
        "/ai-tutor/respond",
        json=_ai_tutor_payload(recentMessages=[{"senderType": "BOT", "message": "Hello"}]),
    )

    assert response.status_code == 400
    assert "recentMessages" in response.get_json()["error"]


def _skill_cells(skill, levels=("A1", "A2", "B1", "B2", "C1", "C2")):
    return [
        {
            "skill": skill,
            "cefrLevel": level,
            "correctCount": 3,
            "totalCount": 3,
            "passed": True,
            "answeredCount": 3,
        }
        for level in levels
    ]


def _course_candidate(course_id, name="Grammar Foundations", skill="GRAMMAR", level="A1"):
    return {
        "courseId": course_id,
        "title": name,
        "name": name,
        "type": "GRAMMAR",
        "level": level,
        "description": "Build grammar foundations with guided practice.",
        "teacherName": "Teacher Linh",
        "enrolled": False,
        "skills": [skill],
        "skillLevels": [{"skill": skill, "cefrLevel": level}],
        "topics": ["Present simple"],
        "knowledgePoints": ["present simple"],
    }


def _course_recommendation_payload():
    return {
        "student": {"correlationId": "6f1c0d1e-2a3b-4c5d-8e9f-0a1b2c3d4e5f", "level": "B1"},
        "assessmentSummary": {
            "assessmentId": 3,
            "level": "B1",
            "scorePercent": 72,
            "completedAt": "2026-12-01T10:15:30Z",
            "totalCorrect": 52,
            "totalItems": 72,
        },
        "skillStats": [
            {
                "skill": "GRAMMAR",
                "scorePercent": 50,
                "attempts": 18,
                "weakKnowledgePoints": ["present simple"],
                "correctCount": 9,
                "totalCount": 18,
            }
        ],
        "learningHistory": {
            "recentCourseIds": [],
            "recentLessonTitles": [],
            "weaknesses": [],
            "recentCourses": [],
        },
        "candidateCourses": [
            _course_candidate(10, "Grammar Foundations", "GRAMMAR", "A1"),
            _course_candidate(11, "Reading First Steps", "READING", "A2"),
        ],
        "constraints": {"maxItems": 3, "allowedCourseIds": [10, 11]},
        "evidenceSource": "PLACEMENT",
        "writingStatus": "NOT_ASSESSED",
        "skillProfiles": [
            {
                "skill": "GRAMMAR",
                "indicativeBand": "A2",
                "confidence": "LOW",
                "correctCount": 12,
                "totalCount": 18,
                "weakKnowledgePoints": ["present simple"],
                "cells": _skill_cells("GRAMMAR"),
            },
            {
                "skill": "READING",
                "indicativeBand": "B1",
                "confidence": "MEDIUM",
                "correctCount": 14,
                "totalCount": 18,
                "weakKnowledgePoints": [],
                "cells": _skill_cells("READING"),
            },
        ],
    }


def _history_only_course_payload():
    payload = _course_recommendation_payload()
    payload["student"] = {"correlationId": "6f1c0d1e-2a3b-4c5d-8e9f-0a1b2c3d4e5f", "level": None}
    payload["assessmentSummary"] = None
    payload["skillProfiles"] = []
    payload["evidenceSource"] = "LEARNING_HISTORY"
    payload["learningHistory"] = {
        "recentCourseIds": [1],
        "recentLessonTitles": ["Present simple"],
        "weaknesses": ["present simple"],
        "recentCourses": [{"courseId": 1, "title": "Completed Grammar", "level": "A1"}],
    }
    return payload


def _post_without_prompt(client, monkeypatch, payload):
    def fail_prompt(_payload):
        raise AssertionError("prompt should not be built for an invalid course request")

    monkeypatch.setattr("app.build_course_recommendation_prompt", fail_prompt)
    return client.post("/course-recommendations/generate", json=payload)


def test_course_recommendation_accepts_full_placement_evidence(client, monkeypatch):
    _mock_llm_text(
        monkeypatch,
        json.dumps(
            {
                "weaknesses": ["present simple"],
                "recommendations": [{"courseId": 10, "score": 0.94, "reason": "Grammar fit"}],
            }
        ),
        "course_recommendation",
    )

    response = client.post("/course-recommendations/generate", json=_course_recommendation_payload())

    assert response.status_code == 200
    assert response.get_json() == {
        "weaknesses": ["present simple"],
        "recommendations": [{"courseId": 10, "score": 0.94, "reason": "Grammar fit"}],
    }


def test_course_recommendation_accepts_history_only_evidence(client, monkeypatch):
    def assert_prompt(prompt):
        assert '"evidenceSource": "LEARNING_HISTORY"' in prompt

    _mock_llm_text(
        monkeypatch,
        json.dumps(
            {
                "weaknesses": ["present simple"],
                "recommendations": [{"courseId": 10, "score": 0.8, "reason": "History fit"}],
            }
        ),
        "course_recommendation",
        assert_prompt,
    )

    response = client.post("/course-recommendations/generate", json=_history_only_course_payload())

    assert response.status_code == 200
    assert response.get_json()["recommendations"] == [
        {"courseId": 10, "score": 0.8, "reason": "History fit"}
    ]


@pytest.mark.parametrize(
    ("mutate", "expected_error"),
    [
        (lambda payload: payload.pop("evidenceSource"), "evidenceSource"),
        (lambda payload: payload.update(evidenceSource="GUESS"), "evidenceSource"),
        (lambda payload: payload.pop("writingStatus"), "writingStatus"),
        (lambda payload: payload.update(writingStatus="B1"), "writingStatus"),
        (lambda payload: payload["student"].pop("correlationId"), "correlationId"),
        (lambda payload: payload["student"].update(correlationId="   "), "correlationId"),
        (lambda payload: payload["student"].update(email="student@example.com"), "student"),
        (lambda payload: payload.update(studentId=42), "studentId"),
        (lambda payload: payload["constraints"].update(allowedCourseIds=[10, 99]), "allowedCourseIds"),
        (lambda payload: payload["constraints"].update(allowedCourseIds=[10, 10]), "allowedCourseIds"),
        (lambda payload: payload["constraints"].update(allowedCourseIds=["10"]), "allowedCourseIds"),
        (lambda payload: payload["candidateCourses"].append(_course_candidate(10)), "candidateCourses"),
        (
            lambda payload: payload["skillProfiles"][0]["cells"][0].update(answeredCount=99),
            "skillProfiles",
        ),
        (
            lambda payload: payload["skillProfiles"][0]["cells"][0].update(cefrLevel="Z9"),
            "skillProfiles",
        ),
    ],
)
def test_course_recommendation_rejects_invalid_evidence_contract(client, monkeypatch, mutate, expected_error):
    payload = _course_recommendation_payload()
    mutate(payload)

    response = _post_without_prompt(client, monkeypatch, payload)

    assert response.status_code == 400
    assert expected_error in response.get_json()["error"]


@pytest.mark.parametrize(
    ("mutate", "expected_error"),
    [
        (
            lambda payload: payload.update(assessmentSummary={"assessmentId": 3}),
            "LEARNING_HISTORY",
        ),
        (lambda payload: payload.update(skillProfiles=[]), None),
        (
            lambda payload: payload["student"].update(level="A2"),
            "LEARNING_HISTORY",
        ),
    ],
)
def test_course_recommendation_rejects_fabricated_history_placement_evidence(
    client, monkeypatch, mutate, expected_error
):
    payload = _history_only_course_payload()
    mutate(payload)

    if expected_error is None:
        _mock_llm_text(
            monkeypatch,
            json.dumps({"weaknesses": [], "recommendations": []}),
            "course_recommendation",
        )
        response = client.post("/course-recommendations/generate", json=payload)
        assert response.status_code == 200
        assert response.get_json() == {"weaknesses": [], "recommendations": []}
        return

    response = _post_without_prompt(client, monkeypatch, payload)

    assert response.status_code == 400
    assert expected_error in response.get_json()["error"]


def test_course_recommendation_rejects_non_empty_history_skill_profiles(client, monkeypatch):
    payload = _history_only_course_payload()
    payload["skillProfiles"] = _course_recommendation_payload()["skillProfiles"]

    response = _post_without_prompt(client, monkeypatch, payload)

    assert response.status_code == 400
    assert "LEARNING_HISTORY" in response.get_json()["error"]


def test_course_recommendation_allows_zero_recommendations(client, monkeypatch):
    _mock_llm_text(
        monkeypatch,
        json.dumps({"weaknesses": ["present simple"], "recommendations": []}),
        "course_recommendation",
    )

    response = client.post("/course-recommendations/generate", json=_course_recommendation_payload())

    assert response.status_code == 200
    assert response.get_json() == {"weaknesses": ["present simple"], "recommendations": []}


def test_course_recommendation_drops_all_invalid_recommendations_without_error(client, monkeypatch):
    _mock_llm_text(
        monkeypatch,
        json.dumps(
            {
                "weaknesses": ["present simple"],
                "recommendations": [
                    {"courseId": 99, "score": 0.9, "reason": "Not a candidate"},
                    {"courseId": 10, "score": 2, "reason": "Out of range"},
                    {"courseId": 10, "score": 0.5, "reason": "   "},
                ],
            }
        ),
        "course_recommendation",
    )

    response = client.post("/course-recommendations/generate", json=_course_recommendation_payload())

    assert response.status_code == 200
    assert response.get_json() == {"weaknesses": ["present simple"], "recommendations": []}


def test_course_recommendation_requires_integer_ids_and_filters_writing_claims(client, monkeypatch):
    _mock_llm_text(
        monkeypatch,
        json.dumps(
            {
                "weaknesses": ["Writing accuracy", "present simple", 5, "   "],
                "recommendations": [
                    {"courseId": 10.0, "score": 0.9, "reason": "Float id"},
                    {"courseId": "11", "score": 0.9, "reason": "String id"},
                    {"courseId": 11, "score": 0.85, "reason": "Reading fit"},
                    {"courseId": 11, "score": 0.7, "reason": "Duplicate"},
                    {"courseId": 10, "score": 1.5, "reason": "Out of range"},
                ],
            }
        ),
        "course_recommendation",
    )

    response = client.post("/course-recommendations/generate", json=_course_recommendation_payload())

    assert response.status_code == 200
    assert response.get_json() == {
        "weaknesses": ["present simple"],
        "recommendations": [{"courseId": 11, "score": 0.85, "reason": "Reading fit"}],
    }


def test_course_recommendation_filters_all_writing_claim_word_forms(client, monkeypatch):
    _mock_llm_text(
        monkeypatch,
        json.dumps(
            {
                "weaknesses": [
                    "writes clearly",
                    "wrote weak conclusions",
                    "written accuracy",
                    "has a good writer",
                    "writing control",
                    "present simple",
                ],
                "recommendations": [{"courseId": 10, "score": 0.9, "reason": "Grammar fit"}],
            }
        ),
        "course_recommendation",
    )

    response = client.post("/course-recommendations/generate", json=_course_recommendation_payload())

    assert response.status_code == 200
    assert response.get_json()["weaknesses"] == ["present simple"]


def test_course_recommendation_prompt_forbids_inventing_levels_and_weaknesses():
    prompt = ai_app.build_course_recommendation_prompt(_course_recommendation_payload())

    assert '"courseId": 123' in prompt
    assert "courseId must be a number from constraints.allowedCourseIds" in prompt
    assert "Do not return courseId as a string" in prompt
    assert "Return multiple courses when multiple weaknesses map to different courses" in prompt
    assert "Do not include markdown, commentary, or extra keys" in prompt
    assert "skillLevels" in prompt
    assert "skills" in prompt
    assert "answeredCount" in prompt
    assert "not a weakness" in prompt
    assert "Do not invent" in prompt
    assert "NOT_ASSESSED" in prompt
    assert "Writing" in prompt
    assert "LEARNING_HISTORY" in prompt
    assert "empty recommendations array" in prompt
