"""Tests for answer.py. They use a fake model: no network and no real API key."""

import answer as answer_module
from answer import (
    DEFAULT_MODEL,
    MISSING_KEY_MESSAGE,
    NETWORK_MESSAGE,
    NOT_FOUND_MESSAGE,
    RATE_LIMIT_MESSAGE,
    RETRY_WAIT_SECONDS,
    answer,
    article_numbers,
    build_prompt,
    check_citations,
    check_quotes,
    format_output,
    find_citations,
)

# Two retrieved chunks, as retrieve() would return them.
CHUNKS = [
    {"chunk_id": "p33_c1", "page_number": 33, "article": 4,
     "text": "Article 4\nDefinitions\n'personal data' means any information relating to an identified or "
             "identifiable natural person", "distance": 0.2},
    {"chunk_id": "p36_c1", "page_number": 36, "article": 6,
     "text": "Article 6\nLawfulness of processing", "distance": 0.3},
]


GOOD_ANSWER = (
    "Personal data is any information about a person who can be identified [Article 4, page 33]. "
    '"any information relating to an identified or identifiable natural person" [Article 4, page 33]'
)


class FakeModel:
    """Pretends to be Gemini: returns canned replies (or raises canned errors) in order."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeAPIError(Exception):
    """Looks like a google-genai API error: it carries an HTTP status code."""

    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class APIConnectionError(Exception):
    """Same class name as google-genai's network error."""


class FakeSleep:
    def __init__(self):
        self.calls = []

    def __call__(self, seconds):
        self.calls.append(seconds)


# ---------- normal cited answer ----------

def test_normal_answer_with_valid_citations_is_verified():
    model = FakeModel(GOOD_ANSWER)
    result = answer("What is personal data?", generate=model, chunks=CHUNKS)
    assert result["status"] == "answered"
    assert result["verified"] is True
    assert result["citations"] == [(4, 33)]
    assert result["invalid_citations"] == []
    assert "[Article 4, page 33]" in result["answer"]


def test_prompt_contains_question_sources_and_their_labels():
    model = FakeModel("x [Article 4, page 33]")
    answer("What is personal data?", generate=model, chunks=CHUNKS)
    prompt = model.prompts[0]
    assert "What is personal data?" in prompt
    assert "[Article 4, page 33]" in prompt and "[Article 6, page 36]" in prompt
    assert "ONLY" in prompt and "NOT_FOUND" in prompt


# ---------- quotes ----------

def test_quote_missing_from_cited_chunk_is_flagged_unverified():
    model = FakeModel('Data is anything. "personal data means any pizza" [Article 4, page 33]')
    result = answer("q", generate=model, chunks=CHUNKS)
    assert result["verified"] is False
    assert result["quotes_missing"] == ["personal data means any pizza"]
    assert "quote" in result["message"]


def test_quote_that_is_in_a_different_chunk_than_the_cited_one_is_flagged():
    found, missing = check_quotes('"Lawfulness of processing" [Article 4, page 33]', CHUNKS)
    assert found == [] and len(missing) == 1


def test_quote_check_ignores_case_line_breaks_and_curly_quotes():
    chunks = [dict(CHUNKS[0], text="Article 4\n\u2018personal data\u2019 means any\ninformation")]
    found, missing = check_quotes('\u201cPersonal data\u201d means any information" [Article 4, page 33]', chunks)
    assert missing == []
    found, missing = check_quotes('"\'personal data\' means any information" [Article 4, page 33]', chunks)
    assert found and not missing


def test_quote_with_ellipsis_is_checked_part_by_part():
    found, missing = check_quotes('"any information ... natural person" [Article 4, page 33]', CHUNKS)
    assert found and not missing


def test_answer_without_a_quote_is_unverified():
    result = answer("q", generate=FakeModel("Personal data is information [Article 4, page 33]."), chunks=CHUNKS)
    assert result["verified"] is False
    assert "no quote" in result["message"]


def test_prompt_asks_for_plain_english_then_exact_quote():
    model = FakeModel(GOOD_ANSWER)
    answer("q", generate=model, chunks=CHUNKS)
    assert "plain, everyday English" in model.prompts[0] and "exact quote" in model.prompts[0]


# ---------- printed output ----------

def test_output_puts_answer_first_then_check_and_short_chunk_list():
    result = answer("q", generate=FakeModel(GOOD_ANSWER), chunks=CHUNKS)
    lines = format_output(result).splitlines()
    assert lines[0] == "Answer:"
    assert lines[1].startswith("Personal data is any information")
    assert any(l.startswith("Check: Verified") for l in lines)
    assert lines[-1] == "Retrieved: Article 4 p33, Article 6 p36"


def test_output_for_not_found():
    result = answer("q", generate=FakeModel("NOT_FOUND"), chunks=CHUNKS)
    assert format_output(result).splitlines()[:2] == ["Answer:", NOT_FOUND_MESSAGE]


# ---------- not found ----------

def test_not_found_reply_gives_clear_not_found_result():
    result = answer("What is the capital of France?", generate=FakeModel("NOT_FOUND"), chunks=CHUNKS)
    assert result["status"] == "not_found"
    assert result["message"] == NOT_FOUND_MESSAGE
    assert result["verified"] is False


def test_no_retrieved_chunks_is_not_found_without_calling_the_model():
    model = FakeModel()  # would fail if called (no replies)
    result = answer("anything", generate=model, chunks=[])
    assert result["status"] == "not_found"
    assert model.prompts == []


# ---------- made-up citations ----------

def test_made_up_citation_is_flagged_unverified():
    model = FakeModel("Fines can reach 20 million euro [Article 83, page 82]. "
                      'Processing needs a lawful basis [Article 6, page 36]. "Lawfulness of processing" [Article 6, page 36]')
    result = answer("How high are fines?", generate=model, chunks=CHUNKS)
    assert result["status"] == "answered"
    assert result["verified"] is False
    assert result["invalid_citations"] == [(83, 82)]
    assert result["citations"] == [(6, 36)]
    assert "UNVERIFIED" in result["message"]


def test_right_article_on_wrong_page_is_flagged():
    valid, invalid = check_citations("x [Article 4, page 36]", CHUNKS)
    assert valid == [] and invalid == [(4, 36)]


def test_answer_without_any_citation_is_unverified():
    result = answer("q", generate=FakeModel("Personal data is information."), chunks=CHUNKS)
    assert result["verified"] is False
    assert "no citations" in result["message"]


def test_find_citations_is_lenient_about_format_and_drops_repeats():
    text = "a [Article 4, page 33] b [article 4 , p. 33] c [Article 6,page 36]"
    assert find_citations(text) == [(4, 33), (6, 36)]


# ---------- missing key ----------

def test_missing_key_gives_clear_message_and_does_not_search(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def no_search(*args, **kwargs):
        raise AssertionError("must not search without a key")

    monkeypatch.setattr(answer_module, "retrieve", no_search)
    result = answer("What is personal data?")
    assert result["status"] == "error"
    assert result["message"] == MISSING_KEY_MESSAGE


def test_blank_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    assert answer("q", chunks=CHUNKS)["message"] == MISSING_KEY_MESSAGE


# ---------- rate limit (429) ----------

def test_rate_limit_is_retried_once_after_a_short_wait():
    model = FakeModel(FakeAPIError(429), GOOD_ANSWER)
    sleep = FakeSleep()
    result = answer("q", generate=model, chunks=CHUNKS, sleep=sleep)
    assert result["status"] == "answered" and result["verified"] is True
    assert sleep.calls == [RETRY_WAIT_SECONDS]
    assert len(model.prompts) == 2


def test_rate_limit_twice_gives_clear_message():
    model = FakeModel(FakeAPIError(429), FakeAPIError(429))
    sleep = FakeSleep()
    result = answer("q", generate=model, chunks=CHUNKS, sleep=sleep)
    assert result["status"] == "error"
    assert result["message"] == RATE_LIMIT_MESSAGE
    assert sleep.calls == [RETRY_WAIT_SECONDS]  # exactly one retry


def test_rate_limit_with_code_attribute_is_also_recognised():
    err = Exception("429")
    err.code = 429  # google.genai.errors.APIError uses .code
    result = answer("q", generate=FakeModel(err, err), chunks=CHUNKS, sleep=FakeSleep())
    assert result["message"] == RATE_LIMIT_MESSAGE


# ---------- other failures ----------

def test_network_error_gives_clear_message_without_retry():
    sleep = FakeSleep()
    result = answer("q", generate=FakeModel(APIConnectionError("down")), chunks=CHUNKS, sleep=sleep)
    assert result["status"] == "error"
    assert result["message"] == NETWORK_MESSAGE
    assert sleep.calls == []


def test_builtin_connection_error_is_a_network_error():
    result = answer("q", generate=FakeModel(ConnectionError()), chunks=CHUNKS, sleep=FakeSleep())
    assert result["message"] == NETWORK_MESSAGE


def test_empty_response_gives_clear_message():
    for empty in ("", "   ", None):
        result = answer("q", generate=FakeModel(empty), chunks=CHUNKS)
        assert result["status"] == "error"
        assert "empty response" in result["message"]


def test_other_api_error_reports_status_code():
    result = answer("q", generate=FakeModel(FakeAPIError(404)), chunks=CHUNKS, sleep=FakeSleep())
    assert result["status"] == "error"
    assert "HTTP 404" in result["message"] and "model name" in result["message"]


# ---------- Article numbers from headings ----------

def test_article_numbers_follow_headings_across_pages():
    ids = ["p33_c0", "p32_c1", "p32_c0", "p34_c0", "p33_c1"]  # deliberately out of order
    docs = ["end of Article 1", "Article 1\nSubject-matter", "intro text",
            "rest of Article 2", "Article 2\nMaterial scope"]
    assert article_numbers(ids, docs) == {
        "p32_c0": None, "p32_c1": 1, "p33_c0": 1, "p33_c1": 2, "p34_c0": 2,
    }


def test_article_numbers_ignore_references_inside_sentences():
    assert article_numbers(["p40_c0"], ["as referred to in Article 6(1)"]) == {"p40_c0": None}


def test_chunk_without_article_is_labelled_clearly_in_prompt():
    prompt = build_prompt("q", [{"chunk_id": "p32_c0", "page_number": 32, "article": None, "text": "t"}])
    assert "[no Article, page 32]" in prompt


def test_default_model_is_a_small_free_tier_model():
    assert DEFAULT_MODEL == "gemini-3.5-flash-lite"
