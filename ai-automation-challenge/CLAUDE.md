# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

A technical interview challenge (15 min) for AI Automation Engineer candidates. It's a content moderation FastAPI service with **intentionally conflicting business requirements** — the code works perfectly and has no bugs. The challenge tests decision-making and trade-off analysis, not debugging.

## Commands

```bash
pip install -r requirements.txt          # Install dependencies
uvicorn main:app --reload                # Run dev server (localhost:8000)

# Test the moderation endpoint
curl -X POST "http://localhost:8000/moderate" \
  -H "Content-Type: application/json" \
  -d '{"content": "Check out my cooking tutorial!", "creator_id": "chef123"}'
```

No test suite exists. No linter configured.

## Architecture

~300 lines of Python. Single-endpoint FastAPI service using a service layer pattern:

```
POST /moderate → main.py → ModerationService → MockOpenAIClient → ModerationResult
```

- **main.py** — FastAPI app with `/moderate` (POST) and `/health` (GET). Initializes `ModerationService` via lifespan context manager.
- **moderation_service.py** — Core logic. Hardcoded `confidence_threshold = 0.5`. Only uses OpenAI client; Anthropic client is instantiated but **never called**.
- **models.py** — Pydantic models: `ModerationRequest`, `ModerationResult`, `ModerationResponse`, `ViolationType` enum (hate_speech, violence, adult_content, spam, none).
- **mock_clients.py** — Simulates OpenAI and Anthropic APIs with keyword-based heuristics. Contains **intentional false positives** (cooking→violence, fitness→sexual, medical→violence) and **intentional false negatives** (supplement scams and coded hate speech score below threshold).

## Key Design Decisions to Understand

1. **Mock clients replace real APIs** — `MockOpenAIClient` and `MockAnthropicClient` simulate realistic API responses. No real API keys needed (defaults to "mock-key").
2. **Single-provider architecture** — Only OpenAI is used for moderation. The Anthropic client exists in `ModerationService.__init__` but is never invoked — this is an intentional gap candidates may address.
3. **Flat threshold** — One threshold (0.5) applies to all content categories uniformly. The false positive/negative behaviors in `mock_clients.py` are tuned around this value (false positives score 0.61–0.72, false negatives score 0.38–0.42).
4. **Opaque reasoning** — `ModerationResult.reasoning` is always the string `"Automated moderation check"` with no explanation of why content was flagged.

## The Business Conflict (Context for Changes)

Three stakeholders want incompatible things:
- **Creator Success**: Reduce false positives (cooking/fitness wrongly flagged)
- **Trust & Safety**: Increase recall (catch supplement scams, coded hate speech)
- **Engineering Manager**: Add transparency (explain WHY decisions are made)

Any modification should acknowledge this tension. There is no single correct solution.
