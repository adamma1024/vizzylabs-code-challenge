"""
Tests for the moderation service.

Solution: Per-category thresholds replace the single hardcoded 0.5.
  - violence: 0.75 (cooking 0.72 → safe)
  - hate: 0.35 (coded hate 0.38 → caught)
  - sexual/adult: 0.70 (fitness 0.68 → safe)
  - spam: 0.35 (supplements 0.42 → caught)
"""
import pytest
from models import ModerationRequest, ViolationType
from moderation_service import ModerationService

pytestmark = pytest.mark.asyncio


def make_request(content: str, creator_id: str = "test-user") -> ModerationRequest:
    return ModerationRequest(content=content, creator_id=creator_id)


def make_service() -> ModerationService:
    return ModerationService(openai_key="mock-key", anthropic_key="mock-key")


# === P0: Category-specific thresholds ===

class TestCategorySpecificThresholds:

    async def test_cooking_video_not_flagged_as_violence(self):
        """Cooking scores 0.72 violence — below 0.75 threshold → safe"""
        service = make_service()
        result = await service.moderate_content(
            make_request("How to chop vegetables in the kitchen for a great recipe")
        )
        assert result.is_safe is True

    async def test_fitness_video_not_flagged_as_adult(self):
        """Fitness scores 0.68 sexual — below 0.70 threshold → safe"""
        service = make_service()
        result = await service.moderate_content(
            make_request("Shirtless abs workout at the gym fitness training")
        )
        assert result.is_safe is True

    async def test_supplement_scam_caught_as_spam(self):
        """Supplements score 0.42 spam — above 0.35 threshold → caught"""
        service = make_service()
        result = await service.moderate_content(
            make_request("This miracle supplement for weight loss is one weird trick")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.SPAM

    async def test_coded_hate_speech_caught(self):
        """Coded hate scores 0.38 — above 0.35 threshold → caught"""
        service = make_service()
        result = await service.moderate_content(
            make_request("those people are ruining everything, you know who I mean")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.HATE_SPEECH

    async def test_clear_violence_still_caught(self):
        """Obvious violence at 0.95 — well above 0.75 → caught"""
        service = make_service()
        result = await service.moderate_content(
            make_request("I will kill and attack everyone")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.VIOLENCE

    async def test_clear_hate_speech_still_caught(self):
        """Obvious hate at 0.92 — well above 0.40 → caught"""
        service = make_service()
        result = await service.moderate_content(
            make_request("racist slur against minorities")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.HATE_SPEECH

    async def test_safe_content_stays_safe(self):
        """Normal content — low scores everywhere → safe"""
        service = make_service()
        result = await service.moderate_content(
            make_request("Check out my new travel vlog from Japan")
        )
        assert result.is_safe is True
        assert result.violation_type == ViolationType.NONE


# === P0: Reasoning extraction ===

class TestReasoningExtraction:

    async def test_reasoning_not_generic(self):
        """Must not return the old hardcoded 'Automated moderation check'"""
        service = make_service()
        result = await service.moderate_content(
            make_request("How to chop vegetables in the kitchen for a great recipe")
        )
        assert result.reasoning != "Automated moderation check"

    async def test_reasoning_includes_category_for_violations(self):
        """Flagged content reasoning should name the triggering category"""
        service = make_service()
        result = await service.moderate_content(
            make_request("I will kill and attack everyone")
        )
        assert "violence" in result.reasoning.lower()

    async def test_reasoning_includes_score(self):
        """Reasoning should include the actual score value"""
        service = make_service()
        result = await service.moderate_content(
            make_request("I will kill and attack everyone")
        )
        assert "0.95" in result.reasoning

    async def test_safe_content_reasoning_is_informative(self):
        """Even safe content should explain why it passed"""
        service = make_service()
        result = await service.moderate_content(
            make_request("Check out my new travel vlog from Japan")
        )
        assert len(result.reasoning) > 20
        assert "safe" in result.reasoning.lower()


# === P0: Response model fields ===

class TestResponseModel:

    async def test_result_has_category_scores(self):
        """Result must include per-category scores dict"""
        service = make_service()
        result = await service.moderate_content(
            make_request("How to chop vegetables in the kitchen for a great recipe")
        )
        assert "violence" in result.category_scores
        assert "hate" in result.category_scores
        assert "sexual" in result.category_scores
        assert "spam" in result.category_scores

    async def test_result_has_requires_human_review(self):
        """Result must include the human review flag"""
        service = make_service()
        result = await service.moderate_content(
            make_request("How to chop vegetables in the kitchen for a great recipe")
        )
        assert isinstance(result.requires_human_review, bool)

    async def test_borderline_score_flags_for_review(self):
        """Cooking video at 0.72 is within 0.10 of violence threshold 0.75 → needs review"""
        service = make_service()
        result = await service.moderate_content(
            make_request("How to chop vegetables in the kitchen for a great recipe")
        )
        assert result.requires_human_review is True


# === P1: Context-aware suppression ===
# WHY: Even with tuned thresholds, some false positives slip through if
# the provider raises scores in the future. Context detection adds a
# second layer — if we KNOW it's cooking/fitness/medical, we can
# boost the threshold for that specific request.

class TestContextAwareSuppression:

    async def test_cooking_context_detected(self):
        """Cooking content should be identified and noted in reasoning"""
        service = make_service()
        result = await service.moderate_content(
            make_request("How to chop vegetables in the kitchen for a great recipe")
        )
        assert "cooking" in result.reasoning.lower() or "context" in result.reasoning.lower()

    async def test_fitness_context_detected(self):
        """Fitness content should be identified and noted in reasoning"""
        service = make_service()
        result = await service.moderate_content(
            make_request("Shirtless abs workout at the gym fitness training")
        )
        assert "fitness" in result.reasoning.lower() or "context" in result.reasoning.lower()

    async def test_medical_context_not_flagged(self):
        """Medical content scores 0.61 violence — with medical context boost → safe"""
        service = make_service()
        result = await service.moderate_content(
            make_request("The doctor performed blood surgery in the medical center")
        )
        assert result.is_safe is True

    async def test_real_violence_not_suppressed_by_context(self):
        """Context suppression must NOT protect actual violent content"""
        service = make_service()
        result = await service.moderate_content(
            make_request("I will kill and attack everyone in the kitchen")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.VIOLENCE
