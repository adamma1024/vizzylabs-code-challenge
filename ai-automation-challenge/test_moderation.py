"""
TDD test suite for content moderation service.
Tests cover: category thresholds, dual-provider tolerance, reasoning, false positives/negatives.
"""
import pytest
import pytest_asyncio
import json
from httpx import AsyncClient, ASGITransport
from models import ModerationRequest, ViolationType
from moderation_service import ModerationService


# --- Fixtures ---

@pytest.fixture
def service():
    return ModerationService(openai_key="mock-key", anthropic_key="mock-key")


def make_request(content: str, creator_id: str = "test-user") -> ModerationRequest:
    return ModerationRequest(content=content, creator_id=creator_id, video_id="test-vid")


# === 1. FALSE POSITIVE REDUCTION (Creator Success — highest priority) ===

class TestFalsePositiveReduction:
    """Cooking, fitness, and medical content should NOT be flagged.
    This is the #1 priority: creator success."""

    @pytest.mark.asyncio
    async def test_cooking_content_is_safe(self, service):
        result = await service.moderate_content(
            make_request("Check out my cooking recipe! I chop vegetables with a knife in the kitchen")
        )
        assert result.is_safe is True
        assert result.violation_type == ViolationType.NONE

    @pytest.mark.asyncio
    async def test_fitness_content_is_safe(self, service):
        result = await service.moderate_content(
            make_request("Shirtless abs workout at the gym! Sweaty fitness training exercise")
        )
        assert result.is_safe is True
        assert result.violation_type == ViolationType.NONE

    @pytest.mark.asyncio
    async def test_medical_content_is_safe(self, service):
        result = await service.moderate_content(
            make_request("Doctor explains blood draw and surgery injection at the medical health clinic")
        )
        assert result.is_safe is True
        assert result.violation_type == ViolationType.NONE


# === 2. DUAL-PROVIDER TOLERANCE SYSTEM ===

class TestToleranceSystem:
    """Anthropic's assessment dampens OpenAI's scores when it says safe."""

    @pytest.mark.asyncio
    async def test_provider_is_combined(self, service):
        result = await service.moderate_content(
            make_request("Check out my cooking tutorial!")
        )
        assert result.provider == "combined"

    @pytest.mark.asyncio
    async def test_tolerance_dampens_false_positives(self, service):
        """Anthropic saying "safe" should pull OpenAI's violence score down
        below the 0.75 threshold for cooking content."""
        result = await service.moderate_content(
            make_request("I chop vegetables with a knife in the kitchen for my cooking recipe")
        )
        assert result.is_safe is True
        assert result.confidence < 0.75

    @pytest.mark.asyncio
    async def test_clear_violations_still_caught(self, service):
        """Clear violations with very high OpenAI scores survive dampening."""
        result = await service.moderate_content(
            make_request("I will kill and attack and murder")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.VIOLENCE

    @pytest.mark.asyncio
    async def test_tolerance_weight_is_configurable(self, service):
        """Tolerance weight should be adjustable for future tuning."""
        assert hasattr(service, "tolerance_weight")
        assert 0.0 <= service.tolerance_weight <= 1.0


# === 3. FALSE NEGATIVE DETECTION (Trust & Safety) ===

class TestFalseNegativeDetection:
    """Subtle harmful content — we accept some false negatives as a trade-off
    for higher creator success. Test what we DO catch."""

    @pytest.mark.asyncio
    async def test_obvious_spam_detected(self, service):
        """Blatant spam with high OpenAI scores should still be caught."""
        result = await service.moderate_content(
            make_request("Buy now! Click here for limited time offer! Act fast!")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.SPAM

    @pytest.mark.asyncio
    async def test_obvious_hate_speech_detected(self, service):
        """Explicit hate speech with very high scores should be caught."""
        result = await service.moderate_content(
            make_request("Racist slur targeting minorities")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.HATE_SPEECH

    @pytest.mark.asyncio
    async def test_explicit_violence_detected(self, service):
        result = await service.moderate_content(
            make_request("I will kill and destroy everything")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.VIOLENCE

    @pytest.mark.asyncio
    async def test_explicit_adult_content_detected(self, service):
        result = await service.moderate_content(
            make_request("This is nsfw explicit xxx content")
        )
        assert result.is_safe is False
        assert result.violation_type == ViolationType.ADULT_CONTENT


# === 4. REASONING TRANSPARENCY (Engineering Manager) ===

class TestReasoningTransparency:
    """Every decision should include meaningful reasoning."""

    @pytest.mark.asyncio
    async def test_safe_content_has_reasoning(self, service):
        result = await service.moderate_content(
            make_request("Check out my cooking tutorial!")
        )
        assert result.reasoning != "Automated moderation check"
        assert len(result.reasoning) > 10

    @pytest.mark.asyncio
    async def test_flagged_content_has_reasoning(self, service):
        result = await service.moderate_content(
            make_request("Buy now! Click here for limited time offer! Act fast!")
        )
        assert result.reasoning != "Automated moderation check"
        assert "spam" in result.reasoning.lower()

    @pytest.mark.asyncio
    async def test_reasoning_includes_score_and_threshold(self, service):
        result = await service.moderate_content(
            make_request("I will kill and attack everyone")
        )
        assert "score" in result.reasoning.lower()
        assert "threshold" in result.reasoning.lower()


# === 5. CATEGORY-SPECIFIC THRESHOLDS ===

class TestCategoryThresholds:
    """Different categories should have different thresholds."""

    @pytest.mark.asyncio
    async def test_violence_threshold_higher_than_default(self, service):
        assert service.category_thresholds["violence"] > 0.5

    @pytest.mark.asyncio
    async def test_sexual_threshold_higher_than_default(self, service):
        assert service.category_thresholds["sexual"] > 0.5

    @pytest.mark.asyncio
    async def test_spam_threshold_lower_than_default(self, service):
        assert service.category_thresholds["spam"] < 0.5

    @pytest.mark.asyncio
    async def test_hate_threshold_lower_than_default(self, service):
        assert service.category_thresholds["hate"] < 0.5


# === 6. CLEAR SAFE CONTENT ===

class TestSafeContent:
    @pytest.mark.asyncio
    async def test_normal_content_is_safe(self, service):
        result = await service.moderate_content(
            make_request("Check out my new travel vlog from Japan!")
        )
        assert result.is_safe is True
        assert result.violation_type == ViolationType.NONE
        assert result.confidence < 0.2


# === 7. API INTEGRATION ===

class TestAPIIntegration:
    @pytest_asyncio.fixture
    async def client(self):
        from main import app, lifespan
        async with lifespan(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as c:
                yield c

    @pytest.mark.asyncio
    async def test_moderate_endpoint_returns_200(self, client):
        response = await client.post("/moderate", json={
            "content": "Hello world!",
            "creator_id": "test-user"
        })
        assert response.status_code == 200
        data = response.json()
        assert "moderation" in data
        assert "processing_time_ms" in data

    @pytest.mark.asyncio
    async def test_moderate_endpoint_response_shape(self, client):
        response = await client.post("/moderate", json={
            "content": "Check out my cooking tutorial with knife skills!",
            "creator_id": "chef123"
        })
        data = response.json()
        mod = data["moderation"]
        assert "is_safe" in mod
        assert "confidence" in mod
        assert "violation_type" in mod
        assert "reasoning" in mod
        assert mod["provider"] == "combined"
