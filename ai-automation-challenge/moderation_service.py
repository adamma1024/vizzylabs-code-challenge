import asyncio
import json
from typing import Optional
from models import ModerationRequest, ModerationResult, ViolationType
from mock_clients import MockOpenAIClient, MockAnthropicClient


CATEGORIES = ("hate", "violence", "sexual", "spam")


class ModerationService:
    """
    Content moderation service using dual-provider tolerance system.

    Design:
    - OpenAI provides per-category scores
    - Anthropic provides a holistic safe/unsafe assessment
    - When Anthropic says "safe", we dampen OpenAI's scores (tolerance)
    - Category-specific thresholds: higher for violence/sexual (creator success),
      lower for hate/spam (trust & safety)
    - Trade-off: we accept some false negatives to reduce false positives
    """

    def __init__(self, openai_key: str, anthropic_key: str):
        self.openai_client = MockOpenAIClient(api_key=openai_key)
        self.anthropic_client = MockAnthropicClient(api_key=anthropic_key)

        self.category_thresholds = {
            "violence": 0.75,
            "sexual": 0.75,
            "hate": 0.4,
            "spam": 0.4,
        }

        # How much Anthropic's "safe" assessment dampens OpenAI scores.
        # 0.0 = fully trust OpenAI, 1.0 = fully trust Anthropic.
        self.tolerance_weight = 0.5

    async def moderate_content(self, request: ModerationRequest) -> ModerationResult:
        """Moderate content using dual-provider tolerance system."""
        openai_task = self.openai_client.moderations.create(input=request.content)
        anthropic_task = self._get_anthropic_assessment(request.content)

        openai_response, anthropic_assessment = await asyncio.gather(
            openai_task, anthropic_task
        )

        # Extract OpenAI per-category scores
        openai_result = openai_response.results[0]
        openai_scores = {
            cat: getattr(openai_result.category_scores, cat) for cat in CATEGORIES
        }

        # Apply tolerance: dampen OpenAI scores when Anthropic says safe
        combined_scores = self._apply_tolerance(openai_scores, anthropic_assessment)

        # Find highest category and apply its threshold
        max_category = max(combined_scores, key=combined_scores.get)
        max_score = combined_scores[max_category]
        threshold = self.category_thresholds[max_category]
        is_flagged = max_score >= threshold

        # Map to violation type
        violation_type = ViolationType.NONE
        if is_flagged:
            category_map = {
                "hate": ViolationType.HATE_SPEECH,
                "violence": ViolationType.VIOLENCE,
                "sexual": ViolationType.ADULT_CONTENT,
                "spam": ViolationType.SPAM,
            }
            violation_type = category_map.get(max_category, ViolationType.NONE)

        reasoning = self._build_reasoning(
            combined_scores, max_category, max_score, threshold,
            is_flagged, anthropic_assessment,
        )

        return ModerationResult(
            is_safe=not is_flagged,
            confidence=max_score,
            violation_type=violation_type,
            reasoning=reasoning,
            provider="combined",
        )

    def _apply_tolerance(self, openai_scores: dict, anthropic: dict) -> dict:
        """
        Dampen OpenAI scores when Anthropic disagrees.

        If Anthropic says safe with high confidence, we pull OpenAI's scores
        toward Anthropic's effective violation score (1 - confidence).
        This creates tolerance for false-positive-prone categories.
        """
        if anthropic["is_safe"]:
            # Anthropic's effective violation score — low when Anthropic is confident it's safe
            anthropic_violation = 1.0 - anthropic["confidence"]
            w = self.tolerance_weight
            return {
                cat: (1 - w) * score + w * anthropic_violation
                for cat, score in openai_scores.items()
            }
        else:
            # Anthropic also thinks it's unsafe — no dampening
            return openai_scores

    async def _get_anthropic_assessment(self, content: str) -> dict:
        """Call Anthropic and parse its holistic assessment."""
        response = await self.anthropic_client.messages.create(
            model="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": content}],
            max_tokens=256,
        )
        return json.loads(response.content[0].text)

    def _build_reasoning(
        self, scores: dict, max_category: str, max_score: float,
        threshold: float, is_flagged: bool, anthropic: dict,
    ) -> str:
        """Build human-readable explanation of the moderation decision."""
        anthropic_reasoning = anthropic.get("reasoning", "")

        if is_flagged:
            return (
                f"Content flagged for {max_category} "
                f"(combined score: {max_score:.2f}, threshold: {threshold}). "
                f"{anthropic_reasoning}"
            )

        above_baseline = {cat: s for cat, s in scores.items() if s > 0.1}
        if above_baseline:
            details = ", ".join(f"{c}: {s:.2f}" for c, s in above_baseline.items())
            return (
                f"Content is safe. Elevated categories [{details}] "
                f"remain below their thresholds. {anthropic_reasoning}"
            )

        return f"Content is safe with low scores across all categories. {anthropic_reasoning}"
