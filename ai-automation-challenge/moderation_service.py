from typing import Optional
from models import ModerationRequest, ModerationResult, ViolationType
from mock_clients import MockOpenAIClient, MockAnthropicClient


# Per-category thresholds — tuned to address stakeholder complaints:
# - Higher violence/adult thresholds → fewer false positives on cooking/fitness
# - Lower spam/hate thresholds → catch supplement scams and subtle hate speech
CATEGORY_THRESHOLDS = {
    "violence": 0.75,      # cooking videos score 0.72 → now passes
    "hate": 0.35,          # coded hate scores 0.38 → now caught
    "sexual": 0.70,        # fitness content scores 0.68 → now passes
    "spam": 0.35,          # supplement scams score 0.42 → now caught
}

# How close a score must be to its threshold to flag for human review
BORDERLINE_MARGIN = 0.10

CATEGORY_TO_VIOLATION = {
    "hate": ViolationType.HATE_SPEECH,
    "violence": ViolationType.VIOLENCE,
    "sexual": ViolationType.ADULT_CONTENT,
    "spam": ViolationType.SPAM,
}


class ModerationService:
    """
    Content moderation service with per-category thresholds.

    Key design decisions:
    - We apply OUR OWN thresholds instead of trusting the provider's flagged boolean
    - Each category has an independent threshold tuned to business needs
    - Borderline scores (within BORDERLINE_MARGIN of threshold) get flagged for future human review
    - Reasoning is generated from actual scores, not hardcoded
    """

    def __init__(self, openai_key: str, anthropic_key: str):
        self.openai_client = MockOpenAIClient(api_key=openai_key)
        self.anthropic_client = MockAnthropicClient(api_key=anthropic_key)
        self.thresholds = CATEGORY_THRESHOLDS

    async def moderate_content(self, request: ModerationRequest) -> ModerationResult:
        """Moderate content using OpenAI with per-category threshold logic."""
        response = await self.openai_client.moderations.create(input=request.content)
        result = response.results[0]
        scores = result.category_scores

        # Extract raw scores into a dict — fixes the original iteration bug
        category_scores = {
            "hate": scores.hate,
            "violence": scores.violence,
            "sexual": scores.sexual,
            "spam": scores.spam,
        }

        # Apply per-category thresholds instead of trusting result.flagged
        violations = {}
        for category, score in category_scores.items():
            threshold = self.thresholds[category]
            if score >= threshold:
                violations[category] = score

        # Determine the worst violation (highest score above its threshold)
        is_safe = len(violations) == 0
        if violations:
            worst_category = max(violations, key=violations.get)
            worst_score = violations[worst_category]
            violation_type = CATEGORY_TO_VIOLATION[worst_category]
        else:
            worst_category = max(category_scores, key=category_scores.get)
            worst_score = category_scores[worst_category]
            violation_type = ViolationType.NONE

        # Check if any score is borderline (close to threshold)
        requires_review = False
        for category, score in category_scores.items():
            threshold = self.thresholds[category]
            if abs(score - threshold) <= BORDERLINE_MARGIN and score > 0.1:
                requires_review = True
                break

        # Build transparent reasoning
        reasoning = self._build_reasoning(
            is_safe, category_scores, violations, worst_category, worst_score
        )

        return ModerationResult(
            is_safe=is_safe,
            confidence=worst_score,
            violation_type=violation_type,
            reasoning=reasoning,
            provider="openai",
            category_scores=category_scores,
            requires_human_review=requires_review,
        )

    def _build_reasoning(
        self,
        is_safe: bool,
        scores: dict[str, float],
        violations: dict[str, float],
        worst_category: str,
        worst_score: float,
    ) -> str:
        """Generate human-readable reasoning from category scores."""
        score_summary = ", ".join(
            f"{cat}: {score:.2f} (threshold: {self.thresholds[cat]:.2f})"
            for cat, score in scores.items()
            if score > 0.05
        )

        if is_safe:
            return (
                f"Content is safe. All scores below thresholds. "
                f"Scores: [{score_summary}]"
            )

        return (
            f"Content flagged for {worst_category} "
            f"(score: {worst_score:.2f}, threshold: {self.thresholds[worst_category]:.2f}). "
            f"Scores: [{score_summary}]"
        )
