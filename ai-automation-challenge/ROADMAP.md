# Content Moderation Service — Roadmap

## Approach A: Category-Specific Thresholds + Dual Provider (Current)

**Goal:** Address all three stakeholder concerns with minimal complexity.

### What We're Building
1. **Category-specific thresholds** — Higher thresholds for violence/sexual (0.75) to reduce false positives on cooking/fitness/medical content. Lower thresholds for hate/spam (0.4) to improve recall on coded hate speech and supplement scams.
2. **Dual-provider averaging** — Call both OpenAI and Anthropic, average their per-category scores. No single provider gets the final say.
3. **Decision reasoning** — Every moderation result includes a human-readable explanation of why content was flagged or cleared, including which categories scored high and what thresholds were applied.

### Stakeholder Impact
| Stakeholder | Improvement |
|---|---|
| Creator Success | False positives reduced via higher violence/sexual thresholds |
| Trust & Safety | Better recall via dual-provider signal + lower hate/spam thresholds |
| Engineering Manager | Full reasoning on every decision |

### Limitations
- Thresholds are manually tuned without production data
- No human review queue for borderline cases
- Both providers are called on every request (no fast-path for obvious content)

---

## Approach B: Multi-Stage Pipeline (Future)

**Goal:** Production-grade moderation with confidence bands, human review, and adaptive thresholds.

### Architecture

```
Request → Stage 1 (Fast Check) → [Clear/Obvious Violation/Borderline]
                                        ↓
                              Stage 2 (Deep Analysis — Anthropic)
                                        ↓
                              [Clear/Violation/Uncertain]
                                        ↓
                              Human Review Queue
```

### Key Changes from Approach A
1. **Confidence bands** — Instead of binary threshold, use three bands:
   - High confidence safe (< 0.3): auto-approve
   - High confidence violation (> 0.8): auto-flag
   - Borderline (0.3–0.8): escalate to Stage 2 or human review
2. **Conditional provider routing** — Only call Anthropic for borderline cases (cost optimization)
3. **Human review queue** — Uncertain cases go to human moderators with AI-generated context
4. **Adaptive thresholds** — Learn from human review decisions to tune thresholds per category over time
5. **Appeal workflow** — Creators can appeal flagged content, triggering re-review with additional context

### Prerequisites (Must Resolve First)
- **User privacy investigation** — How to handle video content in the pipeline without exposing creator data to third-party APIs
- **Human review infrastructure** — Queue system, moderator dashboard, SLA tracking
- **Production data** — Need real moderation data to calibrate confidence bands and adaptive thresholds
- **Cost modeling** — Understand per-request cost of dual-provider calls vs. conditional routing

### Migration Path from A → B
- Approach A's category thresholds become the initial values for Approach B's confidence bands
- Approach A's dual-provider averaging becomes Stage 2's deep analysis
- Approach A's reasoning format carries forward into the human review context
- No breaking API changes — `POST /moderate` response schema stays the same, adds optional fields

---

## Timeline Estimate

| Phase | Scope | Status |
|---|---|---|
| Approach A | Category thresholds + dual provider + reasoning | In Progress |
| Privacy Investigation | Video content handling research | Not Started |
| Approach B Design | Confidence bands + routing + review queue | Blocked on privacy |
| Approach B Implementation | Full multi-stage pipeline | Blocked on design |
