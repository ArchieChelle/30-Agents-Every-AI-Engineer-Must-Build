# ===========================================================================
# iso42001_demo.py — End-to-end ISO/IEC 42001 study-coach demo
# Chapter 15 adaptation of the Education Intelligence Agent
# Book: 30 Agents Every AI Engineer Must Build (Packt Publishing)
#
# Runs fully offline in Simulation Mode (no API key). Set OPENAI_API_KEY to
# route feedback generation through a live LLM instead of ISO42001MockLLM.
#
#   python iso42001_demo.py
#
# The demo follows one learner, "Priya" (an AI compliance analyst preparing
# for an ISO 42001 exam), through:
#   1. An IRT adaptive placement test that estimates her ability (theta).
#   2. A Bayesian-Knowledge-Tracing learning trajectory on a hard objective
#      (the 6.1.2 vs 6.1.4 risk-vs-impact distinction), including a
#      misconception she holds and the targeted feedback that corrects it.
#   3. SM-2 spaced-repetition scheduling once the objective is mastered.
#   4. A curriculum-planner recommendation for what to study next.
# ===========================================================================

import os
import random

from engine import (
    StudentModel, CurriculumPlanner, AdaptivePlacementTest, BKTTracker,
    SpacedRepetitionScheduler, MisconceptionLibrary, FeedbackGenerator,
    Exercise, TestResults,
)
from iso42001_content import (
    build_knowledge_graph, ITEM_BANK, MISCONCEPTION_RULES, ISO42001MockLLM,
)
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resilience import ColorLogger  # noqa: E402

SUBJECT = "ISO/IEC 42001 (AI Management Systems)"
STUDENT_ID = "priya_001"
MASTERY_THRESHOLD = 0.85


def get_llm_client():
    """Return ISO42001MockLLM (Simulation) or a live OpenAI wrapper."""
    log = ColorLogger("Setup")
    if not os.getenv("OPENAI_API_KEY"):
        log.info("No API key detected — running in SIMULATION MODE (ISO42001MockLLM).")
        return ISO42001MockLLM()

    from openai import OpenAI
    client = OpenAI()

    class LiveLLM:
        def generate(self, prompt: str, **kwargs) -> str:
            r = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=kwargs.get("max_tokens", 1024),
                temperature=kwargs.get("temperature", 0.7),
            )
            return r.choices[0].message.content

    log.success("API key detected — running in LIVE MODE (OpenAI gpt-4o).")
    return LiveLLM()


def run_placement(kg, log):
    """IRT 2PL adaptive placement for a learner strong on foundations,
    weaker on advanced clauses (true ability theta ≈ 0.2)."""
    log.info("-" * 60)
    log.info("STEP 1: Adaptive placement test (IRT 2PL)")
    log.info("-" * 60)
    rng = random.Random(42)

    def respond(item):
        true_theta = 0.2
        p = AdaptivePlacementTest.p_correct(true_theta, item["a"], item["b"])
        return rng.random() < p

    test = AdaptivePlacementTest(ITEM_BANK, se_threshold=0.3)
    result = test.run(respond)
    log.success(
        f"Placement complete: theta={result['theta']:.3f}, "
        f"SE={result['se']:.3f}, items_used={result['items_used']}"
    )
    return result


def seed_from_placement(model, log):
    """Translate the placement outcome into starting mastery beliefs:
    Priya has the foundations down but has not yet solidified the risk clauses."""
    log.info("Seeding StudentModel from placement result...")
    model.update_mastery("aims_fundamentals", 0.90)
    model.update_mastery("pdca_cycle", 0.88)
    model.update_mastery("context_clause4", 0.86)
    model.update_mastery("leadership_clause5", 0.86)
    model.update_mastery("planning_clause6", 0.86)
    model.update_mastery("support_clause7", 0.85)
    model.update_mastery("ai_risk_assessment", 0.82)
    # The objective we will actively teach:
    model.update_mastery("ai_impact_assessment", 0.10)


def teach_objective(model, bkt, scheduler, feedback_gen, log):
    """BKT learning trajectory on the 6.1.4 impact-assessment objective."""
    objective = "ai_impact_assessment"
    log.info("-" * 60)
    log.info("STEP 2: Teaching 'Clause 6.1.4 — AI System Impact Assessment'")
    log.info("-" * 60)
    log.info(f"Initial mastery: {model.get_mastery_state()[objective]:.2f}")

    # STAGE 1 — correct recall of the definition
    log.info("STAGE 1: 'Who does the impact assessment protect?' (correct)")
    p = model.get_mastery_state()[objective]
    p = bkt.update(p, correct=True)
    model.update_mastery(objective, p)
    log.success(f"  Mastery → {p:.4f}. Agent: advance.")

    # STAGE 2 — the misconception: conflates 6.1.2 and 6.1.4
    log.info("STAGE 2: Scenario question (incorrect — risk/impact conflation)")
    p = model.get_mastery_state()[objective]
    p = bkt.update(p, correct=False)
    model.update_mastery(objective, p, error="conflated 6.1.2 risk with 6.1.4 impact")
    log.warn(f"  Mastery → {p:.4f}. Agent: diagnose + give feedback.")

    exercise = Exercise(
        id="impact_vs_risk_scenario",
        description=(
            "A hiring model may disadvantage a protected group. Which ISO 42001 "
            "activity is designed to surface this, and whom does it assess?"),
        objective_ids=[objective, "ai_risk_assessment"],
        primary_objective=objective,
        topic="risk",
    )
    submission = (
        "The impact assessment and the risk assessment are the same thing — "
        "both just measure risk to the project's objectives, so I'd run the "
        "risk assessment and record the impact on our delivery timeline."
    )
    grading = TestResults(
        passed=False,
        summary="Incorrect: names risk-to-organization, not consequences to affected people.",
    )
    fb = feedback_gen.generate_feedback(STUDENT_ID, exercise, submission, grading)
    if fb.misconceptions_addressed:
        log.info(
            f"  Misconception detected: {fb.misconceptions_addressed['id']} "
            f"(confidence={fb.misconceptions_addressed['confidence']:.2f})"
        )
    log.info("  --- Feedback to learner ---")
    for line in fb.content.split("\n"):
        log.info(f"    {line}" if line else "")

    # STAGE 3 — correct after the guiding question
    log.info("STAGE 3: Re-answer after feedback (correct)")
    p = model.get_mastery_state()[objective]
    p = bkt.update(p, correct=True)
    model.update_mastery(objective, p)
    log.success(f"  Mastery → {p:.4f}. Agent: reinforce.")

    # STAGE 4 — correct application to a new scenario
    log.info("STAGE 4: Apply to a new scenario (correct)")
    p = model.get_mastery_state()[objective]
    p = bkt.update(p, correct=True)
    model.update_mastery(objective, p)
    log.success(f"  Mastery → {p:.4f}. Agent: schedule spaced review.")
    scheduler.update_schedule(STUDENT_ID, objective, quality=3)

    # STAGE 5 — spaced review a few days later
    log.info("STAGE 5: Spaced review (correct, unaided)")
    p = model.get_mastery_state()[objective]
    p = bkt.update(p, correct=True)
    model.update_mastery(objective, p)
    if p >= MASTERY_THRESHOLD:
        log.success(f"  Mastery → {p:.4f} — THRESHOLD {MASTERY_THRESHOLD} CROSSED!")
    else:
        log.info(f"  Mastery → {p:.4f} (below threshold)")
    scheduler.update_schedule(STUDENT_ID, objective, quality=5)
    return objective, p


def main():
    log = ColorLogger("ISO42001-Coach")
    log.info("=" * 60)
    log.info("ISO/IEC 42001 STUDY COACH — Learner: Priya (compliance analyst)")
    log.info("=" * 60)

    kg = build_knowledge_graph()
    llm = get_llm_client()

    model = StudentModel(STUDENT_ID, kg)
    bkt = BKTTracker(p_transit=0.1, p_slip=0.05, p_guess=0.2)
    planner = CurriculumPlanner(kg, model)
    scheduler = SpacedRepetitionScheduler(model)
    misconceptions = MisconceptionLibrary(llm, rules=MISCONCEPTION_RULES)
    feedback_gen = FeedbackGenerator(llm, model, misconceptions, subject=SUBJECT)

    run_placement(kg, log)
    seed_from_placement(model, log)
    objective, final_p = teach_objective(model, bkt, scheduler, feedback_gen, log)

    # STEP 3 — what to study next
    log.info("-" * 60)
    log.info("STEP 3: Curriculum planner — recommended next objectives")
    log.info("-" * 60)
    next_objs = planner.get_next_objectives(STUDENT_ID, n=3)
    for obj in next_objs:
        log.info(f"  • {obj.id} — {obj.title} (difficulty {obj.estimated_difficulty})")

    log.info("=" * 60)
    log.success(
        f"Session complete. '{objective}' mastery: {final_p:.4f} "
        f"({'mastered' if final_p >= MASTERY_THRESHOLD else 'in progress'})."
    )
    assert final_p >= MASTERY_THRESHOLD, "Expected Priya to cross the mastery threshold"


if __name__ == "__main__":
    main()
