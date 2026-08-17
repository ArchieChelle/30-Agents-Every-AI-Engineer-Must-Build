# ===========================================================================
# engine.py — Domain-agnostic Education Intelligence Agent engine
# Chapter 15: Education and Knowledge Agents — ISO/IEC 42001 adaptation
# Book: 30 Agents Every AI Engineer Must Build (Packt Publishing)
#
# This module extracts the reusable cognitive-loop components from the
# Chapter 15 notebook so they can be pointed at *any* subject domain by
# swapping the knowledge graph, item bank, and misconception rules.
#
# The only change from the notebook originals is that FeedbackGenerator's
# prompt is parameterized by `subject` instead of being hard-coded to
# "Python tutor", so the same engine can tutor ISO 42001 (or anything else).
#
# Algorithms are unchanged: BKT (two-step Bayesian update), IRT 2PL adaptive
# placement, ZPD Gaussian curriculum planning, and SM-2 spaced repetition.
# Ref: Ch.15, pp. 423–440
# ===========================================================================

import os
import sys
import math
import json
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx

# --- Reuse the chapter's cross-cutting infrastructure (chapter15/resilience.py) ---
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resilience import ColorLogger, graceful_fallback  # noqa: E402


# ===========================================================================
# Supporting type definitions (subset used by the education agent)
# ===========================================================================

@dataclass
class LearningObjective:
    """A single node in the knowledge graph DAG."""
    id: str
    title: str
    estimated_difficulty: float
    topic: str
    description: str = ""


@dataclass
class Exercise:
    """An assessment item tied to one or more learning objectives."""
    id: str
    description: str
    objective_ids: list = field(default_factory=list)
    primary_objective: str = ""
    topic: str = ""
    difficulty: float = 0.5


@dataclass
class TestResults:
    """Outcome of grading a submission."""
    passed: bool
    summary: str
    details: dict = field(default_factory=dict)


@dataclass
class Feedback:
    """Structured feedback returned by FeedbackGenerator."""
    content: str
    misconceptions_addressed: Optional[dict] = None
    mastery_updates: dict = field(default_factory=dict)


@dataclass
class Review:
    """A spaced-repetition review item with SM-2 scheduling metadata."""
    objective_id: str = ""
    priority: float = 0.0
    interval: int = 1
    repetitions: int = 0


@dataclass
class MisconceptionResult:
    """Output of the two-stage misconception detection pipeline."""
    misconception_id: str = ""
    confidence: float = 0.0
    description: str = ""
    related_objectives: list = field(default_factory=list)
    suggested_remediation: str = ""


# ===========================================================================
# KnowledgeGraph — DAG of objectives with prerequisite edges
# Ref: Ch.15, pp. 423–426
# ===========================================================================

class KnowledgeGraph:
    """Directed acyclic graph of learning objectives with prerequisite edges."""

    def __init__(self) -> None:
        self.graph = nx.DiGraph()
        self.objectives: dict = {}
        self._logger = ColorLogger("KnowledgeGraph")

    def add_objective(self, objective: LearningObjective) -> None:
        self.objectives[objective.id] = objective
        self.graph.add_node(objective.id, objective=objective)

    def add_prerequisite(self, prereq_id: str, dependent_id: str) -> None:
        """prereq_id must be mastered before dependent_id."""
        self.graph.add_edge(prereq_id, dependent_id)

    def get_all_objectives(self) -> list:
        """Return all objectives in topological (prerequisite) order."""
        ordered_ids = list(nx.topological_sort(self.graph))
        return [self.objectives[oid] for oid in ordered_ids if oid in self.objectives]

    def get_objective(self, objective_id: str) -> LearningObjective:
        return self.objectives[objective_id]

    def get_prerequisites(self, objective_id: str) -> list:
        prereq_ids = list(self.graph.predecessors(objective_id))
        return [self.objectives[pid] for pid in prereq_ids if pid in self.objectives]

    def get_dependents(self, objective_id: str) -> list:
        """Return IDs of all downstream objectives (direct and transitive)."""
        return list(nx.descendants(self.graph, objective_id))

    def summary(self) -> str:
        return (
            f"KnowledgeGraph: {len(self.objectives)} objectives, "
            f"{self.graph.number_of_edges()} prerequisite edges"
        )


# ===========================================================================
# StudentModel — per-learner probabilistic mastery belief state
# Ref: Ch.15, pp. 425–427
# ===========================================================================

class StudentModel:
    """Maintains per-learner mastery state across all objectives."""

    def __init__(self, student_id: str, knowledge_graph: KnowledgeGraph) -> None:
        self.student_id = student_id
        self.knowledge_graph = knowledge_graph
        self._logger = ColorLogger("StudentModel")
        self.mastery: dict = {
            obj.id: {
                "p_mastery": 0.1,
                "attempts": 0,
                "last_seen": None,
                "recent_errors": [],
            }
            for obj in knowledge_graph.get_all_objectives()
        }
        self._schedule_meta: dict = {
            obj.id: {
                "reps": 0,
                "interval": 1,
                "ease_factor": 2.5,
                "next_review": None,
            }
            for obj in knowledge_graph.get_all_objectives()
        }
        self._logger.info(
            f"Initialized StudentModel for '{student_id}' "
            f"with {len(self.mastery)} objectives (all at p=0.1)"
        )

    def get_mastery_state(self, student_id: str = None) -> dict:
        return {oid: state["p_mastery"] for oid, state in self.mastery.items()}

    def get_recent_errors(self, objective_id_or_student_id: str,
                          n: int = 10) -> list:
        if objective_id_or_student_id in self.mastery:
            return self.mastery[objective_id_or_student_id].get("recent_errors", [])
        all_errors = []
        for state in self.mastery.values():
            all_errors.extend(state.get("recent_errors", []))
        return all_errors[-n:]

    def get_mastered_objectives(self, student_id: str = None,
                                threshold: float = 0.85) -> dict:
        return {
            oid: self._schedule_meta[oid]
            for oid, state in self.mastery.items()
            if state["p_mastery"] >= threshold
        }

    def update_mastery(self, objective_id: str, new_p: float,
                       error: str = None) -> None:
        state = self.mastery[objective_id]
        old_p = state["p_mastery"]
        state["p_mastery"] = new_p
        state["attempts"] += 1
        state["last_seen"] = datetime.utcnow()
        if error is not None:
            state["recent_errors"].append(error)
            state["recent_errors"] = state["recent_errors"][-5:]
        self._logger.info(
            f"Mastery update: {objective_id} "
            f"{old_p:.3f} → {new_p:.3f} (attempt #{state['attempts']})"
        )

    def get_objective_metadata(self, student_id: str, objective_id: str) -> dict:
        return self._schedule_meta.get(objective_id, {})

    def update_objective_metadata(self, student_id: str,
                                  objective_id: str, **kwargs) -> None:
        meta = self._schedule_meta.setdefault(objective_id, {})
        meta.update(kwargs)


# ===========================================================================
# CurriculumPlanner — ZPD-aligned next-objective selection
# Ref: Ch.15, pp. 426–429
# ===========================================================================

class CurriculumPlanner:
    """Selects next objectives using prerequisite constraints and a
    ZPD-aligned expected-gain ranking."""

    def __init__(self, knowledge_graph: KnowledgeGraph,
                 student_model: StudentModel,
                 content_library: dict = None) -> None:
        self.graph = knowledge_graph
        self.model = student_model
        self.content = content_library or {}
        self.mastery_threshold = 0.8
        self._logger = ColorLogger("CurriculumPlanner")

    def get_next_objectives(self, student_id: str, n: int = 3) -> list:
        self._logger.info(f"Selecting next objectives for student '{student_id}'...")
        mastery = self.model.get_mastery_state(student_id)
        eligible = []
        for objective in self.graph.get_all_objectives():
            prereqs = self.graph.get_prerequisites(objective.id)
            prereqs_met = all(
                mastery.get(p.id, 0.0) >= self.mastery_threshold for p in prereqs
            )
            not_mastered = mastery.get(objective.id, 0.0) < self.mastery_threshold
            if prereqs_met and not_mastered:
                eligible.append(objective)

        ranked = sorted(
            eligible,
            key=lambda obj: self._expected_gain(obj, mastery, student_id),
            reverse=True,
        )
        selected = ranked[:n]
        if selected:
            top = selected[0]
            gain = self._expected_gain(top, mastery, student_id)
            self._logger.success(
                f"Selected {len(selected)} objectives. Top: '{top.id}' (gain={gain:.3f})"
            )
        else:
            self._logger.warn("No eligible objectives found.")
        return selected

    def _expected_gain(self, objective: LearningObjective,
                       mastery: dict, student_id: str) -> float:
        """G(m,d) = exp(-(d - m - delta)^2 / (2*sigma^2)) * (1 + 0.1*downstream)

        delta = 0.2 (optimal 20% gap above current mastery), sigma = 0.25.
        Ref: Ch.15, p. 423 (formula), p. 427 (constants).
        """
        current = mastery.get(objective.id, 0.0)
        difficulty = objective.estimated_difficulty
        delta = 0.2
        sigma = 0.25
        zpd_score = math.exp(-((difficulty - current - delta) ** 2) / (2 * sigma ** 2))
        downstream = len(self.graph.get_dependents(objective.id))
        return zpd_score * (1 + 0.1 * downstream)


# ===========================================================================
# AdaptivePlacementTest — IRT 2PL adaptive diagnostic
# Ref: Ch.15, pp. 428–431
# ===========================================================================

class AdaptivePlacementTest:
    """Adaptive placement test using the 2PL IRT model."""

    def __init__(self, item_bank: list, se_threshold: float = 0.3) -> None:
        self.items = item_bank
        self.se_threshold = se_threshold
        self.theta: float = 0.0
        self.responses: list = []
        self._logger = ColorLogger("PlacementTest")

    @staticmethod
    def p_correct(theta: float, a: float, b: float) -> float:
        """P(correct | theta, a, b) = 1 / (1 + exp(-a * (theta - b)))."""
        z = -a * (theta - b)
        z = max(-500.0, min(500.0, z))
        return 1.0 / (1.0 + math.exp(z))

    def _information(self, item: dict) -> float:
        """Fisher information: I(theta) = a^2 * P * (1 - P)."""
        p = self.p_correct(self.theta, item['a'], item['b'])
        return (item['a'] ** 2) * p * (1 - p)

    def select_next_item(self, used_ids: set) -> Optional[dict]:
        remaining = [i for i in self.items if id(i) not in used_ids]
        if not remaining:
            return None
        return max(remaining, key=self._information)

    def update_theta(self) -> None:
        """Newton-Raphson MLE update over all responses."""
        theta = self.theta
        for _ in range(25):
            num = den = 0.0
            for item, correct in self.responses:
                p = self.p_correct(theta, item['a'], item['b'])
                num += item['a'] * (correct - p)
                den += (item['a'] ** 2) * p * (1 - p)
            if abs(den) < 1e-10:
                break
            step = num / den
            step = max(-1.0, min(1.0, step))
            theta += step
            theta = max(-4.0, min(4.0, theta))
        self.theta = theta

    def standard_error(self) -> float:
        info = sum(
            (it['a'] ** 2)
            * self.p_correct(self.theta, it['a'], it['b'])
            * (1 - self.p_correct(self.theta, it['a'], it['b']))
            for it, _ in self.responses
        )
        return 1.0 / math.sqrt(info) if info > 0 else float('inf')

    def run(self, get_response_fn) -> dict:
        used = set()
        self._logger.info("Starting adaptive placement test...")
        while True:
            item = self.select_next_item(used)
            if item is None:
                self._logger.warn("Item bank exhausted.")
                break
            correct = get_response_fn(item)
            self.responses.append((item, int(correct)))
            used.add(id(item))
            self.update_theta()
            se = self.standard_error()
            self._logger.info(
                f"Item {len(self.responses)}: skill={item['skill']}, "
                f"b={item['b']:.1f}, correct={correct}, "
                f"theta={self.theta:.3f}, SE={se:.3f}"
            )
            if len(self.responses) >= 5 and se < self.se_threshold:
                self._logger.success(
                    f"Converged after {len(self.responses)} items "
                    f"(SE={se:.3f} < {self.se_threshold})"
                )
                break
        return {
            'theta': self.theta,
            'se': self.standard_error(),
            'items_used': len(self.responses),
        }


# ===========================================================================
# Bayesian Knowledge Tracing — two-step belief update
# Ref: Ch.15, pp. 431–433
# ===========================================================================

def bkt_update(p_mastery: float, correct: bool,
               p_transit: float = 0.1,
               p_slip: float = 0.05,
               p_guess: float = 0.2) -> float:
    """Updated mastery probability after one observation (standard BKT)."""
    if correct:
        p_correct_given_L = 1.0 - p_slip
        p_correct_given_not_L = p_guess
    else:
        p_correct_given_L = p_slip
        p_correct_given_not_L = 1.0 - p_guess
    p_obs = (
        p_correct_given_L * p_mastery
        + p_correct_given_not_L * (1 - p_mastery)
    )
    p_posterior = (p_correct_given_L * p_mastery) / p_obs
    return p_posterior + (1 - p_posterior) * p_transit


class BKTTracker:
    """Reusable Bayesian Knowledge Tracing component with configurable params."""

    def __init__(self, p_transit: float = 0.1,
                 p_slip: float = 0.05,
                 p_guess: float = 0.2) -> None:
        self.p_transit = p_transit
        self.p_slip = p_slip
        self.p_guess = p_guess
        self._logger = ColorLogger("BKTTracker")

    def update(self, p_mastery: float, correct: bool) -> float:
        if correct:
            p_correct_L = 1.0 - self.p_slip
            p_correct_not_L = self.p_guess
        else:
            p_correct_L = self.p_slip
            p_correct_not_L = 1.0 - self.p_guess
        p_obs = p_correct_L * p_mastery + p_correct_not_L * (1 - p_mastery)
        posterior = (p_correct_L * p_mastery) / p_obs
        updated = posterior + (1 - posterior) * self.p_transit
        self._logger.info(f"BKT: {p_mastery:.3f} → {updated:.3f} (correct={correct})")
        return updated


# ===========================================================================
# SpacedRepetitionScheduler — SM-2 algorithm
# Ref: Ch.15, pp. 435–437
# ===========================================================================

class SpacedRepetitionScheduler:
    """Manages review scheduling using the SM-2 algorithm."""

    def __init__(self, student_model: StudentModel) -> None:
        self.model = student_model
        self._logger = ColorLogger("SpacedRepetition")

    def get_due_reviews(self, student_id: str, max_reviews: int = 5) -> list:
        mastered = self.model.get_mastered_objectives(student_id)
        due = []
        now = datetime.utcnow()
        for objective_id, metadata in mastered.items():
            next_review = metadata.get("next_review")
            if next_review and next_review <= now:
                days_overdue = (now - next_review).days
                priority = min(days_overdue / 7.0, 1.0)
                due.append(Review(
                    objective_id=objective_id,
                    priority=priority,
                    interval=metadata.get("interval", 1),
                    repetitions=metadata.get("reps", 0),
                ))
        due.sort(key=lambda r: r.priority, reverse=True)
        self._logger.info(
            f"{len(due)} objectives due for review "
            f"(returning top {min(len(due), max_reviews)})"
        )
        return due[:max_reviews]

    def update_schedule(self, student_id: str, objective_id: str,
                        quality: int) -> None:
        """SM-2 update. Quality 0 (fail) .. 5 (perfect recall).

        ease = max(1.3, ease + 0.1 - (5-q)*(0.08 + (5-q)*0.02))
        Ref: Ch.15, pp. 436–437.
        """
        meta = self.model.get_objective_metadata(student_id, objective_id)
        reps = meta.get("reps", 0)
        interval = meta.get("interval", 1)
        ease = meta.get("ease_factor", 2.5)
        if quality >= 3:
            if reps == 0:
                interval = 1
            elif reps == 1:
                interval = 6
            else:
                interval = int(interval * ease)
            reps += 1
        else:
            reps = 0
            interval = 1
        ease = max(1.3, ease + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
        next_review = datetime.utcnow() + timedelta(days=interval)
        self.model.update_objective_metadata(
            student_id, objective_id,
            reps=reps, interval=interval, ease_factor=ease, next_review=next_review,
        )
        self._logger.info(
            f"Schedule updated: {objective_id} → interval={interval}d, "
            f"reps={reps}, ease={ease:.2f}, quality={quality}"
        )


# ===========================================================================
# Misconception detection + feedback generation
# Ref: Ch.15, pp. 437–440
# ===========================================================================

class MisconceptionLibrary:
    """Two-stage misconception detection: fast rule-based, LLM fallback.

    The rule set is injected (subject-specific), so the same detector works
    for Python, ISO 42001, or any other domain.
    """

    def __init__(self, llm_client, rules: list = None) -> None:
        self.llm = llm_client
        self._logger = ColorLogger("MisconceptionDetector")
        self._rules = rules if rules is not None else []

    def detect_rule_based(self, submission: str,
                          objective_ids: list) -> MisconceptionResult:
        """Stage 1: match submission against known patterns (first 2 keywords)."""
        submission_lower = submission.lower()
        for rule in self._rules:
            if all(kw in submission_lower for kw in rule["pattern_keywords"][:2]):
                self._logger.info(
                    f"Rule-based match: {rule['id']} (confidence={rule['confidence']})"
                )
                return MisconceptionResult(
                    misconception_id=rule["id"],
                    confidence=rule["confidence"],
                    description=rule["description"],
                    related_objectives=rule["related_objectives"],
                    suggested_remediation=rule.get("suggested_remediation", "review_clause"),
                )
        return MisconceptionResult(confidence=0.0)

    @graceful_fallback(
        fallback_value=MisconceptionResult(confidence=0.0),
        component="MisconceptionDetector",
    )
    def detect_llm(self, submission: str, exercise: Exercise,
                   history: list) -> MisconceptionResult:
        """Stage 2: LLM-based detection (invoked when Stage 1 confidence < 0.7)."""
        prompt = (
            f"Diagnose the misconception in this learner submission.\n"
            f"Question: {exercise.description}\n"
            f"Submission:\n{submission}\n"
            f"Recent error pattern: {history}\n"
            f"Return a JSON object with: misconception_id, confidence, "
            f"related_objectives, suggested_remediation."
        )
        response = self.llm.generate(prompt)
        try:
            data = json.loads(response)
            return MisconceptionResult(
                misconception_id=data.get("misconception_id", ""),
                confidence=data.get("confidence", 0.5),
                description=data.get("description", ""),
                related_objectives=data.get("related_objectives", []),
                suggested_remediation=data.get("suggested_remediation", ""),
            )
        except (json.JSONDecodeError, TypeError):
            self._logger.warn("LLM response not valid JSON; using raw text.")
            return MisconceptionResult(
                misconception_id="llm_detected",
                confidence=0.5,
                description=response[:200],
            )


class FeedbackGenerator:
    """Generates personalized, context-aware pedagogical feedback.

    Follows the 4-part pedagogical contract (Ch.15, p. 439):
      1. Acknowledge correct elements
      2. Localize error without revealing the solution
      3. Ask a guiding question
      4. Address the underlying misconception

    `subject` parameterizes the tutor persona so the engine is domain-neutral.
    """

    def __init__(self, llm_client, student_model: StudentModel,
                 misconception_library: MisconceptionLibrary,
                 subject: str = "the subject") -> None:
        self.llm = llm_client
        self.model = student_model
        self.misconceptions = misconception_library
        self.subject = subject
        self._logger = ColorLogger("FeedbackGenerator")

    @graceful_fallback(
        fallback_value=Feedback(content="[Feedback unavailable — see instructor.]"),
        component="FeedbackGenerator",
    )
    def generate_feedback(self, student_id: str, exercise: Exercise,
                          submission: str, test_results: TestResults) -> Feedback:
        self._logger.info(
            f"Generating feedback for student '{student_id}' "
            f"on exercise '{exercise.id}'"
        )
        mastery = self.model.get_mastery_state(student_id)
        history = self.model.get_recent_errors(student_id, n=10)

        detected = self.misconceptions.detect_rule_based(submission, exercise.objective_ids)
        if detected.confidence < 0.7:
            self._logger.info(
                f"Rule-based confidence {detected.confidence:.2f} < 0.7; invoking LLM stage."
            )
            detected = self.misconceptions.detect_llm(submission, exercise, history)

        prompt = (
            f"You are an expert tutor in {self.subject}.\n"
            f"The learner is working on: {exercise.description}\n"
            f"Their answer:\n{submission}\n"
            f"Grading result: {test_results.summary}\n"
            f"Learner context:\n"
            f"- Current mastery of {exercise.topic}: "
            f"{mastery.get(exercise.primary_objective, 0.0):.0%}\n"
            f"- Recent error patterns: {history}\n"
            f"- Detected misconceptions: {detected}\n"
            f"Generate feedback that:\n"
            f"1. Acknowledges what the learner did correctly\n"
            f"2. Identifies the specific error without revealing the full answer\n"
            f"3. Asks a guiding question that leads toward the fix\n"
            f"4. If a misconception is detected, address the underlying confusion"
        )
        response = self.llm.generate(prompt)
        feedback = Feedback(
            content=response,
            misconceptions_addressed=(
                {"id": detected.misconception_id, "confidence": detected.confidence}
                if detected.misconception_id else None
            ),
            mastery_updates={},
        )
        self._logger.success(
            f"Feedback generated ({len(response)} chars). "
            f"Misconception: {detected.misconception_id or 'none detected'}"
        )
        return feedback
