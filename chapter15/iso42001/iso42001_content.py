# ===========================================================================
# iso42001_content.py — ISO/IEC 42001:2023 domain content for the tutor
# Chapter 15 adaptation: Education Intelligence Agent → ISO 42001 study coach
# Book: 30 Agents Every AI Engineer Must Build (Packt Publishing)
#
# This module supplies the three swappable pieces the engine needs:
#   1. build_knowledge_graph()  — DAG of ISO 42001 objectives + prerequisites
#   2. ITEM_BANK                — IRT-calibrated placement questions
#   3. MISCONCEPTION_RULES      — common exam confusions for rule-based detection
#   4. ISO42001MockLLM          — subject-accurate feedback in Simulation Mode
#
# ISO/IEC 42001:2023 is the AI Management System (AIMS) standard. It follows
# the Annex SL high-level structure (clauses 4–10) plus a set of Annex A
# reference controls selected via a Statement of Applicability.
# ===========================================================================

from engine import LearningObjective, KnowledgeGraph
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from resilience import ColorLogger  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Learning objectives — 12 nodes spanning the standard
#    estimated_difficulty ∈ [0,1] roughly tracks the IRT b-parameter.
# ---------------------------------------------------------------------------
OBJECTIVES = [
    LearningObjective(
        "aims_fundamentals", "AIMS Fundamentals & Scope of ISO 42001", 0.15,
        "foundations",
        "What an AI Management System is, the purpose and scope of "
        "ISO/IEC 42001:2023, and how it relates to responsible AI governance."),
    LearningObjective(
        "pdca_cycle", "Annex SL & the Plan-Do-Check-Act Cycle", 0.25,
        "foundations",
        "The high-level structure shared by ISO management-system standards "
        "and how PDCA drives continual improvement of the AIMS."),
    LearningObjective(
        "context_clause4", "Clause 4 — Context of the Organization", 0.30,
        "clauses",
        "Internal/external issues, interested parties and their needs, and "
        "determining the scope and boundaries of the AIMS."),
    LearningObjective(
        "leadership_clause5", "Clause 5 — Leadership & AI Policy", 0.35,
        "clauses",
        "Top-management commitment, the AI policy, and assigning "
        "organizational roles, responsibilities, and authorities."),
    LearningObjective(
        "planning_clause6", "Clause 6 — Planning (Risks, Objectives)", 0.45,
        "clauses",
        "Actions to address risks and opportunities, AI objectives, and "
        "planning changes to the AIMS."),
    LearningObjective(
        "ai_risk_assessment", "Clause 6.1.2 — AI Risk Assessment", 0.55,
        "risk",
        "A repeatable process to identify, analyze, and evaluate risks the "
        "AI system poses to the organization achieving its objectives."),
    LearningObjective(
        "ai_impact_assessment", "Clause 6.1.4 — AI System Impact Assessment", 0.60,
        "risk",
        "Assessing potential consequences of AI systems to individuals, "
        "groups, and society — distinct from organizational risk."),
    LearningObjective(
        "support_clause7", "Clause 7 — Support (Resources, Competence, Info)", 0.40,
        "clauses",
        "Resources, competence, awareness, communication, and control of "
        "documented information needed for the AIMS."),
    LearningObjective(
        "operation_clause8", "Clause 8 — Operation", 0.60,
        "clauses",
        "Operational planning and control, executing risk treatment, and "
        "carrying out AI system impact assessments in practice."),
    LearningObjective(
        "annexA_controls", "Annex A Controls & Statement of Applicability", 0.65,
        "controls",
        "Reference controls (policy, resources, lifecycle, data, third "
        "parties) and justifying inclusion/exclusion via the SoA."),
    LearningObjective(
        "performance_clause9", "Clause 9 — Performance Evaluation", 0.60,
        "clauses",
        "Monitoring and measurement, internal audit, and management review "
        "of the AIMS."),
    LearningObjective(
        "improvement_clause10", "Clause 10 — Improvement", 0.55,
        "clauses",
        "Nonconformity and corrective action, and continual improvement of "
        "the AIMS."),
]

# ---------------------------------------------------------------------------
# Prerequisite edges (prereq_id → dependent_id). Forms a DAG.
# ---------------------------------------------------------------------------
PREREQUISITES = [
    ("aims_fundamentals", "pdca_cycle"),
    ("aims_fundamentals", "context_clause4"),
    ("context_clause4", "leadership_clause5"),
    ("leadership_clause5", "planning_clause6"),
    ("pdca_cycle", "planning_clause6"),
    ("leadership_clause5", "support_clause7"),
    ("planning_clause6", "ai_risk_assessment"),
    ("ai_risk_assessment", "ai_impact_assessment"),
    ("ai_risk_assessment", "operation_clause8"),
    ("support_clause7", "operation_clause8"),
    ("ai_impact_assessment", "annexA_controls"),
    ("planning_clause6", "annexA_controls"),
    ("operation_clause8", "annexA_controls"),
    ("operation_clause8", "performance_clause9"),
    ("performance_clause9", "improvement_clause10"),
]


def build_knowledge_graph() -> KnowledgeGraph:
    """Construct and return the populated ISO 42001 knowledge graph."""
    kg = KnowledgeGraph()
    log = ColorLogger("ISO42001-KG")
    for obj in OBJECTIVES:
        kg.add_objective(obj)
    for prereq, dependent in PREREQUISITES:
        kg.add_prerequisite(prereq, dependent)
    log.success(kg.summary())
    log.info("Topological order: " + " → ".join(o.id for o in kg.get_all_objectives()))
    return kg


# ---------------------------------------------------------------------------
# 2. IRT item bank — 2PL parameters (a = discrimination, b = difficulty).
#    b is on the theta ability scale (roughly -2 easy .. +2 hard).
# ---------------------------------------------------------------------------
ITEM_BANK = [
    {"skill": "aims_fundamentals", "a": 1.2, "b": -1.6,
     "text": "ISO/IEC 42001 is a management-system standard for what?",
     "answer": "Artificial Intelligence Management Systems (AIMS)"},
    {"skill": "aims_fundamentals", "a": 1.0, "b": -1.2,
     "text": "Does ISO 42001 certify an AI model, or an organization's management system?",
     "answer": "the management system"},
    {"skill": "pdca_cycle", "a": 1.1, "b": -0.8,
     "text": "What does the PDCA cycle stand for?",
     "answer": "Plan-Do-Check-Act"},
    {"skill": "context_clause4", "a": 1.3, "b": -0.5,
     "text": "Which clause requires determining interested parties and the scope of the AIMS?",
     "answer": "Clause 4 (Context of the organization)"},
    {"skill": "leadership_clause5", "a": 1.3, "b": -0.2,
     "text": "Under Clause 5, who must establish the AI policy and demonstrate commitment?",
     "answer": "top management"},
    {"skill": "planning_clause6", "a": 1.4, "b": 0.2,
     "text": "Clause 6 requires planning actions to address what two things?",
     "answer": "risks and opportunities"},
    {"skill": "ai_risk_assessment", "a": 1.5, "b": 0.5,
     "text": "The AI risk assessment (6.1.2) evaluates risk to what?",
     "answer": "the organization achieving its objectives"},
    {"skill": "ai_impact_assessment", "a": 1.6, "b": 0.8,
     "text": "The AI system impact assessment (6.1.4) focuses on consequences to whom?",
     "answer": "individuals, groups, and society"},
    {"skill": "ai_impact_assessment", "a": 1.5, "b": 1.0,
     "text": "True/False: the impact assessment and the risk assessment are the same activity.",
     "answer": "False"},
    {"skill": "support_clause7", "a": 1.2, "b": 0.0,
     "text": "Competence, awareness, and documented information are required by which clause?",
     "answer": "Clause 7 (Support)"},
    {"skill": "operation_clause8", "a": 1.5, "b": 0.9,
     "text": "Executing risk treatment and impact assessments operationally is covered by which clause?",
     "answer": "Clause 8 (Operation)"},
    {"skill": "annexA_controls", "a": 1.6, "b": 1.2,
     "text": "How are Annex A controls selected and their inclusion/exclusion justified?",
     "answer": "via the Statement of Applicability (SoA)"},
    {"skill": "annexA_controls", "a": 1.4, "b": 1.4,
     "text": "True/False: all Annex A controls are mandatory for every organization.",
     "answer": "False"},
    {"skill": "performance_clause9", "a": 1.4, "b": 0.7,
     "text": "Internal audit and management review belong to which clause?",
     "answer": "Clause 9 (Performance evaluation)"},
    {"skill": "improvement_clause10", "a": 1.3, "b": 0.6,
     "text": "Nonconformity and corrective action are addressed by which clause?",
     "answer": "Clause 10 (Improvement)"},
]


# ---------------------------------------------------------------------------
# 3. Misconception rules — matched on the first two keywords (all must appear,
#    lowercase substring). Ordered; first match wins.
# ---------------------------------------------------------------------------
MISCONCEPTION_RULES = [
    {
        "id": "risk_vs_impact_conflation",
        "pattern_keywords": ["risk", "impact", "same"],
        "confidence": 0.84,
        "description": (
            "Conflates the AI risk assessment (6.1.2 — risk to the "
            "organization's objectives) with the AI system impact assessment "
            "(6.1.4 — consequences to individuals, groups, and society). They "
            "are distinct, complementary activities."),
        "related_objectives": ["ai_risk_assessment", "ai_impact_assessment"],
        "suggested_remediation": "compare_clause_6_1_2_and_6_1_4",
    },
    {
        "id": "iso42001_vs_iso27001",
        "pattern_keywords": ["27001", "information security"],
        "confidence": 0.86,
        "description": (
            "Treats ISO 42001 as an information-security standard. ISO 27001 "
            "governs information security; ISO 42001 governs the AI management "
            "system. They share Annex SL structure but differ in subject."),
        "related_objectives": ["aims_fundamentals"],
        "suggested_remediation": "review_scope_of_iso42001",
    },
    {
        "id": "annexA_all_mandatory",
        "pattern_keywords": ["annex a", "mandatory"],
        "confidence": 0.83,
        "description": (
            "Believes every Annex A control is mandatory. Controls are "
            "selected based on risk and impact assessment results, and "
            "inclusions/exclusions are justified in the Statement of "
            "Applicability."),
        "related_objectives": ["annexA_controls"],
        "suggested_remediation": "review_statement_of_applicability",
    },
    {
        "id": "certifies_the_model",
        "pattern_keywords": ["certify", "model"],
        "confidence": 0.80,
        "description": (
            "Assumes certification applies to an AI model or product. ISO "
            "42001 certifies the organization's AI *management system*, not an "
            "individual model."),
        "related_objectives": ["aims_fundamentals"],
        "suggested_remediation": "review_certification_scope",
    },
]


# ---------------------------------------------------------------------------
# 4. ISO42001MockLLM — subject-accurate Simulation-Mode responses.
#    Same interface as chapter15/mock_llm.py MockLLM: .generate(prompt) -> str.
# ---------------------------------------------------------------------------
class ISO42001MockLLM:
    """Simulation-mode LLM returning ISO 42001-accurate feedback and diagnosis.

    Routes on prompt keywords, mirroring the notebook's MockLLM design but with
    domain-correct content. Drops in wherever a live LLM client would go.
    """

    _FEEDBACK = (
        "Good — you correctly recognized that ISO/IEC 42001 requires the "
        "organization to assess how its AI systems affect the outside world, "
        "and you tied that to Clause 6. That's the right region of the "
        "standard.\n\n"
        "The gap is in *which* Clause 6 activity you invoked. You described "
        "the effect on the organization's own objectives and called it the "
        "impact assessment. Look again at the distinction between 6.1.2 and "
        "6.1.4: one direction of analysis points inward (what could stop *us* "
        "meeting our objectives), the other points outward (what could happen "
        "to *individuals, groups, and society*).\n\n"
        "Guiding question: if a recruitment model quietly disadvantaged a "
        "protected group, which of the two assessments is designed to surface "
        "that harm — and to whom is the harm being measured? Write the "
        "'assessed party' for each of 6.1.2 and 6.1.4 in one line each.\n\n"
        "Underlying point: the AI risk assessment (6.1.2) and the AI system "
        "impact assessment (6.1.4) are complementary but not interchangeable. "
        "Risk protects the organization's objectives; impact protects people "
        "affected by the AI. A conformant AIMS performs both and feeds their "
        "results into control selection in the Statement of Applicability."
    )

    _MISCONCEPTION_JSON = (
        '{"misconception_id": "risk_vs_impact_conflation", '
        '"confidence": 0.84, '
        '"description": "Learner treats the AI risk assessment (6.1.2) and the '
        'AI system impact assessment (6.1.4) as the same activity. 6.1.2 '
        'assesses risk to the organization\\u2019s objectives; 6.1.4 assesses '
        'consequences to individuals, groups, and society.", '
        '"related_objectives": ["ai_risk_assessment", "ai_impact_assessment"], '
        '"suggested_remediation": "compare_clause_6_1_2_and_6_1_4"}'
    )

    def __init__(self) -> None:
        self._logger = ColorLogger("ISO42001MockLLM")
        self._call_count = 0

    def generate(self, prompt: str, **kwargs) -> str:
        self._call_count += 1
        p = prompt.lower()
        if "diagnose the misconception" in p:
            key, response = "misconception_detect", self._MISCONCEPTION_JSON
        elif "expert tutor" in p and "generate feedback" in p:
            key, response = "feedback_generator", self._FEEDBACK
        else:
            key = "default"
            response = (
                "[MOCK] Simulated ISO 42001 response. Connect an API key for "
                "generative answers."
            )
        self._logger.info(
            f"Call #{self._call_count} routed to mock key '{key}' "
            f"(length={len(response)} chars)"
        )
        return response
