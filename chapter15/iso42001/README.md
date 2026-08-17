# ISO/IEC 42001 Study Coach — Chapter 15 Education Agent Adaptation

An adaptation of Chapter 15's **Education Intelligence Agent** that tutors a
learner preparing for an **ISO/IEC 42001:2023** (AI Management System)
certification instead of Python programming.

The *cognitive loop* is unchanged from the book — probabilistic mastery
belief, ZPD curriculum planning, IRT placement, Bayesian Knowledge Tracing,
SM-2 spaced repetition, and two-stage misconception detection. Only the
**domain content** is swapped: the knowledge graph, the placement item bank,
the misconception rules, and the tutor's subject persona.

## Run it

Runs fully offline in Simulation Mode — no API key required:

```bash
cd chapter15/iso42001
pip install -r ../requirements.txt      # numpy, networkx, python-dotenv
python iso42001_demo.py
```

Set `OPENAI_API_KEY` to route feedback generation through a live LLM
(`gpt-4o`) instead of the built-in `ISO42001MockLLM`.

## What the demo shows

Learner **"Priya"** (an AI compliance analyst) moves through:

1. **Adaptive placement test** (IRT 2PL) — estimates her ability `theta` from
   the fewest, most-informative questions.
2. **A BKT learning trajectory** on the hardest distinction on the exam —
   *Clause 6.1.2 AI risk assessment* (risk to the organization) vs.
   *Clause 6.1.4 AI system impact assessment* (consequences to individuals and
   society). She holds the classic misconception that they are the same; the
   detector catches it and the tutor delivers a targeted conceptual nudge.
3. **SM-2 spaced repetition** — once mastery crosses 0.85, reviews are
   scheduled at expanding intervals to fight decay.
4. **Curriculum planning** — recommends the next eligible objective.

## Files

| File | Purpose |
|---|---|
| `engine.py` | Domain-agnostic agent engine, extracted verbatim from the Ch.15 notebook (BKT, IRT, ZPD planner, SM-2, feedback). The only change: `FeedbackGenerator`'s tutor persona is parameterized by `subject`. |
| `iso42001_content.py` | The ISO 42001 domain: `build_knowledge_graph()`, `ITEM_BANK`, `MISCONCEPTION_RULES`, and `ISO42001MockLLM`. |
| `iso42001_demo.py` | Runnable end-to-end study session for learner "Priya". |
| `README.md` | This file. |

## The ISO 42001 knowledge graph

Twelve objectives spanning the standard, wired as a prerequisite DAG:

```
aims_fundamentals → pdca_cycle ─┐
        │                       ├→ planning_clause6 → ai_risk_assessment → ai_impact_assessment
        └→ context_clause4 → leadership_clause5 → support_clause7                 │
                                                                                  ▼
                       ai_risk_assessment + support_clause7 → operation_clause8 → performance_clause9 → improvement_clause10
                       planning_clause6 + operation_clause8 + ai_impact_assessment → annexA_controls
```

## Misconception rules

Rule-based detection targets four common ISO 42001 exam confusions:

| Rule ID | Confusion it catches |
|---|---|
| `risk_vs_impact_conflation` | Treating 6.1.2 (risk to the org) and 6.1.4 (impact to people) as the same activity. |
| `iso42001_vs_iso27001` | Treating ISO 42001 as an information-security standard (that's ISO 27001). |
| `annexA_all_mandatory` | Believing every Annex A control is mandatory (they're selected via the Statement of Applicability). |
| `certifies_the_model` | Assuming certification applies to an AI model rather than the management system. |

## How to extend it for your own syllabus

The engine never mentions ISO 42001 — point it at any subject by editing
`iso42001_content.py`:

1. **Add/replace objectives** in `OBJECTIVES` and wire `PREREQUISITES`.
2. **Add placement questions** to `ITEM_BANK` (`a` = discrimination,
   `b` = difficulty on the ability scale).
3. **Add misconception rules** to `MISCONCEPTION_RULES` — matched on the first
   two `pattern_keywords` (lowercase substring, all must appear).
4. **Author feedback** in `ISO42001MockLLM` for offline runs, or supply an API
   key to generate it live.

## Relationship to the book

This is companion material that reuses Chapter 15's algorithms unchanged. See
the chapter's primary notebook (`../ch15_education_and_knowledge_agents.ipynb`)
and `../README.md` for the original Python-tutoring implementation and the
mathematical foundations (pp. 423–440).
