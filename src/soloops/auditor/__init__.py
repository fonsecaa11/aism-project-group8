"""Auditor (deterministic layer, docs/PHASE2_3_PROPOSAL.md §6.1): rules R-COM-01..06 + first-match policy.

Independence (§6.1): this package never imports `soloops.agents`. It reads the catalogue and the frozen
vocabulary on its own and recomputes every value; no LLM takes part in the approval decision.
"""
