# Math / modelling section for the ChiRho GRN notebook — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a formal model-specification section with every symbol defined in context, and rewire later sections to reference it.

**Architecture:** Markdown-only edits to `notebooks/chirho_grn_prior_poc.ipynb` (plus one assert cell), applied with a small Python script over the notebook JSON (cell ids are stable), then full re-execution.

**Tech Stack:** Jupyter notebook JSON, MathJax `$$…$$` math, `jupyter nbconvert --execute`.

**Spec:** `docs/superpowers/specs/2026-12-01-chirho-grn-math-section-design.md`

## Global Constraints

- Every symbol defined where it first appears; later uses point back to an equation number `(n)`.
- No end-of-notebook appendix/glossary; no change to model code, fits, or numbers.
- Section numbering: new Sec. 3; old 3–10 → 4–11; cross-references updated.

## Review Focus

- Math rendering on GitHub's notebook viewer (no `\tag`, no `align` dependence; escape `|` in tables).
- Equation numbers referenced in later sections must match the numbers defined in Sec. 3.
- Claims must match code exactly (hard knockdown pins target at no-guide level − s_k; priors' values).
- Stale section references ("Section 6", "Section 9", "8b") after renumbering.
- Identities stated (first-return decomposition, Cov(z)) must be checked by an assert.

---

### Task 1: New Section 3 "The model, formally" + check cell

**Files:** Modify `notebooks/chirho_grn_prior_poc.ipynb` (insert after cell `127c6a55`).

- [ ] Insert markdown cell(s): notation/indexing; generative model (1)–(7) with all priors; steady state + stability + walk-sum reading; control-cell distribution and identifiability; soft & hard interventions in matrix form; estimand Δz = −s_k R[:,t]; first-return decomposition, loop gain, 1/(1−g), observational equivalence of hard model with rescaled s; log-of-mean validity; symbol ↔ code table.
- [ ] Insert code cell asserting, for a random mask-supported stable W: Neumann series = R; R[:,t] = R_tt R^(t)[:,t] for all t; single-loop R_AA = 1/(1−g) on the toy weights; Cov formula vs Monte-Carlo.

### Task 2: Rewire existing sections

- [ ] Renumber headers 3–10 → 4–11 and the outline in cell 0.
- [ ] Cells `b51b9e1c`, `6b65c76a`, `e4497711`, `688b22ef`, `09f9176a`, `addcff7a`, `60470ea1`, `bf81384e`, `b9cea265`, `02f396c0`, `834ff246`: replace restated formulas with equation references, define any new symbol in place (e.g. z*, variational q), fix cross-refs.

### Task 3: Verify & commit

- [ ] Run: `.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/chirho_grn_prior_poc.ipynb` — Expected: exits 0, every "checks passed" line printed.
- [ ] `grep` for stale "Section N" refs; commit.
