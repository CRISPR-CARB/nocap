# Design — expand the math / modelling explanation in the ChiRho GRN-prior notebook

**Date:** 2026-12-01 · **Branch:** `chirho-grn-prior-poc` · **Notebook:** `notebooks/chirho_grn_prior_poc.ipynb`

## Intent

Reviewers (computational biologists and data scientists, fluent in probability/statistics and
biology) should be able to check the model as a whole — every distribution, every symbol, every
derived result — without reading `grn_model`. Methods-section register: formal statements and short
derivations, no tutorial on Poisson/posteriors.

## Goals

- One consolidated **model specification** section, placed between the prior network (Sec. 2) and
  the simulation, with numbered equations.
- **Every symbol is defined in context**, at the equation where it first appears ("where …").
  Later sections that reuse a symbol point back to its equation number.
- State precisely what was previously loose or only in code:
  - all priors (incl. `b`, `σ_e`, `μ_s`, `τ_s`, the `Bernoulli(0.25)` guide prior and why it is irrelevant);
  - the steady state and the stability condition (existence of the solve vs. convergence, ρ(W) < 1, Neumann series / walk-sum reading);
  - control-cell distribution of `z` and what its covariance says about identifiability;
  - soft and hard interventions in matrix form, and the effect estimand `Δz = −s_k R[:, t]`;
  - the first-return decomposition `R_gt = R_tt · R^(t)_gt`, giving loop gain, the `1/(1−g)` buffering
    factor, and why a hard model fits soft data equally well (s absorbs the factor);
  - why the empirical log-of-mean comparison is valid for soft knockdowns;
  - the variational family and the loss being reported.
- Trim duplicated formulas in later sections; replace with references.

## Non-goals / anti-goals

- No large appendix or end-of-notebook glossary.
- No changes to the model, fits, or results.
- No overclaiming identifiability (keep statements to what is shown or derivable).

## Approaches considered

- **A. One specification section before the code (chosen).** Single source of truth; later sections stay short.
- B. Expand inline per section — keeps flow, but the full generative model is never in one place.
- C. Appendix at the end — least disruptive, but readers flip back and forth; user ruled out a big appendix.

## Decisions / builder's calls

- New section is **3. The model, formally**; old Sections 3–10 renumber to 4–11; all cross-references updated.
- Notation: genes `g, p`; cells `c`; guides `k` with target `t(k)`; guide indicators `x_ck`; response
  matrix `R = (I − W)^{-1}`; inputs `u_c`; size factor `L_c`. Equation numbers written as `(1)`, `(2)` (portable across Jupyter/GitHub).
- A compact symbol ↔ code-name table closes the new section (cross-reference, not a glossary appendix).
- One small assert cell in the new section numerically checks the stated identities (consistent
  with the notebook's "asserts are the tests" convention).
- Verification: re-execute the full notebook; all asserts must pass.
