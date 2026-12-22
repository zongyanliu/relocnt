# Hypothesis A — the top-1 score tracks genuine multiplicity, not only model error

Written 2026-12-22, BEFORE the statistic was computed. Nothing below may be changed
after looking at the result.

## Claim
On the 166-protein homology-excluded panel, precursors with more than one recorded
experimental start carry a LOWER top-1 softmax score than precursors with a single
recorded start.

## Data
`history/x1b.tsv` restricted by `homology_recheck.panel()` to the 166 eligible proteins.
Multiplicity = the number of comma-separated entries in the `sites` column, which
includes the reference site itself. Single = 1 entry (expected 128), multi = >= 2
(expected 38).

Score = max over positions of the per-seed softmax averaged over the three released
seeds (`reloc_review_20261218/ismb/linear15.npz`), i.e. the same quantity Fig. 2c bins.
GATE S: this definition must reproduce `results/recheck_reliability.tsv` exactly
(bin sizes 20/34/46/32/34, exact hits 2/10/26/20/27). If it does not, stop; the score
in the figure is some other quantity and this test is not the one the paper describes.

## Primary test, the only one
Difference in MEAN score, single minus multi, with a 95% family-clustered bootstrap
interval: 20 x 500 = 10,000 resamples over the `family` column, seed 20261221 — the
resampling used everywhere else in this paper.

## Gate A
MET if the 95% interval excludes zero AND the point estimate is positive
(single-start proteins score higher).

No subgroup analysis. No alternative multiplicity cut. No switch to a rank test,
a median, or a one-sided p-value after the fact. One test, one direction.

## Pre-registered threat
Multiplicity partly measures how much a protein has been studied, not how ambiguous
its processing is. If the panel carries no per-protein study or spectral count, this
confound cannot be controlled and MUST be stated as a limitation wherever the result
is used.

## If Gate A fails
The result is not reported anywhere. Fig. 2c stays purely descriptive and the
manuscript makes no claim about why the within-+-2 curve is flat.

---

# Outcome, 2026-12-22 — GATE A MET, with one claim explicitly NOT established

GATE S passed: the score reproduces `recheck_reliability.tsv` exactly (20/34/46/32/34,
exact 2/10/26/20/27), so this is the quantity Fig. 2c bins.

Semantics of `sites` verified before testing: no blanks in either the 388 X1b rows or the
166 panel; the reference is among the recorded sites in 166/166; refB is too; the 17
proteins whose two references disagree all fall in the multi group and none in the single
group. **refA is the most upstream recorded site in 166/166** — see the retraction below.

## Primary result
single-start 128, multi-start 38, 145 families.
mean score 0.5605 against 0.4537, **difference +0.1068, 95% family-clustered
[+0.0199, +0.1915]**, 10,000 resamples, none degenerate. **GATE A MET.**

## Robustness
- bootstrap seed: 5 seeds give lower bounds +0.0166 to +0.0215, all above zero
- leave-one-family-out: +0.0961 to +0.1184, no family flips the sign
- species-centred (the pre-registered study-depth threat): +0.0985 [+0.0120, +0.1842]
- multiplicity cut >= 3 (n = 9): +0.1802 [+0.0086, +0.3379]

## The consequence worth reporting
exact 0.555 against 0.368, difference +0.186 [+0.008, +0.357], excludes zero;
within +-2 0.773 against 0.737, difference +0.037 [-0.116, +0.202], **does not**.
Multi-start precursors are lost at the residue and kept within two residues, which is the
mechanism behind the flat within-+-2 curve in Fig. 2c.

## RETRACTED mid-analysis: the mirror control
A first control compared each recorded alternative against the position mirrored across
the reference, and gave +0.1219 [+0.0635, +0.1914]. **It is invalid.** Because refA is by
construction the most upstream recorded site, all 48 alternatives are downstream and every
mirror position lies in a region that cannot hold a recorded site. Discarded, not reported.

Replaced by a region-, direction- and distance-matched control: recorded alternatives
against the non-recorded positions inside the same downstream window of the same protein.
**+0.0513 [-0.0299, +0.1516], 14 of 23 proteins — NOT established.**

## What may and may not be claimed
MAY: the score falls on precursors whose processing is genuinely ambiguous, and their
error is a neighbouring-residue error rather than a gross one.
MAY NOT: that the model identifies which alternative sites those are. This agrees with
the earlier mouse-panel result and with the existing Discussion point that the tool cannot
choose among multiple observed starts.

Limitation that must travel with the result: multiplicity partly measures how much a
protein has been studied. Centring within species does not remove the within-species part.
