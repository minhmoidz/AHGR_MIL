# Candidate A Independent Rebuild Protocol

**Status:** ACTIVE / EXPLORATORY / NO PAPER CLAIM AUTHORIZED
**Protocol ID:** REBUILD-A-20260729
**Date:** 2026-07-29

## Purpose
This document formally freezes the protocol for the independent rebuild of Candidate A (Ours-GMMamba).
Following the failure of the initial Phase A audit (missing predictions and config files for the primary run), a strict and complete re-execution from vendored historical source code is required to establish valid evidence for paper claims.

## Frozen Requirements
- **Historical Source**: `.claude/worktrees/agent-a09c61b0ec7e36713/code/` at commit `72a5bbfe3e0ebde4742c60e2a3244d31ec015763`.
- **Target Architecture**: `v_temp2_cga_ls_cls`
- **Data Scope**: `TCGA-ESCA` (Direct)
- **Constraint**: Must use a test-blind runner. No full 5-fold training or test inference until smoke tests and audits pass and are explicitly authorized by the user.
