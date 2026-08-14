# MANDATORY TEST-SET LOCK NOTICE

> [!CAUTION]
> **THE CANONICAL TCGA-LUNG TEST SET IS OFFICIALLY FROZEN FOR ALL FUTURE METHOD DEVELOPMENT.**

---

## Declarations & Restrictions

1. **Diagnostic Oracle Usage**: The canonical TCGA-Lung test set (1,043 slides / 946 patients across 5 folds) has been evaluated for diagnostic oracle and intervention analysis.
2. **Prohibition of Test-Set Tuning**: All future model architecture decisions, selector designs, loss functions, hyperparameter choices, group selection rules ($k$), teacher target formulations, stopping rules, and decision thresholds MUST be selected exclusively using training / validation / inner cross-validation splits.
3. **Outer Test Set Access**: The outer test set may ONLY be evaluated once after the new method protocol template (`METHOD_PROTOCOL_TEMPLATE.md`) is fully specified, frozen, and signed off in the Scientific Design Review.
4. **Diagnostic $k=3$ Observation**: The test oracle finding that optimal diagnostic group subset size is $k=3$ is purely diagnostic and MUST NOT be hard-coded into any future deployable method.
