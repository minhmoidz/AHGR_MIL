# Candidate A Split Integrity Audit

## Patient-level overlap check
### Fold 0
- Train patients: 92
- Val patients: 33
- Test patients: 31
- No patient overlap between splits.
### Fold 1
- Train patients: 92
- Val patients: 32
- Test patients: 32
- No patient overlap between splits.
### Fold 2
- Train patients: 93
- Val patients: 32
- Test patients: 31
- No patient overlap between splits.
### Fold 3
- Train patients: 94
- Val patients: 31
- Test patients: 31
- No patient overlap between splits.
### Fold 4
- Train patients: 94
- Val patients: 31
- Test patients: 31
- No patient overlap between splits.

Total unique patients in cohort: 156
Total unique slides in cohort: 156

## OOF Coverage across 5 folds
- OOF unique patients: 156
- OOF unique slides: 156
- **PASS**: Every patient is in the test set exactly once across the 5 folds.

### Method: Ours-GMMamba (v_temp2_cga_ls_cls)
- Predictions: 0
- Duplicates: 0
- Missing: 156

### Method: MambaMIL (base)
- Predictions: 803
- Duplicates: 0
- Missing: 0

### Method: TransMIL (base)
- Predictions: 803
- Duplicates: 0
- Missing: 0

### Method: DSMIL (base)
- Predictions: 955
- Duplicates: 152
- Missing: 0

### Method: ACMIL (base)
- Predictions: 955
- Duplicates: 152
- Missing: 0

### Method: GMMamba (base)
- Predictions: 803
- Duplicates: 0
- Missing: 0

### Method: IBMIL (base)
- Predictions: 955
- Duplicates: 152
- Missing: 0