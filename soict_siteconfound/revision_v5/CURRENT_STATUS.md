# Current status — revision v5

Updated 2026-09-11.

W1 is complete and verified. `results/revision_v5/e8_final_verified/aggregate_manifest.json` records `COMPLETE_ENUMERATION` over all 427 predeclared masks, two targets, both within-cell weighting conventions, four policies, and shared seeds. The result is negative for target-weighted superiority: missing-cell prioritization has lower primary finite-reference-width area for mask sizes 2, 3, and 5. The masks and seeds are fixed design variation, not patients or cohorts.

W2 is complete and verified. Phikon was selected before performance inspection after anonymous Hibou-B access returned `GatedRepoError`; no credential or terms were used. The 88 explicit-ID chunks cover all 22,402 source rows, and a train-only probe freezes 5,459 reference predictions at uniform-Q standardized accuracy 0.96443 (pooled 0.96538), compared with historical ResNet reference accuracy 0.91106. A 2026-09-11 fresh-output cached-feature reproduction was byte-identical for reference predictions, metrics, cell performance, and masking diagnostics. This is one fixed representation-sensitivity split, not a SOTA or clinical-generalization result; finite-reference widths are not encoder evidence.

W3 is deferred: PathoROB-Tolkach ESCA did not pass the required provenance, grouping, split-support, and measured-runtime gates in time to preserve W1/W2 and reproducibility.

The runner absolute-path defect is closed by clean custom-output reproduction and table building. The frozen science/layout PDF is [paper.pdf](paper.pdf), SHA-256 `495b44c2c2a77e25844f0611cd5ba200241602da1560267bd66244421849214f`: 15 total pages, Disclosure begins page 12, References begin page 12, and pypdf found no unresolved references. It still contains author, affiliation, email, funding, and competing-interest placeholders. These user-supplied metadata must be completed before submission; they have not been invented.
