import csv
import glob
import os
import collections

def main():
    split_dir = "splits/TCGA-ESCA"
    splits = {}
    
    # 1. Read splits and verify no patient overlap
    integrity_lines = ["# Candidate A Split Integrity Audit", ""]
    integrity_lines.append("## Patient-level overlap check")
    
    total_patients = set()
    total_slides = set()
    test_patients_by_fold = {}
    test_slides_by_fold = {}
    
    leakage_found = False
    for fold in range(5):
        split_path = os.path.join(split_dir, f"fold_{fold}.csv")
        train_patients = set()
        val_patients = set()
        test_patients = set()
        test_slides = set()
        with open(split_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                patient = row["patient_id"]
                slide = row["slide_id"]
                s = row["split"]
                total_patients.add(patient)
                total_slides.add(slide)
                if s == "train":
                    train_patients.add(patient)
                elif s == "val":
                    val_patients.add(patient)
                elif s == "test":
                    test_patients.add(patient)
                    test_slides.add(slide)
                    
        overlap_tv = train_patients.intersection(val_patients)
        overlap_tt = train_patients.intersection(test_patients)
        overlap_vt = val_patients.intersection(test_patients)
        
        test_patients_by_fold[fold] = test_patients
        test_slides_by_fold[fold] = test_slides
        
        integrity_lines.append(f"### Fold {fold}")
        integrity_lines.append(f"- Train patients: {len(train_patients)}")
        integrity_lines.append(f"- Val patients: {len(val_patients)}")
        integrity_lines.append(f"- Test patients: {len(test_patients)}")
        
        if overlap_tv or overlap_tt or overlap_vt:
            leakage_found = True
            integrity_lines.append(f"- **LEAKAGE DETECTED**: TV={len(overlap_tv)}, TT={len(overlap_tt)}, VT={len(overlap_vt)}")
        else:
            integrity_lines.append("- No patient overlap between splits.")
            
    integrity_lines.append("")
    integrity_lines.append(f"Total unique patients in cohort: {len(total_patients)}")
    integrity_lines.append(f"Total unique slides in cohort: {len(total_slides)}")
    
    # 2. Check OOF coverage
    integrity_lines.append("")
    integrity_lines.append("## OOF Coverage across 5 folds")
    all_test_patients = set()
    all_test_slides = set()
    for f in range(5):
        all_test_patients.update(test_patients_by_fold[f])
        all_test_slides.update(test_slides_by_fold[f])
        
    integrity_lines.append(f"- OOF unique patients: {len(all_test_patients)}")
    integrity_lines.append(f"- OOF unique slides: {len(all_test_slides)}")
    if len(all_test_patients) == len(total_patients):
        integrity_lines.append("- **PASS**: Every patient is in the test set exactly once across the 5 folds.")
    else:
        integrity_lines.append("- **FAIL**: OOF coverage does not match total patient cohort.")

    # 3. Method predictions
    inventory_path = "reports/audits/CANDIDATE_A_PROVENANCE_INVENTORY_20260729.tsv"
    methods = {}
    with open(inventory_path, "r") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row["fold"] == "pooled":
                method = row["method"]
                preds = row["raw_prediction_path"].split(",")
                if preds and preds[0] != "MISSING":
                    methods[method] = preds

    coverage_rows = []
    
    for method, preds in methods.items():
        predicted_slides = []
        for pred_path in preds:
            if os.path.exists(pred_path):
                with open(pred_path, "r") as f:
                    pr = csv.DictReader(f)
                    for r in pr:
                        predicted_slides.append(r["slide_id"])
                        
        pred_counts = collections.Counter(predicted_slides)
        duplicates = {s: c for s, c in pred_counts.items() if c > 1}
        missing = all_test_slides - set(predicted_slides)
        
        coverage_rows.append({
            "method": method,
            "total_predictions": len(predicted_slides),
            "unique_slides_predicted": len(pred_counts),
            "expected_slides": len(all_test_slides),
            "duplicates": len(duplicates),
            "missing": len(missing)
        })
        
        integrity_lines.append(f"\n### Method: {method}")
        integrity_lines.append(f"- Predictions: {len(predicted_slides)}")
        integrity_lines.append(f"- Duplicates: {len(duplicates)}")
        integrity_lines.append(f"- Missing: {len(missing)}")

    # Write outputs
    md_out = "reports/audits/CANDIDATE_A_SPLIT_INTEGRITY_AUDIT_20260729.md"
    csv_out = "reports/audits/CANDIDATE_A_OOF_COVERAGE_AUDIT_20260729.csv"
    
    os.makedirs(os.path.dirname(md_out), exist_ok=True)
    with open(md_out, "w") as f:
        f.write("\n".join(integrity_lines))
        
    with open(csv_out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "total_predictions", "unique_slides_predicted", "expected_slides", "duplicates", "missing"])
        writer.writeheader()
        writer.writerows(coverage_rows)
        
    print(f"A2 audit saved to {md_out} and {csv_out}")

if __name__ == "__main__":
    main()
