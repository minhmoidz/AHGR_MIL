"""Build source_mapping.csv from the GDC TSS code table fetched 2026-09-05.

Source: https://gdc.cancer.gov/resources-tcga-users/tcga-code-tables/tissue-source-site-codes
Fetched via WebFetch in this session (2026-09-05), restricted to the 123 TSS codes actually
present in soict_siteconfound/results/{lung,kidney}_tss_support.csv (TCGA-LUAD, TCGA-LUSC,
TCGA-KICH, TCGA-KIRC, TCGA-KIRP). TSS is kept as a string throughout (never cast to numeric).
"""
import csv
import re
from pathlib import Path

# (tss, source_site_raw, bcr, study_name) exactly as returned by the GDC table fetch.
ROWS = [
("05","Indivumed","IGC","Lung adenocarcinoma"),
("18","Princess Margaret Hospital (Canada)","IGC","Lung squamous cell carcinoma"),
("21","Fox Chase Cancer Center","IGC","Lung squamous cell carcinoma"),
("22","Mayo Clinic - Rochester","IGC","Lung squamous cell carcinoma"),
("2K","Greenville Health System","NCH","Kidney renal papillary cell carcinoma"),
("2Z","Moffitt Cancer Center","NCH","Kidney renal papillary cell carcinoma"),
("33","Johns Hopkins","IGC","Lung squamous cell carcinoma"),
("34","University of Pittsburgh","IGC","Lung squamous cell carcinoma"),
("35","Cureline","IGC","Lung adenocarcinoma"),
("37","Cureline","IGC","Lung squamous cell carcinoma"),
("38","UNC","IGC","Lung adenocarcinoma"),
("39","MSKCC","IGC","Lung squamous cell carcinoma"),
("3Z","Mary Bird Perkins Cancer Center - Our Lady of the Lake","NCH","Kidney renal clear cell carcinoma"),
("43","Christiana Healthcare","IGC","Lung squamous cell carcinoma"),
("44","Christiana Healthcare","IGC","Lung adenocarcinoma"),
("46","St. Joseph's Medical Center (MD)","IGC","Lung squamous cell carcinoma"),
("49","Johns Hopkins","IGC","Lung adenocarcinoma"),
("4A","Mary Bird Perkins Cancer Center - Our Lady of the Lake","NCH","Kidney renal papillary cell carcinoma"),
("4B","Mary Bird Perkins Cancer Center - Our Lady of the Lake","NCH","Lung adenocarcinoma"),
("50","University of Pittsburgh","IGC","Lung adenocarcinoma"),
("51","UNC","IGC","Lung squamous cell carcinoma"),
("52","University of Miami","IGC","Lung squamous cell carcinoma"),
("53","University of Miami","IGC","Lung adenocarcinoma"),
("55","International Genomics Consortium","IGC","Lung adenocarcinoma"),
("56","International Genomics Consortium","IGC","Lung squamous cell carcinoma"),
("58","Thoraxklinik at University Hospital Heidelberg","IGC","Lung squamous cell carcinoma"),
("5P","University Hospital Erlangen","NCH","Kidney renal papillary cell carcinoma"),
("60","Roswell Park","IGC","Lung squamous cell carcinoma"),
("62","Thoraxklinik at University Hospital Heidelberg","IGC","Lung adenocarcinoma"),
("63","Ontario Institute for Cancer Research","IGC","Lung squamous cell carcinoma"),
("64","Fox Chase","IGC","Lung adenocarcinoma"),
("66","Indivumed","IGC","Lung squamous cell carcinoma"),
("67","St Joseph's Medical Center (MD)","IGC","Lung adenocarcinoma"),
("68","Washington University - Cleveland Clinic","IGC","Lung squamous cell carcinoma"),
("69","Washington University - Cleveland Clinic","IGC","Lung adenocarcinoma"),
("6A","University of Kansas","NCH","Lung squamous cell carcinoma"),
("6D","University of Oklahoma HSC","NCH","Kidney renal clear cell carcinoma"),
("70","ILSBio","IGC","Lung squamous cell carcinoma"),
("71","ILSBio","IGC","Lung adenocarcinoma"),
("73","Roswell Park","IGC","Lung adenocarcinoma"),
("75","Ontario Institute for Cancer Research (OICR)","IGC","Lung adenocarcinoma"),
("77","Prince Charles Hospital","IGC","Lung squamous cell carcinoma"),
("78","Prince Charles Hospital","IGC","Lung adenocarcinoma"),
("79","Ontario Institute for Cancer Research (OICR)/Ottawa","IGC","Lung squamous cell carcinoma"),
("80","Ontario Institute for Cancer Research (OICR)/Ottawa","IGC","Lung adenocarcinoma"),
("83","CHI-Penrose Colorado","IGC","Lung adenocarcinoma"),
("85","Asterand","IGC","Lung squamous cell carcinoma"),
("86","Asterand","IGC","Lung adenocarcinoma"),
("90","ABS - IUPUI","IGC","Lung squamous cell carcinoma"),
("91","ABS - IUPUI","IGC","Lung adenocarcinoma"),
("92","Washington University - St. Louis","IGC","Lung squamous cell carcinoma"),
("93","Washington University - St. Louis","IGC","Lung adenocarcinoma"),
("94","Washington University - Emory","IGC","Lung squamous cell carcinoma"),
("95","Washington University - Emory","IGC","Lung adenocarcinoma"),
("96","Washington University - NYU","IGC","Lung squamous cell carcinoma"),
("97","Washington University - NYU","IGC","Lung adenocarcinoma"),
("98","Washington University - Alabama","IGC","Lung squamous cell carcinoma"),
("99","Washington University - Alabama","IGC","Lung adenocarcinoma"),
("A3","International Genomics Consortium","IGC","Kidney renal clear cell carcinoma"),
("A4","International Genomics Consortium","IGC","Kidney renal papillary cell carcinoma"),
("AK","Fox Chase","IGC","Kidney renal clear cell carcinoma"),
("AL","Fox Chase","IGC","Kidney renal papillary cell carcinoma"),
("AS","St. Joseph's Medical Center-(MD)","IGC","Kidney renal clear cell carcinoma"),
("AT","St. Joseph's Medical Center-(MD)","IGC","Kidney renal papillary cell carcinoma"),
("B0","University of Pittsburgh","IGC","Kidney renal clear cell carcinoma"),
("B1","University of Pittsburgh","IGC","Kidney renal papillary cell carcinoma"),
("B2","Christiana Healthcare","IGC","Kidney renal clear cell carcinoma"),
("B3","Christiana Healthcare","IGC","Kidney renal papillary cell carcinoma"),
("B4","Cureline","IGC","Kidney renal clear cell carcinoma"),
("B8","UNC","IGC","Kidney renal clear cell carcinoma"),
("B9","UNC","IGC","Kidney renal papillary cell carcinoma"),
("BP","MSKCC","IGC","Kidney renal clear cell carcinoma"),
("BQ","MSKCC","IGC","Kidney renal papillary cell carcinoma"),
("CJ","MD Anderson Cancer Center","IGC","Kidney renal clear cell carcinoma"),
("CZ","Harvard","IGC","Kidney renal clear cell carcinoma"),
("DV","NCI Urologic Oncology Branch","IGC","Kidney renal clear cell carcinoma"),
("DW","NCI Urologic Oncology Branch","IGC","Kidney renal papillary cell carcinoma"),
("EU","CHI-Penrose Colorado","IGC","Kidney renal clear cell carcinoma"),
("EV","CHI-Penrose Colorado","IGC","Kidney renal papillary cell carcinoma"),
("F9","Asterand","IGC","Kidney renal papillary cell carcinoma"),
("G6","Roswell Park","IGC","Kidney renal clear cell carcinoma"),
("G7","Roswell Park","IGC","Kidney renal papillary cell carcinoma"),
("GK","ABS - IUPUI","IGC","Kidney renal clear cell carcinoma"),
("GL","ABS - IUPUI","IGC","Kidney renal papillary cell carcinoma"),
("HE","Ontario Institute for Cancer Research (OICR)","IGC","Kidney renal papillary cell carcinoma"),
("IA","Cleveland Clinic","IGC","Kidney renal papillary cell carcinoma"),
("IZ","ABS - Lahey Clinic","IGC","Kidney renal papillary cell carcinoma"),
("J1","ABS - Lahey Clinic","IGC","Lung squamous cell carcinoma"),
("J2","ABS - Lahey Clinic","IGC","Lung adenocarcinoma"),
("J7","ILSBio","IGC","Kidney renal papillary cell carcinoma"),
("KL","MSKCC","IGC","Kidney Chromophobe"),
("KM","NCI Urologic Oncology Branch","IGC","Kidney Chromophobe"),
("KN","Harvard","IGC","Kidney Chromophobe"),
("KO","MD Anderson Cancer Center","IGC","Kidney Chromophobe"),
("KV","Hartford","IGC","Kidney renal papillary cell carcinoma"),
("L3","Gundersen Lutheran Health System","IGC","Lung squamous cell carcinoma"),
("L4","Gundersen Lutheran Health System","IGC","Lung adenocarcinoma"),
("L9","Candler","IGC","Lung adenocarcinoma"),
("LA","Candler","IGC","Lung squamous cell carcinoma"),
("MF","University of Minnesota","NCH","Lung squamous cell carcinoma"),
("MH","BLN - Baylor","NCH","Kidney renal papillary cell carcinoma"),
("MM","BLN - Baylor","NCH","Kidney renal clear cell carcinoma"),
("MN","BLN - Baylor","NCH","Lung adenocarcinoma"),
("MP","Washington University - Mayo Clinic","NCH","Lung adenocarcinoma"),
("NC","Washington University - CHUV","NCH","Lung squamous cell carcinoma"),
("NJ","Washington University - Rush University","NCH","Lung adenocarcinoma"),
("NK","Washington University - Rush University","NCH","Lung squamous cell carcinoma"),
("NP","International Genomics Consortium","NCH","Kidney Chromophobe"),
("O1","Washington University - CALGB","NCH","Lung adenocarcinoma"),
("O2","Washington University - CALGB","NCH","Lung squamous cell carcinoma"),
("O9","Saint Mary's Health Care","NCH","Kidney renal papillary cell carcinoma"),
("P4","MD Anderson Cancer Center","NCH","Kidney renal papillary cell carcinoma"),
("PJ","Gundersen Lutheran","NCH","Kidney renal papillary cell carcinoma"),
("Q2","University of Oklahoma HSC","NCH","Kidney renal papillary cell carcinoma"),
("S2","Albert Einstein Medical Center","NCH","Lung adenocarcinoma"),
("SX","Mayo Clinic Arizona","NCH","Kidney renal papillary cell carcinoma"),
("T7","Molecular Response","NCH","Kidney renal clear cell carcinoma"),
("UW","University of North Carolina","NCH","Kidney Chromophobe"),
("UZ","University of California San Francisco","NCH","Kidney renal papillary cell carcinoma"),
("V9","Medical College of Georgia","NCH","Kidney renal papillary cell carcinoma"),
("WN","University of Kansas","NCH","Kidney renal papillary cell carcinoma"),
("XC","Albert Einstein Medical Center","NCH","Lung squamous cell carcinoma"),
("Y8","Spectrum Health","NCH","Kidney renal papillary cell carcinoma"),
]

assert len(ROWS) == 123, len(ROWS)
assert len(set(r[0] for r in ROWS)) == 123


def normalize(name: str) -> str:
    """Whitespace/punctuation-only normalization -- NOT a semantic merge.

    Collapses internal whitespace, strips leading/trailing space, and normalizes a
    hyphen-vs-space-vs-missing-period pattern immediately before a parenthetical state
    abbreviation, e.g. "St. Joseph's Medical Center (MD)" vs
    "St Joseph's Medical Center (MD)" vs "St. Joseph's Medical Center-(MD)".
    This is a formatting fix, not evidence that two differently-named institutions are
    the same place -- that judgment is recorded separately in D2_ALIAS_GROUPS below.
    """
    s = re.sub(r"\s+", " ", name.strip())
    s = s.replace("-(", " (")
    s = s.replace("St ", "St. ")
    return s


# D2: documented-alias candidates only -- an institution referred to by two different
# strings in the same official GDC table, where the shorter string is plausibly an
# abbreviation of the longer one for the SAME named institution (not inferred by fuzzy
# text similarity, not merged by default). Each entry needs a stated reason.
D2_ALIAS_GROUPS = {
    "Fox Chase Cancer Center": {
        "alias_of_normalized_names": ["Fox Chase"],
        "reason": (
            "GDC lists TSS 21 as 'Fox Chase Cancer Center' and TSS 64/AK/AL as 'Fox Chase'. "
            "'Fox Chase' is the common short name of Fox Chase Cancer Center (Philadelphia, PA); "
            "no independent evidence was retrieved this session that a *different* institution "
            "named plain 'Fox Chase' exists in the GDC source-site list. Treated as a documented "
            "abbreviation, kept in the D2 sensitivity layer, NOT folded into D1."
        ),
    },
}

# Entity-type tags, corrected after reviewer feedback: the original single
# "VENDOR_OR_CONSORTIUM" bucket incorrectly implied every member is a commercial vendor.
# International Genomics Consortium (IGC) is a nonprofit research organization (est. 2003,
# Phoenix AZ) that coordinated specimen acquisition for TCGA and several other genomics
# projects -- it is NOT a for-profit tissue bank, even though it plays the same
# "aggregates specimens from more than one true physical collection point, so grouping by
# this name does not establish a single physical site" role in the audit. Indivumed,
# Cureline, ILSBio and Asterand ARE commercial biospecimen vendors/biobanks. Both subtypes
# share the audit-relevant property (see NON_INSTITUTIONAL_AGGREGATOR below) but must not
# be described in prose as uniformly "commercial".
COMMERCIAL_BIOSPECIMEN_VENDOR = {"ILSBio", "Asterand", "Cureline", "Indivumed"}
NONPROFIT_RESEARCH_CONSORTIUM = {"International Genomics Consortium"}
NON_INSTITUTIONAL_AGGREGATOR = COMMERCIAL_BIOSPECIMEN_VENDOR | NONPROFIT_RESEARCH_CONSORTIUM


def entity_type(d1_name: str) -> str:
    if d1_name in COMMERCIAL_BIOSPECIMEN_VENDOR:
        return "COMMERCIAL_BIOSPECIMEN_VENDOR"
    if d1_name in NONPROFIT_RESEARCH_CONSORTIUM:
        return "NONPROFIT_RESEARCH_CONSORTIUM"
    if " - " in d1_name or "/" in d1_name:
        return "PARTNERSHIP_OR_COMPOUND_SITE"
    return "INSTITUTION"


with open(Path(__file__).parent.parent / "results" / "revision_v3" / "source_mapping.csv", "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow([
        "tss", "source_site_raw", "source_site_d1_normalized", "bcr_center_type",
        "study_name", "entity_type", "task", "d2_alias_group",
    ])
    for tss, source_raw, bcr, study in ROWS:
        d1 = normalize(source_raw)
        d2_group = None
        for canonical, info in D2_ALIAS_GROUPS.items():
            if d1 == canonical or d1 in info["alias_of_normalized_names"]:
                d2_group = canonical
        task = "lung" if "Lung" in study else "kidney"
        writer.writerow([tss, source_raw, d1, bcr, study, entity_type(d1), task, d2_group or ""])

print("wrote", Path(__file__).parent.parent / "results" / "revision_v3" / "source_mapping.csv")
