"""
RadSight AI - Draft report generation.

Converts raw model probabilities into a structured, human-readable draft
report (Findings / Impression), plus an urgency flag. This is intentionally
template/rule-based (transparent and auditable) rather than free-text LLM
generation, since a radiologist must review and edit every draft report
before it is finalized.
"""

# Probability thresholds
POSITIVE_THRESHOLD = 0.50
BORDERLINE_THRESHOLD = 0.35

# Findings that should trigger an "urgent" flag for worklist prioritization
CRITICAL_PATHOLOGIES = {
    "Pneumothorax",
    "Fracture",
    "Mass",
    "Consolidation",
}

# Human-readable phrasing per pathology, used to build the Findings section
FINDING_PHRASES = {
    "Atelectasis": "Evidence of atelectasis, most likely in the lower lung zones.",
    "Consolidation": "Focal consolidation is present, which may represent pneumonia or another infectious/inflammatory process.",
    "Infiltration": "Diffuse infiltrative opacity is noted.",
    "Pneumothorax": "Findings suspicious for pneumothorax.",
    "Edema": "Findings suggestive of pulmonary edema.",
    "Emphysema": "Hyperinflated lung fields consistent with emphysematous change.",
    "Fibrosis": "Reticular changes suggestive of pulmonary fibrosis.",
    "Effusion": "Blunting of the costophrenic angle(s) suggestive of pleural effusion.",
    "Pneumonia": "Airspace opacity pattern consistent with pneumonia.",
    "Pleural_Thickening": "Pleural thickening is noted.",
    "Cardiomegaly": "Cardiac silhouette is enlarged, suggestive of cardiomegaly.",
    "Nodule": "A discrete pulmonary nodule is identified.",
    "Mass": "A pulmonary mass-like opacity is identified; further characterization (CT) is recommended.",
    "Hernia": "Findings compatible with a hiatal hernia.",
    "Lung Lesion": "A focal lung lesion is identified.",
    "Fracture": "Findings suspicious for an osseous fracture.",
    "Lung Opacity": "Non-specific opacity is present in the lung field.",
    "Enlarged Cardiomediastinum": "The cardiomediastinal silhouette appears widened.",
}


def generate_report(predictions: dict) -> dict:
    """
    predictions: dict of {pathology: probability}, already sorted descending.
    Returns a dict with findings (list), impression (list), urgent (bool),
    and the confidence-annotated pathology table.
    """
    positive = [(k, v) for k, v in predictions.items() if v >= POSITIVE_THRESHOLD]
    borderline = [
        (k, v) for k, v in predictions.items()
        if BORDERLINE_THRESHOLD <= v < POSITIVE_THRESHOLD
    ]

    findings = []
    if not positive and not borderline:
        findings.append("No acute cardiopulmonary abnormality detected by AI analysis.")
    else:
        for name, prob in positive:
            phrase = FINDING_PHRASES.get(name, f"Finding suggestive of {name.lower()}.")
            findings.append(f"{phrase} (AI confidence: {prob * 100:.0f}%)")
        for name, prob in borderline:
            phrase = FINDING_PHRASES.get(name, f"Possible {name.lower()}.")
            findings.append(f"Equivocal: {phrase} (AI confidence: {prob * 100:.0f}%) — correlate clinically.")

    impression = []
    if positive:
        top_names = ", ".join(name for name, _ in positive[:3])
        impression.append(f"Findings suggestive of: {top_names}.")
        impression.append("Clinical correlation and radiologist review recommended.")
    elif borderline:
        impression.append("No definite abnormality; equivocal findings present. Clinical correlation recommended.")
    else:
        impression.append("No significant abnormality detected. Clinical correlation recommended as always.")

    urgent = any(name in CRITICAL_PATHOLOGIES and prob >= POSITIVE_THRESHOLD for name, prob in positive)

    return {
        "findings": findings,
        "impression": impression,
        "urgent": urgent,
        "positive_findings": [{"label": k, "confidence": round(v, 3)} for k, v in positive],
        "borderline_findings": [{"label": k, "confidence": round(v, 3)} for k, v in borderline],
    }
