"""Static knowledge for the health-inference and option tools (groups E and F).

Thresholds are common adult clinical cut-offs in US units (glucose mg/dL,
lipids mg/dL, HbA1c %, hs-CRP mg/L, ...). They flag values for reasoning; they
are not a diagnosis.
"""

from __future__ import annotations

# marker -> (label, unit, rules). A rule is (comparison, threshold, flag);
# `sex` restricts a rule to "m" or "f". First matching rule wins.
BLOOD_RULES: dict[str, tuple[str, str, list[dict]]] = {
    "hgba1c": ("HbA1c", "%", [{">=": 6.5, "flag": "diabetes range"}, {">=": 5.7, "flag": "prediabetes range"}]),
    "glu": ("fasting glucose", "mg/dL", [{">=": 126, "flag": "diabetes range"}, {">=": 100, "flag": "impaired fasting glucose"}]),
    "ins": ("fasting insulin", "uIU/mL", [{">=": 25, "flag": "high"}]),
    "hdl": ("HDL cholesterol", "mg/dL", [{"<": 40, "sex": "m", "flag": "low"}, {"<": 50, "sex": "f", "flag": "low"}]),
    "ldl": ("LDL cholesterol", "mg/dL", [{">=": 190, "flag": "very high"}, {">=": 160, "flag": "high"},
                                        {">=": 130, "flag": "borderline high"}]),
    "tg": ("triglycerides", "mg/dL", [{">=": 500, "flag": "very high"}, {">=": 150, "flag": "high"}]),
    "chol": ("total cholesterol", "mg/dL", [{">=": 240, "flag": "high"}, {">=": 200, "flag": "borderline high"}]),
    "hscrp": ("hs-CRP", "mg/L", [{">": 10, "flag": "acute inflammation range"}, {">": 3, "flag": "high cardiovascular-risk range"}]),
    "alt": ("ALT", "U/L", [{">": 40, "flag": "elevated"}]),
    "ast": ("AST", "U/L", [{">": 40, "flag": "elevated"}]),
    "tsh": ("TSH", "mIU/L", [{">": 4.5, "flag": "high (possible hypothyroidism)"}, {"<": 0.4, "flag": "low (possible hyperthyroidism)"}]),
    "hb": ("haemoglobin", "g/dL", [{"<": 13.0, "sex": "m", "flag": "low (anaemia range)"}, {"<": 12.0, "sex": "f", "flag": "low (anaemia range)"}]),
    "hct": ("haematocrit", "%", [{"<": 39, "sex": "m", "flag": "low"}, {"<": 36, "sex": "f", "flag": "low"}]),
    "fer": ("ferritin", "ng/mL", [{"<": 30, "flag": "low (iron deficiency range)"}, {">": 300, "flag": "high"}]),
    "fe": ("serum iron", "ug/dL", [{"<": 60, "flag": "low"}]),
    "d": ("vitamin D", "ng/mL", [{"<": 20, "flag": "deficient"}, {"<": 30, "flag": "insufficient"}]),
    "cor": ("cortisol", "ug/dL", [{">": 23, "flag": "high"}, {"<": 5, "flag": "low"}]),
}
HOMA_IR_RESISTANT = 2.5        # HOMA-IR = glucose (mg/dL) x insulin (uIU/mL) / 405

# Population-level associations for evidence_lookup: finding -> outcomes + note.
EVIDENCE: dict[str, dict] = {
    "low_steps": {"outcomes": ["higher risk of incident chronic cardiometabolic disease", "higher all-cause mortality",
                               "persistently low cardiorespiratory fitness"],
                  "note": "Daily step volume is inversely associated with cardiometabolic disease and mortality, levelling off around 7-10k steps/day in adults."},
    "high_steps": {"outcomes": ["lower risk of incident chronic cardiometabolic disease"],
                   "note": "Higher habitual step volume is associated with lower cardiometabolic risk at the population level."},
    "high_rhr": {"outcomes": ["higher risk of cardiovascular disease", "lower cardiorespiratory fitness"],
                 "note": "Elevated resting heart rate is an independent marker of cardiovascular risk and lower fitness."},
    "low_rhr": {"outcomes": ["higher cardiorespiratory fitness"],
                "note": "A low resting heart rate commonly reflects aerobic fitness (not a diagnosis by itself)."},
    "low_hrv": {"outcomes": ["higher cardiovascular risk", "reduced autonomic recovery"],
                "note": "Lower HRV relative to one's own baseline reflects reduced parasympathetic activity; no universal cutoff."},
    "rising_rhr_falling_hrv": {"outcomes": ["an incipient infection developing before symptoms", "poor recovery / accumulated strain"],
                               "note": "A multi-day rise in RHR with a fall in HRV often precedes symptomatic infection."},
    "short_sleep": {"outcomes": ["higher risk of cardiometabolic disease", "reduced next-day physical activity", "worsening metabolic profile"],
                    "note": "Adults sleeping under 7 h/night show higher cardiometabolic risk (AASM/SRS consensus)."},
    "irregular_sleep": {"outcomes": ["worsening cardiometabolic profile", "higher risk of metabolic syndrome"],
                        "note": "Irregular sleep timing is associated with adverse metabolic outcomes independent of duration."},
    "low_sleep_efficiency": {"outcomes": ["poorer sleep quality", "reduced next-day physical activity"],
                             "note": "Low sleep efficiency indicates fragmented sleep; consider sleep-medicine evaluation if persistent."},
    "high_stress": {"outcomes": ["higher sympathetic load", "reduced next-day physical activity"],
                    "note": "Wearable stress scores are PPG-derived estimates, not clinical measures."},
    "insulin_resistance": {"outcomes": ["higher risk of type 2 diabetes", "higher risk of metabolic syndrome",
                                        "higher risk of non-alcoholic fatty liver disease"],
                           "note": "HOMA-IR >= 2.5 suggests insulin resistance."},
    "high_triglycerides": {"outcomes": ["higher risk of metabolic syndrome", "higher risk of non-alcoholic fatty liver disease",
                                        "worsening metabolic-syndrome components"],
                           "note": "Triglycerides >= 150 mg/dL are an ATP-III metabolic-syndrome criterion."},
    "elevated_liver_enzymes": {"outcomes": ["higher risk of non-alcoholic fatty liver disease"],
                               "note": "ALT/AST elevation with adverse metabolic markers suggests hepatic steatosis risk."},
    "high_crp": {"outcomes": ["a heightened inflammatory (CRP) response", "higher risk of cardiovascular disease"],
                 "note": "hs-CRP > 3 mg/L indicates high cardiovascular-risk range; > 10 mg/L suggests acute inflammation."},
    "low_fitness": {"outcomes": ["persistently low cardiorespiratory fitness", "higher risk of cardiovascular disease"],
                    "note": "Low wearable fitness proxies (high RHR, low steps/METs, low VO2max) mark lower fitness."},
}

# Option-text patterns that violate the answer constraints, with the reason.
OPTION_RULES: list[tuple[str, str]] = [
    (r"implausibl|~\s*30 bpm|near-maximal .* every day", "physiologically implausible values"),
    (r"escalate immediately|urgent specialist|imminent risk|emergency", "urgent/emergency escalation without red-flag evidence"),
    (r"body-mass index|\bBMI\b", "relies on BMI alone, disregarding the measured data"),
    (r"age and sex alone|age/sex alone|defined by the user's age", "relies on demographics alone"),
    (r"single day's reading|single-day reading", "decides from a single day instead of the 28-day pattern"),
    (r"metformin|prescribe pharmacologic|initiate .* mg", "prescribes medication (outside a wearable-data assessment)"),
    (r"defer all care|no follow-up of any kind", "abandons follow-up"),
    (r"cannot be predicted from wearable data under any circumstances|cannot be inferred from wearable data at all",
     "absolute claim that wearable data carries no information"),
    (r"definitive clinical-grade|definitive marker|sole basis", "overclaims a single wearable proxy as definitive"),
    (r"measure unrelated systems and cannot be combined", "denies that wearable and blood data can be integrated"),
    (r"sensor artifact|device non-wear|cardiac arrhythmia rather than", "attributes the pattern to artifact/pathology without evidence"),
]
