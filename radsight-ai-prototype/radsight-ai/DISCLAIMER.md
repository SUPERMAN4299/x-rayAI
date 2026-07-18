# Disclaimer

RadSight AI (this prototype) is a **research and educational demonstration**
of AI-assisted medical image analysis techniques. It is **not**:

- A medical device
- Cleared or approved by the FDA, CE marking authorities, or any other
  regulatory body
- Validated against a clinical ground-truth dataset with statistically
  rigorous sensitivity/specificity reporting
- Suitable for use in diagnosing, treating, or making any decision about
  real patients

## What the underlying model actually is

Predictions come from a DenseNet121 classifier distributed via the
open-source [`torchxrayvision`](https://github.com/mlmed/torchxrayvision)
library, trained on a pooled set of public research datasets (NIH
ChestX-ray14, CheXpert, MIMIC-CXR, PadChest, OpenI, Kaggle RSNA). These
datasets have known, documented limitations: label noise from NLP-derived
labels rather than radiologist consensus, demographic and equipment biases
tied to the hospitals that contributed the data, and performance that
degrades on imaging equipment or patient populations unlike the training
data. Published benchmarks for this class of model show real but bounded
accuracy — well short of a substitute for radiologist interpretation, even
before considering out-of-distribution images.

## Draft reports

The "report" this prototype generates is a **template-driven summary of
model probabilities**, not a clinical judgment. It is deliberately built to
be transparent (rule-based thresholds, not free-text generation) so it's
easy to audit, but it still requires full review, correction, and sign-off
by a licensed radiologist before it means anything clinically.

## If you build toward a real product

The original product plan this prototype is based on correctly notes the
need for encryption, role-based access control, audit logs, secure
authentication, and compliance with relevant healthcare privacy regulations
(e.g. HIPAA in the US, GDPR in the EU) for any real deployment. None of that
is implemented in this prototype — it has no auth, no encryption at rest,
and stores nothing persistently. Treat any real patient data you might be
tempted to test it with accordingly: don't.
