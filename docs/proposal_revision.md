# Revised proposal (scope change)

This text was pasted in by the team and **supersedes** the PDF `Group13_Project_Proposal.pdf`
(sections 2 to 6) wherever the two disagree. The PDF predicts a single price with Ridge and LightGBM
on all of Taipei. The revision narrows the scope and predicts an 80% price range instead.
It is kept here word for word. Do not edit it; put interpretations in `README.md`.

---

Scope: entire homes in Wanhua, Zhongzheng and Datong districts, quoted for 1 to 3 weekday nights within 30 days, excluding holidays
Split: two time-based backtests (Mar to Jun and Jun to Sep), with 1,143 training and 1,370 test listings in the second
Data: each listing has (1) tabular attributes (2) amenities (3) reviews (4) host profiles
Label: weekday nightly price (TWD), predicted as an 80% price range
Challenges: (1) skewed prices (2) mostly one-bedroom units (3) many listings per host (4) studios recorded as missing bedrooms in some snapshots (5) price columns that leak the label

4. Baseline and Planned Approach

Models: B0 is the 10th to 90th percentile price of listings with the same guest capacity, mirroring how hosts check similar-sized units; B1 is LightGBM quantile regression for the lower and upper bounds; the main model calibrates B1 with conformalized quantile regression (CQR)
Preprocessing: (1) scope filters (2) log price (3) trimming thresholds learned from training data only (4) missing bedrooms set to studio (5) leakage removal (6) host-held-out calibration split
Features: (1) size and layout (2) top 60 amenities (3) location (district, coordinates) (4) reviews (count, recency, sub-scores) (5) host profile (superhost, tenure, listing count) (6) property type
