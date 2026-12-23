# AGENTS.md: Group 13 final report

Hi! This file is for every member of Group 13 and for the AI assistant each of us writes with. The report is a CVPR 2027-style paper on calibrated 80% price ranges for Taipei Airbnb listings.

Claude Code, Codex, Cursor and Gemini CLI read this file automatically when opened in this folder. If you use a chat assistant in the browser (ChatGPT, Claude, Gemini), upload this file together with the files of your own folder at the start of the conversation.

**How to read this file:** there are really only two things to stick to, in section 1: the section plan and the course's format rules. Everything else here is help, so feel free to use it or ignore it. Write your part however you like.

**For AI assistants:** ask which member (P1, P2, P3 or P4) you are helping. Keep to section 1, and otherwise follow the member's own choices of structure, wording and style. Sections 2 to 8 are suggestions, not rules.

## 1. The two things to stick to

### The section plan

The main sections stay as planned:

- Abstract
- 1 Introduction
- 2 Related Work
- 3 Method
- 4 Experiments
- 5 Limitations
- 6 Conclusion
- Data Availability

Who writes what is in section 2. Inside your own part, subsections, order, titles and style are completely up to you.

### The course's format rules

Quoted from the course:

> **(a) Written Report**
>
> Length: 5–8 pages (PDF), including figures, tables, and references.
>
> Template: CVPR 2027 Submission Template
>
> Format: A single PDF using the CVPR 2027 LaTeX template.
>
> Submit one report per group.
>
> Please use the LaTeX template and remember to uncomment the anonymous author line.
>
> **(b) Source Code and Dataset**
>
> Source code: Upload your source code directly to E3. Please include all necessary scripts or notebooks and brief instructions for reproducing your experimental results.
>
> Dataset: Provide the dataset download link(s) in your written report. Do not upload the dataset itself to E3. If you collected or created your own dataset, provide an accessible download link.

In practice:

- **Length.** 5 to 8 pages including references, in one single PDF. Unlike a real CVPR paper, references count and there is no appendix or second file.
- **Template.**
  - The official kit `author-kit-CVPR2027-v1-latex.zip` is already set up in `CVPR/`.
  - Leave `cvpr.sty` and `ieeenat_fullname.bst` as they are.
  - Do not squeeze margins, fonts or spacing.
- **Anonymous author line.** It is `\usepackage[review]{cvpr}` in `main.tex`, already active. Page 1 then shows "Anonymous CVPR submission". Keep names, student IDs and personal links out of the PDF.
- **Code and data.**
  - The code and a short reproduction README go to E3 (P3).
  - The report gives the dataset link (P2).
  - The dataset itself is not uploaded.

### A few friendly reminders

These are not rules, they just make merging and fact-checking easier:

- Working in your own folder keeps merging simple. `main.tex`, `preamble.tex`, `main.bib` and this file are kept by P1.
- Numbers are easiest to defend when they come from the project's saved outputs (section 4).
- English in the shared folder, since we all read it.

## 2. Who does what

Page numbers are rough guides that help us stay under 8 pages together, nothing more. They add up to about 7.5 pages, which leaves a little slack.

| Member | Folder and files | Writes | About |
|---|---|---|---:|
| P1 Writing and integration | `P1_Writing_Integration/`: `0_abstract`, `1_introduction`, `2_related_work`, `6_conclusion` | Title and Abstract, Introduction, Related Work, Conclusion, References. Merges everything at the end | 2.5 pages |
| P2 Data and problem | `P2_Data_Problem/`: `3a_problem_and_data`, `5_limitations`, `7_data_availability` | First part of the Method (problem formulation and data), Limitations, Data Availability | 1.7 pages |
| P3 Methods and code | `P3_Methods_Code/`: `3_0_method_intro`, `3b_method`, `4a_experimental_setup`, `code_submission/` | Opening paragraph of the Method ("We introduce ...", before P2's part), second part of the Method (the model), opening of the Experiments (settings, baselines, metrics, configuration), code for E3 | 1.7 pages |
| P4 Experiments | `P4_Experiments/`: `4b_experiments` | Results and analysis in the Experiments | 1.6 pages |

P3 made both figures. Figure 1 is the page-1 teaser (source `P3_Methods_Code/figures/P3_teaser.tex`, set under the title by `P3_Methods_Code/0_teaser.tex`, which `main.tex` inputs in place of `\maketitle`); cite it with `\cref{fig:teaser}`. Figure 2 is the method figure (source `P3_Methods_Code/figures/P3_pipeline.tex`, a full-width float defined in `3_0_method_intro.tex`); cite it with `\cref{fig:pipeline}`. Figure numbers follow automatically, so please cite by label.

The `\section{Method}` and `\section{Experiments}` lines sit in `main.tex`, because two members write inside each of them. The Method opens with P3's one-paragraph introduction of the method, then P2's part, then P3's model subsections. P4's part comes after P3's opening paragraphs in the Experiments.

## 3. Practical tips

**Sharing**
- With GitHub: pull before you start, commit only your own folder, and push now and then so others see your labels and references.
- With the zip: send only your own `P#` folder back to P1, who puts everything together.

**Building**
- **Overleaf:** upload the `CVPR/` folder and set `main.tex` as the main document.
- **Locally,** from `CVPR/`:

  ```
  latexmk -pdf -bibtexfudge- -outdir=build main.tex
  ```

  Without latexmk:

  ```
  pdflatex "-output-directory=build" main.tex
  bibtex build/main
  pdflatex "-output-directory=build" main.tex
  pdflatex "-output-directory=build" main.tex
  ```

  `build/` is ignored by git. Delete it before zipping.

**Placeholders.** `\TODO{P2}{funnel table}` prints a red note with your ID. It takes two arguments, the kit's original took one.

**Figures.** Put them in your own `figures/` and start the file name with your ID, for example `P2_price_distribution.pdf`. LaTeX silently picks the first file it finds when two folders hold the same name.

**References**
- Put them in your own `refs.bib`.
- Keys like `romano2019conformalized` (first author, year, first title word) help, because two people citing the same paper then get the same key. Duplicate keys stop BibTeX.
- Already in `main.bib`, so cite them without adding them again: `romano2019conformalized` (CQR), `ke2017lightgbm`, `koenker1978regression`, `vovk2005algorithmic`, `vovk2013conditional` (Mondrian), `lei2018distribution` (split conformal), `gneiting2007strictly` (interval score).
- P1 merges everything at the end.
- Please cite only papers you have actually checked.

**Labels**
- Cite each other with `\cref`. The labels in place:
  - sections: `sec:intro`, `sec:related`, `sec:method`, `sec:experiments`, `sec:limitations`, `sec:conclusion`;
  - P3's: `sec:method-features`, `sec:method-quantile`, `sec:method-conformal`, `sec:method-group`, `sec:exp-setup`.
- If you add something others may want to cite, note its label in the comment at the top of your file and mention it to the group.
- A `??` for another member's label in your local build is normal until their part exists. Please do not create a stand-in `\label` for it.

## 4. Facts and numbers: where to look, and what is easy to get wrong

**Source.**
- The project's private GitHub repository (ask the group for access), branch `main` at commit `c302b8f` (2026-12-08). The repository URL should not appear in the paper.
- The project zip shared in early December is older: it has no 20-seed runs and no Mondrian CQR.
- `reports/final_report.md` on the open branch `docs/final-update` is a full earlier draft. It is handy raw material, but check its numbers against the CSV files.

Some early notes, including our first outline, say things the code does not do. A heads-up so nobody loses time:

| Easy to write | What the code actually does |
|---|---|
| single seed | 20 random host splits (seeds 42 to 61), averaged |
| 5 models | Six compared methods: `\capr`, `\qrl`, `\ours`, `\ours-District`, `\ours-Price`, and `\ours{} w/o reviews` (the uncalibrated model is also run without reviews) |
| all splits are host-disjoint | Fit and calibration never share a host, and neither does the Sep pilot test set. The backtest test sets do include returning hosts and listings |
| host-clustered bootstrap | a bootstrap that resamples test hosts (as clusters) and the 20 seeds jointly: 2,000 resamples, 95% percentile interval, coverage only. Width and interval score have no CI |
| the seed changes LightGBM's randomness | The seed sets the host split (in the Sep pilot, also the test hosts). LightGBM receives it too, but has no randomness at the default settings used |
| the capacity baseline works on log price | `\capr` uses P10 and P90 of the price in TWD; only `\qrl`, `\ours` and its variants use log price |
| Zhongzheng and Datong always use the overall correction | Any group with fewer than 30 calibration listings uses it; how often depends on the split |
| pre-registered extension | extension (the timing cannot be shown) |
| future work: calibration per band or district | Already tried as Mondrian CQR (per district and per predicted-price quartile). It did not help the cheap listings, whose band is defined by the observed price |
| CQR guarantees 80% in the next quarter | The guarantee needs exchangeable data; backtest coverage is an observed result |

## 5. Shared notation (suggested)

Using the same symbols makes the paper read as one piece. P2 introduces them in the problem formulation. If you would like a different symbol, just agree on it with P2.

| Symbol | Meaning |
|---|---|
| `$x$` | listing features |
| `$p$` | quoted nightly price in TWD |
| `$y = \log p$` | log price, natural logarithm |
| `$\alpha = 0.2$` | miscoverage level; the target coverage is `$1-\alpha$` |
| `$\tau$` | quantile level, 0.1 or 0.9 (the README calls this "alpha", which is LightGBM's parameter name) |
| `$\hat{q}_{\mathrm{lo}}(x), \hat{q}_{\mathrm{hi}}(x)$` | predicted lower and upper quantiles of `$y$` |
| `$s_i$` | conformity score of calibration listing `$i$` |
| `$n$` | number of calibration listings |
| `$\hat{Q}$` | conformal correction on the log scale |
| `$[L(x), U(x)]$` | final interval in TWD |

Method names are LaTeX macros defined in `preamble.tex`, so a name changes everywhere at once. Please use the macros instead of typing the names:

| Macro | Prints (provisional) | What it is | Old name in the repository |
|---|---|---|---|
| `\ours` | CalRange | our method: LightGBM quantile regression with conformal calibration on held-out hosts | CQR with reviews |
| `\capr` | CapRange | baseline: 10th to 90th percentile of listings with the same guest capacity | B0 capacity |
| `\qrl` | QR-LightGBM | baseline: LightGBM quantile regression without calibration | B1 with reviews |
| `\ours-District`, `\ours-Price` | CalRange-District, CalRange-Price | group-wise (Mondrian) calibration by district or by predicted price | Mondrian CQR district / pred band |
| `\ours{} w/o reviews` | CalRange w/o reviews | `\ours` without the review features | CQR no reviews |

The names are provisional until the group agrees on them.

Evaluation names: **Mar→Jun**, **Jun→Sep**, **Sep pilot**.

## 6. Ideas for structure and style (optional)

A recent CVPR paper we found useful as a model is Pantheon360 (CVPR 2026):
https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Pantheon360_Taming_Digital_Twin_Generation_via_3D-Aware_360deg_Video_Diffusion_CVPR_2026_paper.pdf

Ideas from it you might like:
- It opens the Method with the problem formulation and the data.
- It gives each evaluation setting its own subsection in the Experiments.
- Its captions start with a short bold title sentence.
- Its tables mark each metric with ↑ or ↓.

General habits of CVPR papers, if helpful:
- Each paragraph makes one point, early.
- The Method explains the approach and why. Results live in the Experiments, with a one-line preview in the Abstract and Introduction.
- Figures and tables are cited in the text, with captions that make sense on their own.
- No code variable names in the text.

None of this is required. Write in the way that works for you.

## 7. Material for each part

Use as much or as little of this as you like. All paths are in the repository.

### P1: Abstract, Introduction, Related Work, Conclusion

- **Main numbers:** `reports/figures/EVAL_02_model_comparison.md`.
- **Project framing:** `README.md` and `docs/proposal_revision.md`.
- **Ideas from the first outline:**
  - Introduction: why a calibrated range helps a host; the 80% task; why it is hard (heavy-tailed prices, listings clustered by host, quarter-to-quarter shift); three contributions (a scoped, leakage-audited problem; the baseline → quantile model → CQR pipeline with host-grouped splits; a validation with a pilot and two chronological backtests); a one-line preview of the findings.
  - Related Work: hedonic and Airbnb pricing; quantile regression and gradient boosting; conformal prediction and CQR; conformal prediction under shift.
- **Possibly useful references** (please check before citing): Rosen 1974; Koenker and Bassett 1978; Ke et al. 2017 (LightGBM); Vovk et al. 2005; Lei et al. 2018; Romano et al. 2019 (CQR); Tibshirani et al. 2019; Gibbs and Candès 2021; Barber et al. 2023.
- **Future-work ideas:**
  - adaptive recalibration under shift;
  - a better quantile model for cheap listings;
  - seasonality features;
  - real transaction data.

### P2: problem formulation and data, Limitations, Data Availability

- **Scope rules:** `src/research_scope.py`.
- **Filter counts:** `reports/three_snapshot_filter_counts.csv` (742 / 1,033 / 1,306 eligible listings).
- **Eligible hosts and checksums:** `reports/three_snapshot_quality.csv`.
- **Returning listings and hosts:** `reports/three_snapshot_overlap.csv`.
- **Label-leaking columns:** `data/data_dictionary.csv`.
- **Text drafts:** `reports/data_section.md` and `docs/dataset-sharing.md`.
- **Figure:**
  - `src/plot_selected_eda.py` draws the price histogram and the median price by district;
  - a listings-per-host plot does not exist yet.
- **Handy numbers,** all for the 1,306 September listings:
  - median price about 2,570 TWD, maximum 109,053 TWD;
  - 317 hosts, about 4.1 listings per host.
  - Other figures, such as 2,630 TWD, describe a different subset.
- **The first outline suggested:**
  - a requirements table R1–R7 (coverage near 80%, narrow intervals, host-disjoint splits, no leakage, chronological validity, subgroup reporting, reproducibility);
  - limitations: quotes are not transactions; three districts in one city over one year; returning hosts and listings; no tuning; hard-coded 2026 holidays; locally generated March and June checksums.
- **Dataset links:**
  - Inside Airbnb, in the form `https://data.insideairbnb.com/taiwan/northern-taiwan/taipei/<date>/data/listings.csv.gz`, licence CC BY 4.0.
  - Link to Inside Airbnb rather than our private repository.
  - Old snapshots can disappear, so it is worth clicking the links again just before submitting.

### P3: model part of the Method, opening of the Experiments, code for E3

- **Code:** `src/price_intervals.py` and `src/final_results.py`.
- **E3 package:**
  - `src/`, `tests/`, `notebooks/`, `pyproject.toml`, `uv.lock` and a short README;
  - without `data/`, since the dataset is not uploaded.

### P4: results and analysis

- **Main table:** `reports/figures/EVAL_02_model_comparison.md` and `.csv`.
- **Per-subgroup results:** `reports/metrics/*_summary.csv` (groupings `district`, `price_band`, `returning`) and `reports/figures/EVAL_coverage_ci_by_subgroup.csv`.
- **Existing figures:** `reports/figures/EVAL_03_coverage_by_price_band.png`, `EVAL_04_coverage_by_district.png`, and optionally `EVAL_05_feature_importance.png`.
- **Pipeline checks:** `reports/validation/validation_log.md` and `tests/`.
- **Worth knowing:**
  - the lower observed-price band is under-covered in every setting, and the middle band is over-covered;
  - one split can be far from the mean: see `coverage_min` and `coverage_max` in the summary files.

## 8. Before we submit (P1, together with everyone)

A final check on the merged PDF and the E3 upload:

- [ ] One PDF, from the CVPR 2027 template, submitted once for the group.
- [ ] 5 to 8 pages including references, with no appendix.
- [ ] `\usepackage[review]{cvpr}` is still active, and page 1 shows "Anonymous CVPR submission" with no names anywhere.
- [ ] `cvpr.sty` and `ieeenat_fullname.bst` are unchanged, and the layout was not squeezed.
- [ ] No `\TODO`, `??`, duplicate references or duplicate labels left.
- [ ] The dataset links work.
- [ ] E3 has the code and a reproduction README, and no dataset.
- [ ] The numbers match the repository outputs.
