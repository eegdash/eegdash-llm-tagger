# Human reference labels (Supplementary Data S1)

`reference_labels.csv` holds the dataset-level human annotations used to evaluate the tagger in "LLM Tagger: Proposing Dataset-Level Labels for Open Electrophysiology Data" (Kokate, Aristimunha and Delorme). It has one row for each of the 190 datasets that carry a label on at least one axis.

## How the labels were made

The labels come from an audit of the NEMAR repository:

> Brandmeyer T, Riggs A, Reddi V, et al. Neuroelectromagnetic Data Archive and Repository: Open-source platform analysis. *Aperture Neuro*. 2026; 6(SI 1). https://doi.org/10.52294/001c.154162

The article and its Supplementary Table 1 are published under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Its Methods describe how the labels were made:

- **Logging.** A team of five students reviewed the NEMAR datasets available in August 2024. For each dataset they logged, among other metadata, the type of subjects, the modality of the experiment and the type of experiment, as free text. Their main source was the dataset's NEMAR entry; where that lacked detail, they consulted the linked publications.
- **Standardisation.** Authors T. Brandmeyer, A. Riggs and A. Delorme then mapped the free-text entries onto broader categories for consistency, for example "object recognition" onto "Perception".

The audit values here come from the standardised columns of Supplementary Table 1:
- `Type of subject (categorized)`
- `Modality of Exeriment (categorized)` (the column name's spelling is the original's)
- `Type of Experiment (categorized)`

Download [Supplementary Table 1](https://apertureneuro.org/article/154162-neuroelectromagnetic-data-archive-and-repository-open-source-platform-analysis/attachment/321471.xlsx) from the journal. This CSV uses its accessions and the three categorised columns.

The EEGDash summary table copied these labels into its columns `Type Subject`, `modality of exp` and `type of exp`. The paper scores [the 5 October 2025 EEGDash snapshot](https://github.com/eegdash/EEGDash/blob/c6479299b7058bf6c9e0dcc64231bee1eca65816/eegdash/dataset/dataset_summary.csv). The same file was also distributed [at the BSD-3-Clause relicensing commit](https://github.com/eegdash/EEGDash/blob/ceb5a6ee4766bd394c5f21128930b17cbf0d7ff3/eegdash/dataset/dataset_summary.csv).

## Columns

| Column | Meaning |
|---|---|
| `accession` | OpenNeuro accession |
| `audit_pathology`, `audit_modality`, `audit_type` | The audit's standardised type of subjects, modality of experiment and type of experiment. Where the audit lists a dataset in two rows (two experiments), both values are given in source-row order, separated by ` \| `, even when they are equal |
| `reference_pathology`, `reference_modality`, `reference_type` | The raw values in the EEGDash table. Some of them, such as the pathology Other, were not scored |
| `relation_to_audit` | Compared on all three fields after trimming and case-folding, with a blank cell counting as Unknown:<br>• `identical` (171)<br>• `renamed` (10): identical except that Parkinson's Disease is written Parkinson's<br>• `changed` (9) |
| `differences` | For `changed` rows, each differing field: recoded as Other, audit label left blank, second label added, or labels of two experiments combined. The reasons for these differences are not recorded |
| `v2_pathology`, `v2_modality`, `v2_type` | The vocabulary version 2 labels to which the analysis maps the raw values; the paper names these axes pathology, perceptual modality and cognitive domain.<br>• empty: no reference value, or Unknown<br>• `Unknown`: the raw value has no version 2 successor and that axis was not scored<br>• `/`: joins two accepted labels |
| `used_in_evaluation` | Whether the dataset was scored on at least one axis (173 datasets) |
| `excluded_as` | Why an unscored dataset was left out:<br>• prompt example (15)<br>• README nearly duplicates a prompt example (1)<br>• record from a failed call (1) |

Of the 173 scored datasets, 165 carry the audit's labels and 8 differ from them.

## Source versions

The audit's analysis repository has its own export of the same spreadsheet: https://github.com/sccn/nemar_paper_plot, commit `d6570560`, file `data/data_04_29_2025.csv`. That export differs from the published table in one value: for ds003602 it gives the pathology Twins where the published table gives Healthy. This file follows the published table.

## Caveats

- The audit reports no measure of agreement between annotators.
- The labels were visible while the tagger was developed, and its 15 prompt examples were drawn from these datasets. They are therefore not an independent test set.
- A. Delorme, who helped standardise the categories, is an author of the tagger paper.

## Licence and attribution

This file adapts Supplementary Table 1 of Brandmeyer et al. (2026) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The new mappings and evaluation flags are also available under CC BY 4.0. The EEGDash values retain their BSD-3-Clause notice, reproduced below. The adaptations are:
- keeping three columns
- adding the EEGDash table's values, which come from the EEGDash repository (BSD-3-Clause) and whose differences from the audit are listed in the `differences` column
- adding the mapping to vocabulary version 2 and the evaluation flags, both made by the tagger paper's authors

Please cite Brandmeyer et al. (2026) for the annotations, and the tagger paper for the comparison and mapping.

## File integrity

SHA-256 for `reference_labels.csv` is `b43068b782df55d680200539f745667329ef0df8023e4d9002c86e8fadf28602`.

<details>
<summary>EEGDash BSD-3-Clause notice</summary>

```text
BSD 3-Clause License

Copyright (c) 2024-2025, EEGDash contributors
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

</details>
