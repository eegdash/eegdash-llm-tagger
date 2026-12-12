# Changelog

## 0.1.3

- Merge the security fixes released on `main` on 21 November 2026:
  `EEGDashTaggerClient` sends `TAGGER_API_KEY` as `X-API-Key`, batch cache
  lookups share the per-dataset error policy, dataset ids are quoted in read
  URLs, and dependency floors patch known vulnerabilities in locked packages.
- Require Python 3.11.5 or later. Add the OSV dependency scan workflow.
- Remove the obsolete `setup.py`; `pyproject.toml` is the only build configuration.
- License the code under BSD-3-Clause, as EEGDash does, instead of MIT.
- The prompt, 15 examples, vocabulary and labelling policy are unchanged from 0.1.2.

## 0.1.2 — release candidate

- Map MCI and mild cognitive impairment to `Other clinical`, not `Dementia`.
- Require a documented recruiting diagnosis instead of inferring Parkinson's
  disease from DBS or another condition from a procedure alone.
- Use one confidence definition: an uncalibrated evidence-strength rubric.
- Define the first label as primary and any second label as an additional supported
  category, not an alternative guess; normalization preserves that order.
- Mark new request provenance as `annotation_origin=machine_generated` and
  `review_status_at_generation=unreviewed`; these flags are not curator approval.
- Retain the 15 examples and allowed label lists unchanged. The corrected prompt
  and alias table apply to new calls only; no production catalogue was retagged.
  Historical accuracy/agreement or repeatability results do not validate this prompt.

## 0.1.1 — release candidate

- Include the canonical v2 prompt and 15 examples in non-editable wheels.
- Install the three CLI implementations as package modules; retain script wrappers.
- Raise `TaggingError` for transport and invalid model responses instead of
  returning fabricated successful `Unknown` records. Valid abstentions remain valid.
- Validate required label axes and finite per-axis confidence, preserve structured
  reasoning values, and reject missing prompt files explicitly.
- Capture input/request/prompt/example/vocabulary/configuration identities at the
  time of each new call. Writers validate those identities and reject legacy
  results lacking evidence of actual inputs; this does not reconstruct old runs.
- Mark batch failures explicitly and exit nonzero when any call fails.
- Require explicit Mongo configuration instead of an embedded credential.
- Replace the unasserted network parser check with offline synthetic fixtures,
  add error/provenance regression tests, and test ordinary wheel installations in CI.

- Read CSV fields as text for compatibility with pandas 3, preserving existing and low-confidence values.
- Use the catalogue HTTP admin protocol directly, require an admin token for writes, check dataset existence, and validate the success/count envelope instead of calling a nonexistent client method.


Version 0.1.0 remains the historical version described by the archived catalogue
analysis. The v2 vocabulary and canonical prompt/example content are unchanged in
0.1.1; the repair concerns packaging, execution and provenance.
