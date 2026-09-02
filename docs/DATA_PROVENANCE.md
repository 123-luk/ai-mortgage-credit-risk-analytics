# Data Provenance

## Provider and dataset

- Provider: Freddie Mac
- Dataset: Single-Family Loan-Level Dataset (SFLLD), Standard Dataset Sample
- Current audited release: Release 47
- Release date: 2026-07-29
- Origination cutoff: 2026-03-31
- Performance cutoff: 2026-03-31
- Official landing page: https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset
- Authenticated download location: Clarity Data Intelligence, SFLLD Data Download page

## Intended project extract

- Dataset choice: Standard Dataset Sample, not the Full Dataset and not the Non-Standard Dataset
- Intended origination vintages: 2006-2023
- Development vintages: 2006-2019
- Forward/OOT vintages: 2020-2023
- Expected archive granularity: one `sample_YYYY.zip` archive per vintage year
- Expected inner files: `sample_orig_YYYY.txt` and `sample_perf_YYYY.txt`
- Expected full-vintage sample size: approximately 50,000 loans per year

## Actual local acquisition and archive audit

- User-confirmed download date: 2026-08-31
- Locally observed file modification date: 2026-08-31 (per-file UTC timestamps are in `data/raw_manifest.csv`)
- Archives present: 18, exactly `sample_2006.zip` through `sample_2023.zip`
- Compressed bytes: 833,072,056
- Vintage coverage: complete 2006-2023; no duplicate or unexpected vintage
- Full Standard Dataset archives found: none
- CRC audit: all 18 archives passed
- Actual archive members: each archive contains exactly `sample_orig_YYYY.txt` and `sample_perf_YYYY.txt`
- Member audit: `outputs/data_quality/zip_content_audit.csv`

The original ZIP names and bytes were not changed. Raw archives remain under the gitignored `data/raw/` directory; no full extraction cache was created.

## Official documentation retrieval

Public Release 47 technical files were retrieved from Freddie Mac on 2026-08-31 into the gitignored `.cache/official_docs/` directory for schema audit only:

| File | SHA-256 |
|---|---|
| `file_layout_july_2026.xlsx` | `CE054271C42B7AD5F173A045C73368D997A2AC99253DCB312A45CCEF43A4B13E` |
| `file_headers_july_2026.zip` | `DB1390531CA9EA9CE11DE2B2E1F42114DBA5461D7E10A0EB508A4F464FF9E25A` |
| `release-47-sample-files.zip` | `C1374946C9414C8182F2F7C637776808B5C109A43D19A4CA928F9A1A4933FA06` |

The public Release 47 sample files are format examples only. They are not a substitute for the authenticated per-vintage Sample Dataset.

## Usage restrictions

Use is governed by Freddie Mac's SFLLD Terms and Conditions:
https://capitalmarkets.freddiemac.com/crt/docs/pdfs/fre_terms_conditions_sflld.pdf

Operational controls:

- Raw Freddie Mac files must not be committed to Git or redistributed through this repository.
- Do not store user credentials, tokens, session cookies, or account details.
- Do not attempt to re-identify borrowers or link records for identification.
- Public project outputs must be aggregated or otherwise non-reconstructive and must respect the applicable non-commercial/research terms.
- Any broader redistribution requires separate authorization from Freddie Mac.

## Processing lineage

```text
Freddie Mac / Clarity Sample Dataset archives
    -> data/raw/ (original names, immutable local source, gitignored)
    -> data/raw_manifest.csv (relative metadata only)
    -> Release 47 schema and type validation
    -> selective, chunked parsing
    -> loan-level aggregation
    -> data-quality reports
    -> data/processed/ (derived, gitignored)
```

On 2026-08-31, the authenticated Sample Dataset archives were locally validated and the full 2015 vintage was processed for an ingestion-only smoke test. No raw row content is committed or redistributed.

## Phase 2 processed lineage

The 2006–2019 development panel was rebuilt from the 14 corresponding original archives using ZIP-direct, selective, chunked Release 47 ingestion. It contains 700,000 loan rows and 86 columns in 14 Zstandard-compressed Parquet partitions. The complete local lineage, partition SHA-256 values, source archives, build timestamp, PyArrow version, schema version and target-contract version are recorded in `data/processed/development_manifest.json`.

The processed Parquet partitions, manifest and loan-level model scores remain gitignored. Only aggregated/non-reconstructive validation and baseline reports under `outputs/phase2/` are intended for version control.

No 2020–2023 archive was read by the Phase 2 panel or baseline scripts. Their presence was already established by the Phase 1 archive audit; their outcomes remain reserved for the later forward/OOT phase.
