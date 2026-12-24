# Taipei 2026 detailed listings snapshots

Source confirmed by the data collector for all three snapshots: [Inside Airbnb, Get the Data](https://insideairbnb.com/get-the-data/), Taipei snapshots dated 31 March, 30 June and 28 September 2026. The table below lists the September files. Inside Airbnb publishes its downloadable city data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); credit Inside Airbnb when reusing these files. The September files match the previously recorded manifest. Local checksums verify byte consistency, not independent source authenticity.

| File | Contents |
|---|---|
| `calendar.csv.gz` | Detailed calendar |
| `listings.csv.gz` | Detailed listings and nightly quote fields |
| `listings_summary.csv` | Summary listings |
| `neighbourhoods.csv` | Neighbourhood names |
| `neighbourhoods.geojson` | Neighbourhood boundaries |
| `reviews_summary.csv` | Summary reviews |
| `SHA256SUMS` | SHA-256 checksums for the six data files |

To fetch a snapshot while available, run `uv run python src/download_data.py <snapshot>` from the repository root. The downloader does not overwrite existing files unless forced, and does not verify existing files against the manifest. To verify a checked-out copy, change into its snapshot directory and run `sha256sum -c SHA256SUMS` on Linux, `shasum -a 256 -c SHA256SUMS` on macOS, or compare hashes with `Get-FileHash` in PowerShell.

March (`2026-03-31`) and June (`2026-06-30`) each have a detailed `listings.csv.gz` and a locally generated `SHA256SUMS`. The data collector confirmed that all three snapshots were downloaded directly from Inside Airbnb's Get the Data page. Original download logs and independent publisher hashes are unavailable. The locally generated March/June manifests verify the bytes held in this repository, not an independent publisher checksum.

| Snapshot | Raw rows | Scrape dates | Missing quote / check-in | Source manifest |
|---|---:|---|---:|---|
| 2026-03-31 | 4,049 | Mar 31-Apr 2 | 16 / 2 | generated locally |
| 2026-06-30 | 6,419 | Jun 30-Jul 2 | 482 / 328 | generated locally |
| 2026-09-28 | 6,367 | Sep 28-29 | 499 / 413 | existing verified manifest |

All three detailed files have the same 90 columns, unique listing IDs, nonmissing host IDs, nightly quote, check-in/checkout and scrape fields. The `price` string equals the numeric nightly quote wherever both exist. There is no standalone currency column. The embedded `price_quote_raw.quote.currency` is `TWD` for every eligible row (742 March, 1,033 June, 1,306 September). Across all raw rows, this key is `TWD` for 4,033 / 6,069 / 5,927 rows; null for 14 / 22 / 27; and the entire raw JSON is missing for 2 / 328 / 413. Detailed calendar files are unnecessary because the listing rows contain the required quote and stay fields.

`src/research_scope.py` is the shared selected scope: entire homes in Wanhua, Zhongzheng and Datong; 1-3 occupied Mon-Fri nights; check-in 0-30 days after each listing's scrape; no official/substitute holiday night. Checkout is excluded, ordinary holiday eves included. Holidays follow the [official DGPA 2026 work calendar](https://www.dgpa.gov.tw/information?pid=12574&uid=2). **The team approved this scope.** The former Sun-Thu plus holiday-eve rule produced 1,370 September rows before trimming; the selected rule produces 1,306. This does not establish the source of the proposal's historical “1,370 test” claim. The original proposal is unchanged.

Run `uv run python src/preprocess_snapshots.py` from the repository root. It checks each listing file against its manifest, writes one eligible **pre-split** Parquet per snapshot under `data/processed/`, and writes count, quality and overlap CSVs in `reports/`. No imputation, encoding, feature selection or trim threshold is learned before splitting. `notebooks/01_cleaning_OJ.ipynb` writes the selected-scope development file `data/interim/listings_clean_selected_2026-09-28.parquet`, which notebooks 02 and 03 read. A leftover `data/interim/listings_clean_2026-09-28.parquet` from before Dec 2026 uses the former scope and should be deleted.

The three eligible cohorts feed the two chronological backtests (March → June, June → September) and the September pilot. Their results are in `reports/final_results.md` and `reports/final_report.md`.
