# Prepare a private Galaxus hand-in

Run the builder in the Oblique checkout using Python 3.11 or later. Set `PROJECT` to the absolute workspace root containing `project-arca/` and `knowledge-graph/`. Use full Git commit hashes of the source repositories for `MODEL`, `DATA` and `DOCUMENTS`. The model revision must include this builder and its release resources. The documents revision must include both source reports, the approved English report PDF and the English deck. The resulting SHA-256 and private ZIP path are printed at the end of the command.

```sh
python3 -B release/build_entry.py --project "$PROJECT" --model "$MODEL" \
  --data "$DATA" --documents "$DOCUMENTS" --name ARCA-entry-overlay.zip
python3 -B release/verify_entry.py "$PROJECT/tmp/arca-handin/ARCA-entry-overlay.zip" "$SHA256"
```

`--demo` accepts a verified, viewable HTTPS URL. Update the bilingual reports and PDFs with the verified video first. The archive uses an explicit file list, reads immutable Git blobs and records each checksum. Regenerating from matching inputs on the same Python and zlib versions verifies byte equality. For changed inputs, pass a new filename.

## Apply the reviewed archive

Create an entry repository with the organiser's **Use this template** action after obtaining clearance to publish team sources, documentation and adapters. Check the upstream revision in `entry-manifest.json`. Apply the review archive in the template root. Its team-filled README retains the organiser's challenge and layout instructions and links to the project's documentation. Add the adapter's immutable public revision and accessible demo once published. Confirm which licences the team grants for its contributions. The organiser's Apache licence is copied for attribution in `docs/template-LICENSE.txt`. Its technical-report template credits its documentation under CC BY 4.0.

Install and test from the extracted `src/oblique/` using `RUN.md`. A qualifying final submission also needs the separate Sprintd and Kaggle actions listed in the organiser's instructions.
