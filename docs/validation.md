# Independent validation protocol

## Assemble the study

Use full, permissioned, de-identified PDFs. Replace names and contact details in the documents themselves and use opaque filenames. Keep job and candidate identifiers stable. Write the job requirements before reviewing the rankers. Aim for 10–20 candidates per job, including plausible near matches. Include multiple jobs in each split. Reserve the test jobs and candidates before choosing model settings. Keep alternate versions of the same person's resume in one split.

Create an ignored `private-study/` directory with a `resumes/` subdirectory, PDFs named by ID, and a `jobs.json` manifest. The example shows the format with two separate candidate pools. Use larger pools for the actual study.

```json
[
  {
    "job_id": "J001",
    "split": "development",
    "requirements": "Required: build SQL reports\nRequired: present findings to stakeholders\nPreferred: maintain dashboards",
    "resume_ids": ["R001", "R002"]
  },
  {
    "job_id": "J002",
    "split": "test",
    "requirements": "Required: conduct usability interviews\nPreferred: organize findings with affinity maps",
    "resume_ids": ["R003", "R004"]
  }
]
```

```powershell
python validate_study.py private-study prepare
```

The command checks that each PDF contains readable text and rejects shared IDs or identical extracted resume text across splits. Review the split manually for near duplicates and related job descriptions. It creates a blank `ratings.csv` containing only job IDs, resume IDs and an empty grade. Give reviewers the PDFs and the job requirements without split labels, model scores or rank order. Keep the two rating files independent until both reviewers finish.

## Rate each pair

| Grade | Resume evidence |
| --- | --- |
| 0 | No demonstrated experience relevant to the listed requirements |
| 1 | Some relevant evidence, with at least one required qualification unsupported |
| 2 | Evidence for every required qualification |
| 3 | Evidence for every required and preferred qualification |

Use evidence in the document. Count equivalent work described with different words. Treat keyword mentions without demonstrated use, negation, and interest in training according to the surrounding context. Keep notes on ambiguous grades and supporting pages in a separate local file. The primary reviewer covers every pair. Ask the second reviewer to rate an independently selected subset spanning both splits and several jobs. Create an adjudicated copy after both reviewers finish if disagreements need resolution, and retain the original ratings for agreement calculations.

## Evaluate and inspect errors

With both rating files in `private-study/`, run the evaluation. Add `--adjudicated private-study/adjudicated.csv` if you have a complete resolved set. To run only the three lexical baselines, omit `--semantic`. Add `--offline` to use an already cached MiniLM model.

```powershell
python validate_study.py private-study evaluate --primary private-study/primary.csv --secondary private-study/secondary.csv --semantic
```

Record the number of doubly rated pairs, exact agreement and linear weighted Cohen’s kappa in `reviewer-agreement.csv`. The benchmark selects the hybrid weight using development grades and reports mean Precision@5, Recall@5 and @10, nDCG@5 and @10, and MRR on test jobs. The local `results.csv` contains per-job metrics, relevance counts, and top-five IDs and grades. Record jobs without any grade-2 or grade-3 resumes as a limitation, since their recall is reported as zero. [French study workflow](french-study.md)

Inspect test jobs where rankers disagree. For high-ranked grade-0 or grade-1 resumes and missed grade-2 or grade-3 resumes, record the rank, grade, failure reason, and whether the extracted text accurately represents the PDF. In the Streamlit app, audit a sample of displayed quotes. Check the source page, whether the quote supports the requirement in context, and whether “No evidence found” overlooks supporting text. Report audit counts and illustrative de-identified examples alongside the ranking metrics.
