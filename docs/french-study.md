# French résumé evaluation

This study uses version 3 of the Kaggle Resume Dataset as an additional local candidate pool. The source contains 66 PDFs and 34 JPGs. Initial inspection found one byte-identical duplicate, 57 unique PDFs with usable embedded text, and 42 files that required OCR to assess. The source documents and reviewer materials stay in the ignored `private-study/` directory. [Kaggle source](https://www.kaggle.com/datasets/amineipad/resumecv-dataset)

## Prepare review copies

Freeze the project-coordination and logistics requirements before seeing reviewer grades. The two jobs share one evaluation pool. The code uses a fixed hybrid weight when evaluating this pool, so it fits no settings to the reviewer labels. Keep the two jobs together when interpreting the results.

```powershell
python prepare_french_study.py private-study/kaggle-resumecv-v3 private-study/french-evaluation/job-profiles.json private-study/french-validation-ocr --ocr
```

Run without `--ocr` for the text-only pool. The OCR path requires Tesseract with `fra` and `eng` language data. Preparation creates page-numbered JSON text drafts, a separate private source inventory, a redaction checklist, and two independent rating sheets. The second reviewer receives a deterministic sample of 25 candidates per job. The filenames in the rating sheets are candidate IDs.

Check each draft against its source for OCR errors and identifying details. Remove residual names, contact details, and irrelevant personal information before marking `approved` as `yes` in `redaction-check.csv`. The export gives each reviewer their own rating sheet, role requirements, and page-numbered text copies. Keep the source inventory, model scores and the other reviewer's grades private. The loader validates the approval checklist before it exports or evaluates the approved copies.

```powershell
python validate_study.py private-study/french-validation-ocr pack --destination private-study/french-reviewer-packets
```

## Consignes pour l’annotation

Lisez les expériences et les réalisations décrites dans le CV. Une compétence formulée autrement peut satisfaire une exigence si le parcours fournit un exemple concret. Une compétence seulement citée dans un objectif professionnel ne démontre pas à elle seule une expérience. Notez le numéro de page et la justification des cas ambigus séparément.

| Note | Critère |
| --- | --- |
| 0 | Aucune expérience pertinente démontrée. |
| 1 | Expérience partiellement pertinente. Au moins une exigence obligatoire reste sans preuve. |
| 2 | Les deux exigences obligatoires sont démontrées. |
| 3 | Les deux exigences obligatoires et le critère souhaité sont démontrés. |

Chaque personne note les CV sans consulter les scores du modèle ni les évaluations de l’autre personne. Comparez les notes après les deux sessions. Conservez les fichiers originaux pour calculer l’accord même si vous créez ensuite une version arbitrée.

## Evaluate after the ratings are returned

```powershell
python validate_study.py private-study/french-validation-ocr evaluate --primary private-study/french-validation-ocr/primary.csv --secondary private-study/french-validation-ocr/secondary.csv --semantic --embedding-model Multilingual-MiniLM --fixed-hybrid-weight 0.25 --offline
```

Repeat with `--embedding-model MiniLM` and a separate `--output` path to compare with the original English baseline. The report includes candidate counts, Precision@5, Recall@5 and @10, nDCG@5 and @10, MRR, and linear weighted Cohen’s kappa with exact agreement and overlap counts. If the reviewers resolve differences, pass the complete resolved ratings with `--adjudicated` and retain the independent ratings for computing agreement. The multilingual baseline is the local Sentence Transformers model `paraphrase-multilingual-MiniLM-L12-v2`. [Model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)

For shortlist analysis on this study, run `study_diagnostics.py rerank --study <study-folder> --ratings <completed-ratings.csv> --embedder Multilingual-MiniLM --offline --shortlists 5 10 20 --output <private-output.csv>`. The cross-encoder is an English-trained baseline, so French results measure its behavior under a language shift.
