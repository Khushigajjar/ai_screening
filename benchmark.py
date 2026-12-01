"""Compare ranking methods on the same synthetic candidate pools."""

import argparse
import csv
from math import log2
from pathlib import Path
from statistics import mean

from demo_data import CASES
from ranking import (LEXICAL_METHODS, MODEL_NAME, MODEL_REVISION, hybrid_scores, ranked_indices,
                     score_resumes)


def metrics(grades, scores, k=5):
    ranked = [grades[index] for index in ranked_indices(scores)[:k]]
    ideal = sorted(grades, reverse=True)[:k]

    def gain(values):
        return sum((2 ** grade - 1) / log2(rank + 2) for rank, grade in enumerate(values))

    ideal_gain = gain(ideal)
    relevant = sum(grade >= 2 for grade in grades)
    return (gain(ranked) / ideal_gain if ideal_gain else 0.0,
            sum(grade >= 2 for grade in ranked) / relevant if relevant else 0.0)


def ranking_metrics(grades, scores):
    order = ranked_indices(scores)
    hits = [grades[index] >= 2 for index in order]
    ndcg5, recall5 = metrics(grades, scores)
    ndcg10, recall10 = metrics(grades, scores, k=10)
    return {'candidates': len(grades), 'relevant_candidates': sum(hits),
            'partial_candidates': sum(grade == 1 for grade in grades),
            'ndcg@5': ndcg5, 'recall@5': recall5, 'precision@5': sum(hits[:5]) / 5,
            'ndcg@10': ndcg10, 'recall@10': recall10,
            'mrr': next((1 / rank for rank, match in enumerate(hits, 1) if match), 0.0)}


def evaluate(encoder=None, cases=CASES, fixed_weight=None):
    methods = LEXICAL_METHODS + (('Sentence embeddings',) if encoder is not None else ())
    runs = [(case, score_resumes(case.job, case.resumes, methods, encoder)) for case in cases]
    weight = fixed_weight if encoder is not None else None
    if encoder is not None and weight is None:
        development = [(case, scores) for case, scores in runs if case.split == 'development']
        weight = max((0.5, 0.25, 0.75), key=lambda value: mean(
            metrics(case.grades, hybrid_scores(scores['BM25'], scores['Sentence embeddings'], value))[0]
            for case, scores in development))

    rows = []
    for case, scores in runs:
        if weight is not None:
            scores['Hybrid'] = hybrid_scores(scores['BM25'], scores['Sentence embeddings'], weight)
        for method, values in scores.items():
            shortlist = ranked_indices(values)[:5]
            rows.append({'split': case.split, 'job': case.title, 'method': method,
                         **ranking_metrics(case.grades, values),
                         'top5_candidates': ' | '.join(case.resumes[i].name for i in shortlist),
                         'top5_grades': ' | '.join(str(case.grades[i]) for i in shortlist)})
    return rows, weight


def load_encoder(offline):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, revision=MODEL_REVISION, local_files_only=offline)


def report(rows, weight, output):
    if weight is not None:
        print(f'Hybrid BM25 weight selected on development jobs: {weight:.2f}')
    columns = ('ndcg@5', 'recall@5', 'precision@5', 'ndcg@10', 'recall@10', 'mrr')
    print(f'{"Method":<30}' + ''.join(f'{key:>13}' for key in columns))
    for method in dict.fromkeys(row['method'] for row in rows):
        results = [row for row in rows if row['split'] == 'test' and row['method'] == method]
        print(f'{method:<30}' + ''.join(f'{mean(row[key] for row in results):13.3f}' for key in columns))
    if output:
        with output.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic', action='store_true', help='Include MiniLM and the tuned hybrid.')
    parser.add_argument('--offline', action='store_true', help='Load only a locally cached MiniLM model.')
    parser.add_argument('--output', type=Path, help='Write per-job metrics to a CSV file.')
    args = parser.parse_args()
    encoder = load_encoder(args.offline) if args.semantic else None
    rows, weight = evaluate(encoder)
    report(rows, weight, args.output)


if __name__ == '__main__':
    main()
