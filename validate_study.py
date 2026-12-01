"""Prepare blind ratings and evaluate a permissioned resume study locally."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
import re

from pypdf.errors import PdfReadError
from sklearn.metrics import cohen_kappa_score

from benchmark import evaluate, load_encoder, report
from demo_data import Case
from ingestion import MAX_PDF_BYTES, read_pdf
from ranking import parse_requirements


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise ValueError(f'Invalid job or resume ID: {value!r}.')
    return value


def load_study(folder):
    jobs = json.loads((folder / 'jobs.json').read_text(encoding='utf-8-sig'))
    cases, resumes, job_ids, resume_splits, text_splits = [], {}, set(), {}, {}
    for row in jobs:
        job_id = identifier(row['job_id'])
        split = row['split']
        job = row['requirements']
        priorities = {priority for priority, _ in parse_requirements(job)}
        if job_id in job_ids or split not in {'development', 'test'}:
            raise ValueError(f'{job_id}: duplicate job ID or invalid split.')
        if not {'Required', 'Preferred'} <= priorities or 'Unspecified' in priorities:
            raise ValueError(f'{job_id}: label every requirement and include both priorities.')
        job_ids.add(job_id)
        ids = [identifier(item) for item in row['resume_ids']]
        if len(set(ids)) != len(ids) or len(ids) < 2:
            raise ValueError(f'{job_id}: a pool needs at least two unique resumes.')
        for resume_id in ids:
            if resume_splits.setdefault(resume_id, split) != split:
                raise ValueError(f'{job_id}: resume {resume_id} appears across splits.')
            if resume_id not in resumes:
                path = folder / 'resumes' / f'{resume_id}.pdf'
                if path.stat().st_size > MAX_PDF_BYTES:
                    raise ValueError(f'{resume_id} exceeds the PDF size limit.')
                resumes[resume_id] = read_pdf(resume_id, path.read_bytes())
            text = ' '.join(' '.join(resumes[resume_id].pages).lower().split())
            if text_splits.setdefault(text, split) != split:
                raise ValueError(f'{job_id}: identical extracted resume text appears across splits.')
        Random(job_id).shuffle(ids)
        cases.append(Case(job_id, split, job, tuple(resumes[item] for item in ids), ()))
    if {case.split for case in cases} != {'development', 'test'}:
        raise ValueError('Include separate development and test jobs.')
    return cases


def prepare(cases, output):
    with output.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['job_id', 'resume_id', 'grade'])
        for case in cases:
            writer.writerows((case.title, resume.name, '') for resume in case.resumes)


def read_ratings(path, expected, require_complete):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'job_id', 'resume_id', 'grade'} <= set(reader.fieldnames or ()):
            raise ValueError('Ratings need job_id, resume_id, and grade columns.')
        ratings, seen = {}, set()
        for row in reader:
            key = row['job_id'], row['resume_id']
            grade = (row['grade'] or '').strip()
            if key not in expected or key in seen:
                raise ValueError(f'Unexpected or duplicate rating for {key}.')
            seen.add(key)
            if grade:
                if grade not in {'0', '1', '2', '3'}:
                    raise ValueError(f'Use a grade from 0 to 3 for {key}.')
                ratings[key] = int(grade)
    if require_complete and ratings.keys() != expected:
        raise ValueError(f'{len(expected - ratings.keys())} required ratings are missing.')
    if not ratings:
        raise ValueError('No ratings were entered.')
    return ratings


def agreement(primary, secondary):
    keys = sorted(primary.keys() & secondary.keys())
    first = [primary[key] for key in keys]
    second = [secondary[key] for key in keys]
    exact = sum(a == b for a, b in zip(first, second)) / len(keys)
    kappa = ('undefined (one rating category)' if len(set(first + second)) == 1
             else f'{cohen_kappa_score(first, second, labels=[0, 1, 2, 3], weights="linear"):.3f}')
    print(f'Reviewer agreement on {len(keys)} pairs: {exact:.1%} exact, linear weighted kappa {kappa}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    subcommands = parser.add_subparsers(dest='command', required=True)
    subcommands.add_parser('prepare', help='Create a blank ratings.csv in the study folder.')
    run = subcommands.add_parser('evaluate', help='Evaluate complete ratings against the benchmark rankers.')
    run.add_argument('--primary', type=Path, required=True)
    run.add_argument('--secondary', type=Path)
    run.add_argument('--adjudicated', type=Path)
    run.add_argument('--semantic', action='store_true')
    run.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    try:
        cases = load_study(args.study)
        if args.command == 'prepare':
            prepare(cases, args.study / 'ratings.csv')
            print(f'Prepared blind ratings for {len(cases)} jobs.')
            return
        expected = {(case.title, resume.name) for case in cases for resume in case.resumes}
        primary = read_ratings(args.primary, expected, require_complete=True)
        if args.secondary:
            agreement(primary, read_ratings(args.secondary, expected, require_complete=False))
        grades = read_ratings(args.adjudicated, expected, require_complete=True) if args.adjudicated else primary
        cases = [Case(case.title, case.split, case.job, case.resumes,
                      tuple(grades[case.title, resume.name] for resume in case.resumes)) for case in cases]
        encoder = load_encoder(args.offline) if args.semantic else None
        rows, weight = evaluate(encoder, cases)
        report(rows, weight, args.study / 'results.csv')
    except (OSError, ValueError, KeyError, TypeError, PdfReadError) as error:
        parser.exit(2, f'Study error: {error}\n')


if __name__ == '__main__':
    main()
