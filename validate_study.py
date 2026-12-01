"""Prepare blind ratings and evaluate a permissioned resume study locally."""

import argparse
import csv
import json
from pathlib import Path
from random import Random
import re
import shutil

from pypdf.errors import PdfReadError
from sklearn.metrics import cohen_kappa_score

from benchmark import evaluate, report
from demo_data import Case
from ingestion import MAX_PDF_BYTES, read_pdf
from models import EMBEDDERS, load_embeddings
from ranking import Resume, parse_requirements


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise ValueError(f'Invalid job or resume ID: {value!r}.')
    return value


def load_study(folder, allow_test_only=False):
    jobs = json.loads((folder / 'jobs.json').read_text(encoding='utf-8-sig'))
    cases, resumes, job_ids, resume_splits, text_splits = [], {}, set(), {}, {}
    drafts = folder / 'redaction-drafts'
    approved = set()
    if drafts.is_dir():
        with (folder / 'redaction-check.csv').open(encoding='utf-8-sig', newline='') as handle:
            approved = {row['resume_id'] for row in csv.DictReader(handle) if row['approved'].strip().lower() == 'yes'}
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
                if drafts.is_dir():
                    if resume_id not in approved:
                        raise ValueError(f'Redaction review is pending for {resume_id}.')
                    pages = json.loads((drafts / f'{resume_id}.json').read_text(encoding='utf-8-sig'))
                    if not isinstance(pages, list) or not all(isinstance(page, str) for page in pages) or not any(pages):
                        raise ValueError(f'{resume_id}: expected a nonempty list of text pages.')
                    resumes[resume_id] = Resume(resume_id, tuple(pages))
                else:
                    path = folder / 'resumes' / f'{resume_id}.pdf'
                    if path.stat().st_size > MAX_PDF_BYTES:
                        raise ValueError(f'{resume_id} exceeds the PDF size limit.')
                    resumes[resume_id] = read_pdf(resume_id, path.read_bytes())
            text = ' '.join(' '.join(resumes[resume_id].pages).lower().split())
            if text_splits.setdefault(text, split) != split:
                raise ValueError(f'{job_id}: identical extracted resume text appears across splits.')
        Random(job_id).shuffle(ids)
        cases.append(Case(job_id, split, job, tuple(resumes[item] for item in ids), ()))
    splits = {case.split for case in cases}
    if splits != {'development', 'test'} and not (allow_test_only and splits == {'test'}):
        raise ValueError('Include separate development and test jobs.')
    return cases


def prepare(cases, output):
    with output.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['job_id', 'resume_id', 'grade'])
        for case in cases:
            writer.writerows((case.title, resume.name, '') for resume in case.resumes)


def export_reviewer_packets(folder, destination, cases):
    resumes = {resume.name: resume for case in cases for resume in case.resumes}
    expected = {(case.title, resume.name) for case in cases for resume in case.resumes}
    assignments = {}
    for reviewer in ('primary', 'secondary'):
        path = folder / f'{reviewer}-blank.csv'
        with path.open(encoding='utf-8-sig', newline='') as handle:
            rows = list(csv.DictReader(handle))
        pairs = {(row['job_id'], row['resume_id']) for row in rows}
        if (len(pairs) != len(rows) or not pairs or not pairs <= expected
                or any(row['grade'].strip() for row in rows) or (reviewer == 'primary' and pairs != expected)):
            raise ValueError(f'The {reviewer} worksheet must contain valid ungraded assignments.')
        assignments[reviewer] = {candidate for _, candidate in pairs}
    destination.mkdir(parents=True, exist_ok=False)
    for reviewer, ids in assignments.items():
        output = destination / reviewer
        text_folder = output / 'resumes'
        text_folder.mkdir(parents=True)
        shutil.copyfile(folder / f'{reviewer}-blank.csv', output / 'ratings.csv')
        shutil.copyfile(folder / 'reviewer-job-profiles.json', output / 'job-profiles.json')
        for candidate in sorted(ids):
            pages = resumes[candidate].pages
            text = '\n\n'.join(f'--- Page {index} ---\n{page}' for index, page in enumerate(pages, 1))
            (text_folder / f'{candidate}.txt').write_text(text, encoding='utf-8')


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


def agreement(primary, secondary, output=None):
    keys = sorted(primary.keys() & secondary.keys())
    if not keys:
        raise ValueError('The reviewers have no common completed ratings.')
    groups = [('all_jobs', keys)] + [(job, [key for key in keys if key[0] == job])
                                    for job in sorted({key[0] for key in keys})]
    rows = []
    for label, pairs in groups:
        rows.append(agreement_row(label, pairs, primary, secondary))
    if output:
        with output.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def agreement_row(label, keys, primary, secondary):
    first = [primary[key] for key in keys]
    second = [secondary[key] for key in keys]
    exact = sum(a == b for a, b in zip(first, second)) / len(keys)
    kappa = (None if len(set(first + second)) == 1 else
             float(cohen_kappa_score(first, second, labels=[0, 1, 2, 3], weights='linear')))
    display = 'undefined (one rating category)' if kappa is None else f'{kappa:.3f}'
    print(f'{label}: {len(keys)} overlapping pairs, {exact:.1%} exact, linear weighted kappa {display}.')
    return {'job_id': label, 'overlapping_pairs': len(keys), 'exact_agreement': exact, 'linear_weighted_kappa': kappa}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    subcommands = parser.add_subparsers(dest='command', required=True)
    subcommands.add_parser('prepare', help='Create a blank ratings.csv in the study folder.')
    pack = subcommands.add_parser('pack', help='Export separate worksheets and approved text for each reviewer.')
    pack.add_argument('--destination', type=Path, required=True)
    run = subcommands.add_parser('evaluate', help='Evaluate complete ratings against the benchmark rankers.')
    run.add_argument('--primary', type=Path, required=True)
    run.add_argument('--secondary', type=Path)
    run.add_argument('--adjudicated', type=Path)
    run.add_argument('--semantic', action='store_true')
    run.add_argument('--embedding-model', choices=EMBEDDERS, default='MiniLM')
    run.add_argument('--fixed-hybrid-weight', type=float, help='Use a pre-registered weight and allow test-only studies.')
    run.add_argument('--output', type=Path, help='Defaults to results.csv in the local study folder.')
    run.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    try:
        fixed_weight = getattr(args, 'fixed_hybrid_weight', None)
        if fixed_weight is not None and not 0 <= fixed_weight <= 1:
            raise ValueError('Fixed hybrid weight must be between zero and one.')
        cases = load_study(args.study, allow_test_only=fixed_weight is not None or args.command == 'pack')
        if args.command == 'prepare':
            prepare(cases, args.study / 'ratings.csv')
            print(f'Prepared blind ratings for {len(cases)} jobs.')
            return
        if args.command == 'pack':
            export_reviewer_packets(args.study, args.destination, cases)
            print('Prepared separate blinded reviewer packets.')
            return
        expected = {(case.title, resume.name) for case in cases for resume in case.resumes}
        primary = read_ratings(args.primary, expected, require_complete=True)
        if args.secondary:
            agreement(primary, read_ratings(args.secondary, expected, require_complete=False),
                      args.study / 'reviewer-agreement.csv')
        grades = read_ratings(args.adjudicated, expected, require_complete=True) if args.adjudicated else primary
        cases = [Case(case.title, case.split, case.job, case.resumes,
                      tuple(grades[case.title, resume.name] for resume in case.resumes)) for case in cases]
        encoder = load_embeddings(args.embedding_model, args.offline, reuse_passages=True) if args.semantic else None
        rows, weight = evaluate(encoder, cases, fixed_weight)
        if fixed_weight is not None and encoder is not None:
            print(f'Pre-set hybrid BM25 weight: {fixed_weight:.2f}')
        report(rows, weight if fixed_weight is None else None, args.output or args.study / 'results.csv')
    except (OSError, ValueError, KeyError, TypeError, PdfReadError) as error:
        parser.exit(2, f'Study error: {error}\n')


if __name__ == '__main__':
    main()
