"""Final ranking evaluation on the repository's full PDF corpus."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from benchmark import evaluate, load_encoder, report
from demo_data import Case
from ingestion import read_upload
from ranking import Resume


ROOT = Path(__file__).resolve().parent
FINAL_LEXICAL_WEIGHT = 0.25
CORPUS_FINGERPRINT = '329f1c34604ac8b245d27ea5333d26f67cf08bf6923b79ea0d983adc8b2cdf95'
# Grades are single-reviewer judgments based on demonstrated work. Unlisted pairs are grade 0.
# Candidate IDs follow the case-insensitive filename order of the bundled PDFs.
ROLES = (
    ('Data Analyst', ('build Tableau dashboards', 'analyze datasets', 'automate reporting with SQL'),
     {7: 1, 12: 1, 14: 2, 15: 1, 16: 3}),
    ('Python Backend Developer', ('develop backend services in Python', 'build REST APIs', 'deploy to AWS'),
     {4: 1, 5: 1, 6: 1, 12: 1, 17: 1, 19: 3}),
    ('Financial Analyst', ('build financial forecasts', 'conduct variance analysis', 'prepare reports for leadership'),
     {1: 1, 7: 3, 9: 1}),
    ('Graphic Designer', ('design marketing campaign materials', 'develop visual brand identity', 'design for print and digital channels'),
     {2: 3, 11: 1, 20: 1}),
    ('UX Designer', ('conduct user interviews and usability tests', 'create interactive prototypes', 'design mobile interfaces'),
     {2: 1, 20: 3}),
    ('DevOps Engineer', ('automate infrastructure provisioning', 'monitor production systems', 'manage cloud migrations'),
     {4: 1, 6: 1, 10: 3, 12: 1, 13: 1, 17: 1, 19: 1}),
    ('Network Security Analyst', ('conduct vulnerability assessments', 'monitor security events', 'configure firewall or intrusion detection controls'),
     {10: 3, 13: 2}),
    ('Machine Learning Developer', ('build predictive models', 'prepare or engineer training features', 'evaluate model performance'),
     {12: 3, 14: 1, 15: 2, 16: 1}),
)


def bundled_corpus_available():
    return (ROOT / 'Resumes.zip').is_file() and any((ROOT / 'Resumes').glob('*.pdf'))


def load_corpus():
    loose = sorted((ROOT / 'Resumes').glob('*.pdf'), key=lambda path: path.name.lower())
    files = {path.name: path.read_bytes() for path in loose}
    data = (ROOT / 'Resumes.zip').read_bytes()
    with ZipFile(ROOT / 'Resumes.zip') as archive:
        entries = [item for item in archive.infolist() if item.filename.lower().endswith('.pdf')]
        paired = [(Path(item.filename.replace('\\', '/')).name, archive.read(item)) for item in entries]
    digests = {name: sha256(value).digest() for name, value in files.items()}
    zip_digests = {name: sha256(value).digest() for name, value in paired}
    if len(files) != 20 or len(paired) != 20 or len(set(digests.values())) != 20 or zip_digests != digests:
        raise ValueError('The ZIP and loose PDF corpus must contain the same 20 unique documents.')
    fingerprint = sha256(b''.join(name.encode('utf-8') + b'\0' + digest for name, digest in digests.items()))
    if fingerprint.hexdigest() != CORPUS_FINGERPRINT:
        raise ValueError('The bundled PDFs have changed. The reference grades apply to the original corpus.')
    resumes, errors = read_upload('Resumes.zip', data)
    if errors or len(resumes) != len(files):
        raise ValueError(f'ZIP parsing returned {len(resumes)} resumes and {len(errors)} errors.')
    pages = {Path(resume.name).name: resume.pages for resume in resumes}
    for name, content in files.items():
        single, single_errors = read_upload(name, content)
        if single_errors or not single or single[0].pages != pages[name]:
            raise ValueError('Single-PDF and ZIP text extraction disagree.')
    return tuple(Resume(f'R{index:02}', pages[path.name]) for index, path in enumerate(loose, 1))


def final_cases():
    resumes = load_corpus()
    return tuple(Case(title, 'test', '\n'.join(f'{priority}: {requirement}' for priority, requirement
                                              in zip(('Required', 'Required', 'Preferred'), requirements)),
                      resumes, tuple(grades.get(index, 0) for index in range(1, len(resumes) + 1)))
                 for title, requirements, grades in ROLES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semantic', action='store_true')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'docs' / 'final-results.csv')
    args = parser.parse_args()
    cases = final_cases()
    encoder = load_encoder(args.offline) if args.semantic else None
    rows, _ = evaluate(encoder, cases, fixed_weight=FINAL_LEXICAL_WEIGHT)
    print(f'{len(cases[0].resumes)} unique PDFs matched across single and ZIP ingestion; {len(cases)} roles evaluated.')
    report(rows, None, args.output)


if __name__ == '__main__':
    main()
