"""Prepare private rating sheets and text-redaction drafts from PDF and JPG resumes."""

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
from random import Random
import re
import unicodedata

from ingestion import DOCUMENT_SUFFIXES, read_document
from ranking import redact_contacts


CONTACT_LINE = re.compile(r'^\s*(?:(?:adresse(?: postale)?|nationalité|situation familiale|état civil|'
                          r'téléphone|tél\.?|tel\.?|portable|mobile|courriel|e-?mail)\s*(?::|(?=\+?\d))|'
                          r'(?:date de naissance|né[e]? le)\b)', re.IGNORECASE)
SOCIAL_LINK = re.compile(r'\b(?:https?://)?(?:www\.)?(?:linkedin\.com|facebook\.com|instagram\.com)/\S+',
                         re.IGNORECASE)
SHORT_PHONE = re.compile(r'(?<!\d)\+?\d{2,4}(?:[ .)\-]+\d{2,4}){2,5}(?!\d)')


def mask_source_name(text, candidate_name):
    def fold(value):
        return ''.join(char for char in unicodedata.normalize('NFKD', value.casefold())
                       if not unicodedata.combining(char))

    words = re.findall(r'[^\W\d_]+', fold(candidate_name))
    if len(words) < 2:
        return text
    forms = [r'[\W_]+'.join(map(re.escape, order)) for order in (words, words[::-1])]
    pattern = re.compile(r'(?<!\w)(?:' + '|'.join(forms) + r')(?!\w)')
    positions, parts = [], []
    for offset, char in enumerate(text):
        part = fold(char)
        parts.append(part)
        positions.extend([offset] * len(part))
    for match in reversed(list(pattern.finditer(''.join(parts)))):
        start, end = positions[match.start()], positions[match.end() - 1] + 1
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        text = text[:start] + '[NOM MASQUÉ]' + text[end:]
    return text


def redact_page(text, candidate_name):
    text = SOCIAL_LINK.sub('[LIEN MASQUÉ]', redact_contacts(text))
    text = SHORT_PHONE.sub(lambda match: '[TÉLÉPHONE MASQUÉ]' if len(re.sub(r'\D', '', match[0])) >= 9
                           else match[0], text)
    text = mask_source_name(text, candidate_name)
    return '\n'.join('[COORDONNÉES MASQUÉES]' if CONTACT_LINE.search(line) else line
                     for line in text.splitlines())


def write_rows(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)


def prepare(source, profiles, destination, ocr, overlap):
    destination.mkdir(parents=True, exist_ok=False)
    drafts = destination / 'redaction-drafts'
    drafts.mkdir()
    accepted, inventory, seen = [], [], set()
    paths = sorted((path for path in source.rglob('*') if path.is_file()
                    and path.suffix.lower() in DOCUMENT_SUFFIXES),
                   key=lambda path: (path.suffix.lower() != '.pdf', path.as_posix().casefold()))
    for index, path in enumerate(paths, 1):
        candidate = f'R{index:03}'
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).digest()
        if digest in seen:
            state = 'exact_duplicate'
        else:
            seen.add(digest)
            try:
                resume = read_document(candidate + path.suffix, raw, ocr=ocr, ocr_language='fra+eng')
                pages = [redact_page(page, re.sub(r'^cv[ _-]*', '', path.stem, flags=re.IGNORECASE))
                         for page in resume.pages]
            except Exception as error:
                state = type(error).__name__ if ocr or path.suffix.lower() == '.pdf' else 'ocr_required'
            else:
                if sum(character.isalpha() for character in ''.join(pages)) >= 100:
                    (drafts / f'{candidate}.json').write_text(json.dumps(pages, ensure_ascii=False, indent=2),
                                                             encoding='utf-8')
                    accepted.append(candidate)
                    state = 'needs_redaction_review'
                else:
                    state = 'insufficient_text'
        inventory.append((candidate, path.relative_to(source).as_posix(), path.suffix.lower(), state))
        if index % 20 == 0:
            print(f'Inspected {index}/{len(paths)} files.', flush=True)
    write_rows(destination / 'source-inventory.private.csv', ['resume_id', 'source_path', 'format', 'status'], inventory)
    write_rows(destination / 'redaction-check.csv', ['resume_id', 'approved'], ((key, '') for key in accepted))
    jobs = [{'job_id': profile['job_id'], 'split': 'test', 'resume_ids': accepted,
             'requirements': '\n'.join(f'{priority}: {requirement}'
                                       for priority, key in [('Required', 'required'), ('Preferred', 'preferred')]
                                       for requirement in profile[key])} for profile in profiles]
    (destination / 'jobs.json').write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding='utf-8')
    public_profiles = [{key: value for key, value in profile.items() if key != 'split'} for profile in profiles]
    (destination / 'reviewer-job-profiles.json').write_text(json.dumps(public_profiles, ensure_ascii=False, indent=2),
                                                          encoding='utf-8')
    primary = [(job['job_id'], candidate, '') for job in jobs for candidate in accepted]
    secondary = []
    for job in jobs:
        overlap_ids = Random('secondary-' + job['job_id']).sample(accepted, min(overlap, len(accepted)))
        secondary.extend((job['job_id'], candidate, '') for candidate in sorted(overlap_ids))
    fields = ['job_id', 'resume_id', 'grade']
    write_rows(destination / 'primary-blank.csv', fields, primary)
    write_rows(destination / 'secondary-blank.csv', fields, secondary)
    print(f'{len(accepted)} review drafts from {len(paths)} files, {len(primary)} primary and {len(secondary)} overlapping ratings.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('profiles', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--ocr', action='store_true', help='Requires Tesseract with fra and eng trained data.')
    parser.add_argument('--overlap', type=int, default=25, help='Pairs per role assigned to both reviewers.')
    args = parser.parse_args()
    if args.overlap < 1:
        parser.error('--overlap must be positive')
    if not args.source.is_dir():
        parser.error('Source folder does not exist.')
    if args.ocr:
        import shutil

        import pytesseract

        if not shutil.which('tesseract') or not {'fra', 'eng'} <= set(pytesseract.get_languages()):
            parser.error('Tesseract with French and English language data is required for OCR.')
    profiles = json.loads(args.profiles.read_text(encoding='utf-8-sig'))
    logging.getLogger('pypdf').setLevel(logging.ERROR)
    prepare(args.source, profiles, args.destination, args.ocr, args.overlap)


if __name__ == '__main__':
    main()
