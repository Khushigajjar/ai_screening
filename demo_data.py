"""Synthetic, role-disjoint cases with authored relevance judgments."""

from dataclasses import dataclass
from random import Random

from ranking import Resume


@dataclass(frozen=True)
class Case:
    title: str
    split: str
    job: str
    resumes: tuple[Resume, ...]
    grades: tuple[int, ...]


DEVELOPMENT_DISTRACTORS = (
    'Restored chipped glaze and catalogued ceramics for a museum exhibition.',
    'Maintained irrigation schedules and supervised seasonal pruning in a vineyard.',
    'Rehearsed chamber music and coordinated sheet music for concerts.',
    'Inspected bakery ovens, mixed dough, and managed daily pastry production.',
    'Repaired bicycle drivetrains and checked wheel alignment for customers.',
    'Led wildlife walking tours and monitored nesting sites for protected birds.',
)
TEST_DISTRACTORS = (
    'Fitted prescription lenses to spectacle frames and adjusted nose pads.',
    'Managed a greenhouse nursery and propagated native flowering plants.',
    'Maintained acoustic pianos and replaced worn felt on hammers.',
    'Roasted coffee beans and evaluated the flavor of trial batches.',
    'Restored stained glass panels for historic buildings.',
    'Groomed dogs and maintained a daily boarding schedule.',
)


def case(title, split, requirements, direct, paraphrase, partial):
    job = '\n'.join(f'{priority}: {text}' for priority, text in zip(
        ('Required', 'Required', 'Preferred'), requirements))
    interest = 'Seeking introductory training in ' + ', '.join(requirements) + '. No practical experience in these areas.'
    distractors = DEVELOPMENT_DISTRACTORS if split == 'development' else TEST_DISTRACTORS
    entries = [(1, partial), (3, paraphrase), (0, interest), (2, direct),
               *((0, text) for text in distractors)]
    Random(title).shuffle(entries)
    resumes = tuple(Resume(f'Candidate {index:02}', (text,))
                    for index, (_, text) in enumerate(entries, start=1))
    return Case(title, split, job, resumes, tuple(grade for grade, _ in entries))


CASES = (
    case('Data Analyst', 'development', ('write SQL queries', 'build reporting dashboards', 'present insights to stakeholders'),
         'Write SQL queries and build reporting dashboards for the sales team.',
         'Used relational database joins to investigate sales trends. Developed interactive KPI visualizations. Briefed business leaders on the findings.',
         'Wrote SQL queries for weekly data exports.'),
    case('Frontend Developer', 'development', ('build React components', 'implement accessible web interfaces', 'write browser tests'),
         'Build React components and implement accessible web interfaces as part of a product team.',
         'Created reusable React widgets. Added keyboard navigation and screen reader support. Automated end-to-end checks in Playwright.',
         'Maintained a React component library.'),
    case('QA Engineer', 'development', ('automate regression tests', 'track software defects', 'test REST APIs'),
         'Automate regression tests and track software defects across releases.',
         'Built automated checks for previously fixed bugs. Filed and triaged reproducible issues. Validated JSON endpoints with Postman.',
         'Logged defects found during exploratory sessions.'),
    case('Accounts Assistant', 'development', ('reconcile bank statements', 'process supplier invoices', 'assist month-end closing'),
         'Reconcile bank statements and process supplier invoices for two branches.',
         'Matched cash ledger entries against account activity. Approved vendor bills for payment. Prepared accruals at the end of each reporting period.',
         'Entered supplier invoices into an accounting system.'),
    case('UX Researcher', 'test', ('conduct user interviews', 'synthesize qualitative findings', 'plan usability studies'),
         'Conduct user interviews and synthesize qualitative findings for a mobile product.',
         'Moderated one-on-one discovery sessions. Grouped observations using affinity mapping. Designed task-based sessions to evaluate a prototype.',
         'Transcribed several user interviews for the product team.'),
    case('Cloud Operations Engineer', 'test', ('maintain Kubernetes deployments', 'respond to production incidents', 'automate infrastructure provisioning'),
         'Maintain Kubernetes deployments and respond to production incidents during on-call shifts.',
         'Operated container workloads on managed clusters. Restored live services during outages. Defined repeatable cloud environments using Terraform.',
         'Reviewed Kubernetes manifests in a development environment.'),
    case('Technical Writer', 'test', ('write API documentation', 'verify code examples', 'maintain a documentation style guide'),
         'Write API documentation and verify code examples before release.',
         'Authored endpoint reference material. Executed sample snippets against a sandbox. Updated editorial conventions for product manuals.',
         'Proofread a developer documentation site.'),
    case('Financial Analyst', 'test', ('build financial forecasts', 'analyze budget variances', 'prepare management reports'),
         'Build financial forecasts and analyze budget variances for the marketing division.',
         'Modeled projected revenues and costs. Investigated differences between planned and actual spending. Prepared performance packs for leadership.',
         'Assisted with a monthly budget variance spreadsheet.'),
    case('Security Analyst', 'test', ('triage security alerts', 'investigate suspicious activity', 'document incident findings'),
         'Triage security alerts and investigate suspicious activity on corporate endpoints.',
         'Prioritized SIEM notifications. Correlated unusual access events across log sources. Wrote post-incident summaries with supporting evidence.',
         'Reviewed security alerts during a supervised placement.'),
    case('Accessibility Specialist', 'test', ('audit digital accessibility', 'test with assistive technologies', 'write remediation guidance'),
         'Audit digital accessibility and test with assistive technologies across client sites.',
         'Evaluated web pages against WCAG. Checked journeys using NVDA and voice input. Wrote prioritized fixes for product teams.',
         'Ran automated accessibility scans on landing pages.'),
    case('Payroll Specialist', 'test', ('process employee payroll', 'verify payroll deductions', 'reconcile payroll accounts'),
         'Process employee payroll and verify payroll deductions for hourly staff.',
         'Ran pay cycles for employees. Checked tax and benefit withholdings. Balanced wage ledger totals against disbursements.',
         'Checked payroll deductions under supervision.'),
    case('Database Administrator', 'test', ('monitor database performance', 'manage database backups', 'test disaster recovery'),
         'Monitor database performance and manage database backups for internal applications.',
         'Diagnosed slow queries using execution plans. Scheduled database snapshots and retention. Practiced restoring services during outage drills.',
         'Checked whether nightly database backups completed.'),
)
