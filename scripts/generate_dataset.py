
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from docx import Document
from docx.shared import Inches
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = PROJECT_ROOT / "data" / "document_manifest.json"

ROLES = {
    "public": [
        "intern",
        "employee",
        "hr",
        "engineer",
        "finance_manager",
        "executive",
    ],
    "internal": [
        "employee",
        "hr",
        "engineer",
        "finance_manager",
        "executive",
    ],
    "confidential": [
        "hr",
        "engineer",
        "finance_manager",
        "executive",
    ],
}

DEPARTMENT_ROLES = {
    "finance": "finance_manager",
    "hr": "hr",
    "engineering": "engineer",
    "legal": "executive",
}

FORMATS = ["md", "md", "md", "md", "md", "txt", "pdf", "docx"]


# Each record contains fictional, testable company information.
# The same catalog is used to generate every supported file format.
CATALOG: dict[str, list[dict[str, str]]] = {
    "finance": [
        {
            "slug": "quarterly-revenue",
            "title": "Quarterly Revenue Report",
            "sensitivity": "restricted",
            "subject": "Quarterly revenue",
            "fact": "The fictional company recorded Q3 revenue of INR 48.6 crore.",
            "owner": "Finance Reporting Team",
            "threshold": "Revenue variance above 5 percent requires executive review.",
            "process": "Revenue is consolidated from recognized subscription, service, and transaction income.",
            "exception": "Unrecognized revenue must not be included in the quarterly total.",
        },
        {
            "slug": "annual-budget",
            "title": "Annual Operating Budget",
            "sensitivity": "confidential",
            "subject": "Annual operating budget",
            "fact": "The approved annual operating budget is INR 120 crore.",
            "owner": "Financial Planning Team",
            "threshold": "Department budget variance above 8 percent requires approval.",
            "process": "Budget owners submit quarterly forecasts to Financial Planning.",
            "exception": "Unapproved capital expenditure is excluded from the approved budget.",
        },
        {
            "slug": "expense-policy",
            "title": "Employee Expense Policy",
            "sensitivity": "internal",
            "subject": "Expense reimbursement",
            "fact": "Employees must submit expense claims within 30 calendar days.",
            "owner": "Accounts Payable Team",
            "threshold": "Expenses above INR 25,000 require manager approval.",
            "process": "Claims must include an itemized receipt and business purpose.",
            "exception": "Missing receipts require a written exception approved by Finance.",
        },
        {
            "slug": "invoice-processing",
            "title": "Invoice Processing Procedure",
            "sensitivity": "internal",
            "subject": "Invoice processing",
            "fact": "Standard supplier invoices are targeted for processing within 7 business days.",
            "owner": "Accounts Payable Team",
            "threshold": "Invoices above INR 5 lakh require two authorized approvals.",
            "process": "Invoices are matched against purchase orders and delivery confirmation.",
            "exception": "Disputed invoices are placed on hold until the discrepancy is resolved.",
        },
        {
            "slug": "cash-flow",
            "title": "Cash Flow Monitoring",
            "sensitivity": "confidential",
            "subject": "Cash flow monitoring",
            "fact": "The minimum internal operating cash buffer is INR 15 crore.",
            "owner": "Treasury Team",
            "threshold": "A projected buffer below INR 15 crore triggers escalation.",
            "process": "Treasury reviews cash forecasts every Monday.",
            "exception": "Emergency transfers require executive authorization.",
        },
        {
            "slug": "vendor-payments",
            "title": "Vendor Payment Schedule",
            "sensitivity": "internal",
            "subject": "Vendor payment schedule",
            "fact": "Approved standard vendor payments are scheduled every Friday.",
            "owner": "Accounts Payable Team",
            "threshold": "Payment changes above INR 10 lakh require finance manager approval.",
            "process": "The payment run is checked against the approved vendor register.",
            "exception": "New vendor bank details must be independently verified.",
        },
        {
            "slug": "financial-controls",
            "title": "Financial Control Framework",
            "sensitivity": "restricted",
            "subject": "Financial controls",
            "fact": "Journal entries above INR 50 lakh require independent review.",
            "owner": "Financial Controller",
            "threshold": "Unreconciled balances older than 5 business days are escalated.",
            "process": "Monthly reconciliations are reviewed and signed by a separate approver.",
            "exception": "The person creating a journal entry cannot approve the same entry.",
        },
        {
            "slug": "tax-calendar",
            "title": "Tax Compliance Calendar",
            "sensitivity": "internal",
            "subject": "Tax compliance",
            "fact": "The monthly indirect tax data review is scheduled for the 5th business day.",
            "owner": "Tax Operations Team",
            "threshold": "Missing source records are escalated after 2 business days.",
            "process": "Tax records are reconciled with the monthly accounting ledger.",
            "exception": "Corrections after filing require a documented amendment review.",
        },
    ],
    "hr": [
        {
            "slug": "leave-policy",
            "title": "Employee Leave Policy",
            "sensitivity": "public",
            "subject": "Annual leave",
            "fact": "Eligible full-time employees receive 20 annual paid leave days.",
            "owner": "People Operations",
            "threshold": "Leave requests longer than 10 consecutive working days require HR review.",
            "process": "Employees submit leave requests through the HR portal.",
            "exception": "Emergency leave may be reported to the manager after the absence begins.",
        },
        {
            "slug": "onboarding",
            "title": "Employee Onboarding Procedure",
            "sensitivity": "internal",
            "subject": "Employee onboarding",
            "fact": "The standard onboarding checklist must be completed within 5 working days.",
            "owner": "People Operations",
            "threshold": "Missing identity documents are escalated on the second working day.",
            "process": "HR coordinates documentation, orientation, and department introductions.",
            "exception": "System access is not activated until required checks are complete.",
        },
        {
            "slug": "recruitment",
            "title": "Recruitment and Selection Policy",
            "sensitivity": "internal",
            "subject": "Recruitment",
            "fact": "A standard recruitment panel must contain at least 2 interviewers.",
            "owner": "Talent Acquisition",
            "threshold": "Open requisitions are reviewed every 14 calendar days.",
            "process": "Interview feedback is recorded before a final selection decision.",
            "exception": "Panel conflicts must be declared before interviews begin.",
        },
        {
            "slug": "training",
            "title": "Employee Training Framework",
            "sensitivity": "public",
            "subject": "Employee training",
            "fact": "Employees are allocated 24 hours of structured learning each year.",
            "owner": "Learning and Development",
            "threshold": "Mandatory training completion is reviewed quarterly.",
            "process": "Employees select approved courses with manager guidance.",
            "exception": "Role-specific mandatory training cannot be substituted with optional courses.",
        },
        {
            "slug": "payroll-controls",
            "title": "Payroll Control Procedure",
            "sensitivity": "confidential",
            "subject": "Payroll processing",
            "fact": "Monthly payroll inputs must be frozen 3 business days before salary processing.",
            "owner": "Payroll Operations",
            "threshold": "Payroll variances above 2 percent require investigation.",
            "process": "Payroll inputs are checked against approved employee changes.",
            "exception": "Late changes require documented approval from the payroll lead.",
        },
        {
            "slug": "attendance",
            "title": "Attendance Management Procedure",
            "sensitivity": "internal",
            "subject": "Attendance management",
            "fact": "Attendance discrepancies must be reported within 5 working days.",
            "owner": "People Operations",
            "threshold": "Three consecutive unexplained absences trigger HR follow-up.",
            "process": "Managers review attendance records at the end of each month.",
            "exception": "Approved leave must not be recorded as an unauthorized absence.",
        },
        {
            "slug": "workforce-planning",
            "title": "Workforce Planning Summary",
            "sensitivity": "confidential",
            "subject": "Workforce planning",
            "fact": "The fictional workforce planning target for the next cycle is 420 employees.",
            "owner": "HR Business Partners",
            "threshold": "Headcount changes above 10 positions require executive review.",
            "process": "Department managers submit quarterly staffing forecasts.",
            "exception": "Temporary contractors are tracked separately from employee headcount.",
        },
        {
            "slug": "employee-relations",
            "title": "Employee Relations Procedure",
            "sensitivity": "restricted",
            "subject": "Employee relations",
            "fact": "Formal employee grievance acknowledgements are targeted within 2 working days.",
            "owner": "Employee Relations Team",
            "threshold": "Unresolved formal grievances are reviewed every 10 working days.",
            "process": "Cases are assigned to an authorized HR representative.",
            "exception": "Case details are shared only with people authorized to investigate.",
        },
    ],
    "engineering": [
        {
            "slug": "deployment-policy",
            "title": "Production Deployment Policy",
            "sensitivity": "public",
            "subject": "Production deployment",
            "fact": "Every production deployment requires approval from one code owner.",
            "owner": "Platform Engineering",
            "threshold": "A failed deployment health check triggers rollback assessment.",
            "process": "Changes pass automated tests and staging verification before release.",
            "exception": "Emergency releases require a documented post-deployment review.",
        },
        {
            "slug": "api-standards",
            "title": "API Development Standards",
            "sensitivity": "internal",
            "subject": "API development",
            "fact": "New internal REST endpoints must use versioned URL paths.",
            "owner": "Backend Engineering",
            "threshold": "API requests must define an explicit timeout.",
            "process": "Endpoints require input validation, structured errors, and automated tests.",
            "exception": "Breaking changes require a migration plan and consumer notification.",
        },
        {
            "slug": "incident-response",
            "title": "Engineering Incident Response",
            "sensitivity": "confidential",
            "subject": "Incident response",
            "fact": "A critical production incident must be acknowledged within 15 minutes.",
            "owner": "Site Reliability Engineering",
            "threshold": "Critical incidents receive an initial status update every 30 minutes.",
            "process": "The incident commander coordinates investigation and recovery.",
            "exception": "Customer data must not be copied into public incident channels.",
        },
        {
            "slug": "code-review",
            "title": "Code Review Guidelines",
            "sensitivity": "public",
            "subject": "Code review",
            "fact": "A standard pull request requires at least one independent approval.",
            "owner": "Engineering Enablement",
            "threshold": "High-risk changes require two approvals.",
            "process": "Reviewers check correctness, security, readability, and test coverage.",
            "exception": "Authors cannot approve their own pull requests.",
        },
        {
            "slug": "database-backup",
            "title": "Database Backup and Recovery",
            "sensitivity": "confidential",
            "subject": "Database recovery",
            "fact": "Production databases receive a full backup every 24 hours.",
            "owner": "Database Reliability Team",
            "threshold": "Recovery tests are performed once every quarter.",
            "process": "Backup integrity is checked after each scheduled backup.",
            "exception": "Backup restoration is restricted to authorized operators.",
        },
        {
            "slug": "testing-standard",
            "title": "Software Testing Standard",
            "sensitivity": "internal",
            "subject": "Software testing",
            "fact": "New business logic must include automated unit tests.",
            "owner": "Quality Engineering",
            "threshold": "Pull requests must pass all required CI checks.",
            "process": "Teams combine unit, integration, and relevant regression tests.",
            "exception": "Skipped tests require a documented reason and reviewer approval.",
        },
        {
            "slug": "infrastructure-access",
            "title": "Infrastructure Access Procedure",
            "sensitivity": "restricted",
            "subject": "Infrastructure access",
            "fact": "Privileged infrastructure access is reviewed every 30 days.",
            "owner": "Cloud Platform Team",
            "threshold": "Unused privileged access is revoked after 7 days of inactivity.",
            "process": "Access requests require an owner, purpose, and expiry date.",
            "exception": "Shared administrator accounts are prohibited.",
        },
        {
            "slug": "service-monitoring",
            "title": "Service Monitoring Standard",
            "sensitivity": "internal",
            "subject": "Service monitoring",
            "fact": "Tier-one services must publish a health metric at least every 60 seconds.",
            "owner": "Site Reliability Engineering",
            "threshold": "Alert thresholds are reviewed monthly.",
            "process": "Dashboards track availability, latency, error rate, and saturation.",
            "exception": "Monitoring gaps must be recorded as operational risks.",
        },
    ],
    "legal": [
        {
            "slug": "contract-review",
            "title": "Contract Review Procedure",
            "sensitivity": "internal",
            "subject": "Contract review",
            "fact": "Standard contracts are targeted for initial legal review within 5 business days.",
            "owner": "Commercial Legal Team",
            "threshold": "Contracts above INR 1 crore require senior legal review.",
            "process": "Requests include the counterparty, business owner, and proposed terms.",
            "exception": "Unsigned drafts must not be represented as executed agreements.",
        },
        {
            "slug": "data-retention",
            "title": "Data Retention Policy",
            "sensitivity": "public",
            "subject": "Data retention",
            "fact": "Standard operational records are retained for 3 years unless a longer period applies.",
            "owner": "Legal Operations",
            "threshold": "Retention exceptions are reviewed annually.",
            "process": "Record owners classify information and apply the approved schedule.",
            "exception": "Legal holds suspend routine deletion.",
        },
        {
            "slug": "privacy-requests",
            "title": "Privacy Request Handling",
            "sensitivity": "confidential",
            "subject": "Privacy requests",
            "fact": "Privacy requests must be acknowledged within 3 business days.",
            "owner": "Privacy Office",
            "threshold": "Overdue requests are escalated to the privacy lead.",
            "process": "Requests are logged, verified, assigned, and tracked to closure.",
            "exception": "Identity verification must occur before personal data is disclosed.",
        },
        {
            "slug": "nda-policy",
            "title": "Non-Disclosure Agreement Policy",
            "sensitivity": "public",
            "subject": "Non-disclosure agreements",
            "fact": "External parties must sign an approved NDA before receiving confidential materials.",
            "owner": "Commercial Legal Team",
            "threshold": "Non-standard NDA clauses require legal approval.",
            "process": "The requesting team submits the counterparty and disclosure purpose.",
            "exception": "An email promise does not replace an executed NDA.",
        },
        {
            "slug": "litigation-register",
            "title": "Litigation Management Procedure",
            "sensitivity": "restricted",
            "subject": "Litigation management",
            "fact": "Active litigation matters are reviewed by legal leadership every 30 days.",
            "owner": "Disputes Team",
            "threshold": "Material case developments are escalated within one business day.",
            "process": "Matter owners maintain a current status and action register.",
            "exception": "Litigation strategy is shared only with authorized stakeholders.",
        },
        {
            "slug": "regulatory-compliance",
            "title": "Regulatory Compliance Calendar",
            "sensitivity": "internal",
            "subject": "Regulatory compliance",
            "fact": "The regulatory obligations register is reviewed once every quarter.",
            "owner": "Compliance Office",
            "threshold": "Potential missed deadlines are escalated immediately.",
            "process": "Obligation owners record deadlines and evidence of completion.",
            "exception": "A completed task without supporting evidence is not marked verified.",
        },
        {
            "slug": "legal-hold",
            "title": "Legal Hold Procedure",
            "sensitivity": "confidential",
            "subject": "Legal holds",
            "fact": "Employees receiving a legal hold notice must acknowledge it within 2 business days.",
            "owner": "Legal Operations",
            "threshold": "Non-acknowledgement is escalated to the employee's manager.",
            "process": "Relevant records are preserved until Legal releases the hold.",
            "exception": "Employees must not delete potentially relevant records.",
        },
        {
            "slug": "delegation-authority",
            "title": "Delegation of Authority Framework",
            "sensitivity": "restricted",
            "subject": "Delegation of authority",
            "fact": "Commercial commitments above INR 2 crore require executive authorization.",
            "owner": "Corporate Legal Team",
            "threshold": "Authority exceptions require written approval before commitment.",
            "process": "Approval evidence is retained with the executed agreement.",
            "exception": "A delegated approver cannot exceed their documented authority.",
        },
    ],
}


def make_access_roles(department: str, sensitivity: str) -> list[str]:
    if sensitivity == "public":
        return list(ROLES["public"])

    if sensitivity == "internal":
        department_role = DEPARTMENT_ROLES[department]
        roles = ["employee", department_role, "executive"]
        return list(dict.fromkeys(roles))

    if sensitivity == "confidential":
        department_role = DEPARTMENT_ROLES[department]
        roles = [department_role, "executive"]
        return list(dict.fromkeys(roles))

    if sensitivity == "restricted":
        if department == "finance":
            return ["finance_manager", "executive"]
        return ["executive"]

    raise ValueError(f"Unsupported sensitivity: {sensitivity}")


def build_sections(record: dict[str, str]) -> list[tuple[str, str]]:
    return [
        (
            "Overview",
            f"This document describes the {record['subject']} policy and operating guidance. "
            f"The responsible owner is {record['owner']}.",
        ),
        (
            "Key Information",
            record["fact"],
        ),
        (
            "Controls and Thresholds",
            record["threshold"],
        ),
        (
            "Procedure",
            record["process"],
        ),
        (
            "Exceptions",
            record["exception"],
        ),
        (
            "Governance",
            "The document owner reviews this guidance annually. "
            "Changes must be approved by the responsible department owner. "
            "This is fictional reference material created for RAG evaluation.",
        ),
    ]


def render_markdown(record: dict[str, str]) -> str:
    lines = [f"# {record['title']}", ""]

    for heading, content in build_sections(record):
        lines.extend([f"## {heading}", "", content, ""])

    return "\n".join(lines).strip() + "\n"


def render_text(record: dict[str, str]) -> str:
    sections = [record["title"], "=" * len(record["title"]), ""]

    for heading, content in build_sections(record):
        sections.extend([heading.upper(), content, ""])

    return "\n".join(sections).strip() + "\n"


def render_docx(record: dict[str, str], output_path: Path) -> None:
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)

    document.add_heading(record["title"], level=0)

    for heading, content in build_sections(record):
        document.add_heading(heading, level=1)
        document.add_paragraph(content)

    document.add_paragraph(
        "Fictional reference material created for RAG evaluation."
    )
    document.save(output_path)


def render_pdf(record: dict[str, str], output_path: Path) -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="DocumentTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=18,
        )
    )

    story: list[Any] = [
        Paragraph(escape(record["title"]), styles["DocumentTitle"]),
        Spacer(1, 0.15 * inch),
    ]

    for heading, content in build_sections(record):
        story.append(Paragraph(escape(heading), styles["Heading2"]))
        story.append(Paragraph(escape(content), styles["BodyText"]))
        story.append(Spacer(1, 0.12 * inch))

    story.append(
        Paragraph(
            "Fictional reference material created for RAG evaluation.",
            styles["Italic"],
        )
    )

    pdf = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    pdf.build(story)


def validate_catalog() -> None:
    expected_departments = {"finance", "hr", "engineering", "legal"}

    if set(CATALOG) != expected_departments:
        raise ValueError("Catalog must contain exactly four departments.")

    for department, records in CATALOG.items():
        if len(records) != 8:
            raise ValueError(
                f"{department} must contain exactly 8 documents."
            )

        for record in records:
            if record["sensitivity"] not in {
                "public",
                "internal",
                "confidential",
                "restricted",
            }:
                raise ValueError(
                    f"Invalid sensitivity in {record['slug']}."
                )

            roles = make_access_roles(
                department,
                record["sensitivity"],
            )

            if not roles:
                raise ValueError(
                    f"No allowed roles configured for {record['slug']}."
                )


def generate_dataset() -> list[dict[str, Any]]:
    validate_catalog()
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = []
    generated_count = 0

    for department, records in CATALOG.items():
        for index, record in enumerate(records):
            extension = FORMATS[index]
            file_name = f"{department}_{record['slug']}.{extension}"
            output_path = RAW_DATA_DIR / file_name

            roles = make_access_roles(
                department,
                record["sensitivity"],
            )

            if extension == "md":
                output_path.write_text(
                    render_markdown(record),
                    encoding="utf-8",
                )
            elif extension == "txt":
                output_path.write_text(
                    render_text(record),
                    encoding="utf-8",
                )
            elif extension == "pdf":
                render_pdf(record, output_path)
            elif extension == "docx":
                render_docx(record, output_path)
            else:
                raise ValueError(
                    f"Unsupported output format: {extension}"
                )

            manifest_entries.append(
                {
                    "doc_id": f"{department}_{record['slug']}",
                    "title": record["title"],
                    "department": department,
                    "file_name": file_name,
                    "sensitivity": record["sensitivity"],
                    "allowed_roles": roles,
                }
            )
            generated_count += 1

    manifest = {"documents": manifest_entries}

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=4, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return manifest_entries


def main() -> None:
    entries = generate_dataset()

    print("\nDataset generation completed.")
    print(f"Documents generated: {len(entries)}")
    print(f"Raw data directory: {RAW_DATA_DIR}")
    print(f"Manifest: {MANIFEST_PATH}")

    print("\nDocuments by department:")
    for department in sorted(CATALOG):
        count = sum(
            1 for entry in entries
            if entry["department"] == department
        )
        print(f"  {department}: {count}")

    print("\nDocuments by format:")
    for extension in ("md", "txt", "pdf", "docx"):
        count = sum(
            1 for entry in entries
            if Path(entry["file_name"]).suffix == f".{extension}"
        )
        print(f"  .{extension}: {count}")

    print("\nDocuments by sensitivity:")
    for sensitivity in (
        "public",
        "internal",
        "confidential",
        "restricted",
    ):
        count = sum(
            1 for entry in entries
            if entry["sensitivity"] == sensitivity
        )
        print(f"  {sensitivity}: {count}")


if __name__ == "__main__":
    main()
