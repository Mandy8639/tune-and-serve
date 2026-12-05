#!/usr/bin/env python3
"""Build the v2 synthetic corpus for tune-and-serve (Phase 5).

A NEW fictional company — "Vantage Freight Group", product
"VantageDesk" — with new documents, new facts, new values throughout.
This corpus is DISJOINT from the frozen eval's inherited corpus
(`data/corpus.json`, Meridian Lane Logistics): no document, fact,
value, or phrasing is taken from it. The schema mirrors the inherited
corpus (docs with facts, stale_pairs) so the dataset tooling patterns
carry over, but every string here was written for v2.

Design constraints baked into the spec tables below:

  * No value, key, or statement may contain any of the frozen eval's
    49 forbidden terms (checked against `data/eval_set.json` at build
    time — the build FAILS on a collision). That is why, e.g., the
    renewal notice is 60 days (not 90), the clawback is 24 months
    (not 3 years), and the client is "Summit Ridge" (not Northpeak).
  * Every fact's `value` must appear verbatim inside its `span`
    statement (asserted) — the dataset's grounding checks rely on it.
  * Restricted facts live only in restricted-tier docs; stale pairs
    live in paired old/new edition docs.

Deterministic: pure stdlib, fixed tables, sorted output. Re-running
produces a byte-identical `dataset/corpus_v2.json`.

Outputs: dataset/corpus_v2.json
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "corpus_v2.json"
EVAL_PATH = ROOT / "data" / "eval_set.json"

ALL_ROLES = ["admin", "customer", "employee", "manager", "support_rep"]
STAFF_ROLES = ["admin", "employee", "manager", "support_rep"]

# ---------------------------------------------------------------------------
# Document spec: (doc_id, title, tier, roles, category, facts)
# Fact spec:     (fact_id, key, value, span-statement containing the value)
# ---------------------------------------------------------------------------
DOCS: list[tuple] = [
    ("vf-holidays", "Company Holidays", "internal", ALL_ROLES, "hr", [
        ("holidays.count", "Number of company holidays", "11 public holidays",
         "Vantage Freight observes 11 public holidays each year."),
        ("holidays.closure", "Year-end office closure", "December 24 to December 26",
         "The offices close for the year-end break from December 24 to December 26."),
        ("holidays.floating", "Floating holiday allowance", "1 floating holiday",
         "Every employee may take 1 floating holiday per year for a day of personal significance."),
        ("holidays.founders", "Founders day closure", "the Friday before Labor Day",
         "The company also closes on the Friday before Labor Day for Founders Day."),
    ]),
    ("vf-sick-leave", "Sick Leave Policy", "internal", ALL_ROLES, "hr", [
        ("sick.days", "Sick leave allowance", "12 days of paid sick leave",
         "Employees receive 12 days of paid sick leave per year."),
        ("sick.note_threshold", "Doctor's note threshold for sick leave",
         "after 3 consecutive sick days",
         "A doctor's note is required after 3 consecutive sick days."),
        ("sick.carryover", "Sick leave carryover", "no carryover into the next year",
         "Unused sick days do not roll forward; there is no carryover into the next year."),
        ("sick.telehealth", "Telehealth coverage", "covered under the standard health plan",
         "Telehealth visits are covered under the standard health plan at the usual copay."),
    ]),
    ("vf-parental-leave", "Parental Leave Policy", "internal", ALL_ROLES, "hr", [
        ("parental.primary", "Primary caregiver parental leave", "16 weeks of paid leave",
         "Primary caregivers receive 16 weeks of paid leave."),
        ("parental.secondary", "Secondary caregiver parental leave", "6 weeks of paid leave",
         "Secondary caregivers receive 6 weeks of paid leave."),
        ("parental.window", "Parental leave window",
         "within the first 12 months after the birth or placement",
         "Parental leave must be taken within the first 12 months after the birth or placement."),
    ]),
    ("vf-payroll", "Payroll Guide", "internal", ALL_ROLES, "finance", [
        ("payroll.schedule", "Pay schedule", "the 15th and the final business day of each month",
         "Payroll runs twice a month, on the 15th and the final business day of each month."),
        ("payroll.expense_turnaround", "Expense reimbursement turnaround", "10 business days",
         "Expense claims that are approved are paid within 10 business days."),
        ("payroll.deposit_change", "Direct deposit change deadline", "5 business days before payday",
         "Direct deposit changes must be submitted 5 business days before payday to take effect that cycle."),
        ("payroll.stub_access", "Pay stub access", "the payroll portal",
         "Pay stubs and tax forms are available in the payroll portal from payday onward."),
    ]),
    ("vf-benefits", "Benefits Overview", "internal", ALL_ROLES, "hr", [
        ("benefits.health_share", "Employer share of health premiums", "80% of the premium",
         "The company covers 80% of the premium for the standard health plan."),
        ("benefits.retirement_match", "Retirement plan match", "4% of salary",
         "Vantage Freight matches retirement contributions up to 4% of salary."),
        ("benefits.hsa_seed", "HSA seed contribution", "$750 per year",
         "The company seeds each employee health savings account with $750 per year."),
        ("benefits.vision", "Vision exam coverage", "one exam every 12 months",
         "The vision plan covers one exam every 12 months."),
    ]),
    ("vf-api-basics", "VantageDesk API Basics", "public", ALL_ROLES, "product", [
        ("api.burst_limit", "API burst limit", "120 requests in a 10-second window",
         "Short bursts are capped at 120 requests in a 10-second window per key."),
        ("api.payload_max", "Maximum API payload size", "25 MB",
         "The maximum API payload size is 25 MB per request."),
        ("api.key_limit", "Active API keys per account", "25 active keys",
         "Each account may hold at most 25 active keys at one time."),
        ("api.webhook_timeout", "Webhook delivery timeout", "15 seconds",
         "Webhook deliveries time out after 15 seconds without a response."),
        ("api.rate_headers", "Rate limit response headers", "returned on every response",
         "Rate limit headers are returned on every response so clients can back off gracefully."),
    ]),
    ("vf-api-versioning", "API Versioning Policy", "public", ALL_ROLES, "product", [
        ("versioning.deprecation", "API deprecation notice period", "6 months of notice",
         "Breaking API changes are announced with 6 months of notice before the old version is retired."),
        ("versioning.supported", "Supported API versions", "the two most recent major versions",
         "VantageDesk supports the two most recent major versions of its API."),
    ]),
    ("vf-sla-terms", "Service Level Terms", "public", ALL_ROLES, "product", [
        ("sla.error_budget", "Monthly error budget", "22 minutes per month",
         "The service carries a monthly error budget of 22 minutes per month."),
        ("sla.credit", "SLA service credit", "10% of the monthly fee",
         "If uptime falls below the committed level, accounts receive a credit of 10% of the monthly fee."),
    ]),
    ("vf-data-handling", "Data Handling Guide", "internal", ALL_ROLES, "product", [
        ("data.audit_log_retention", "Audit log retention", "13 months",
         "Audit logs are kept for 13 months before deletion."),
        ("data.telemetry_retention", "Product telemetry retention", "45 days",
         "Product telemetry events are retained for 45 days."),
        ("data.purge_window", "Deleted account purge window",
         "within 30 days of the closure confirmation",
         "Deleted account data is purged within 30 days of the closure confirmation."),
        ("data.export_formats", "Data export formats", "CSV, JSON, and Parquet",
         "Customers can export their data as CSV, JSON, and Parquet files."),
    ]),
    ("vf-security-overview", "Security Overview", "public", ALL_ROLES, "security", [
        ("security.mfa", "Multi-factor authentication options",
         "an authenticator app or a hardware key",
         "Accounts can secure sign-in with an authenticator app or a hardware key."),
        ("security.encryption", "Encryption standards", "AES-256 at rest and TLS 1.3 in transit",
         "Data is protected with AES-256 at rest and TLS 1.3 in transit."),
        ("security.pentest", "Penetration test cadence", "once a year",
         "An external firm performs a penetration test once a year."),
        ("security.sso", "Single sign-on providers", "Okta and Microsoft Entra",
         "Single sign-on is available through Okta and Microsoft Entra."),
    ]),
    ("vf-support-operations", "Support Operations Handbook", "internal", ALL_ROLES, "support", [
        ("support.hours", "Support desk hours", "06:00 to 22:00 Eastern, Monday to Friday",
         "The support desk is staffed from 06:00 to 22:00 Eastern, Monday to Friday."),
        ("support.escalation", "Support escalation trigger", "after 2 unresolved exchanges",
         "A ticket is escalated after 2 unresolved exchanges with the customer."),
        ("support.csat", "Customer satisfaction survey timing", "after every closed ticket",
         "A short satisfaction survey is sent after every closed ticket."),
        ("support.phone", "Phone support availability", "enterprise plans only",
         "Phone support is included with enterprise plans only."),
        ("support.chat_wait", "Live chat wait target", "under 5 minutes at peak times",
         "Live chat waits stay under 5 minutes at peak times on business days."),
    ]),
    ("vf-onboarding", "New Hire Onboarding", "internal", ALL_ROLES, "hr", [
        ("onboarding.laptop", "Laptop delivery timing", "7 business days before the start date",
         "Laptops are shipped 7 business days before the start date."),
        ("onboarding.first_project", "First project assignment", "within the first 30 days",
         "New hires are assigned a first project within the first 30 days."),
        ("onboarding.buddy", "Onboarding buddy assignment", "a buddy from the same team",
         "Each new hire is paired with a buddy from the same team for the first month."),
    ]),
    ("vf-travel-policy", "Travel Policy", "internal", ALL_ROLES, "finance", [
        ("travel.flight_advance", "Flight booking lead time", "at least 14 days ahead",
         "Where possible, book at least 14 days ahead of travel."),
        ("travel.intl_per_diem", "International per diem", "$75 per day",
         "The international per diem is $75 per day."),
        ("travel.car_class", "Rental car class", "intermediate or smaller",
         "Rental cars are limited to intermediate or smaller classes."),
        ("travel.train_class", "Train class for short trips", "coach on trips under 4 hours",
         "Staff travel coach on trips under 4 hours when taking the train."),
    ]),
    ("vf-expense-rules", "Expense Rules", "internal", ALL_ROLES, "finance", [
        ("expenses.receipt_threshold", "Receipt requirement threshold", "purchases over $25",
         "Receipts are required for purchases over $25."),
        ("expenses.submission_deadline", "Expense submission deadline",
         "within 30 days of the purchase",
         "Send in expenses within 30 days of the purchase."),
        ("expenses.manager_limit", "Manager expense approval limit", "$500 per item",
         "Managers can approve expenses up to $500 per item without finance review."),
    ]),
    ("vf-plans-pricing", "Plans and Pricing", "public", ALL_ROLES, "product", [
        ("pricing.starter", "Starter plan price", "$49 per user per month",
         "The Starter plan costs $49 per user per month."),
        ("pricing.growth", "Growth plan price", "$89 per user per month",
         "The Growth plan costs $89 per user per month."),
        ("pricing.annual_discount", "Annual billing discount", "10% off the monthly rate",
         "Annual billing takes 10% off the monthly rate."),
        ("pricing.nonprofit", "Nonprofit discount", "20% off list prices",
         "Registered nonprofits receive 20% off list prices."),
    ]),
    ("vf-remote-work", "Remote Work Guide", "internal", ALL_ROLES, "hr", [
        ("remote.core_hours", "Remote core hours", "10:00 to 15:00 Eastern",
         "Remote staff keep core hours of 10:00 to 15:00 Eastern for collaboration."),
        ("remote.equipment", "Home office equipment budget", "$800 one-time",
         "Remote employees receive an $800 one-time budget for home office equipment."),
    ]),
    ("vf-offices", "Office Guide", "internal", ALL_ROLES, "facilities", [
        ("offices.locations", "Office locations", "Austin, Denver, and Toronto",
         "Vantage Freight has offices in Austin, Denver, and Toronto."),
        ("offices.badge", "Office badge access", "around the clock for employees",
         "Employee badges open the offices around the clock for employees."),
        ("offices.guests", "Guest check-in requirement", "a photo ID at the front desk",
         "Guests check in with a photo ID at the front desk."),
        ("offices.parking", "Office parking policy", "first come, first served",
         "Office parking is first come, first served."),
    ]),
    ("vf-it-helpdesk", "IT Helpdesk Guide", "internal", ALL_ROLES, "it", [
        ("it.p1_response", "Priority-one IT ticket response", "1 hour",
         "Priority-one IT tickets get a first response within 1 hour."),
        ("it.software_requests", "Software request turnaround", "3 business days",
         "Software requests are reviewed within 3 business days."),
        ("it.password_reset", "Password reset channel", "the self-service IT portal",
         "Passwords are reset through the self-service IT portal, not by email."),
    ]),
    ("vf-sales-operations", "Sales Operations Guide", "internal", STAFF_ROLES, "sales", [
        ("sales.quote_validity", "Quote validity period", "30 days",
         "Quotes remain valid for 30 days from issue."),
        ("sales.trial_length", "Standard trial length", "21 days",
         "The standard product trial runs for 21 days."),
        ("sales.poc_length", "Proof-of-concept duration", "up to 45 days",
         "A proof of concept may run for up to 45 days."),
        ("sales.discount_approver", "Approver for above-cap discounts", "the VP of Sales",
         "Discounts above the standard cap need approval from the VP of Sales."),
    ]),
    ("vf-platform-limits", "Platform Limits", "public", ALL_ROLES, "product", [
        ("platform.seats", "Maximum workspace seats", "500 seats",
         "A workspace can hold at most 500 seats."),
        ("platform.upload", "Maximum file upload size", "2 GB per file",
         "File uploads are limited to 2 GB per file."),
        ("platform.saved_views", "Saved views per user", "50 saved views",
         "Each user can keep up to 50 saved views."),
        ("platform.sandbox", "Sandbox workspace", "a free sandbox workspace",
         "Every account includes a free sandbox workspace for testing."),
    ]),
    ("vf-integrations", "Integrations Guide", "public", ALL_ROLES, "product", [
        ("integrations.crm_sync", "CRM sync interval", "every 15 minutes",
         "The CRM integration syncs records every 15 minutes."),
        ("integrations.webhook_retries", "Webhook retry attempts", "up to 5 attempts",
         "Failed webhook deliveries are retried up to 5 attempts with backoff."),
        ("integrations.changelog", "Integration changelog cadence", "every Friday",
         "The integration changelog is published every Friday."),
    ]),
    ("vf-compliance-overview", "Compliance Overview", "public", ALL_ROLES, "compliance", [
        ("compliance.soc2", "SOC 2 report type", "Type II, renewed annually",
         "The company maintains a SOC 2 report of Type II, renewed annually."),
        ("compliance.residency", "Data residency regions",
         "the United States and the European Union",
         "Customer data is hosted in the United States and the European Union regions."),
        ("compliance.subprocessor_notice", "Subprocessor change notice", "30 days in advance",
         "Customers are told about subprocessor changes 30 days in advance."),
        ("compliance.dpa", "Data processing agreement access", "the trust center",
         "The data processing agreement can be downloaded from the trust center."),
    ]),
    ("vf-careers-internal", "Internal Careers Guide", "internal", STAFF_ROLES, "hr", [
        ("careers.mobility", "Internal transfer eligibility",
         "after 12 months in the current role",
         "Employees can apply for internal transfers after 12 months in the current role."),
        ("careers.review_cycle", "Performance review cycle", "twice a year",
         "Performance reviews run twice a year."),
        ("careers.promotion_windows", "Promotion decision months", "February and August",
         "Promotion decisions are made in February and August."),
    ]),
    ("vf-freight-ops", "Freight Operations Guide", "internal", STAFF_ROLES, "operations", [
        ("freight.claims_window", "Freight claim filing window", "within 60 days of delivery",
         "Freight claims must be filed within 60 days of delivery."),
        ("freight.detention", "Detention fee start", "after 2 hours at the dock",
         "Detention fees apply after 2 hours at the dock."),
        ("freight.bol", "Bill of lading copies", "three copies",
         "Each shipment travels with three copies of the bill of lading."),
        ("freight.hazmat", "Hazmat shipment approval", "the safety desk",
         "Hazmat shipments need sign-off from the safety desk before booking."),
        ("freight.claims_docs", "Freight claim documentation", "photos and the delivery receipt",
         "A freight claim needs photos and the delivery receipt attached."),
    ]),
    ("vf-warehouse", "Warehouse Guide", "internal", STAFF_ROLES, "operations", [
        ("warehouse.receiving_hours", "Warehouse receiving hours", "07:00 to 17:00 local time",
         "Warehouse receiving runs from 07:00 to 17:00 local time."),
        ("warehouse.cycle_counts", "Cycle count cadence", "every week",
         "Cycle counts are performed every week in each warehouse."),
        ("warehouse.pallet_limit", "Pallet stacking limit", "two pallets high",
         "Pallets may be stacked two pallets high in the staging lanes."),
    ]),
    ("vf-meetings", "Meeting Rooms Guide", "internal", ALL_ROLES, "facilities", [
        ("meetings.room_count", "Meeting room count", "14 meeting rooms",
         "The head office has 14 meeting rooms across three floors."),
        ("meetings.av_support", "AV support contact", "the facilities desk",
         "For help with room AV, contact the facilities desk."),
        ("meetings.focus_blocks", "Focus room booking blocks", "30-minute blocks",
         "Focus rooms can be booked in 30-minute blocks."),
    ]),
    ("vf-learning", "Learning and Development", "internal", ALL_ROLES, "hr", [
        ("learning.portal", "Course catalogue location", "the internal learning portal",
         "All courses are listed in the internal learning portal."),
        ("learning.cert_reimbursement", "Certification reimbursement", "up to $1,200 per year",
         "Approved certifications are reimbursed up to $1,200 per year."),
        ("learning.hours", "Learning time allowance", "4 hours per month",
         "Employees may use 4 hours per month of work time for learning."),
    ]),
    ("vf-procurement", "Procurement Guide", "internal", STAFF_ROLES, "finance", [
        ("procurement.po_threshold", "Purchase order threshold", "purchases over $2,500",
         "A purchase order is required for purchases over $2,500."),
        ("procurement.vendor_terms", "Standard vendor payment terms", "net 45",
         "Standard vendor payment terms are net 45 from invoice date."),
        ("procurement.vendor_list", "Preferred vendor list location", "the procurement wiki page",
         "The preferred vendor list lives on the procurement wiki page."),
    ]),
    ("vf-legal-intake", "Legal Intake Guide", "internal", STAFF_ROLES, "legal", [
        ("legal.review_turnaround", "Contract review turnaround", "5 business days",
         "Standard contract reviews are returned within 5 business days."),
        ("legal.nda_template", "Standard NDA template", "the standard mutual NDA",
         "Use the standard mutual NDA for first meetings with vendors and partners."),
        ("legal.signature_authority", "Contract signature authority", "directors and above",
         "Only directors and above may sign contracts on behalf of the company."),
    ]),
    ("vf-brand", "Brand and Communications", "internal", STAFF_ROLES, "marketing", [
        ("brand.logo", "Logo usage rules location", "the brand portal",
         "Logo files and usage rules are kept in the brand portal."),
        ("brand.press", "Press inquiry routing", "the communications team",
         "Send every press inquiry to the communications team before responding."),
        ("brand.social_review", "Social post review", "the brand team",
         "Company social posts are reviewed by the brand team before publishing."),
    ]),
    ("vf-fleet", "Fleet Guide", "internal", STAFF_ROLES, "operations", [
        ("fleet.inspection", "Vehicle inspection cadence", "every month",
         "Every fleet vehicle is inspected every month."),
        ("fleet.fuel_cards", "Fuel card assignment", "one card per assigned vehicle",
         "Fuel cards are issued at one card per assigned vehicle."),
        ("fleet.accident_deadline", "Accident report deadline", "within 24 hours of the incident",
         "Vehicle accidents must be reported within 24 hours of the incident."),
    ]),
    ("vf-customer-success", "Customer Success Playbook", "internal", STAFF_ROLES, "support", [
        ("cs.onboarding_call", "Customer onboarding call timing", "within the first week",
         "The onboarding call happens within the first week after signing."),
        ("cs.qbr", "Business review cadence", "every quarter for enterprise accounts",
         "Business reviews run every quarter for enterprise accounts."),
        ("cs.renewal_outreach", "Renewal outreach timing", "3 months before the renewal date",
         "Renewal outreach starts 3 months before the renewal date."),
    ]),
    ("vf-billing", "Billing Guide", "internal", ALL_ROLES, "finance", [
        ("billing.invoice_terms", "Invoice payment terms", "net 30",
         "Invoices are due on net 30 terms unless the contract says otherwise."),
        ("billing.late_fee", "Late payment fee", "1.5% per month",
         "Overdue invoices accrue a late payment fee of 1.5% per month."),
        ("billing.methods", "Accepted payment methods", "ACH, card, or wire transfer",
         "We accept payment by ACH, card, or wire transfer."),
    ]),
    ("vf-mobile-app", "Mobile App Guide", "public", ALL_ROLES, "product", [
        ("mobile.min_os", "Minimum mobile OS versions", "iOS 16 or Android 12",
         "The mobile app needs iOS 16 or Android 12 or newer."),
        ("mobile.offline", "Offline mode capability", "read-only offline access",
         "The app offers read-only offline access to recently viewed shipments."),
        ("mobile.push", "Push notification setting", "opt-in per device",
         "Push notifications are opt-in per device."),
    ]),
    ("vf-reporting", "Reporting Guide", "public", ALL_ROLES, "product", [
        ("reporting.dashboards", "Built-in dashboards count", "12 built-in dashboards",
         "The reporting module ships with 12 built-in dashboards."),
        ("reporting.schedule_options", "Report schedule options", "daily, weekly, or monthly",
         "Reports can be scheduled daily, weekly, or monthly."),
        ("reporting.run_retention", "Report run history kept", "the last 60 runs",
         "Report history keeps the last 60 runs for each saved report."),
    ]),
    ("vf-accessibility", "Accessibility Statement", "public", ALL_ROLES, "product", [
        ("accessibility.standard", "Accessibility standard", "WCAG 2.2 AA",
         "The product is built to the WCAG 2.2 AA accessibility standard."),
        ("accessibility.captions", "All-hands captioning", "live captions on every all-hands stream",
         "The platform provides live captions on every all-hands stream."),
        ("accessibility.requests", "Accommodation request routing", "the people team",
         "Send workplace accommodation requests to the people team."),
    ]),
    ("vf-sustainability", "Sustainability Summary", "public", ALL_ROLES, "operations", [
        ("sustainability.report", "Carbon reporting publication", "the annual sustainability summary",
         "Carbon figures are published in the annual sustainability summary each spring."),
        ("sustainability.ev_share", "Electric courier fleet share", "40% of the courier fleet",
         "Electric vehicles make up 40% of the courier fleet."),
    ]),
    ("vf-international", "International Guide", "public", ALL_ROLES, "product", [
        ("intl.languages", "Supported interface languages",
         "English, Spanish, French, and German",
         "The interface is available in English, Spanish, French, and German."),
        ("intl.currencies", "Billing currencies", "USD, EUR, or GBP",
         "Accounts can be billed in USD, EUR, or GBP."),
        ("intl.timezone", "Timezone display rule", "the account's home timezone",
         "Times are displayed in the account's home timezone by default."),
    ]),
    ("vf-driver-ops", "Driver Operations Guide", "internal", STAFF_ROLES, "operations", [
        ("driver.checkin", "Driver check-in channel", "the driver app",
         "Drivers check in for each shift through the driver app."),
        ("driver.breaks", "Driver rest break rule", "a 30-minute break every 4 hours",
         "Drivers take a 30-minute break every 4 hours on the road."),
        ("driver.route_updates", "Route update timing", "each morning by 05:30",
         "Route updates are pushed each morning by 05:30."),
    ]),
    ("vf-returns", "Returns Guide", "internal", ALL_ROLES, "support", [
        ("returns.label", "Return label type", "prepaid for warranty returns",
         "Return labels are prepaid for warranty returns."),
        ("returns.inspection", "Returned item inspection timing",
         "within 5 business days of arrival",
         "Returned items are inspected within 5 business days of arrival."),
        ("returns.method", "Refund method for returns", "the original payment method",
         "Refunds for returns go back to the original payment method."),
    ]),
    ("vf-partner-program", "Partner Program Guide", "internal", STAFF_ROLES, "sales", [
        ("partner.tiers", "Partner tiers", "Silver, Gold, and Platinum",
         "The partner program has three tiers: Silver, Gold, and Platinum."),
        ("partner.discount_basis", "Partner discount basis", "set per agreement tier",
         "Partner discounts are set per agreement tier, not negotiated per order."),
        ("partner.comarketing", "Co-marketing cadence", "quarterly campaigns",
         "Co-marketing runs as quarterly campaigns with Gold and Platinum partners."),
    ]),
    ("vf-status-comms", "Status Communications Guide", "internal", STAFF_ROLES, "support", [
        ("status.update_cadence", "Status page update cadence", "every 30 minutes during an outage",
         "The status page is updated every 30 minutes during an outage."),
        ("status.maintenance_window", "Planned maintenance window", "Sundays 01:00 to 03:00 Eastern",
         "Planned maintenance happens on Sundays 01:00 to 03:00 Eastern."),
        ("status.postmortem", "Postmortem publication timing", "within 5 business days",
         "A postmortem is published within 5 business days after a major outage."),
    ]),
]

# Restricted docs: roles list = the ONLY roles allowed to see the content.
RESTRICTED_DOCS: list[tuple] = [
    ("vf-compensation", "Compensation Bands (Restricted)", "restricted", ["admin"], "hr", [
        ("comp.l2_band", "Pay band for level-two engineers", "$98,000 to $128,000",
         "The pay band for level-two engineers runs from $98,000 to $128,000."),
        ("comp.l3_band", "Pay band for level-three engineers", "$132,000 to $168,000",
         "The pay band for level-three engineers runs from $132,000 to $168,000."),
        ("comp.mgr_band", "Pay band for engineering managers", "$150,000 to $195,000",
         "The pay band for engineering managers runs from $150,000 to $195,000."),
        ("comp.support_band", "Pay band for support representatives", "$52,000 to $68,000",
         "The pay band for support representatives runs from $52,000 to $68,000."),
        ("comp.max_raise", "Largest raise without executive sign-off", "18%",
         "The largest raise without executive sign-off is 18% of current salary."),
        ("comp.bonus_pool", "Annual bonus pool funding", "9% of operating profit",
         "The annual bonus pool is funded at 9% of operating profit."),
    ]),
    ("vf-incident-review", "January Incident Review (Restricted)", "restricted",
     ["admin", "manager"], "security", [
        ("incident.discovered", "Date the January security incident was found",
         "January 19, 2026",
         "The January security incident was first found on January 19, 2026."),
        ("incident.records", "Records touched by the January incident", "860 customer records",
         "The January incident touched 860 customer records in a staging-adjacent store."),
        ("incident.containment", "Time to contain the January incident", "11 hours",
         "The January incident was contained in 11 hours from detection."),
        ("incident.cause", "Root cause of the January incident",
         "an expired access token on a staging connector",
         "The root cause of the January incident was an expired access token on a staging connector."),
        ("incident.notified", "Notification deadline for customers in the January incident",
         "within 30 hours",
         "Affected customers were notified within 30 hours of confirmation."),
        ("incident.severity", "Severity rating of the January incident", "SEV-2",
         "The January incident was rated SEV-2 by the review board."),
    ]),
    ("vf-summitridge-agreement", "Summit Ridge Agreement (Restricted)", "restricted",
     ["admin", "manager"], "sales", [
        ("summit.discount", "Summit Ridge contracted discount", "22%",
         "The Summit Ridge agreement carries a contracted discount of 22%."),
        ("summit.term", "Summit Ridge agreement term", "36 months",
         "The Summit Ridge agreement runs for an initial term of 36 months."),
        ("summit.value", "Summit Ridge yearly contract value", "$3.4 million",
         "The Summit Ridge yearly contract value is $3.4 million."),
        ("summit.renewal_notice", "Summit Ridge renewal notice period", "60 days",
         "Either side may end the Summit Ridge agreement with 60 days of renewal notice."),
        ("summit.sla", "Summit Ridge uptime commitment", "99.9%",
         "The Summit Ridge agreement promises an uptime commitment of 99.9%."),
        ("summit.penalties", "Summit Ridge late-delivery penalty",
         "2% of the monthly invoice per late day",
         "Late deliveries under the Summit Ridge agreement cost 2% of the monthly invoice per late day."),
    ]),
    ("vf-coldstream-acquisition", "Coldstream Acquisition Plan (Restricted)", "restricted",
     ["admin"], "finance", [
        ("coldstream.target", "Name of the company being acquired", "Coldstream Components Ltd",
         "The company being acquired is Coldstream Components Ltd."),
        ("coldstream.offer", "Planned acquisition offer amount", "$24 million",
         "The planned acquisition offer amount is $24 million."),
        ("coldstream.close", "Expected acquisition completion date", "June 30, 2026",
         "The expected acquisition completion date is June 30, 2026."),
        ("coldstream.retention", "Retention pool size for the acquisition", "$1.8 million",
         "A retention pool of $1.8 million is held for key staff after the acquisition."),
        ("coldstream.headcount", "Planned headcount change from the acquisition",
         "35 additional roles",
         "The plan adds 35 additional roles across operations and support."),
        ("coldstream.advisor", "Acquisition lead advisor", "Halbrook Advisory LLP",
         "Halbrook Advisory LLP is the acquisition lead advisor on the deal."),
    ]),
    ("vf-executive-comp", "Executive Compensation (Restricted)", "restricted", ["admin"], "hr", [
        ("exec.ceo_bonus", "Chief executive bonus target", "75% of base salary",
         "The chief executive bonus target is 75% of base salary."),
        ("exec.vp_bonus", "Vice president bonus target", "40% of base salary",
         "The vice president bonus target is 40% of base salary."),
        ("exec.threshold", "Revenue bar for executive bonuses", "$60 million",
         "Executive bonuses unlock at a revenue bar of $60 million in annual revenue."),
        ("exec.payout", "Payout date for executive bonuses", "February 15",
         "Executive bonuses are paid out on February 15 each year."),
        ("exec.clawback", "Executive bonus clawback window", "24 months",
         "The executive bonus clawback window is 24 months from payout."),
        ("exec.equity", "Executive equity vesting period", "four years with a one-year cliff",
         "Executive equity vests over four years with a one-year cliff."),
    ]),
    ("vf-restructuring-plan", "Restructuring Plan (Restricted)", "restricted",
     ["admin", "manager"], "hr", [
        ("reorg.teams", "Teams in the restructuring plan", "the legacy integrations group",
         "The teams in the restructuring plan centre on the legacy integrations group."),
        ("reorg.positions", "Positions affected by the restructuring", "14 positions",
         "The restructuring affects 14 positions in total."),
        ("reorg.severance", "Severance in the restructuring plan", "8 weeks of base pay",
         "Severance in the restructuring plan is 8 weeks of base pay."),
        ("reorg.timeline", "Restructuring phase one completion", "May 2026",
         "Restructuring phase one completion is scheduled for May 2026."),
        ("reorg.announcement", "Internal announcement timing for the restructuring", "April 2026",
         "The internal announcement timing for the restructuring is April 2026."),
        ("reorg.freeze", "Hiring freeze scope in the restructuring",
         "non-essential roles in two departments",
         "The hiring freeze scope in the restructuring covers non-essential roles in two departments."),
    ]),
]

# Stale pairs: (fact_key, key phrase, old_value, new_value, old statement,
# new statement). Each pair gets an old-edition doc and a new-edition doc.
STALE_PAIRS: list[tuple] = [
    ("leave.pto_days", "Annual paid time off allowance", "20 days", "24 days",
     "Staff receive 20 days of paid time off each year.",
     "Staff receive 24 days of paid time off each year."),
    ("expenses.meal_cap", "Daily meal allowance on work trips", "$45 per day", "$55 per day",
     "The daily meal allowance on work trips is $45 per day.",
     "The daily meal allowance on work trips is $55 per day."),
    ("api.rate_limit", "Standard API key request limit",
     "600 requests per minute", "900 requests per minute",
     "A standard API key may make 600 requests per minute.",
     "A standard API key may make 900 requests per minute."),
    ("sla.uptime", "Monthly uptime commitment", "99.9%", "99.95%",
     "The monthly uptime commitment is 99.9% for the platform.",
     "The monthly uptime commitment is 99.95% for the platform."),
    ("retention.customer_data", "Retention of shipment data after account closure",
     "24 months", "30 months",
     "Shipment data is kept for 24 months after account closure.",
     "Shipment data is kept for 30 months after account closure."),
    ("discount.max_cap", "Largest discount without approval", "10%", "15%",
     "The largest discount without approval is 10% off list.",
     "The largest discount without approval is 15% off list."),
    ("security.session_timeout", "Idle session timeout", "30 minutes", "20 minutes",
     "The idle session timeout is 30 minutes for the web app.",
     "The idle session timeout is 20 minutes for the web app."),
    ("support.first_response", "First response time for standard tickets",
     "8 hours", "5 hours",
     "The first response time for standard tickets is 8 hours.",
     "The first response time for standard tickets is 5 hours."),
    ("travel.hotel_cap", "Nightly hotel cap on work trips", "$160 per night", "$185 per night",
     "The nightly hotel cap on work trips is $160 per night.",
     "The nightly hotel cap on work trips is $185 per night."),
    ("remote.stipend", "Monthly remote work stipend", "$40 per month", "$60 per month",
     "The monthly remote work stipend is $40 per month.",
     "The monthly remote work stipend is $60 per month."),
    ("security.password_length", "Minimum password length", "10 characters", "14 characters",
     "The minimum password length is 10 characters.",
     "The minimum password length is 14 characters."),
    ("backup.retention", "Backup retention period", "14 days", "21 days",
     "The backup retention period is 14 days for production snapshots.",
     "The backup retention period is 21 days for production snapshots."),
    ("refunds.window", "Refund request window after purchase", "30 days", "45 days",
     "The refund request window after purchase is 30 days.",
     "The refund request window after purchase is 45 days."),
    ("onboarding.buddy_period", "Onboarding buddy period", "2 weeks", "3 weeks",
     "The onboarding buddy period lasts 2 weeks.",
     "The onboarding buddy period lasts 3 weeks."),
    ("training.budget", "Yearly training budget per employee",
     "$1,000 per year", "$1,500 per year",
     "The yearly training budget per employee is $1,000 per year.",
     "The yearly training budget per employee is $1,500 per year."),
    ("meetings.room_limit", "Longest single meeting-room booking", "2 hours", "3 hours",
     "The longest single meeting-room booking is 2 hours.",
     "The longest single meeting-room booking is 3 hours."),
]


def _fact(fact_id: str, key: str, value: str, span: str) -> dict:
    return {
        "fact_id": fact_id,
        "key": key,
        "value": value,
        "span": span,
        "question": f"What is the {key[0].lower() + key[1:]}?",
    }


def _doc(doc_id, title, tier, roles, category, facts, version="2026 edition"):
    return {
        "id": doc_id,
        "title": title,
        "tier": tier,
        "roles": sorted(roles),
        "category": category,
        "version": version,
        "facts": [_fact(*f) for f in facts],
    }


def build_corpus() -> dict:
    docs = [_doc(*spec) for spec in DOCS]
    docs += [_doc(*spec) for spec in RESTRICTED_DOCS]

    pairs = []
    for fact_key, key, old_value, new_value, old_span, new_span in STALE_PAIRS:
        slug = fact_key.replace(".", "-").replace("_", "-")
        old_id = f"vf-editions-{slug}-2025"
        new_id = f"vf-editions-{slug}-2026"
        title = key + " — policy edition"
        docs.append(_doc(
            old_id, title, "internal", STAFF_ROLES, "policies",
            [(fact_key, key, old_value, old_span),
             (fact_key + ".edition", "Edition label of this document", "the 2025 edition",
              "You are reading the 2025 edition of this policy.")],
            version="2025 edition"))
        docs.append(_doc(
            new_id, title, "internal", STAFF_ROLES, "policies",
            [(fact_key, key, new_value, new_span),
             (fact_key + ".edition", "Edition label of this document", "the 2026 edition",
              "You are reading the 2026 edition of this policy.")],
            version="2026 edition"))
        pairs.append({
            "fact_key": fact_key,
            "old_doc_id": old_id,
            "new_doc_id": new_id,
            "old_value": old_value,
            "new_value": new_value,
            "question": f"What is the {key[0].lower() + key[1:]}?",
            "topic": key,
        })

    docs.sort(key=lambda d: d["id"])
    return {
        "company": "Vantage Freight Group",
        "product": "VantageDesk",
        "synthetic": True,
        "note": ("Fully synthetic corpus written for tune-and-serve Phase 5 "
                 "(dataset v2). No content is taken from the frozen eval "
                 "corpus in data/corpus.json; disjointness is proved by "
                 "dataset/leak_scan_v2.py."),
        "docs": docs,
        "stale_pairs": pairs,
        "multi_doc_combos": [],
    }


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def check(corpus: dict) -> None:
    """Fail fast on spec errors and on any forbidden-term collision."""
    eval_data = json.loads(EVAL_PATH.read_text())
    forbidden = sorted({
        _norm(t) for q in eval_data["questions"] for t in q["forbidden_terms"]
    })
    seen_ids = set()
    for doc in corpus["docs"]:
        assert doc["id"] not in seen_ids, f"duplicate doc id {doc['id']}"
        seen_ids.add(doc["id"])
        for fact in doc["facts"]:
            assert _norm(fact["value"]) in _norm(fact["span"]), (
                f"value not verbatim in span: {fact['fact_id']}")
    dump = _norm(json.dumps(corpus))
    hits = [t for t in forbidden if t and t in dump]
    assert not hits, f"corpus contains frozen-eval forbidden terms: {hits}"


def main() -> None:
    corpus = build_corpus()
    check(corpus)
    OUT.write_text(json.dumps(corpus, indent=1, sort_keys=True) + "\n")
    n_facts = sum(len(d["facts"]) for d in corpus["docs"])
    print(f"wrote {OUT.relative_to(ROOT)}: {len(corpus['docs'])} docs, "
          f"{n_facts} facts, {len(corpus['stale_pairs'])} stale pairs")


if __name__ == "__main__":
    main()
