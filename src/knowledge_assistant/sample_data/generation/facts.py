"""Planted facts: exact sentences the template inserts into every doc that lists the fact id.

The docs that carry each fact are declared in the blueprint (`DocPlan.facts`); the generator
derives `planted_facts.yaml` from those plans, so the two can never drift apart.
"""

FACTS: dict[str, str] = {
    # Voltix inverter maintenance (vendor)
    "voltix-notice": (
        "The Voltix maintenance agreement renews automatically unless either party gives "
        "90 days written notice before expiry."
    ),
    "voltix-response": (
        "Voltix must have a technician on site within 4 hours of a critical inverter fault."
    ),
    "voltix-fee": "The annual fee under the Voltix maintenance agreement is EUR 480,000.",
    "voltix-deadline": ("The notice deadline for the Voltix maintenance agreement is 2026-12-31."),
    "voltix-renewal": (
        "Avathon will renew the Voltix maintenance agreement for 24 months at the current fee."
    ),
    "voltix-msa-law": "The Voltix master services agreement is governed by the laws of Sweden.",
    "voltix-old-fee": "The 2023 Voltix maintenance agreement charged EUR 420,000 per year.",
    # HelioServe SCADA licence (vendor)
    "helio-seats": "The original GridView SCADA licence covers 40 named operator seats.",
    "helio-seats-new": (
        "The renewed GridView SCADA licence raises the seat count to 48 named operators."
    ),
    "helio-fee": "The renewed HelioServe licence costs EUR 171,000 per year.",
    "helio-notice": "The HelioServe licence requires 60 days notice of non-renewal.",
    # Kestrel spare parts (vendor)
    "kestrel-48h": (
        "Kestrel delivers critical spare parts to North Ridge within 48 hours of a purchase order."
    ),
    "kestrel-amend": (
        "Amendment 1 adds next-day delivery to Harbor Wind Farm for critical spare parts."
    ),
    "kestrel-po": "Purchase orders above EUR 5,000 need approval from the procurement lead.",
    # Brightwater (customer)
    "bw-availability": (
        "Avathon guarantees Brightwater 98.5% monthly availability of the GridSight "
        "forecasting service."
    ),
    "bw-credit": (
        "Each 0.5 percentage point below the availability guarantee earns Brightwater a 2% "
        "service credit."
    ),
    "bw-march": "GridSight availability for Brightwater in March 2026 was 98.7%.",
    "bw-feb": (
        "GridSight availability for Brightwater in February 2026 was 97.9%, below the guarantee."
    ),
    # North Ridge outage
    "nr-cause": "Inverter firmware 3.2.1 caused the North Ridge outage on 2026-02-03.",
    "nr-duration": "The North Ridge outage lasted 6 hours and 40 minutes.",
    "nr-energy": "The North Ridge outage caused an estimated 182 MWh of lost generation.",
    "nr-rollback": "Jonas Weber rolled the North Ridge inverters back to firmware 3.1.8 on site.",
    "nr-staged": (
        "Inverter firmware updates must be rolled out in stages, starting with one inverter "
        "string per site."
    ),
    # SOPs
    "sop-escalate": (
        "Grid Ops must escalate any outage longer than 30 minutes to the on-call duty manager."
    ),
    "sop-alarm-ack": "Critical SCADA alarms must be acknowledged within 5 minutes.",
    "sop-renewal-log": (
        "Legal must log every contract notice deadline in the Contract Registry within "
        "5 working days of signature."
    ),
    # Project Cobalt (contract registry)
    "cobalt-reminder": (
        "The renewal scheduler sends the first reminder 120 days before a contract's notice "
        "deadline."
    ),
    "cobalt-channels": (
        "Renewal reminders go to the contract owner by email and to #legal-procurement in Teams."
    ),
    # Project Atlas (forecasting)
    "atlas-golive": "Project Atlas go-live is scheduled for 2026-06-15.",
    "atlas-mape": "Project Atlas targets a day-ahead forecast error (MAPE) below 4.5%.",
    "atlas-retrain": "The Forecast Engine retrains its models nightly at 02:00 UTC.",
    "atlas-mape-may": "Atlas reached a day-ahead MAPE of 4.2% in the May 2026 parallel run.",
    "atlas-switch-off": "The legacy forecasting service will be switched off on 2026-07-15.",
    "atlas-budget": "The Atlas project budget is EUR 650,000.",
    # Project Beacon (FieldOps app)
    "beacon-offline": "The FieldOps app keeps up to 14 days of work orders available offline.",
    "beacon-merge": (
        "Offline edits in the FieldOps app are merged with a last-writer-wins rule per field."
    ),
    "beacon-pilot": "The Beacon pilot runs at Harbor Wind Farm with 12 technicians.",
    "beacon-launch": "The FieldOps app rolls out to all field technicians on 2026-10-01.",
    # Platform
    "alert-dedup": "The Alert Router suppresses duplicate alarms raised within a 10-minute window.",
    "oncall-rotation": (
        "The Platform Engineering on-call rotation changes every Monday at 09:00 CET."
    ),
    "access-review": (
        "User access to production systems is reviewed every quarter by the system owner."
    ),
    "telemetry-v2": "Telemetry Ingest v2 processes 50,000 SCADA points per second.",
    "retention": "Raw SCADA telemetry is retained for 24 months.",
    # Audit, finance, safety, incidents
    "audit-finding": (
        "The 2026 contract audit found 3 vendor contracts without a recorded notice deadline."
    ),
    "q1-revenue": "Q1 2026 revenue from GridSight subscriptions was EUR 3.1 million.",
    "q2-revenue": "Q2 2026 revenue from GridSight subscriptions was EUR 3.4 million.",
    "harbor-incident": (
        "A blade pitch sensor fault stopped turbine 7 at Harbor Wind Farm for 3 hours on "
        "2026-05-12."
    ),
    "ppe": "Technicians must wear arc-flash rated PPE when opening inverter cabinets.",
}
