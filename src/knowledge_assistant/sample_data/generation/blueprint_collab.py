"""Collaboration documents: email threads, Teams threads and meeting summaries."""

from knowledge_assistant.sample_data.generation.builders import (
    d,
    discusses,
    email,
    follows_up,
    meeting,
    refers,
    teams,
)
from knowledge_assistant.sample_data.generation.model import Action, DocPlan, KeyDate
from knowledge_assistant.sample_data.vocab import Sensitivity

CONF = Sensitivity.CONFIDENTIAL

V = "ext:j.okafor@voltix.example"
VR = "ext:r.tanaka@voltix.example"
HK = "ext:m.keller@helioserve.example"
BW = "ext:s.patel@brightwater.example"
KS = "ext:l.moreau@kestrel.example"


def emails() -> list[DocPlan]:
    th_voltix = "th-voltix-renewal"
    th_atlas = "th-atlas-cutover"
    th_fw = "th-firmware-321"
    th_helio = "th-helio-renewal"
    th_kestrel = "th-kestrel-sow"
    plans = [
        email(
            "COL-EML-001",
            "Voltix maintenance agreement - renewal notice",
            "mail-legal",
            "legal-procurement",
            "priya.nair",
            [V],
            "2026-09-01 09:10",
            ["contract-renewal", "vendor-management"],
            "opening a renewal conversation with an inverter maintenance vendor",
            cc=["sofia.russo"],
            thread_id=th_voltix,
            attachments=["ENT-CON-001"],
            sensitivity=CONF,
            lead=[
                "Hi [[ext:j.okafor@voltix.example]], we would like to open the renewal "
                "discussion for the [[org:voltix]] inverter maintenance agreement. "
                "The signed agreement is attached for reference."
            ],
            facts=["voltix-deadline"],
            key_dates=[
                KeyDate("renewal", d("2026-12-31"), "Our internal renewal deadline is 2026-12-31.")
            ],
        ),
        email(
            "COL-EML-002",
            "RE: Voltix maintenance agreement - renewal notice",
            "mail-legal",
            "legal-procurement",
            V,
            ["priya.nair"],
            "2026-09-03 14:22",
            ["contract-renewal", "vendor-management"],
            "a vendor replying to a renewal request and asking about pricing",
            cc=["sofia.russo"],
            thread_id=th_voltix,
            parent_id="COL-EML-001",
            sensitivity=CONF,
            lead=[
                "Thanks [[priya.nair]]. [[org:voltix]] is happy to renew and would like to "
                "discuss indexation of the fee before the sync with your team."
            ],
        ),
        email(
            "COL-EML-003",
            "RE: RE: Voltix maintenance agreement - renewal notice",
            "mail-legal",
            "legal-procurement",
            "priya.nair",
            [V],
            "2026-11-04 10:05",
            ["contract-renewal", "vendor-management"],
            "confirming the outcome of a renewal negotiation with a maintenance vendor",
            cc=["sofia.russo", "david.okoye"],
            thread_id=th_voltix,
            parent_id="COL-EML-002",
            sensitivity=CONF,
            lead=[
                "Hi [[ext:j.okafor@voltix.example]], confirming the outcome of yesterday's "
                "renewal sync."
            ],
            facts=["voltix-renewal"],
            decisions=["The renewal will be signed by [[sofia.russo]] on behalf of Avathon."],
            actions=[
                Action(
                    "[[david.okoye]] to raise the purchase order for the renewed "
                    "Voltix term by 2026-11-20",
                    "david.okoye",
                    d("2026-11-20"),
                )
            ],
        ),
        email(
            "COL-EML-004",
            "Follow-up: Voltix renewal sync #2",
            "mail-legal",
            "legal-procurement",
            "priya.nair",
            ["rahul.mehta", "sofia.russo"],
            "2026-10-07 08:45",
            ["contract-renewal"],
            "recap and open points after a vendor renewal meeting",
            sensitivity=CONF,
            mentions=[
                follows_up(
                    "COL-MTG-002",
                    "Following up on the Voltix renewal sync #2 "
                    "meeting (COL-MTG-002), here are the open points.",
                )
            ],
            actions=[
                Action(
                    "[[rahul.mehta]] to send the inverter fault statistics for 2026 by 2026-10-14",
                    "rahul.mehta",
                    d("2026-10-14"),
                ),
                Action(
                    "[[sofia.russo]] to review the indexation clause by 2026-10-21",
                    "sofia.russo",
                    d("2026-10-21"),
                ),
            ],
        ),
        email(
            "COL-EML-005",
            "Atlas cutover plan",
            "mail-platform",
            "platform-eng",
            "tomas.lindqvist",
            ["mei.chen", "omar.haddad"],
            "2026-05-20 16:00",
            ["forecasting", "data-migration"],
            "planning the cutover from a legacy forecasting service to a new engine",
            cc=["rahul.mehta"],
            thread_id=th_atlas,
            lead=["Team, here is the draft cutover plan for [[proj:atlas]]."],
            mentions=[
                discusses(
                    "ENT-DES-004",
                    "The plan follows the cutover section of the "
                    "Atlas Forecast Engine Architecture v2 design (ENT-DES-004).",
                )
            ],
            actions=[
                Action(
                    "[[mei.chen]] to dry-run the data backfill by 2026-06-01",
                    "mei.chen",
                    d("2026-06-01"),
                )
            ],
        ),
        email(
            "COL-EML-006",
            "RE: Atlas cutover plan",
            "mail-platform",
            "platform-eng",
            "mei.chen",
            ["tomas.lindqvist"],
            "2026-05-21 09:30",
            ["forecasting", "data-migration"],
            "an engineer replying with concerns about a data backfill",
            cc=["omar.haddad"],
            thread_id=th_atlas,
            parent_id="COL-EML-005",
            lead=[
                "[[tomas.lindqvist]], the backfill needs two nights of read-only access to "
                "the [[sys:forecast-engine]] history tables."
            ],
        ),
        email(
            "COL-EML-007",
            "RE: RE: Atlas cutover plan",
            "mail-platform",
            "platform-eng",
            "tomas.lindqvist",
            ["mei.chen", "omar.haddad"],
            "2026-05-22 11:15",
            ["forecasting", "data-migration"],
            "agreeing a maintenance window for a platform migration",
            cc=["rahul.mehta"],
            thread_id=th_atlas,
            parent_id="COL-EML-006",
            lead=["Agreed, [[mei.chen]]. [[omar.haddad]] will reserve the window."],
            decisions=[
                "The Atlas backfill runs in the 2026-06-06 to 2026-06-07 maintenance window."
            ],
        ),
        email(
            "COL-EML-008",
            "Legacy forecasting switch-off",
            "mail-gridops",
            "grid-ops",
            "rahul.mehta",
            ["anna.berg", "kiran.rao"],
            "2026-06-24 08:30",
            ["forecasting"],
            "announcing the retirement date of a legacy forecasting service",
            cc=["tomas.lindqvist"],
            mentions=[
                follows_up(
                    "COL-MTG-007", "Following up on Atlas steering committee #4 (COL-MTG-007):"
                )
            ],
            facts=["atlas-switch-off"],
            mentioned=["mei.chen"],
            extra=[
                "Please move any remaining dashboards to [[prod:gridsight]] before then.",
                "[[mei.chen]] can help migrate saved views.",
            ],
        ),
        email(
            "COL-EML-009",
            "Urgent: North Ridge inverter trips",
            "mail-gridops",
            "grid-ops",
            "rahul.mehta",
            [VR],
            "2026-02-03 07:55",
            ["incident-response", "firmware"],
            "urgent request to a vendor after inverters tripped at a solar park",
            cc=["anna.berg"],
            mentioned=["jonas.weber"],
            thread_id=th_fw,
            sensitivity=CONF,
            lead=[
                "[[ext:r.tanaka@voltix.example]], all inverters at [[loc:north-ridge]] "
                "tripped this morning after the overnight [[sys:inverter-firmware]] update. "
                "[[jonas.weber]] is on his way to site."
            ],
            key_dates=[
                KeyDate("incident", d("2026-02-03"), "Incident opened on 2026-02-03 at 05:40 UTC.")
            ],
        ),
        email(
            "COL-EML-010",
            "RE: Urgent: North Ridge inverter trips",
            "mail-gridops",
            "grid-ops",
            VR,
            ["rahul.mehta"],
            "2026-02-03 08:20",
            ["incident-response", "firmware"],
            "a vendor acknowledging an urgent fault and promising on-site support",
            cc=["anna.berg"],
            thread_id=th_fw,
            parent_id="COL-EML-009",
            sensitivity=CONF,
            lead=[
                "Acknowledged, [[rahul.mehta]]. Our technician is dispatched under the "
                "critical fault clause."
            ],
            facts=["voltix-response"],
        ),
        email(
            "COL-EML-011",
            "RE: RE: Urgent: North Ridge inverter trips",
            "mail-gridops",
            "grid-ops",
            "rahul.mehta",
            [VR],
            "2026-02-03 15:10",
            ["incident-response", "firmware"],
            "closing an urgent vendor thread after service was restored",
            cc=["anna.berg", "kiran.rao"],
            mentioned=["jonas.weber"],
            thread_id=th_fw,
            parent_id="COL-EML-010",
            sensitivity=CONF,
            lead=["Generation is restored. [[J. Weber]] confirmed the rollback on site."],
            actions=[
                Action(
                    "[[ext:r.tanaka@voltix.example]] to deliver the firmware root cause "
                    "analysis by 2026-02-10",
                    VR,
                    d("2026-02-10"),
                )
            ],
        ),
        email(
            "COL-EML-012",
            "HelioServe licence renewal 2026-2028",
            "mail-legal",
            "legal-procurement",
            HK,
            ["david.okoye"],
            "2026-06-10 13:00",
            ["licensing", "contract-renewal"],
            "a software vendor sending a renewed licence for signature",
            cc=["priya.nair"],
            thread_id=th_helio,
            attachments=["ENT-CON-005"],
            sensitivity=CONF,
            lead=[
                "Dear [[david.okoye]], please find the renewed [[org:helioserve]] licence attached."
            ],
            facts=["helio-seats-new", "helio-fee"],
        ),
        email(
            "COL-EML-013",
            "RE: HelioServe licence renewal 2026-2028",
            "mail-legal",
            "legal-procurement",
            "david.okoye",
            [HK],
            "2026-06-12 10:40",
            ["licensing", "contract-renewal"],
            "confirming signature of a software licence",
            cc=["priya.nair"],
            thread_id=th_helio,
            parent_id="COL-EML-012",
            sensitivity=CONF,
            lead=["Thanks [[ext:m.keller@helioserve.example]], signed copy returned today."],
        ),
        email(
            "COL-EML-014",
            "Actions from incident review #1",
            "mail-gridops",
            "grid-ops",
            "anna.berg",
            ["rahul.mehta", "kiran.rao"],
            "2026-02-06 09:00",
            ["incident-response", "firmware"],
            "recap of actions after an incident review",
            cc=["omar.haddad"],
            mentions=[
                follows_up(
                    "COL-MTG-008",
                    "Following up on incident review board #1 "
                    "(COL-MTG-008), the actions are below.",
                )
            ],
            actions=[
                Action(
                    "[[kiran.rao]] to add a firmware version panel to [[sys:scada]] by 2026-02-20",
                    "kiran.rao",
                    d("2026-02-20"),
                )
            ],
        ),
        email(
            "COL-EML-015",
            "2026 contract audit - findings",
            "mail-legal",
            "legal-procurement",
            "sofia.russo",
            ["priya.nair", "david.okoye"],
            "2026-04-14 15:30",
            ["compliance", "contract-renewal"],
            "sharing contract audit findings with legal",
            sensitivity=CONF,
            mentions=[
                discusses(
                    "ENT-RPT-012", "The 2026 Contract Compliance Audit report has been published."
                )
            ],
            facts=["audit-finding"],
            actions=[
                Action(
                    "[[priya.nair]] to record the missing notice deadlines in the "
                    "[[sys:contract-registry]] by 2026-04-30",
                    "priya.nair",
                    d("2026-04-30"),
                )
            ],
        ),
        email(
            "COL-EML-016",
            "Kestrel SOW - delivery times",
            "mail-legal",
            "legal-procurement",
            "david.okoye",
            [KS],
            "2026-03-02 11:00",
            ["spare-parts", "vendor-management"],
            "clarifying delivery commitments with a logistics vendor",
            cc=["lena.vogel"],
            thread_id=th_kestrel,
            sensitivity=CONF,
            lead=[
                "Hi [[ext:l.moreau@kestrel.example]], [[lena.vogel]] asked us to confirm the "
                "delivery commitment."
            ],
            mentions=[
                discusses(
                    "ENT-CON-007",
                    "Section 3 of the Kestrel spare parts statement of work is clear on this:",
                )
            ],
            facts=["kestrel-48h"],
        ),
        email(
            "COL-EML-017",
            "RE: Kestrel SOW - delivery times",
            "mail-legal",
            "legal-procurement",
            KS,
            ["david.okoye"],
            "2026-03-03 09:15",
            ["spare-parts", "vendor-management"],
            "a logistics vendor proposing an extension to a second site",
            cc=["lena.vogel"],
            thread_id=th_kestrel,
            parent_id="COL-EML-016",
            sensitivity=CONF,
            lead=[
                "Confirmed, [[D. Okoye]]. [[org:kestrel]] can also cover [[loc:harbor-wind]] "
                "from September if you want to amend the scope."
            ],
        ),
        email(
            "COL-EML-018",
            "Kestrel amendment 1 signed",
            "mail-field",
            "field-service",
            "david.okoye",
            ["lena.vogel", "jonas.weber"],
            "2026-08-20 10:00",
            ["spare-parts"],
            "telling field service that a logistics amendment is signed",
            attachments=["ENT-CON-008"],
            lead=["Hi [[lena.vogel]], the [[org:kestrel]] amendment is signed and attached."],
            facts=["kestrel-amend"],
        ),
        email(
            "COL-EML-019",
            "Brightwater SLA review",
            "mail-gridops",
            "grid-ops",
            "rahul.mehta",
            [BW],
            "2026-01-15 10:00",
            ["customer-sla", "kpi-reporting"],
            "preparing a quarterly service level review with a customer",
            cc=["kiran.rao"],
            sensitivity=CONF,
            lead=["Dear [[ext:s.patel@brightwater.example]], ahead of the quarterly review:"],
            mentions=[
                discusses(
                    "ENT-CON-009", "As set out in the Brightwater GridSight service agreement,"
                )
            ],
            facts=["bw-availability"],
        ),
        email(
            "COL-EML-020",
            "GridSight availability - March 2026",
            "mail-gridops",
            "grid-ops",
            "kiran.rao",
            [BW],
            "2026-04-06 09:30",
            ["customer-sla", "kpi-reporting"],
            "sending a customer the monthly availability figure",
            cc=["rahul.mehta"],
            attachments=["ENT-RPT-004"],
            sensitivity=CONF,
            lead=[
                "Hi [[ext:s.patel@brightwater.example]], the March operations report is attached."
            ],
            facts=["bw-march"],
        ),
        email(
            "COL-EML-021",
            "Q1 2026 results",
            "mail-allhands",
            "legal-procurement",
            "david.okoye",
            ["rahul.mehta", "tomas.lindqvist", "lena.vogel", "priya.nair"],
            "2026-04-20 12:00",
            ["finance"],
            "company update on quarterly results",
            lead=["Hello everyone, a short update on the first quarter."],
            facts=["q1-revenue"],
            extra=["Thank you all for a strong start to the year."],
        ),
        email(
            "COL-EML-022",
            "Renewal reminders - next steps",
            "mail-legal",
            "legal-procurement",
            "sofia.russo",
            ["priya.nair", "tomas.lindqvist"],
            "2026-03-12 14:00",
            ["contract-renewal"],
            "next steps on automating contract renewal reminders",
            mentions=[
                follows_up(
                    "COL-TMS-002",
                    "Following up on our #legal-procurement thread "
                    "about missed renewal dates (COL-TMS-002):",
                )
            ],
            lead=["[[tomas.lindqvist]] agreed to scope this as [[proj:cobalt]]."],
            actions=[
                Action(
                    "[[tomas.lindqvist]] to share a first design draft by 2026-03-31",
                    "tomas.lindqvist",
                    d("2026-03-31"),
                )
            ],
        ),
        email(
            "COL-EML-023",
            "Q2 2026 results",
            "mail-allhands",
            "legal-procurement",
            "david.okoye",
            ["rahul.mehta", "tomas.lindqvist", "lena.vogel", "priya.nair"],
            "2026-07-21 12:00",
            ["finance"],
            "company update on quarterly results",
            lead=["Hello everyone, the second quarter closed last week."],
            facts=["q2-revenue"],
        ),
        email(
            "COL-EML-024",
            "Harbor Wind turbine 7 stop",
            "mail-field",
            "field-service",
            "jonas.weber",
            ["lena.vogel"],
            "2026-05-12 17:40",
            ["field-maintenance"],
            "a technician reporting a turbine stop and repair",
            lead=["[[lena.vogel]], short report from [[loc:harbor-wind]] today."],
            facts=["harbor-incident"],
        ),
        email(
            "COL-EML-025",
            "Quarterly access review reminder",
            "mail-platform",
            "platform-eng",
            "omar.haddad",
            ["tomas.lindqvist", "mei.chen"],
            "2026-07-01 09:00",
            ["security"],
            "reminding system owners about access reviews",
            facts=["access-review"],
            actions=[
                Action(
                    "[[mei.chen]] to review [[sys:fieldops-app]] admin accounts by 2026-07-15",
                    "mei.chen",
                    d("2026-07-15"),
                )
            ],
        ),
        email(
            "COL-EML-026",
            "Beacon pilot feedback round",
            "mail-field",
            "field-service",
            "lena.vogel",
            ["jonas.weber"],
            "2026-07-30 08:00",
            ["mobile-app"],
            "collecting technician feedback on a mobile app pilot",
            mentioned=["mei.chen"],
            lead=[
                "[[jonas.weber]], please collect feedback from the [[proj:beacon]] pilot "
                "crew this week."
            ],
            extra=["[[mei.chen]] will join the feedback call on Friday."],
        ),
    ]
    background = [
        (
            "Password rotation this Friday",
            "mail-allhands",
            "platform-eng",
            "omar.haddad",
            ["rahul.mehta", "priya.nair"],
            "2026-01-09 10:00",
            ["security"],
            "IT reminder that passwords must be rotated",
        ),
        (
            "Office move - floor 3",
            "mail-allhands",
            "legal-procurement",
            "david.okoye",
            ["tomas.lindqvist", "lena.vogel"],
            "2026-02-16 09:00",
            ["social"],
            "logistics of moving teams to a new office floor",
        ),
        (
            "Phishing warning: fake invoice emails",
            "mail-allhands",
            "platform-eng",
            "omar.haddad",
            ["priya.nair", "rahul.mehta"],
            "2026-03-04 11:20",
            ["security"],
            "warning staff about a phishing campaign using fake invoices",
        ),
        (
            "Training sign-up: high-voltage awareness",
            "mail-field",
            "field-service",
            "lena.vogel",
            ["jonas.weber"],
            "2026-03-18 08:10",
            ["safety"],
            "inviting technicians to a safety training course",
        ),
        (
            "Travel policy update",
            "mail-allhands",
            "legal-procurement",
            "sofia.russo",
            ["rahul.mehta", "lena.vogel"],
            "2026-04-01 13:00",
            ["finance"],
            "changes to the company travel and expenses policy",
        ),
        (
            "Invoice query - March",
            "mail-legal",
            "legal-procurement",
            "david.okoye",
            ["priya.nair"],
            "2026-04-08 15:00",
            ["finance", "vendor-management"],
            "an accounts payable query about a vendor invoice",
        ),
        (
            "Grid Ops shift swap request",
            "mail-gridops",
            "grid-ops",
            "kiran.rao",
            ["rahul.mehta"],
            "2026-04-22 18:30",
            ["on-call"],
            "an analyst asking to swap a weekend shift",
        ),
        (
            "GridSight 2026.3 release notes",
            "mail-platform",
            "platform-eng",
            "mei.chen",
            ["tomas.lindqvist", "omar.haddad"],
            "2026-05-05 10:00",
            ["architecture"],
            "summary of a product release for the platform team",
        ),
        (
            "Summer holiday schedule",
            "mail-allhands",
            "legal-procurement",
            "priya.nair",
            ["sofia.russo", "david.okoye"],
            "2026-05-28 09:00",
            ["social"],
            "collecting summer holiday plans to plan cover",
        ),
        (
            "Spare parts stock count",
            "mail-field",
            "field-service",
            "jonas.weber",
            ["lena.vogel"],
            "2026-06-03 16:00",
            ["spare-parts"],
            "results of a warehouse stock count",
        ),
        (
            "On-call handover notes",
            "mail-platform",
            "platform-eng",
            "omar.haddad",
            ["mei.chen"],
            "2026-06-15 09:05",
            ["on-call"],
            "handover notes between on-call engineers",
        ),
        (
            "Grid Ops dashboard access",
            "mail-gridops",
            "grid-ops",
            "anna.berg",
            ["kiran.rao"],
            "2026-07-08 10:30",
            ["security"],
            "request for access to an operations dashboard",
        ),
        (
            "Budget planning 2027 kickoff",
            "mail-allhands",
            "legal-procurement",
            "david.okoye",
            ["rahul.mehta", "tomas.lindqvist", "lena.vogel"],
            "2026-09-15 09:00",
            ["finance"],
            "kicking off next year's budget planning",
        ),
        (
            "Team offsite logistics",
            "mail-platform",
            "platform-eng",
            "tomas.lindqvist",
            ["mei.chen", "omar.haddad"],
            "2026-09-22 14:00",
            ["social"],
            "logistics for a team offsite",
        ),
        (
            "NDA template refresh",
            "mail-legal",
            "legal-procurement",
            "sofia.russo",
            ["priya.nair", "david.okoye"],
            "2026-10-02 11:00",
            ["compliance"],
            "refreshing the standard non-disclosure template",
        ),
    ]
    for offset, (title, box, team, sender, to, at, topics, brief) in enumerate(background):
        plans.append(
            email(f"COL-EML-{27 + offset:03d}", title, box, team, sender, to, at, topics, brief)
        )
    return plans


def teams_threads() -> list[DocPlan]:
    th_nr = "th-teams-north-ridge"
    plans = [
        teams(
            "COL-TMS-001",
            "Voltix notice clause",
            "chan-legal",
            "legal-procurement",
            ["priya.nair", "sofia.russo", "david.okoye"],
            "2026-08-25 15:40",
            ["contract-renewal"],
            "debating a notice clause in a vendor contract",
            sensitivity=CONF,
            lead=["[[sofia.russo]]: before we open talks, can someone confirm the notice terms?"],
            mentions=[
                discusses(
                    "ENT-CON-001",
                    "[[priya.nair]]: checked the Voltix Inverter "
                    "Maintenance Agreement 2025 (ENT-CON-001).",
                )
            ],
            facts=["voltix-notice"],
            extra=["[[david.okoye]]: good, that gives us until the end of the year."],
        ),
        teams(
            "COL-TMS-002",
            "Missed renewal dates",
            "chan-legal",
            "legal-procurement",
            ["sofia.russo", "priya.nair"],
            "2026-03-10 11:05",
            ["contract-renewal"],
            "frustration about renewal dates tracked in spreadsheets",
            lead=[
                "[[S. Russo]]: we nearly missed another renewal date last month.",
                "[[P. Nair]]: we need reminders from a system, not a spreadsheet.",
            ],
        ),
        teams(
            "COL-TMS-003",
            "Renewal scheduler lead time",
            "chan-platform-eng",
            "platform-eng",
            ["tomas.lindqvist", "mei.chen"],
            "2026-04-16 10:20",
            ["contract-renewal", "architecture"],
            "engineers agreeing the lead time for automated reminders",
            mentions=[
                discusses(
                    "ENT-DES-002",
                    "[[tomas.lindqvist]]: per the Renewal Reminder Service Design v2,",
                )
            ],
            facts=["cobalt-reminder"],
            extra=["[[mei.chen]]: makes sense, legal asked for a long runway."],
        ),
        teams(
            "COL-TMS-004",
            "SCADA seat count",
            "chan-legal",
            "legal-procurement",
            ["david.okoye", "priya.nair"],
            "2026-05-06 09:50",
            ["licensing"],
            "checking how many operator seats a software licence includes",
            mentions=[
                discusses(
                    "ENT-CON-004",
                    "[[david.okoye]]: looking at the HelioServe GridView SCADA Licence 2025 now.",
                )
            ],
            facts=["helio-seats"],
        ),
        teams(
            "COL-TMS-005",
            "More GridView seats",
            "chan-grid-ops",
            "grid-ops",
            ["rahul.mehta", "anna.berg", "kiran.rao"],
            "2026-07-02 08:15",
            ["licensing"],
            "operators asking for more licensed seats",
            mentions=[
                discusses(
                    "ENT-CON-005",
                    "[[rahul.mehta]]: the HelioServe GridView SCADA Licence 2026-2028 is signed.",
                )
            ],
            facts=["helio-seats-new"],
            mentioned=[HK],
            extra=[
                "[[anna.berg]]: great, the night shift can finally log in separately.",
                "[[kiran.rao]]: thanks to [[ext:m.keller@helioserve.example]] for the quick "
                "turnaround.",
            ],
        ),
        teams(
            "COL-TMS-006",
            "Retrain schedule",
            "chan-platform-eng",
            "platform-eng",
            ["mei.chen", "omar.haddad"],
            "2026-03-25 13:30",
            ["forecasting"],
            "engineers discussing the model retraining schedule",
            lead=["[[omar.haddad]]: when does the [[sys:forecast-engine]] retrain again?"],
            facts=["atlas-retrain"],
            extra=["[[M. Chen]]: and it finishes well before the day-ahead deadline."],
        ),
        teams(
            "COL-TMS-007",
            "Parallel run looks good",
            "chan-platform-eng",
            "platform-eng",
            ["tomas.lindqvist", "mei.chen"],
            "2026-05-29 17:10",
            ["forecasting"],
            "celebrating results of a parallel run",
            lead=[
                "[[tomas.lindqvist]]: [[proj:atlas]] parallel run numbers are in, "
                "beating the legacy model every day this week."
            ],
        ),
        teams(
            "COL-TMS-008",
            "North Ridge down",
            "chan-grid-ops",
            "grid-ops",
            ["rahul.mehta", "anna.berg", "kiran.rao"],
            "2026-02-03 12:30",
            ["incident-response", "firmware"],
            "live coordination during a site outage",
            mentioned=["jonas.weber"],
            thread_id=th_nr,
            sensitivity=CONF,
            lead=[
                "[[anna.berg]]: [[loc:north-ridge]] is fully offline, all inverters tripped.",
                "[[kiran.rao]]: [[sys:scada]] shows the trips right after the firmware push.",
                "[[rahul.mehta]]: [[jonas.weber]] is driving to site to roll back.",
            ],
            facts=["nr-cause"],
        ),
        teams(
            "COL-TMS-009",
            "Escalation threshold",
            "chan-grid-ops",
            "grid-ops",
            ["rahul.mehta", "kiran.rao"],
            "2026-03-11 09:00",
            ["outage-handling"],
            "discussing when to escalate outages",
            mentions=[
                discusses(
                    "ENT-SOP-002",
                    "[[rahul.mehta]]: reminder that the Outage Handling SOP v2 is now in force.",
                )
            ],
            facts=["sop-escalate"],
        ),
        teams(
            "COL-TMS-010",
            "Offline window for work orders",
            "chan-field-service",
            "field-service",
            ["lena.vogel", "jonas.weber", "marco.silva"],
            "2026-06-24 14:00",
            ["mobile-app"],
            "technicians asking how long the app works without signal",
            lead=["[[marco.silva]]: how long can I work without signal at the remote sites?"],
            facts=["beacon-offline"],
            mentioned=["mei.chen"],
            extra=[
                "[[jonas.weber]]: plenty for a normal rotation.",
                "[[lena.vogel]]: [[mei.chen]] is fixing the remaining sync bugs.",
            ],
        ),
        teams(
            "COL-TMS-011",
            "FieldOps rollout date",
            "chan-field-service",
            "field-service",
            ["lena.vogel", "marco.silva"],
            "2026-08-26 10:00",
            ["mobile-app"],
            "announcing when a mobile app reaches all technicians",
            lead=[
                "[[lena.vogel]]: the pilot went well, so we are rolling out [[FieldKit]] "
                "on the new app."
            ],
            facts=["beacon-launch"],
        ),
        teams(
            "COL-TMS-012",
            "Sync lost my edits",
            "chan-field-service",
            "field-service",
            ["marco.silva", "jonas.weber"],
            "2026-06-30 16:45",
            ["mobile-app"],
            "a technician reporting lost edits after syncing",
            mentions=[
                refers(
                    "KNW-ISS-005",
                    "[[jonas.weber]]: known bug, see issue #7 (KNW-ISS-005) in the FieldOps repo.",
                )
            ],
            lead=["[[M. Silva]]: my checklist edits vanished after the app synced."],
        ),
        teams(
            "COL-TMS-013",
            "February availability miss",
            "chan-grid-ops",
            "grid-ops",
            ["kiran.rao", "rahul.mehta"],
            "2026-03-03 10:10",
            ["customer-sla"],
            "operators noticing a missed availability target",
            sensitivity=CONF,
            mentions=[
                discusses(
                    "ENT-CON-009",
                    "[[kiran.rao]]: this triggers the service "
                    "credit in the Brightwater service agreement.",
                )
            ],
            facts=["bw-feb"],
        ),
        teams(
            "COL-TMS-014",
            "North Ridge post-incident",
            "chan-grid-ops",
            "grid-ops",
            ["anna.berg", "rahul.mehta"],
            "2026-02-04 09:00",
            ["incident-response"],
            "a follow-up message in an incident thread the next morning",
            thread_id=th_nr,
            parent_id="COL-TMS-008",
            sensitivity=CONF,
            lead=["[[A. Berg]]: all strings at [[NRSP]] stable overnight on the old firmware."],
        ),
        teams(
            "COL-TMS-015",
            "Contract Registry demo",
            "chan-platform-eng",
            "platform-eng",
            ["tomas.lindqvist", "omar.haddad"],
            "2026-09-02 15:00",
            ["contract-renewal"],
            "announcing a demo of a new internal tool",
            lead=["[[tomas.lindqvist]]: [[CReg]] demo for legal on Thursday."],
        ),
    ]
    chatter = [
        (
            "chan-general",
            "general",
            ["anna.berg", "jonas.weber"],
            "Lunch on Friday?",
            "2026-01-16 11:30",
            "colleagues planning a team lunch",
        ),
        (
            "chan-general",
            "general",
            ["priya.nair", "mei.chen"],
            "Birthday cake in the kitchen",
            "2026-02-11 14:00",
            "a birthday celebration in the office kitchen",
        ),
        (
            "chan-general",
            "general",
            ["david.okoye", "kiran.rao"],
            "Parking garage closed",
            "2026-03-09 07:50",
            "a closed parking garage and alternatives",
        ),
        (
            "chan-general",
            "general",
            ["omar.haddad", "lena.vogel", "marco.silva"],
            "Coffee machine is fixed",
            "2026-04-02 09:15",
            "a repaired coffee machine",
        ),
        (
            "chan-general",
            "general",
            ["tomas.lindqvist", "sofia.russo"],
            "Hackathon teams",
            "2026-05-14 16:00",
            "forming teams for an internal hackathon",
        ),
        (
            "chan-platform-eng",
            "platform-eng",
            ["mei.chen", "omar.haddad"],
            "Flaky CI again",
            "2026-02-24 10:40",
            "a flaky continuous integration pipeline",
        ),
        (
            "chan-platform-eng",
            "platform-eng",
            ["tomas.lindqvist", "mei.chen"],
            "Laptop refresh",
            "2026-04-27 12:00",
            "a laptop hardware refresh",
        ),
        (
            "chan-field-service",
            "field-service",
            ["jonas.weber", "marco.silva"],
            "Storm warning tomorrow",
            "2026-01-28 17:20",
            "bad weather affecting site visits",
        ),
        (
            "chan-field-service",
            "field-service",
            ["lena.vogel", "jonas.weber"],
            "Van booking",
            "2026-05-19 08:30",
            "booking a service van",
        ),
        (
            "chan-grid-ops",
            "grid-ops",
            ["kiran.rao", "anna.berg"],
            "Night shift snacks",
            "2026-06-11 22:10",
            "snacks for the night shift",
        ),
        (
            "chan-legal",
            "legal-procurement",
            ["sofia.russo", "david.okoye"],
            "Which signature tool?",
            "2026-07-15 10:00",
            "choosing an e-signature tool",
        ),
        (
            "chan-general",
            "general",
            ["rahul.mehta", "lena.vogel"],
            "Charity run sign-up",
            "2026-08-05 12:30",
            "signing up for a charity run",
        ),
        (
            "chan-field-service",
            "field-service",
            ["marco.silva", "lena.vogel"],
            "Timesheet reminder",
            "2026-09-30 16:00",
            "a reminder to submit timesheets",
        ),
        (
            "chan-platform-eng",
            "platform-eng",
            ["omar.haddad", "tomas.lindqvist"],
            "Pager noise last night",
            "2026-10-13 08:05",
            "noisy on-call pages overnight",
        ),
        (
            "chan-general",
            "general",
            ["anna.berg", "priya.nair"],
            "Year-end party venue",
            "2026-11-10 13:00",
            "choosing a venue for the year-end party",
        ),
    ]
    for offset, (chan, team_id, who, title, at, brief) in enumerate(chatter):
        team = {"general": "platform-eng"}.get(team_id, team_id)
        plans.append(
            teams(f"COL-TMS-{16 + offset:03d}", title, chan, team, who, at, ["social"], brief)
        )
    return plans


def meetings() -> list[DocPlan]:
    plans: list[DocPlan] = []
    # Voltix renewal sync (legal-procurement), 3 occurrences.
    vr = ("mtg-voltix-renewal", "legal-procurement", "priya.nair")
    plans += [
        meeting(
            "COL-MTG-001",
            "Voltix renewal sync #1",
            *vr,
            ["rahul.mehta", "sofia.russo", V],
            "2026-09-08 09:00",
            1,
            ["contract-renewal", "vendor-management"],
            "first meeting with a vendor about renewing a maintenance agreement",
            agenda=["Current agreement terms", "Service performance", "Next steps"],
            presenters=["priya.nair"],
            absentees=["david.okoye"],
            attachments=["ENT-CON-001"],
            sensitivity=CONF,
            lead=["[[priya.nair]] walked through the current [[org:voltix]] terms."],
            facts=["voltix-notice"],
            actions=[
                Action(
                    "[[ext:j.okafor@voltix.example]] to send a renewal proposal by 2026-09-30",
                    V,
                    d("2026-09-30"),
                )
            ],
        ),
        meeting(
            "COL-MTG-002",
            "Voltix renewal sync #2",
            *vr,
            ["rahul.mehta", "sofia.russo", "david.okoye", V],
            "2026-10-06 09:00",
            2,
            ["contract-renewal", "vendor-management"],
            "second vendor renewal meeting reviewing a proposal",
            agenda=["Renewal proposal", "Fee indexation", "Notice deadline"],
            presenters=[V],
            sensitivity=CONF,
            lead=["[[J. Okafor]] presented the [[VLX]] renewal proposal."],
            facts=["voltix-deadline"],
            decisions=["Avathon will not accept fee indexation above 2% per year."],
            actions=[
                Action(
                    "[[sofia.russo]] to draft the renewal amendment by 2026-10-27",
                    "sofia.russo",
                    d("2026-10-27"),
                )
            ],
        ),
        meeting(
            "COL-MTG-003",
            "Voltix renewal sync #3",
            *vr,
            ["rahul.mehta", "sofia.russo", "david.okoye", V],
            "2026-11-03 09:00",
            3,
            ["contract-renewal", "vendor-management"],
            "final vendor renewal meeting agreeing terms",
            agenda=["Amendment review", "Decision"],
            presenters=["sofia.russo"],
            sensitivity=CONF,
            facts=["voltix-fee", "voltix-renewal"],
            decisions=["The renewed term keeps the 4-hour critical fault response."],
            actions=[
                Action(
                    "[[priya.nair]] to confirm the outcome to [[org:voltix]] in "
                    "writing by 2026-11-05",
                    "priya.nair",
                    d("2026-11-05"),
                )
            ],
        ),
    ]
    # Atlas steering committee, 4 occurrences.
    at = ("mtg-atlas-steering", "platform-eng", "tomas.lindqvist")
    plans += [
        meeting(
            "COL-MTG-004",
            "Atlas steering committee #1",
            *at,
            ["rahul.mehta", "mei.chen", "anna.berg"],
            "2026-01-20 14:00",
            1,
            ["forecasting", "data-migration"],
            "kick-off of a forecasting migration project",
            agenda=["Scope", "Budget", "Milestones"],
            presenters=["tomas.lindqvist"],
            duration=60,
            lead=["[[tomas.lindqvist]] opened the [[proj:atlas]] kick-off."],
            facts=["atlas-budget"],
            decisions=["Atlas will use the new Forecast Engine for all day-ahead forecasts."],
            actions=[
                Action(
                    "[[mei.chen]] to publish the architecture design by 2026-02-15",
                    "mei.chen",
                    d("2026-02-15"),
                )
            ],
        ),
        meeting(
            "COL-MTG-005",
            "Atlas steering committee #2",
            *at,
            ["rahul.mehta", "mei.chen", "anna.berg", "omar.haddad"],
            "2026-03-17 14:00",
            2,
            ["forecasting"],
            "progress review of a forecasting migration",
            agenda=["Architecture v2", "Go-live date"],
            presenters=["mei.chen"],
            duration=60,
            lead=["[[M. Chen]] presented architecture v2 of [[ATL]]."],
            facts=["atlas-golive"],
            decisions=["The Atlas go-live moves from 2026-05-04 to 2026-06-15."],
            key_dates=[KeyDate("go_live", d("2026-06-15"), "Agreed go-live: 2026-06-15.")],
        ),
        meeting(
            "COL-MTG-006",
            "Atlas steering committee #3",
            *at,
            ["rahul.mehta", "mei.chen", "omar.haddad"],
            "2026-05-12 14:00",
            3,
            ["forecasting"],
            "readiness review before a go-live",
            agenda=["Parallel run", "Cutover plan"],
            absentees=["anna.berg"],
            presenters=["omar.haddad"],
            duration=60,
            lead=["[[omar.haddad]] reported on cutover readiness for the [[sys:forecast-engine]]."],
            actions=[
                Action(
                    "[[omar.haddad]] to book the cutover maintenance window by 2026-05-26",
                    "omar.haddad",
                    d("2026-05-26"),
                )
            ],
        ),
        meeting(
            "COL-MTG-007",
            "Atlas steering committee #4",
            *at,
            ["rahul.mehta", "mei.chen", "omar.haddad", "anna.berg"],
            "2026-06-23 14:00",
            4,
            ["forecasting"],
            "post go-live review of a forecasting migration",
            agenda=["Go-live review", "Legacy retirement"],
            presenters=["rahul.mehta"],
            duration=60,
            facts=["atlas-mape-may", "atlas-switch-off"],
            decisions=["The legacy forecasting service is retired after a 30-day overlap."],
        ),
    ]
    # Incident review board, 3 occurrences.
    ir = ("mtg-incident-review", "grid-ops", "rahul.mehta")
    plans += [
        meeting(
            "COL-MTG-008",
            "Incident review board #1 - North Ridge",
            *ir,
            ["anna.berg", "kiran.rao", "jonas.weber", "omar.haddad"],
            "2026-02-05 10:00",
            1,
            ["incident-response", "firmware"],
            "first review of a solar park outage",
            agenda=["Timeline", "Root cause", "Actions"],
            presenters=["anna.berg"],
            attachments=["ENT-RPT-001"],
            sensitivity=CONF,
            lead=["[[anna.berg]] presented the attached incident timeline."],
            facts=["nr-cause", "nr-duration"],
            actions=[
                Action(
                    "[[jonas.weber]] to inspect all [[NRSP]] inverter strings by 2026-02-12",
                    "jonas.weber",
                    d("2026-02-12"),
                )
            ],
        ),
        meeting(
            "COL-MTG-009",
            "Incident review board #2 - firmware process",
            *ir,
            ["anna.berg", "kiran.rao", "omar.haddad", "lena.vogel"],
            "2026-02-19 10:00",
            2,
            ["incident-response", "firmware"],
            "reviewing the firmware update process",
            agenda=["Vendor RCA", "Rollout process"],
            presenters=["kiran.rao"],
            absentees=["jonas.weber"],
            sensitivity=CONF,
            lead=["[[K. Rao]] summarised the vendor root cause analysis from [[org:voltix]]."],
            facts=["nr-staged"],
            decisions=[
                "Inverter firmware updates need sign-off from Grid Ops and Field "
                "Service before rollout."
            ],
            actions=[
                Action(
                    "[[anna.berg]] to write the inverter firmware rollout SOP by 2026-03-05",
                    "anna.berg",
                    d("2026-03-05"),
                )
            ],
        ),
        meeting(
            "COL-MTG-010",
            "Incident review board #3 - close-out",
            *ir,
            ["anna.berg", "kiran.rao", "lena.vogel"],
            "2026-03-05 10:00",
            3,
            ["incident-response"],
            "closing out an incident review",
            agenda=["Action review", "Close-out"],
            presenters=["anna.berg"],
            optional=["lena.vogel"],
            lead=["All actions from the [[North Ridge]] review are complete."],
            decisions=["The North Ridge incident is closed."],
        ),
    ]
    # Beacon fortnightly review, 3 occurrences.
    br = ("mtg-beacon-review", "field-service", "lena.vogel")
    plans += [
        meeting(
            "COL-MTG-011",
            "Beacon review #1",
            *br,
            ["jonas.weber", "mei.chen", "tomas.lindqvist"],
            "2026-07-07 13:00",
            1,
            ["mobile-app"],
            "first review of a mobile app pilot",
            agenda=["Pilot status", "Offline window"],
            presenters=["mei.chen"],
            mentions=[
                follows_up(
                    "COL-TMS-010",
                    "Following up on the #field-service thread "
                    "about the offline window (COL-TMS-010).",
                )
            ],
            facts=["beacon-pilot"],
            actions=[
                Action(
                    "[[mei.chen]] to fix the lost-edits sync bug by 2026-07-17",
                    "mei.chen",
                    d("2026-07-17"),
                )
            ],
        ),
        meeting(
            "COL-MTG-012",
            "Beacon review #2",
            *br,
            ["jonas.weber", "mei.chen"],
            "2026-07-21 13:00",
            2,
            ["mobile-app"],
            "second review of a mobile app pilot",
            agenda=["Bug status", "Feedback"],
            absentees=["tomas.lindqvist"],
            presenters=["jonas.weber"],
            lead=["[[jonas.weber]] shared pilot feedback from [[HWF]]."],
            decisions=["The [[sys:fieldops-app]] keeps the field-level merge rule."],
        ),
        meeting(
            "COL-MTG-013",
            "Beacon review #3",
            *br,
            ["jonas.weber", "mei.chen", "tomas.lindqvist"],
            "2026-08-04 13:00",
            3,
            ["mobile-app"],
            "go/no-go for a mobile app rollout",
            agenda=["Go/no-go", "Rollout plan"],
            presenters=["lena.vogel"],
            mentions=[
                discusses(
                    "ENT-DES-005",
                    "The team re-checked the FieldOps Offline Sync Design against pilot results.",
                )
            ],
            facts=["beacon-launch"],
            decisions=["[[BCN]] is approved for full rollout."],
            key_dates=[KeyDate("go_live", d("2026-10-01"), "Full rollout starts 2026-10-01.")],
            actions=[
                Action(
                    "[[lena.vogel]] to schedule app training for all technicians by 2026-09-15",
                    "lena.vogel",
                    d("2026-09-15"),
                )
            ],
        ),
    ]
    # Grid Ops weekly, 7 occurrences.
    gw = ("mtg-gridops-weekly", "grid-ops", "rahul.mehta")
    weekly = [
        ("2026-02-02 08:30", "Shift handover and SCADA alarms", [], []),
        ("2026-02-09 08:30", "North Ridge recovery", ["nr-energy"], []),
        ("2026-02-16 08:30", "Alarm noise", [], []),
        (
            "2026-03-02 08:30",
            "February KPIs",
            ["bw-feb"],
            ["A service credit note goes to Brightwater for February."],
        ),
        ("2026-03-09 08:30", "Outage SOP v2", ["sop-escalate"], []),
        ("2026-03-16 08:30", "Lakeside maintenance", [], []),
        ("2026-03-23 08:30", "Atlas readiness for Grid Ops", [], []),
    ]
    notes = {
        1: ("jonas.weber", "[[jonas.weber]] confirmed every inverter string is back online."),
        5: ("lena.vogel", "[[lena.vogel]] will provide two technicians for the outage window."),
        6: ("mei.chen", "[[mei.chen]] will demo the new forecast views to the shift leads."),
    }
    for offset, (when, topic, facts, decisions) in enumerate(weekly):
        mentioned_person, note = notes.get(offset, (None, None))
        plans.append(
            meeting(
                f"COL-MTG-{14 + offset:03d}",
                f"Grid Ops weekly - {topic}",
                *gw,
                ["kiran.rao"] if offset == 2 else ["anna.berg", "kiran.rao"],
                when,
                offset + 1,
                ["kpi-reporting"],
                f"weekly operations meeting about {topic.lower()}",
                agenda=[topic, "Open actions"],
                presenters=["kiran.rao"],
                duration=30,
                absentees=["anna.berg"] if offset == 2 else [],
                mentioned=[mentioned_person] if mentioned_person else [],
                facts=facts,
                decisions=decisions,
                lead=[f"[[rahul.mehta]] chaired the weekly; focus this week: {topic}."],
                extra=[note] if note else [],
            )
        )
    return plans
