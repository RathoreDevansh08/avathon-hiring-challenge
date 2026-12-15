# Spec: sample-data

Module id: `sample-data` · Package: `knowledge_assistant.sample_data` · Depends on: platform · Status: **Approved** (2026-12-15)

## Objective

Provide a realistic, reproducible synthetic corpus for the company **Avathon** (decided 2026-12-15; all people, vendors, customers and figures are fictional) that covers all three data categories. It is shaped as if exported from Microsoft Graph (mail, Teams, meetings), SharePoint, GitHub and Confluence, already summarized and cleaned (README assumption). The corpus contains **planted facts** that cross document boundaries, so golden queries have known correct answers and known relevant doc ids.

## Requirements

### Scenario
- `scenario.yaml` (committed) defines the world: about 12 people across 4 teams (Grid Ops, Platform Eng, Legal & Procurement, Field Service), 3–4 projects, 3 vendors/contracts, systems, and dated events across 2025–2026.
- `planted_facts.yaml` lists about 40 facts (e.g. "Vendor Voltix contract renewal notice period is 90 days"). Each fact names the doc ids that must contain it. Some facts deliberately span categories, e.g. a contract clause (b) discussed in a Teams thread (a) and implemented in a repo README (c).

### Corpus (≈ 200 docs), under `data/raw/<category>/<source>/`

| Category | Source | ~Count | Formats |
|---|---|---|---|
| collaboration | email_threads (summarized) | 40 | `.json` |
| collaboration | teams_channels | 30 | `.json` (channel, messages[]) |
| collaboration | meeting_summaries | 20 | `.md` |
| enterprise | contracts | 12 | `.pdf`, `.docx` |
| enterprise | sops | 15 | `.md`, `.docx` |
| enterprise | reports | 15 | `.pdf`, `.md` |
| enterprise | design_docs | 15 | `.md` |
| knowledge | github (README / issues / PRs) | 25 | `.md`, `.json` |
| knowledge | sharepoint | 15 | `.docx`, `.pdf` |
| knowledge | confluence | 15 | `.html`, `.md` |

- Every file has a sidecar `<file>.meta.json`:
  ```json
  {"doc_id": "ENT-CON-003", "title": "...", "category": "enterprise", "source_system": "sharepoint",
   "sub_type": "contract", "format": "pdf", "authors": ["priya.nair"], "team": "legal-procurement",
   "created_at": "2025-11-03T10:12:00Z", "updated_at": "...", "access_item_ids": ["sp-legal-contracts"],
   "thread_id": null, "references": ["ENT-SOP-007"], "sensitivity": "confidential"}
  ```
- Distractors: near-duplicate docs, superseded versions (v1 vs v2 of an SOP), and noisy chit-chat in Teams. These make precision measurable.

### Seed data (`data/seed/`)
`teams.yaml`, `users.yaml` (username, display name, email, team, demo password supplied via `.env`, never committed in plain text), `access_items.yaml` (id, kind: `email_group | teams_channel | meeting | github_repo | sharepoint_folder | confluence_space`, owning team, name), and `user_access.yaml` (user → access_item ids). At least one user is restricted (e.g. a contractor without legal access) to demo the ACL.

### Generator and validator
- `generate`: builds docs from the scenario with the LLM (`smart` tier, local Ollama by default) using fixed prompts, then renders formats. Planted facts are inserted by the template, not left to the model, so a weaker local model can't drop them. The generator then renders formats (PDF via `reportlab`, DOCX via `python-docx`). It runs **once**. The output is committed and is the source of truth.
- `validate` (runs in CI): every file has valid metadata (Pydantic), doc ids are unique, every `access_item_id`, author and team exist in the seed, every planted fact string is found in its listed docs, and every category/source count is within ±20% of the target.

## Success Criteria

- [ ] `sample_data validate --root data` exits 0 on the committed corpus.
- [ ] All 10 sources and ≥ 5 file formats are present.
- [ ] ≥ 40 planted facts, ≥ 8 of them spanning 2+ categories.
- [ ] ≥ 1 restricted user whose ACL excludes ≥ 1 doc that would otherwise match a golden query.
- [ ] The company is "Avathon". No real person, vendor or customer names.

## Boundaries (module-specific)

- Ask first: regenerating or editing the committed corpus after `evaluation` baselines exist.
- Never: commit seed passwords in plain text.
