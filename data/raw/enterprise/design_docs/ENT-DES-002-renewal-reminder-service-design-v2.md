# Renewal Reminder Service Design v2

Status: approved. Version: 2.

Author: Tomas Lindqvist. Reviewers: Priya Nair, Mei Chen.

Approver: Sofia Russo.

## Context

Cobalt adds a RenewalScheduler to the CReg.

Manual tracking of contractual obligations often leads to missed deadlines and administrative bottlenecks. As the portfolio expands, the need for a reliable, automated system to monitor expiration dates becomes critical. This design outlines a robust framework to ensure timely notifications without human intervention or error.

## Design

The renewal scheduler sends the first reminder 120 days before a contract's notice deadline.

Renewal reminders go to the contract owner by email and to #legal-procurement in Teams.

## Components

- Renewal Scheduler
- Contract Registry

## Decisions

- Reminders are calculated from the notice deadline, not the expiry date.

## Action items

- Omar to provision the scheduler queue by 2026-05-01

## Open questions

The proposed solution integrates seamlessly with existing operational databases to detect upcoming renewal windows. By triggering alerts well before critical milestones, the system allows stakeholders sufficient time to review terms and initiate negotiations. This approach minimizes risk and maintains compliance across all active agreements.
