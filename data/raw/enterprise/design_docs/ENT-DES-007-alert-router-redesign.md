# Alert Router Redesign

Status: approved. Version: 1.

Author: Omar Haddad. Reviewers: Anna Berg, Tomas Lindqvist.

Approver: Tomas Lindqvist.

## Context

After the North Ridge alarm flood, the Alert Router needs deduplication.

The current alarm system generates excessive notifications, leading to operator fatigue and missed critical issues. This redesign aims to streamline routing logic, ensuring only essential alerts reach the control room. By filtering out redundant signals, we improve response times and reduce operational stress.

## Design

The Alert Router suppresses duplicate alarms raised within a 10-minute window.

## Components

- Alert Router

## Decisions

- Alarm deduplication happens before routing to on-call.

## Open questions

This document outlines the proposed changes to alarm prioritization and escalation paths. It details how new thresholds will be applied to distinguish between minor fluctuations and severe operational deviations. The goal is to create a more focused alert environment that supports safer and more efficient decision making.
