# Telemetry Data Lake

Status: rejected. Version: 1.

Author: Mei Chen. Reviewers: Omar Haddad.

Approver: Tomas Lindqvist.

## Context

The initial concept aimed to consolidate raw sensor streams into a centralized repository. This approach prioritized immediate volume over long term usability. Stakeholders expressed concerns about the lack of clear data governance. The proposed architecture did not adequately address how historical records would be managed or validated over time.

## Components

- Telemetry Ingest

## Open questions

Reviewers highlighted significant gaps in the security model for sensitive operational metrics. The design failed to define clear access controls for different user groups. Without robust encryption standards, the system posed unnecessary risks. These deficiencies led to the formal rejection of the proposal during the final evaluation phase.
