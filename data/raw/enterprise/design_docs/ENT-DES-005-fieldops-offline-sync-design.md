# FieldOps Offline Sync Design

Status: approved. Version: 1.

Author: Mei Chen. Reviewers: Lena Vogel, Tomas Lindqvist.

Approver: Tomas Lindqvist.

## Context

Beacon needs OfflineSync for remote sites.

Field teams often operate in areas with unstable or absent network coverage. This document outlines the technical approach for creating and managing work orders while offline. The goal is to ensure continuous workflow without interrupting daily operations during connectivity gaps.

## Design

The FieldOps app keeps up to 14 days of work orders available offline.

Offline edits in the FieldOps app are merged with a last-writer-wins rule per field.

The Beacon pilot runs at Harbor Wind Farm with 12 technicians.

## Components

- Offline Sync
- FieldOps App

## Decisions

- Conflicts are resolved per field, not per work order.

## Open questions

The proposed solution relies on local data storage to cache active tasks and user input. Changes made in the field will queue automatically for synchronization. This design prioritizes data integrity and conflict resolution when the device reconnects to the central platform.
