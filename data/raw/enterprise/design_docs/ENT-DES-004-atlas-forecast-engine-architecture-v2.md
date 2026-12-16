# Atlas Forecast Engine Architecture v2

Status: approved. Version: 2.

Author: Mei Chen. Reviewers: Tomas Lindqvist, Rahul Mehta.

Approver: Tomas Lindqvist.

## Context

Project Atlas replaces the legacy forecasting service with the FCE.

The proposed architecture aims to centralize data ingestion and preprocessing to support consistent forecasting workflows. This design prioritizes modularity, enabling independent scaling of components while maintaining clear interfaces between data collection, model execution, and output delivery for operational decision support.

## Design

Project Atlas go-live is scheduled for 2026-06-15.

Project Atlas targets a day-ahead forecast error (MAPE) below 4.5%.

The Forecast Engine retrains its models nightly at 02:00 UTC.

Target go-live: 2026-06-15.

## Components

- Forecast Engine
- Telemetry Ingest

## Decisions

- Atlas runs the legacy and new models in parallel for 30 days.

## Open questions

By separating concerns into distinct layers, the system allows for easier maintenance and future expansion. The focus remains on reliability and transparency, ensuring that generated predictions can be traced back to their underlying inputs and assumptions, thus supporting informed planning and resource allocation strategies.
