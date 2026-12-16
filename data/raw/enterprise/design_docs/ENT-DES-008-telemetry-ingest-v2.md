# Telemetry Ingest v2

Status: approved. Version: 2.

Author: Omar Haddad. Reviewers: Mei Chen.

Approver: Tomas Lindqvist.

## Context

The TI pipeline reads from SCADA.

The existing data ingestion routes were not built to handle the increased volume of sensor readings required for real-time monitoring. As the fleet expanded, delays in processing began to affect the accuracy of operational dashboards and automated alerts.

## Design

Telemetry Ingest v2 processes 50,000 SCADA points per second.

Raw SCADA telemetry is retained for 24 months.

## Components

- Telemetry Ingest
- GridView SCADA

## Open questions

To resolve these constraints, the architecture team evaluated several approaches for scaling the telemetry backend. The focus shifted toward improving throughput without overhauling the entire infrastructure, ensuring that current systems remained stable during the transition.
