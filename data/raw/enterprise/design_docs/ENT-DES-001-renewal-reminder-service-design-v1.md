# Renewal Reminder Service Design v1

Status: superseded. Version: 1.

Author: Tomas Lindqvist. Reviewers: Priya Nair.

## Context

The renewal scheduler sends the first reminder 60 days before a contract's notice deadline.

This document outlines the initial architecture for an automated system that sends timely reminders to customers before their service agreements expire. The goal is to reduce manual workload and ensure consistent communication, helping the team maintain high retention rates without relying on individual memory or ad hoc processes.

## Components

- Renewal Scheduler

## Open questions

The proposed solution integrates with existing customer records to identify upcoming deadlines and trigger notifications through preferred channels. It will support configurable lead times and message templates, allowing staff to adjust the tone and frequency of outreach based on customer segment and historical response patterns.
