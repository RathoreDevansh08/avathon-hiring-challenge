# SCADA Integration via OPC UA

Status: approved. Version: 1.

Author: Anna Berg. Reviewers: Omar Haddad.

Approver: Rahul Mehta.

## Context

The current monitoring infrastructure relies on proprietary interfaces that limit flexibility and increase maintenance overhead. To improve operational efficiency, the system will adopt a widely recognized open standard for data exchange. This shift ensures broader compatibility with existing software tools and simplifies future upgrades without extensive reengineering.

## Components

- GridView SCADA

## Open questions

Implementing the new protocol requires careful mapping of legacy signals to standardized data structures. Engineers must verify that all critical operational parameters are correctly translated and remain accessible during normal and abnormal conditions. This groundwork supports reliable performance and facilitates seamless integration across the broader control environment.
