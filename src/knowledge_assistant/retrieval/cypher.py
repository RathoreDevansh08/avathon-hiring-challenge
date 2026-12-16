"""The fixed, parameterized Cypher behind the graph templates (spec/DATA-MODEL.md §9).

The LLM never writes Cypher, and no user value is ever formatted into these strings: they are
assembled once at import time from constants, and every value is a `$parameter`.

Rules applied by every query:
- ACL on every Document / ActionItem / Decision node on the path (`access_item_ids` property).
- Supernode guard: never expand *through* a Topic / Organization / Container of degree > 50.
- Bounded work: <= 3 hops, a LIMIT per hop, and a 2 s transaction timeout (set by the runner).
- Index-backed starts: key lookups or per-label seeks, never an AllNodesScan.
"""

from knowledge_assistant.ingestion import Role


def acl(var: str) -> str:
    """ACL predicate for one node variable."""
    return f"any(a IN {var}.access_item_ids WHERE a IN $acl)"


# DATA-MODEL §9 path predicate, verbatim.
PATH_ACL = (
    "all(n IN nodes(p) WHERE NOT (n:Document OR n:ActionItem OR n:Decision) "
    "OR any(a IN n.access_item_ids WHERE a IN $acl))"
)

ENTITY_LABELS = ("Organization", "Project", "System", "Component", "Product", "Location")
DOC_ENTITY_RELS = "ABOUT|PARTY|MENTIONS_ORG"
DOC_SHARED_RELS = "HAS_TOPIC|ABOUT|PARTY|MENTIONS_ORG"

# Role (DATA-MODEL §2) -> the Person<->Document relationship that projects it (DATA-MODEL §7).
ROLE_RELATIONSHIPS: dict[Role, str] = {
    Role.AUTHOR: "AUTHORED",
    Role.CONTRIBUTOR: "CONTRIBUTED",
    Role.LAST_EDITOR: "EDITED",
    Role.SENDER: "SENT",
    Role.RECIPIENT: "SENT_TO",
    Role.CC: "SENT_TO",
    Role.MENTIONED: "MENTIONS_PERSON",
    Role.PARTICIPANT: "POSTED_IN",
    Role.ORGANIZER: "ORGANIZED",
    Role.ATTENDEE: "ATTENDED",
    Role.ABSENTEE: "INVITED",
    Role.PRESENTER: "PRESENTED",
    Role.OWNER: "OWNS",
    Role.SIGNATORY: "SIGNED",
    Role.APPROVER: "APPROVED",
    Role.REVIEWER: "REVIEWED",
    Role.ASSIGNEE: "ASSIGNED",
}
PERSON_DOC_RELS: tuple[str, ...] = tuple(sorted(set(ROLE_RELATIONSHIPS.values())))

# One index seek per entity label (uniqueness constraint on entity_id), unioned.
ENTITY_SEEK = (
    "CALL () {\n"
    + "\n  UNION\n".join(
        f"  MATCH (e:{label}) WHERE e.entity_id IN $entity_ids RETURN e" for label in ENTITY_LABELS
    )
    + "\n}\n"
)

_DOC_DATE_RANGE = (
    "($date_from IS NULL OR d.event_at >= $date_from) "
    "AND ($date_to IS NULL OR d.event_at < $date_to)"
)
_SUB_TYPES = "($sub_types = [] OR d.sub_type IN $sub_types)"
_DOC_FIELDS = "d.doc_id AS doc_id, d.title AS title, d.sub_type AS sub_type, d.event_at AS event_at"
_NAME = "coalesce(n.doc_id, n.name, n.label, n.display_name, n.id)"
_PATH_FIELDS = (
    f"[n IN nodes(p) | {_NAME}] AS path_nodes, "
    "[r IN relationships(p) | [type(r), "
    "coalesce(startNode(r).doc_id, startNode(r).name, startNode(r).label, "
    "startNode(r).display_name, startNode(r).id)]] AS path_rels"
)

# --- related_docs / graph expansion: one hop per query, frontier-at-a-time ------------------

EXPAND_LINKS = f"""
UNWIND $frontier AS fid
MATCH (s:Document {{doc_id: fid}})
WHERE {acl("s")}
CALL (s) {{
  MATCH p = (s)-[r]-(d:Document)
  WHERE type(r) IN $link_types AND d.doc_id <> s.doc_id AND {PATH_ACL}
  RETURN r, d
  ORDER BY d.event_at DESC
  LIMIT $per_node
}}
RETURN s.doc_id AS src, type(r) AS rel, startNode(r) = s AS forward,
       d.doc_id AS dst, d.sub_type AS sub_type
LIMIT $per_hop
"""

# Shared Topic / entity neighbours. The degree check happens *before* expanding out of `x`,
# so a supernode is never traversed.
EXPAND_SHARED = f"""
UNWIND $frontier AS fid
MATCH (s:Document {{doc_id: fid}})
WHERE {acl("s")}
CALL (s) {{
  MATCH (s)-[r1:{DOC_SHARED_RELS}]->(x)
  WITH x, r1, coalesce(x.degree, COUNT {{ (x)--() }}) AS degree
  WHERE degree <= $max_degree
  MATCH (x)<-[:{DOC_SHARED_RELS}]-(d:Document)
  WHERE d.doc_id <> s.doc_id AND {acl("d")}
  RETURN x, r1, d, degree
  LIMIT $per_node
}}
RETURN s.doc_id AS src, d.doc_id AS dst, d.sub_type AS sub_type, type(r1) AS via,
       x:Topic AS is_topic, degree, coalesce(x.label, x.name, x.topic_id, x.entity_id) AS through
LIMIT $per_hop
"""

# --- docs_by_entity / timeline --------------------------------------------------------------

DOCS_BY_ENTITY = (
    ENTITY_SEEK
    + f"""
MATCH (d:Document)-[r:{DOC_ENTITY_RELS}]->(e)
WHERE {acl("d")}
  AND ($roles = [] OR coalesce(r.role, CASE type(r) WHEN 'MENTIONS_ORG' THEN 'mentioned'
       ELSE 'subject' END) IN $roles)
  AND {_SUB_TYPES} AND {_DOC_DATE_RANGE}
RETURN {_DOC_FIELDS}, type(r) AS rel, coalesce(r.role, '') AS role,
       coalesce(e.name, e.entity_id) AS anchor, coalesce(r.confidence, 1.0) AS confidence
ORDER BY confidence DESC, d.event_at DESC, d.doc_id
LIMIT $limit
"""
)

TIMELINE = (
    ENTITY_SEEK
    + f"""
MATCH (d:Document)-[r:{DOC_ENTITY_RELS}]->(e)
WHERE {acl("d")} AND {_DOC_DATE_RANGE}
WITH d, collect(type(r))[0] AS rel, collect(coalesce(e.name, e.entity_id))[0] AS anchor
RETURN {_DOC_FIELDS}, rel, anchor
ORDER BY d.event_at ASC, d.doc_id
LIMIT $limit
"""
)

# --- docs_by_person / people_for ------------------------------------------------------------

DOCS_BY_PERSON = f"""
MATCH (pn:Person {{person_id: $person_id}})
MATCH (pn)-[r]-(d:Document)
WHERE type(r) IN $rel_types AND {acl("d")}
  AND (type(r) <> 'SENT_TO' OR coalesce(r.kind, 'to') IN $sent_to_kinds)
  AND {_SUB_TYPES} AND {_DOC_DATE_RANGE}
RETURN {_DOC_FIELDS}, type(r) AS rel, startNode(r) = pn AS forward,
       coalesce(r.kind, '') AS kind, coalesce(pn.display_name, pn.person_id) AS anchor
ORDER BY d.event_at DESC, d.doc_id
LIMIT $limit
"""

_PEOPLE_RETURN = """
RETURN pn.person_id AS person_id, coalesce(pn.display_name, pn.person_id) AS name,
       collect(DISTINCT [type(r), coalesce(r.kind, '')]) AS rels,
       count(DISTINCT d) AS weight, collect(DISTINCT d.doc_id)[..5] AS doc_ids
ORDER BY weight DESC, name
LIMIT $limit
"""

PEOPLE_FOR_DOC = (
    f"""
MATCH (d:Document {{doc_id: $doc_id}})
WHERE {acl("d")}
MATCH (pn:Person)-[r]-(d)
WHERE type(r) IN $rel_types
"""
    + _PEOPLE_RETURN
)

# People are reached only through docs the caller can see (WORKS_ON is derived from all docs,
# so following it could reveal invisible work).
PEOPLE_FOR_ENTITY = (
    ENTITY_SEEK
    + f"""
MATCH (d:Document)-[:{DOC_ENTITY_RELS}]->(e)
WHERE {acl("d")}
WITH DISTINCT d
LIMIT $per_hop
MATCH (pn:Person)-[r]-(d)
WHERE type(r) IN $rel_types
"""
    + _PEOPLE_RETURN
)

# --- outcomes -------------------------------------------------------------------------------

_DECISION_WHERE = f"""
WHERE {acl("d")} AND {acl("x")}
  AND ($date_from IS NULL OR x.decided_at >= $date_from)
  AND ($date_to IS NULL OR x.decided_at < $date_to)
  AND ($containers = [] OR EXISTS {{
        MATCH (d)-[:IN]->(c:Container) WHERE c.container_id IN $containers }})
"""
_DECISION_RETURN = """
RETURN x.id AS id, coalesce(x.text, '') AS text, x.decided_at AS decided_at,
       d.doc_id AS doc_id, d.title AS doc_title, anchor
ORDER BY x.decided_at DESC, x.id
LIMIT $limit
"""

DECISIONS = (
    """
MATCH (d:Document)-[:DECIDED]->(x:Decision)
WITH d, x, null AS anchor
"""
    + _DECISION_WHERE
    + _DECISION_RETURN
)

DECISIONS_BY_ENTITY = (
    ENTITY_SEEK
    + """
CALL (e) {
  MATCH (x:Decision)-[:ABOUT]->(e)
  MATCH (d:Document)-[:DECIDED]->(x)
  RETURN d, x
  UNION
  MATCH (d:Document)-[:ABOUT|PARTY|MENTIONS_ORG]->(e)
  MATCH (d)-[:DECIDED]->(x:Decision)
  RETURN d, x
}
WITH d, x, collect(DISTINCT coalesce(e.name, e.entity_id))[0] AS anchor
"""
    + _DECISION_WHERE
    + _DECISION_RETURN
)

_ACTION_WHERE = f"""
WHERE {acl("d")} AND {acl("x")}
  AND ($status IS NULL OR x.status = $status)
  AND ($due_from IS NULL OR x.due >= $due_from)
  AND ($due_to IS NULL OR x.due <= $due_to)
  AND ($owner IS NULL OR EXISTS {{ MATCH (x)-[:ASSIGNED_TO]->(:Person {{person_id: $owner}}) }})
"""
_ACTION_RETURN = """
OPTIONAL MATCH (x)-[:ASSIGNED_TO]->(o:Person)
RETURN x.id AS id, coalesce(x.text, '') AS text, x.status AS status, x.due AS due,
       d.doc_id AS doc_id, d.title AS doc_title, o.person_id AS owner_person_id,
       o.display_name AS owner_name, anchor
ORDER BY x.due ASC, x.id
LIMIT $limit
"""

ACTION_ITEMS = (
    """
MATCH (d:Document)-[:HAS_ACTION]->(x:ActionItem)
WITH d, x, null AS anchor
"""
    + _ACTION_WHERE
    + _ACTION_RETURN
)

ACTION_ITEMS_BY_ENTITY = (
    ENTITY_SEEK
    + """
CALL (e) {
  MATCH (x:ActionItem)-[:ABOUT]->(e)
  MATCH (d:Document)-[:HAS_ACTION]->(x)
  RETURN d, x
  UNION
  MATCH (d:Document)-[:ABOUT|PARTY|MENTIONS_ORG]->(e)
  MATCH (d)-[:HAS_ACTION]->(x:ActionItem)
  RETURN d, x
}
WITH d, x, collect(DISTINCT coalesce(e.name, e.entity_id))[0] AS anchor
"""
    + _ACTION_WHERE
    + _ACTION_RETURN
)

# --- structure ------------------------------------------------------------------------------

THREAD_OR_SERIES = f"""
MATCH (s:Document {{doc_id: $doc_id}})
WHERE {acl("s")}
CALL (s) {{
  MATCH p = (s)-[:IN_THREAD]->(:Thread)<-[:IN_THREAD]-(d:Document)
  WHERE {PATH_ACL}
  RETURN d, 'thread' AS via, p
  LIMIT $per_hop
  UNION
  MATCH (s)-[:IN]->(c:MeetingSeries)
  WHERE coalesce(c.degree, COUNT {{ (c)--() }}) <= $max_degree
  MATCH p = (s)-[:IN]->(c)<-[:IN]-(d:Document)
  WHERE {PATH_ACL}
  RETURN d, 'series' AS via, p
  LIMIT $per_hop
  UNION
  MATCH p = (s)-[:NEXT_IN_SERIES*1..3]-(d:Document)
  WHERE {PATH_ACL}
  RETURN d, 'series' AS via, p
  LIMIT $per_hop
  UNION
  MATCH p = (s)
  RETURN s AS d, 'self' AS via, p
}}
WITH d, via, p
ORDER BY length(p)
WITH d, collect(via)[0] AS via, collect(p)[0] AS p
RETURN {_DOC_FIELDS}, via, length(p) AS hops, {_PATH_FIELDS}
ORDER BY d.event_at ASC, d.doc_id
LIMIT $limit
"""

VERSION_CHAIN = f"""
MATCH (s:Document {{doc_id: $doc_id}})
WHERE {acl("s")}
MATCH p = (s)-[:SUPERSEDES*0..3]-(d:Document)
WHERE {PATH_ACL}
WITH d, p
ORDER BY length(p)
WITH d, collect(p)[0] AS p
RETURN {_DOC_FIELDS}, d.version AS version, coalesce(d.is_latest, false) AS is_latest,
       length(p) AS hops, {_PATH_FIELDS}
ORDER BY d.event_at ASC, d.doc_id
LIMIT $limit
"""

# Graph-anchored ranking for a named container ("#grid-ops"): docs IN it, newest first.
DOCS_IN_CONTAINER = f"""
MATCH (c:Container {{container_id: $container_id}})
MATCH (d:Document)-[:IN]->(c)
WHERE {acl("d")}
RETURN {_DOC_FIELDS}, 'IN' AS rel, coalesce(c.name, c.container_id) AS anchor
ORDER BY d.event_at DESC, d.doc_id
LIMIT $limit
"""
