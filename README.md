# avathon-hiring-challenge

## Problem Statement - S2
Gen AI for Enterprise Documents

A company drowning in unstructured
content (contracts, reports, SOPs,
emails) needs AI to extract, classify,
summarize, or answer questions.

## Problem Description
My company has unstructured data falling into and limited to the following categories -
a. Collaboration - Emails, Teams Channels, Meeting Summaries
b. Enterprise - Contracts, SOPs, Reports, Design-Docs
c. Knowledge Repositories - Github, Sharepoint, Confluence

We want to create an application for our internal users so that they can -
1. Get filtered documents based on their semantic/fts search query.
2. Get summarised answers (with attached references) for their semantic queries based on the documents.

This we need to deliver by setting up a Knowledge Graph to efficiently query the network of documents (connected based on metadata-tags generated) and feeding this to a well coordinated Agentic AI workflow (with RAG if required) to efficiently query and process all the information recieved from documents corresponding to filtered doc-ids. The Agentic flow should be state-managed and users should be able to revert/modify at any step or jump to any previous step.

## Application Features
1. SSO based Auth for our company's internal users. Currently support Username/Password based Auth since we don't have SSO in place. Store the Auth records in DB.
2. For every user, we get information on access to specfic Email groups, Teams channels, Meetings, Github repos, Sharepoint folders, Confluence pages, etc. through a common portal which maps users to these access-items (We assume it to be stored efficiently in a table for now).
3. Users can do private/public searches on this tool. Private creating a session only visible to them and public session being visible to everyone.
4. Users get to see most common public searches, their search history / summarizations.
5. On every session, users get to select/adjust filders like Author, Date, Scope (Global/Team/Personal), File format, etc. and on the basis of that query/summarize results.
6. While using agents to query/summarize results, they get to do Human In The Loop modifications (/Auto-Approve). The queries cannot go out of scope of professional usage.
7. On the basis of type of document/data category(a/b/c from previous section), one of the agent decides on hyperparameter configs adjuting to sensitivity of doc type. eg. for team channels users might need less specific results, but for contracts/reports/SOPs users will require deterministic/precise results.

## Interfaces
1. Login Page
2. Home Page -
* On the left pane, we show User history, where user can select any of previous history to continue search on. It also gives a button to start a new session.
* On the right/main pane, user get to select the filters(Author/Date/Scope/File-Format), and run seach based on toggle button selections - Public/Private, Semantic/FTS. Then they get an option to further generate a summary if required by them. For the Agentic flow they get to see the main steps and intermediate results and give commands on each step / auto-approve (They also get to jump to any previous step and resume from their i.e. state-mangement). On the right pane itself, user also get option to add file to specifically run their search/summarization on.

## Assumptions
1. Data is already dumped into a local folder and extracted from that to create KNowlege Graph / Vector DB.
2. Authentication is done based on an auth table in the DB (since we don't have cloud setup)

## Tech Stack
* Python (with Ollama, Langgraph, Langsmith, Streamlit)
* SQL
* Cypher
* Neo4J
* Postgres (with tsvector, pgvector)
* Docker


## Additional Requirements
1. Create sample unstructured data of each type dumped into a local folder (assumably from Teams Graph APIs/Sharepoint/Github/Confluence). Assume email threads are summarized and stored properly and likewise for all data categories.
2. Create test runners on sample queries (at least 20) and build proper inferencing mechanism to test the LLM answers. Select the right metrics for it. These will be used in the end for demo.
3. Create proper telemetry, model analytics tables/dumps so that we can trace logs and model performances. Also record Precision@k,
Recall@k, and faithfulness for RAG.
4. Application built is robust, efficient, scalable and follows strict development design rules.
