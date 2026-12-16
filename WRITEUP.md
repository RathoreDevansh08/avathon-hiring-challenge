# Enterprise Knowledge Assistant: Technical Write-Up

**AVATHON | AI Intelligence Challenge**<br>
**Name:** Devansh Rathore  **Scenario S2:** Gen AI for Enterprise Documents

---

## 1. Problem & Domain

Company knowledge is spread across emails, Teams chats, meeting notes, contracts, SOPs, reports, GitHub, SharePoint and Confluence. Finding a simple fact can mean opening ten documents in five tools. An example is *"What is the notice period in the Voltix contract, and who agreed to it?"*.

I built an assistant that does two things:

1. **Search** returns the right documents for a question. It respects filters such as author, date, team and format.
2. **Summarise** writes a short answer in which every sentence links to the passage it came from.

**Why this is a good AI opportunity.** Most of this content is unstructured text. Keyword search can't connect "the Voltix renewal" in an email to the contract it refers to. Language models can read text, pull out facts (people, dates, decisions, action items) and write answers. They can also make things up, so the system has to keep them tied to real sources.

**Why this track and approach.** The task is about enterprise documents, so the design is retrieval-augmented generation (RAG): the model only answers from passages we retrieve. It adds two pieces:

- **A knowledge graph** links documents to people, projects and each other. This answers relational questions like "which meetings did Rahul attend about Voltix?".
- **An agent workflow with human review** lets a user check and correct the plan, the sources and the answer before accepting it.

## 2. Approach & Algorithm Decisions

| Decision | What I chose | Alternative considered | Why I rejected it |
|---|---|---|---|
| **Finding passages** | **Hybrid search**: keyword search (Postgres full-text) plus meaning-based vector search, merged with Reciprocal Rank Fusion (RRF) | Vector search only | Vector search misses exact terms like contract IDs, product codes and names. Keyword search misses paraphrases. Using both covers both cases. |
| **Merging the two result lists** | **RRF**, which combines lists by rank position | A weighted sum of raw scores | The two score types are on different scales. A weighted sum needs tuning and breaks when the data changes. RRF needs no tuning. |
| **Re-ordering the top results** | A small **cross-encoder** reranker (MiniLM) that reads question and passage together | Asking the LLM to rank passages | The LLM is slower, costs API calls per query, and is less consistent. The cross-encoder runs locally in milliseconds. |
| **Splitting documents** | **Structure-aware chunks**: about 400 tokens, following sections; emails and chats split by groups of messages | Fixed-size windows | Fixed windows cut clauses and conversations in half, so answers lose context and speakers. |
| **Connecting documents** | A **Neo4j knowledge graph** queried only through fixed, pre-written query templates | Letting the LLM write graph queries itself ("text-to-Cypher") | LLM-written queries can be wrong or unsafe and are hard to secure. Fixed templates take only validated IDs and always apply access control. |
| **Extracting facts** (people, dates, decisions) | LLM extraction, then a check that every fact **appears word-for-word** in the source | Trusting the LLM's output as is; rule-based name recognition | Unchecked output lets made-up facts into the graph. Rules can't detect things like "decided" or "owns this action item". |
| **Access control** | Built **into every database and graph query** (a user only ever sees items they have access to) | Search everything, then hide forbidden results afterwards | Filtering afterwards can leak content through counts, summaries or bugs. Filtering inside the query means forbidden documents are never read. |
| **Orchestration** | **LangGraph** state machine with checkpoints saved in Postgres: guardrail → understand question → choose settings → three specialist agents → merge → answer → verify | One big "retrieve and answer" prompt | The spec requires users to pause, edit, rewind and resume at any step. That needs saved state per step, which a single prompt can't give. |
| **Settings per document type** | An agent proposes settings (strictness, number of results, creativity) per category, **clamped to safe ranges** | Letting the LLM set them freely | Contracts and SOPs must be precise (temperature 0). Chats can be looser. Fixed bounds keep a bad suggestion from making contract answers creative. |
| **Hallucination control** | A **verify step** checks each claim against its cited passage and revises the answer once if support falls below 80% | Trusting citations as written | Models sometimes cite a source that doesn't say what they claim. |
| **Model hosting** | Open-weight model (Qwen) via a hosted API, swappable through one setting | Running the model locally with Ollama | Local generation was too slow on a laptop for multi-step agent runs. The provider layer still supports Ollama. |

## 3. Results & Error Analysis

**Evaluation set:** 24 in-scope questions with known correct documents, 4 access-control probes and 12 out-of-scope questions, over 203 synthetic "Avathon" documents.

| Metric (search: hybrid + graph + rerank, top 5) | Result |
|---|---|
| Recall@5 (relevant documents found in the top 5) | **59 / 72 = 82%** |
| Questions with at least one relevant document in the top 5 | **23 / 24** |
| Questions where every relevant document was found | **17 / 24** |
| Access-control leaks (restricted user asking about contracts and outages) | **0 / 4** |

**Honest caveats:**

- **Not a true held-out set.** The evaluation set was written together with the synthetic data.
- **Seeded extraction.** For this run, fact extraction came from the ground-truth file instead of the LLM, because of free-tier API limits. These numbers therefore measure search and the graph, not extraction quality.
- **No answer-quality scores.** I have not yet measured answer quality: faithfulness, citation accuracy and the refusal rate on out-of-scope questions.

**Where it fails and why:**

- **Chatty documents outrank the source** (*"What is the notice period for the Voltix agreement?"*, 1 of 4 found). Many emails discuss the notice period. They beat the contract and its supporting docs on word overlap. Giving authoritative document types a boost for factual questions would help.
- **Questions about dates** (*"Which contracts expire in 2027?"*, 2 of 4 found). Text search can't compare dates. The answer needs a structured "expiry date" filter, which only the agent path extracts.
- **Structured facts in conversation** (*"Which action items does Sofia own?"*, 1 of 2 found). Action items live inside meeting notes and emails. They are better answered by the action-items lookup tool than by passage ranking.
- **A broken test question.** One question's text is truncated by a formatting error in the test file (0 of 2 found). It is a test-data bug, not a model failure.
- **Over-filtering in the agent (found and fixed during testing).** The question-understanding step guessed filters that were too narrow. It labelled a SharePoint maintenance plan an "enterprise report", which hid every relevant passage, so summaries said "Not found" while search worked. The fix: if the guessed filters match nothing the user can see, they are dropped, keeping only the user's own filters.

## 4. Production & Limitations

**Production consideration: cost and rate limits of the LLM.** One summary takes about 5–8 model calls (guardrail, understanding, up to three specialists, answer, verify). On the free tier this hit the 100-requests-per-day cap within a few test runs.

For production I would:

- move to a paid or self-hosted model
- cache answers for repeated public questions
- use a smaller, cheaper model for the guardrail and verify steps
- track per-user cost (token counts are already logged per call)

Retries and a concurrency limit are already configurable.

**Limitation to fix before real deployment: authentication and access sync.** Login today is username and password stored in our own table. Document access comes from a static table loaded at setup. A real deployment needs:

- **company single sign-on (SSO)** instead of local passwords
- **live sync of permissions** from Microsoft 365, GitHub and Confluence

Otherwise someone removed from a channel could still see its content until the next manual reload. Before trusting the system with real data, I would also:

- run the evaluation on real, held-out documents with LLM extraction switched on
- measure answer faithfulness
