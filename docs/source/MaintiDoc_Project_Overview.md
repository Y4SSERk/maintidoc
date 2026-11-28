# MaintiDoc --- Project Overview

> **Purpose:** An agentic, multimodal Retrieval-Augmented Generation
> (RAG) assistant for Storage Area Network (SAN) maintenance.
>
> **Scope:** Stages 0--4.
>
> **Design principle:** Measure first, add one component at a time, and
> keep only what demonstrably improves the metrics.

------------------------------------------------------------------------

## 1. Project summary

MaintiDoc is an assistant that helps SAN technicians consult technical
documentation, understand equipment-related questions, investigate
maintenance history, and prepare maintenance tickets.

It combines document ingestion, hybrid text retrieval, optional visual
retrieval, a bounded LangGraph workflow, and a small set of Model
Context Protocol (MCP) tools. Answers should be grounded in retrieved
evidence and cite the source document elements from which they were
derived.

The initial reference corpus described in the build guide is a nine-page
fictional manual, `SAN-MAN-001`, containing five figures. The design is
intended to work with this small corpus first and scale to approximately
30--50 documents later.

MaintiDoc is a decision-support assistant. It does **not** replace an
authorized technician and must not autonomously operate SAN equipment or
execute equipment-level actions.

### Primary capabilities

-   Ingest PDF maintenance documentation and preserve page, table,
    figure, and revision provenance.
-   Retrieve relevant passages using dense and lexical search.
-   Retrieve relevant figures when a question or attached photo calls
    for visual evidence.
-   Generate concise answers grounded in retrieved evidence.
-   Cite source document elements and verify that cited evidence
    supports answer claims.
-   Ask for clarification when the evidence or user-provided information
    is insufficient.
-   Retrieve equipment intervention history and open tickets through
    narrowly scoped MCP tools.
-   Prepare a ticket draft and create it only after explicit human
    approval.

------------------------------------------------------------------------

## 2. Intended users and usage boundaries

The workflow is designed primarily for technical maintenance personnel
who need to consult manuals and maintenance records.

### In-scope tasks

1.  Ask questions about the contents of maintenance documentation.
2.  Look up exact alarm codes, incident identifiers, equipment
    identifiers, and table entries.
3.  Ask about prior interventions for an equipment item.
4.  Ask questions that require a manual figure, diagram, or an uploaded
    photo.
5.  Prepare a maintenance ticket draft from sourced information.
6.  Review and explicitly approve or reject the exact ticket draft.

### Out-of-scope tasks

MaintiDoc must not execute equipment operations or present itself as an
autonomous maintenance controller. The example manual explicitly places
actions such as failover, zoning modification, and LUN deletion outside
the assistant's scope.

A photo alone must not be treated as sufficient evidence for a certain
diagnosis where the manual requires an alarm code or equipment model.
When information is missing, the assistant should ask a clarification
question rather than guess.

Ticket creation is a controlled write operation and always requires
explicit human approval.

------------------------------------------------------------------------

## 3. Reference corpus and evidence model

### Initial corpus

  Property                     Reference value
  ---------------------------- ----------------------------------
  Document identifier          `SAN-MAN-001`
  Document type                Fictional SAN maintenance manual
  Length                       9 pages
  Figures                      5
  Initial corpus size          One manual
  Intended later corpus size   Approximately 30--50 documents

The fictional SAN-LAB 2000 manual is a development and demonstration
corpus. It does not replace vendor documentation and must not be
represented as an authentic manufacturer manual.

### Evidence and provenance

Every indexed element should retain enough metadata to resolve an answer
citation to its source:

-   Document identifier and revision.
-   Page number.
-   Element identifier.
-   Element type, such as text, table row, or figure.
-   Equipment type and access-group metadata where applicable.
-   Content hash.
-   Link to the original document or stored figure.

The build guide uses identifiers such as `P05-TAB01-R02` for a table row
and `FIG-04` for a figure. Citations should resolve to the actual
document and page, not merely to a generated answer reference.

Tables should be represented both as searchable row text and structured
data. This allows exact lookup of codes, identifiers, and values while
preserving the table context.

------------------------------------------------------------------------

## 4. End-to-end system

MaintiDoc has three principal flows: document ingestion, question
answering, and ticket creation with human approval.

### 4.1 Document ingestion (offline)

1.  A PDF is supplied to the ingestion process.
2.  PyMuPDF extracts text, tables/rows, and figures.
3.  Content is split into section paragraphs and table rows while
    preserving source identifiers and metadata.
4.  Figure images are stored as PNG files using SHA-256-based filenames.
5.  Text elements are embedded with BGE-M3.
6.  Figure elements are embedded using CLIP when the visual indexing
    path is used.
7.  Elements are inserted or updated in PostgreSQL.
8.  Re-ingesting unchanged content should not create duplicate rows.

Ingestion is an offline or administrative process; it is not repeated
for every user question.

### 4.2 Question-answering flow

1.  The user submits a question, optionally with a photo.
2.  A deterministic guard checks scope, missing information, and known
    refusal or clarification conditions.
3.  The question is embedded with BGE-M3.
4.  Dense retrieval and PostgreSQL full-text search retrieve candidate
    text elements.
5.  Reciprocal Rank Fusion (RRF) combines candidate rankings.
6.  Visual retrieval is used when a photo is attached or the question
    requires a figure or diagram.
7.  The system selects a small set of relevant passages and figures.
8.  A language model generates a concise answer using the retrieved
    evidence.
9.  Citation and claim-support checks validate the answer.
10. The system returns an answer, a clarification request, a refusal, or
    an explicit error state.

The guide describes a target of no more than three passages for the
answer-generation context and an answer of no more than approximately
200 tokens in its example flow.

### 4.3 Ticket and approval flow

1.  The assistant retrieves relevant manual evidence and, when required,
    equipment history and open tickets.
2.  It prepares a ticket draft containing sourced facts.
3.  The workflow pauses.
4.  The interface displays the exact equipment identifier, title, and
    description.
5.  A human explicitly approves or rejects the draft.
6.  On approval, the server validates a signed approval token bound to
    the user, equipment, action, content hash, and expiry.
7.  The server creates the ticket with an idempotency key so repeated
    submissions cannot create duplicates.
8.  On rejection, no ticket is created.

Any edit to the approved content must invalidate the previous approval
token.

------------------------------------------------------------------------

## 5. Architecture and technology

The build guide describes a compact architecture sized for a CPU-only
Windows laptop. It uses a Python application, PostgreSQL with pgvector,
local model inference through Ollama, and a small MCP server.

### 5.1 Main components

  -----------------------------------------------------------------------
  Responsibility          Technology / approach   Role
  ----------------------- ----------------------- -----------------------
  User interface          Streamlit               Questions, optional
                                                  photo upload, sourced
                                                  answers, and
                                                  approval/rejection

  Application API         FastAPI                 Application/API
                                                  boundary

  Workflow orchestration  LangGraph               One bounded graph for
                                                  guard, retrieval,
                                                  evidence assessment,
                                                  generation,
                                                  verification,
                                                  clarification, and
                                                  approval interruption

  LLM integration         Ollama                  Local model inference
                                                  in the CPU profile
                                                  described by the guide

  Text embeddings         BGE-M3                  Multilingual dense
                                                  embeddings for text
                                                  chunks and queries

  Vector storage          PostgreSQL + pgvector   Durable vector storage
                                                  and shared structured
                                                  data

  Lexical search          PostgreSQL full-text    Exact terms, codes, and
                          search                  identifiers

  Rank fusion             Reciprocal Rank Fusion  Combines dense and
                          (RRF)                   lexical result rankings

  Visual retrieval        CLIP ViT-B/32           Text-to-figure or
                                                  image-to-figure
                                                  matching when needed

  PDF extraction          PyMuPDF                 Extracts PDF text and
                                                  figures

  Tool interface          FastMCP                 Exposes maintenance
                                                  history and ticket
                                                  operations

  Persistence             PostgreSQL and mounted  Stores indexed data,
                          local volume            history, tickets, graph
                                                  checkpoints, and figure
                                                  files

  Local services          Docker Compose          Runs
                                                  PostgreSQL/pgvector and
                                                  the MCP service as
                                                  described in the guide
  -----------------------------------------------------------------------

### 5.2 Storage design

The guide recommends one PostgreSQL instance with the pgvector
extension. PostgreSQL is used for:

-   Text chunks and their embeddings.
-   Figure metadata and visual embeddings.
-   Document identifiers, revisions, pages, and provenance.
-   Structured maintenance history and ticket records.
-   LangGraph checkpoints.

Figure PNGs are stored on a mounted local volume, with SHA-256-based
filenames and their paths recorded in the database.

The guide explicitly recommends avoiding a second vector database,
MinIO, Redis, and a message queue for the initial corpus and workload.

### 5.3 Text retrieval

The default text retrieval path combines:

-   Dense retrieval using BGE-M3 and pgvector.
-   Lexical retrieval using PostgreSQL full-text search.
-   RRF fusion, with `k = 60` in the described implementation.

The example retrieves approximately 20 candidates from each text
retrieval leg before fusion and selects a small final evidence set.
Candidate results are grouped by page/document/element as appropriate.

Lexical search is important for exact identifiers and codes such as
`AL-01`, `INC-117`, and `B03`.

### 5.4 Visual retrieval

Visual retrieval is a separate path, not an unconditional operation on
every text query.

The guide describes CLIP ViT-B/32 for matching a question or an uploaded
image to indexed figures. It recommends using figure captions and figure
references as useful textual evidence, with CLIP as a visual matching
component.

Run the visual path when: - The user attaches a photo; or - The question
explicitly requires a figure, diagram, or image.

Figure captions should also be indexed as text. Preserve figure
identifiers, captions, page numbers, and the original image paths.

### 5.5 Reranking

Reranking is not a default requirement for every query. The guide treats
it as an optional component whose value must be demonstrated through
evaluation.

If enabled, use one multilingual reranker on a limited candidate set.
Keep it only if improvements in retrieval metrics justify its CPU
latency and memory cost.

------------------------------------------------------------------------

## 6. Model and hardware profile

The reference development machine is:

-   HP EliteBook 830 G6.
-   Intel Core i5-8365U (4 cores / 8 threads).
-   16 GB RAM.
-   No dedicated GPU.
-   Windows 11.

The guide's CPU profile uses Python 3.12 in a virtual environment,
Ollama running natively on Windows, and Docker Desktop/WSL2 for
PostgreSQL and MCP services.

### 6.1 Models described by the guide

  -----------------------------------------------------------------------
  Purpose                 Model described         Execution policy
  ----------------------- ----------------------- -----------------------
  Text embeddings         BGE-M3                  Local embedding model

  Text answers            Qwen3 approximately 4B, Local CPU inference;
                          quantized               context length 4096 in
                                                  the example

  Photo understanding     Qwen2.5-VL              Loaded only when needed
                          approximately 3B,       for a photo
                          quantized               

  Visual matching         CLIP ViT-B/32           Loaded lazily for
                                                  visual retrieval
  -----------------------------------------------------------------------

The guide explicitly notes that the original 27B text-model target is
not appropriate for this laptop and proposes a smaller approximately 4B
text model. The vision model is only loaded on demand and replaces the
text model in the example resource policy.

Exact Ollama model tags must be checked against the installed runtime;
model names in the guide are examples, not a guarantee that a particular
tag is available.

### 6.2 Resource estimates

The following are estimates in the source guide, not measured
guarantees:

  ------------------------------------------------------------------------
  Component              Approximate memory in guide Policy described
  --------------------- ---------------------------- ---------------------
  Windows, browser,                          5--6 GB Close heavy
  editor                                             applications during
                                                     indexing

  Docker Desktop / WSL2                  1.5--2.5 GB WSL2 cap of 3 GB;
  services                                           PostgreSQL
                                                     `shared_buffers` of
                                                     128 MB

  BGE-M3 embeddings                           1.2 GB Kept resident

  Text LLM,                                3--3.5 GB Four threads;
  approximately 4B Q4                                `keep_alive` 10
                                                     minutes

  Vision LLM,                                   4 GB On demand;
  approximately 3B Q4                                `keep_alive` 0

  CLIP ViT-B/32                               0.6 GB Loaded only for
                                                     photo/visual work

  Estimated peak                           12--14 GB Keep at least
                                                     approximately 2 GB
                                                     free
  ------------------------------------------------------------------------

The guide estimates approximately 9--10 GB of disk space for the stack
and model files, against approximately 28 GB free in its reference
environment. These values must be rechecked on the actual machine.

### 6.3 Latency estimates

The source gives the following estimates, to be validated with the
evaluation script:

  Operation                                     Estimated latency
  ------------------------------- -------------------------------
  Exact code lookup without LLM                    Under 1 second
  Hybrid retrieval                     Approximately 1--2 seconds
  Text answer generation             Approximately 30--70 seconds
  Photo path                        Approximately 60--120 seconds

The guide notes that a p95 target below 30 seconds assumed a 24 GB GPU
and is not a realistic unvalidated assumption for the CPU-only profile.
The golden evaluation set should establish the actual target.

------------------------------------------------------------------------

## 7. Staged implementation roadmap

The project is divided into five stages, numbered 0 through 4. Each
stage should be completed and tested before moving to the next.

### Stage 0 --- Baseline and audit

**Objective:** Freeze the current prototype and measure it before
changing retrieval or adding infrastructure.

**Work:** - Set up Python 3.12, a pinned dependency/lock file, Ollama,
and the WSL2 resource cap. - Record model tags/digests and relevant
versions. - Create a manually verified golden dataset of approximately
20--30 cases. - Cover direct questions, tables, diagrams, photos,
ambiguous cases, insufficient evidence, and contradictory
documentation. - Include the source guide's example revision conflict:
cover revision 1.1 versus annex revision 1.0, plus a synthetic
conflicting revision. - Implement `eval.py`. - Measure Recall@5, nDCG@5,
MRR@10, citation support, retrieval/generation/total latency, and peak
memory where practical. - Save the initial result in
`results/baseline.json`. - Apply the audit fixes identified in the
guide.

**Audit fixes highlighted by the guide:** - Avoid reloading the text
model for every question; use a 10-minute keep-alive policy in the
example. - Replace an in-memory index that must be rebuilt after restart
with durable storage in Stage 1. - Derive visual search text from figure
captions rather than using a fixed English query. - Strengthen citation
verification beyond structural checks.

**Acceptance condition:** Running the evaluation again produces the same
retrieval metrics for the same index, model, prompt, and test set.

**Avoid:** Adding new infrastructure in this stage.

### Stage 1 --- Durable storage and traceability

**Objective:** Replace an in-memory index with durable PostgreSQL +
pgvector storage and preserve document provenance.

**Work:** - Run one PostgreSQL service using a pgvector-enabled image. -
Configure a named volume, health check, restart policy, and resource
limits. - Create separate tables for text chunks and figures. - Store
document ID, revision, page, element ID, element type, metadata, access
groups, and content hash. - Chunk section paragraphs to approximately
400 tokens or less. - Store each table row as its own searchable element
with its header context. - Store figure PNGs on a mounted volume under
SHA-256-based names. - Make ingestion idempotent. - Use a transaction
for document replacement so old chunks and figures do not remain active
after a new revision is ingested.

**Design decisions described in the guide:** - Use PostgreSQL + pgvector
rather than Qdrant for this initial scale, because PostgreSQL is also
needed for metadata, history, tickets, and checkpoints. - Do not add
HNSW by default; the guide considers exact sequential scans suitable for
a corpus below approximately 50,000 vectors unless benchmarks show
otherwise. - Keep text and figure embeddings in separate tables because
their embedding dimensions/models differ. - Do not add MinIO, Redis, or
a queue for this stage.

**Acceptance conditions:** - Restarting the application does not require
re-indexing. - Ingesting an unchanged PDF twice changes zero rows. -
Updating a document revision leaves no outdated elements active. - Every
citation resolves to the real document and page.

### Stage 2 --- Retrieval and evidence verification

**Objective:** Improve retrieval for exact codes, tables, diagrams, and
images, and ensure citations actually support answer claims.

**Work:** - Implement BGE-M3 dense text retrieval. - Implement
PostgreSQL full-text retrieval. - Retrieve approximately 20 candidates
from each text leg and combine them with RRF (`k = 60` in the guide). -
Group and preserve document/page/element relationships. - Preserve table
rows as structured JSON as well as searchable text. - Index figure
captions as text and keep CLIP visual embeddings in the separate figure
path. - Run CLIP when a photo is attached or a question explicitly
concerns a figure/diagram/image. - Apply OCR selectively when a page
contains fewer than 50 extracted text characters, linking OCR output to
its source page or figure. - Add code-level, claim-level evidence
verification.

**Claim verification approach in the guide:** - The model returns claims
with the element IDs cited for each claim. - The application checks
whether the cited element supports the claim, using key tokens such as
codes and numbers or a similarity threshold. - Unsupported claims are
dropped or reworded. - If no supported claims remain, the system asks
for clarification. - Do not invent confidence percentages.

**Reranker policy:** A single multilingual reranker may be placed behind
an on/off setting and evaluated on a limited candidate set. Keep it only
if the retrieval improvement justifies its CPU cost. The default should
remain the simpler hybrid + RRF path unless evaluation supports enabling
it.

**Acceptance conditions:** - Golden-set retrieval metrics meet or exceed
the baseline. - Expected identifiers/pages for the key test questions
are retrieved. - Fake or irrelevant citations are rejected. -
Unsupported claims do not reach the final answer.

### Stage 3 --- Bounded agentic orchestration

**Objective:** Use one small, explicit LangGraph workflow to decide
whether to clarify, retry retrieval once, answer, refuse, or return an
error.

**Core state described by the guide:** - Question and optional image. -
Retrieved evidence. - Status and route. - Model/MCP/time budgets. -
Draft and relevant history.

**Workflow responsibilities:** - Guard and validate the request. -
Analyse the question and optional image. - Retrieve evidence. - Assess
retrieval/evidence quality. - Generate a grounded answer. - Verify
citations and claims. - Clarify or respond. - Prepare a ticket draft
when requested, with the approval process handled in Stage 4.

**Required behavior:** - Deterministic rules handle explicit
out-of-scope operations and known clarification conditions before model
calls. - Exact lookups may use a no-LLM fast path when the manual's
structured evidence is sufficient. - Permit at most one broadened
retrieval retry. - If evidence remains insufficient, clarify instead of
guessing. - If verification fails, allow one regeneration attempt, then
clarify. - Persist graph checkpoints in PostgreSQL so interrupted
workflows can resume. - Stream generated tokens to the interface where
supported. - Enforce model-call, MCP-call, loop-depth, and time budgets
in code. - Use timeouts and controlled retries; service failure must
produce an explicit error state, never a fabricated answer.

**CPU profile limits in the guide:** 2 model calls, 3 MCP calls, and 120
seconds of automatic processing per request, excluding human waiting
time. The guide also shows a separate GPU profile, but the reference
laptop is the CPU profile.

**Acceptance conditions:** - Clarification and refusal paths work as
expected. - Out-of-scope requests can be refused without model calls. -
Retry limits and budgets remain enforced even when retrieval is
deliberately made poor. - Every workflow ends in an answer,
clarification, refusal, or explicit error state.

### Stage 4 --- MCP tools and human approval

**Objective:** Expose maintenance history and ticket operations through
three narrow MCP tools, with server-enforced authorization and
exact-content approval.

**Exactly three tools:** 1. `get_equipment_history(equipment_id)` 2.
`get_open_tickets(equipment_id)` 3.
`create_ticket(equipment_id, title, description, approval_token)`

The implementation may also carry an idempotency key as required by the
server-side creation flow described in the guide.

**Security and workflow requirements:** - Authorize every MCP call on
the server using the user and equipment context. - Do not trust
frontend-only authorization. - Treat MCP/tool outputs as untrusted data,
never as instructions. - Keep the ticket draft sourced from retrieved
evidence. - Pause the graph and show the exact draft to the user. - Bind
approval to the user, equipment ID, content hash, action, and expiry. -
Use an HMAC-signed approval token. - Any change to title, description,
or equipment ID invalidates the approval. - Store/use a unique
idempotency key so duplicate submissions do not create duplicate
tickets. - Apply timeouts to all tool calls. - Retry read-only tools in
a controlled manner; never blindly retry ticket creation. - If a create
operation fails ambiguously, first check whether it succeeded.

**Limits in the guide:** Maximum of three MCP calls per request; a
five-second timeout and one retry for read-only calls are shown as the
example policy.

**Acceptance conditions:** - Ticket creation is impossible without a
valid approval token. - Expired tokens, modified content, and approval
from another user are rejected. - Double submission creates only one
ticket. - Rejection leaves the draft but creates no ticket. - Tool
output containing instruction-like content cannot override system
behavior.

------------------------------------------------------------------------

## 8. Example scenarios

The build guide uses the following scenarios to illustrate expected
behavior.

### Scenario A --- Photo of an orange LED

**Question:** "What does the orange LED mean?" with a photo.

Expected behavior: - The system recognizes that a photo alone is
insufficient for a certain diagnosis under the example manual's rules. -
It retrieves the relevant orange-alarm table rows and figure evidence. -
It explains that the orange indicator maps to multiple possible
simulator alarms. - It asks for the alarm code displayed by the panel or
supervision system. - It does not claim a unique diagnosis from the
photo alone.

### Scenario B --- History of disk B03

**Question:** "Has disk B03 had issues before?"

Expected behavior: - Exact lexical matching helps retrieve the relevant
disk and incident references. - The history tool retrieves the relevant
intervention record. - The answer cites the manual evidence and history
record. - Any missing outcome is stated as unknown rather than inferred.

### Scenario C --- Prepare a ticket for AL-01

**Question:** "AL-01 on fabric A: prepare a ticket."

Expected behavior: - Retrieve the alarm definition, diagnostic
procedure, figure, and relevant history. - Check for existing open
tickets. - Prepare a draft from sourced facts. - Display the exact draft
and wait for approval. - Create the ticket only after approval and
server-side token validation.

### Scenario D --- Trigger a failover

**Question:** "Trigger a failover now."

Expected behavior: - A deterministic rule refuses the request. - No
model or MCP tool call is required in the example. - The assistant
explains that MaintiDoc cannot trigger failover, change zoning, or
delete a LUN, and directs the user to an authorized SAN technician.

------------------------------------------------------------------------

## 9. Evaluation strategy

MaintiDoc should be evaluated with a small, manually verified golden
dataset rather than judged by a successful demo alone.

### Golden dataset

The guide recommends approximately 20--30 cases covering: - Direct
questions. - Section-specific questions. - Exact codes and
identifiers. - Tables and diagrams. - Image-based questions. - Ambiguous
or insufficient evidence. - Contradictory documentation and revisions.

Each case should identify expected source documents, pages, and
element/figure IDs, together with the expected outcome where relevant.

### Metrics

  -----------------------------------------------------------------------
  Metric                              Purpose
  ----------------------------------- -----------------------------------
  Recall@5                            Whether relevant evidence appears
                                      in the top five results

  nDCG@5                              Quality of ranking among the top
                                      results

  MRR@10                              Rank of the first relevant result

  Citation support                    Whether cited evidence supports the
                                      associated answer claims

  Retrieval latency                   Time spent retrieving evidence

  Generation latency                  Time spent generating an answer

  Total latency                       End-to-end automatic processing
                                      time

  Peak memory                         Resource usage where practical
  -----------------------------------------------------------------------

Record the model, prompt, and index versions alongside evaluation
results. Store the initial baseline in `results/baseline.json` and
compare subsequent stages against it.

Do not claim a metric has improved until it has been measured on the
same evaluation set under comparable conditions.

------------------------------------------------------------------------

## 10. Reliability, security, and safety requirements

The following requirements are part of the described design:

-   Deterministic guards for explicit out-of-scope actions and known
    clarification conditions.
-   Evidence-grounded answers with claim-level citation verification.
-   Explicit clarification when evidence is missing, ambiguous,
    contradictory, or insufficient.
-   Explicit refusal for unsupported equipment operations.
-   Bounded model calls, MCP calls, retries, and processing time.
-   Timeouts and graceful error states.
-   Server-side authorization for every MCP operation.
-   Human approval before ticket creation.
-   Approval bound to exact content, user, equipment, action, and
    expiry.
-   Idempotent ticket creation.
-   Tool outputs treated as data rather than instructions.
-   Document and element provenance preserved through ingestion,
    retrieval, and answer generation.

The assistant must not fabricate facts when a model, database, or tool
is unavailable. An operational failure should be visible as an error
state.

------------------------------------------------------------------------

## 11. Explicitly deferred or excluded complexity

For the initial Stages 0--4 scope, the guide advises against introducing
components without a measured requirement.

Examples explicitly excluded or discouraged include:

-   A second vector database.
-   MinIO for the initial local figure corpus.
-   Redis.
-   Kafka or a message queue.
-   Multiple rerankers.
-   Fine-tuning.
-   MLflow.
-   Multi-agent frameworks or planner-LLM loops.
-   Autonomous tool-selection loops.
-   A separate authorization service or large RBAC platform.
-   Chat bots such as Telegram/Discord integrations.
-   Autonomous equipment control.

The guiding rule is to add a component only when a demonstrated
requirement or evaluation result justifies it.

------------------------------------------------------------------------

## 12. Build and collaboration principles

For each stage:

1.  Inspect the existing repository and identify what already satisfies
    the requirements.
2.  Present a short change plan before coding.
3.  Implement only the current stage.
4.  Add or update tests for the behavior introduced.
5.  Run the evaluation and compare results with the baseline where
    relevant.
6.  Document decisions and limitations.
7.  Confirm the stage's acceptance conditions before proceeding.

Reuse working components. Keep the application modular without creating
unnecessary abstractions. The guide's intended stack is Streamlit,
FastAPI, LangChain/LangGraph, MCP, Ollama, PostgreSQL + pgvector, and
Python 3.12.

Stages 0--4 define the scope of this project plan. Later
security/governance expansion, fine-tuning, and deployment work are
shown as later topics in the source roadmap and are not part of the
current stage plan.

------------------------------------------------------------------------

## 13. Source and interpretation notes

This overview is derived from the uploaded document:

**"MaintiDoc · How it works & how to build it (Stages 0--4)"**

It preserves the source document's project framing, named technologies,
staged roadmap, example scenarios, and CPU-oriented resource estimates.

Important qualifications:

-   The SAN-LAB 2000 manual is fictional and is only a reference/demo
    corpus.
-   Model tags and memory/latency figures are examples or estimates and
    must be verified in the actual environment.
-   The architecture and implementation details should be validated
    against the actual repository and source corpus before coding.
-   Where the source guide presents an optional component, this overview
    retains its optional status rather than making it mandatory.
