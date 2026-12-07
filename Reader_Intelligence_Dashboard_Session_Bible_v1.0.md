# Reader Intelligence Dashboard --- Session Bible

**Document version:** 1.0\
**Prepared:** November 8, 2026\
**Project repository:** `C:\Projects\reading-intelligence-dashboard`\
**Knowledge cutoff:** Latest project evidence available in the working
history through October 22, 2026\
**Status:** Research and prototype foundations established; Reader DNA
scoring baseline frozen; profile/dashboard implementation remains the
next major product step.

> **Purpose of this document:** Give a fresh AI session enough verified
> project context to continue the Reader Intelligence Dashboard without
> reconstructing prior conversations. This is a working handoff, not a
> replacement for source code, tests, architecture documentation, or the
> actual data files. Where the historical record does not establish a
> fact, this document says so rather than guessing.

------------------------------------------------------------------------

## 1. Executive summary

The Reader Intelligence Dashboard is a reusable reading-analytics
product built around readers' Goodreads data. It is intended to turn a
reader's personal reading history and to-read list into useful,
explainable insights: reading patterns, semantic book communities,
reader preference and exploration signals, book recommendations,
unfinished-series awareness, and shareable/Instagram-ready outputs.

The project began as a Goodreads ingestion and reading dashboard effort
and evolved into a more ambitious reader-intelligence prototype. Its
core technical direction is:

1.  Ingest Goodreads public shelf data through its RSS feeds.
2.  Preserve source data and normalize it into a canonical
    reader/book/reading-record/shelf model.
3.  Derive reading status from evidence rather than assuming that every
    imported record has a reliable status.
4.  Build semantic representations of books using sentence embeddings
    and curated metadata.
5.  Group semantically related books into communities using a similarity
    graph and Leiden clustering.
6.  Combine a reader's interactions with those communities into separate
    preference, avoidance, and exploration signals, with evidence
    strength made visible.
7.  Use those signals to build interpretable reader profiles and
    eventually power recommendations and a user-facing dashboard.

The project has already demonstrated that Goodreads RSS ingestion can
work across multiple public profiles and that the semantic-community and
Reader DNA experiments can produce useful prototype outputs. The current
emphasis should be on productizing and explaining the existing
results---not rebuilding validated ingestion, embeddings, clustering, or
scoring without a specific reason.

## 2. Product vision and intended users

### 2.1 Product goal

Build a reusable reading intelligence tool that accepts a reader's
Goodreads data and produces a personal, useful view of their reading
life.

### 2.2 Intended capabilities

-   Import books from a reader's public Goodreads shelves.
-   Retain all imported books, including records whose reading status is
    uncertain.
-   Distinguish read, currently reading, to-read, and
    unknown/needs-confirmation records.
-   Help readers understand their reading patterns and interests.
-   Identify semantic book communities that are more meaningful than
    broad bookstore genres alone.
-   Derive separate signals for established preference, exploration, and
    supported avoidance.
-   Recommend books using both reader evidence and book-to-book semantic
    relationships.
-   Identify unfinished series and potentially useful seasonal reading
    suggestions.
-   Produce polished, shareable content suitable for Instagram.
-   Remain reusable by people other than the original developer.

### 2.3 Product principles

-   **Retain, don't silently discard:** Imported books remain in the
    system even when their status is uncertain.
-   **Evidence over assumptions:** Do not infer that a book was read
    from `date_added`; it is not reading history.
-   **Separate signals:** Preference, exploration, and avoidance are
    distinct concepts, not components to collapse into one opaque score.
-   **Expose confidence/evidence:** A score without an explanation of
    its evidence is misleading.
-   **Avoid false certainty:** Model-derived scores are not
    probabilities and should not be presented as such.
-   **Privacy by design:** Raw reader-level data and identifiable
    reading histories should remain local unless the user has knowingly
    consented to a clearly defined use.
-   **Keep scope controlled:** Reuse validated artifacts and avoid
    rebuilding working pipeline components merely to make the
    architecture more elaborate.
-   **Make outputs interpretable:** Broad semantic communities should
    eventually be complemented by understandable subgenre/theme labels.

## 3. Repository and technical environment

### 3.1 Repository

Known local repository path:

``` text
C:\Projects\reading-intelligence-dashboard
```

The project uses Python, VS Code, Git/GitHub, and a local virtual
environment. The established Python baseline for the project is Python
3.13.x. Earlier work encountered a local Python 3.14.6 installation; do
not assume that the active project environment has changed from the
documented 3.13 baseline without checking.

The user prefers explicit, beginner-friendly Git instructions and has
used both GitHub Desktop and the Git CLI.

### 3.2 Known project paths and artifacts

Paths confirmed in project discussions include:

``` text
src/
  ingest/
    goodreads.py
  model/
    transform.py
    database.py
  analytics/
    metadata_normalization.py

scripts/
  inspect_book.py
  [additional ingestion, analytics, and experiment scripts]

data/
  reading_intelligence.db
  processed/
    canonical/
      semantic_books.csv
      reading_dna/
        reader_community_reading_dna_experiment.csv
        reader_community_evidence.csv
        [reader-community ranking output]
```

The exact complete current repository tree has not been revalidated in
this handoff. Treat the paths above as known paths, not as a claim that
this is the entire tree.

### 3.3 Database

A local SQLite database was used:

``` text
data/reading_intelligence.db
```

The early canonical schema included:

-   `readers`
-   `books`
-   `reading_records`
-   `shelves`

The earlier portfolio-level database also used tables such as `authors`,
`book_authors`, `publishers`, `recipes`, `ingredients`, and `reviews`;
those belong to the broader Book & Culinary Intelligence Platform work
and should not automatically be assumed to be part of the current Reader
Intelligence Dashboard schema.

### 3.4 Known tooling and model

-   Python
-   pandas / data-analysis scripts
-   SQLite
-   Goodreads RSS ingestion
-   Open Library metadata and subjects
-   Sentence Transformers
-   `all-MiniLM-L6-v2` embedding model
-   384-dimensional book embeddings
-   cosine similarity
-   K-nearest-neighbor graph construction
-   Leiden community detection using the RBConfiguration partition
-   Git and GitHub for version control

Do not introduce a new embedding model, graph library, database, or
orchestration framework without first examining the current
implementation and establishing a concrete need.

## 4. Goodreads ingestion: implementation and validation

### 4.1 Ingestion approach

The ingestion prototype uses Goodreads public RSS shelf feeds. The work
tested pagination and multiple real public profiles.

The project deliberately separates raw source records from canonical
interpretation. Goodreads source values should remain traceable; derived
reading status belongs in the normalized/canonical layer.

### 4.2 Validation across readers

The ingestion approach was validated against three real public Goodreads
profiles.

Known validation results:

  -----------------------------------------------------------------------
  Profile / test   Records returned   Unique Goodreads      Duplicate IDs
                                                   IDs 
  -------------- ------------------ ------------------ ------------------
  User's profile                359                359                  0

  Sarah's public              1,866              1,866                  0
  profile                                              

  Shannon's                   1,330              1,330                  0
  public profile                                       

  **Combined**            **3,555**          **3,555**              **0**
  -----------------------------------------------------------------------

A separate later canonical-work count across the multi-reader experiment
was 3,303 canonical works. This is not inconsistent with the 3,555
source records: different readers can have records for the same
underlying work.

Pagination test for the user's profile:

-   Page 1: 200 records
-   Page 2: 159 records
-   Page 3: 0 records

The pagination test returned the expected 359 records with no duplicate
Goodreads book IDs.

### 4.3 Source fields observed

The ingested dataframe included:

-   `source`
-   `source_book_id`
-   `title`
-   `author`
-   `isbn`
-   `pages`
-   `user_rating`
-   `average_rating`
-   `date_read`
-   `date_added`
-   `date_created`
-   `shelves`
-   `description`
-   `publication_year`
-   `cover_url`
-   `goodreads_url`
-   `ingested_at`

Some Goodreads records had incomplete publisher and ISBN information.
Missing source metadata should be treated as a data limitation, not
silently fabricated.

### 4.4 Important ingestion findings and decisions

-   Goodreads RSS ingestion was validated across three profiles.
-   Pagination was validated for the user's 359-record profile.
-   Duplicate Goodreads IDs were not observed in the reported
    profile-level tests.
-   A book can appear on a reader's read shelf without a `date_read`.
-   Some users' feeds did not provide a conventional `read` shelf value
    for every book.
-   A book's `date_added` indicates when it was added to Goodreads, not
    when it was read.
-   A `date_read`, rating, review, or recognizable reading-status shelf
    can provide evidence about reading status, but absence of one field
    alone should not cause a book to be dropped.

The reusable ingestion findings were documented in:

``` text
docs/goodreads-ingestion-findings.md
```

The project had a `v0.1.0` and `v0.2.0` milestone/tag history. The
v0.2.0 baseline was associated with reusable Goodreads ingestion and
reading-status classification. Verify the actual Git tags and commit
history before making release claims or changing versioning.

## 5. Canonical reading model and status classification

### 5.1 Canonical entities

The agreed conceptual model is:

-   **Reader:** The person whose reading activity is being analyzed.
-   **Book:** The canonical book/work entity.
-   **Reading Record:** A reader's relationship with a book, including
    source-derived activity and user-specific fields.
-   **Shelf:** A Goodreads shelf or normalized shelf classification.

Reading status is derived separately from raw source data. Do not treat
the Goodreads shelf field as the entire canonical model.

### 5.2 Status values and evidence

Known status categories:

-   `read`
-   `currently_reading`
-   `to_read`
-   `unknown`

Unknown books are retained and presented to the user as **Needs
confirmation** rather than being discarded or guessed into a status.

The earlier V1 canonical run produced 359 records:

  Status                  Count
  ------------------- ---------
  Read                      116
  To-read                   213
  Currently reading           7
  Unknown                    23
  **Total**             **359**

An earlier exploratory result had 90 read, 213 to-read, 8
currently-reading, and 48 unknown. Those counts reflect an earlier
classification/run and were superseded by the later 359-record canonical
result. Do not mix counts from different runs.

A separate raw feed count showed 138 records with a missing/NaN shelf
value, 213 to-read, and 8 currently-reading. This was an intermediate
source-level count, not the final canonical status distribution.

### 5.3 Data-quality experience: Clean Your Reading Data

The eventual feature name is **Clean Your Reading Data**.

Requirements:

-   Keep every imported book.
-   Identify records without enough evidence of reading status as
    **Needs confirmation**.
-   Do not infer a read status merely because a record exists or has a
    `date_added`.
-   Explain why a book needs confirmation.
-   Give the reader a clear way to strengthen the record, for example by
    adding a read date or rating in Goodreads.
-   Identify books marked/read that have no review and optionally prompt
    the reader to add one.
-   Reviews are optional; do not make a review a requirement for
    retaining or classifying a book.
-   Keep the experience user-friendly and avoid turning this small
    project into an over-engineered data-cleaning product.

Do not change the validated ingestion or transformation pipeline just
because unknown records exist. The unknown category is an intentional
product/data-quality outcome.

## 6. Semantic book intelligence

### 6.1 Objective

The semantic layer aims to represent books by their content and themes
rather than relying only on broad retailer or Goodreads genres. It
provides the foundation for semantic communities, related-book
discovery, and more nuanced reader profiles.

### 6.2 Embedding baseline

Known embedding configuration:

-   Model: `all-MiniLM-L6-v2`
-   Embedding dimension: 384
-   Input text combines:
    -   title
    -   author
    -   description
    -   curated Open Library subjects

The project has a canonical semantic book artifact:

``` text
data/processed/canonical/semantic_books.csv
```

### 6.3 Similarity graph and community baseline

Frozen semantic baseline:

  Parameter                     Baseline
  ----------------------------- --------------------------
  Books                         3,321
  Neighbors                     K = 20
  Cosine similarity threshold   ≥ 0.40
  Graph                         Weighted and symmetrized
  Clustering                    Leiden RBConfiguration
  Resolution                    3.0
  Communities                   55
  Singletons                    12

Reported graph/community characteristics include a mean internal
similarity of 0.524 and minimum of 0.401 for the cited fantasy-heavy
Community 0 example.

The project uses community membership as a broad semantic neighborhood,
not as a definitive genre label or a claim that every book in a
community is interchangeable.

### 6.4 Example inspection

One inspected example:

-   `The Knight and the Moth`
-   `Nettle & Bone`
-   Cosine similarity: 0.573
-   Both assigned to Leiden Community 0
-   Community 0 contained 257 books in that baseline

The example illustrates that semantic similarity can capture shared
thematic or narrative qualities even when a reader might not use the
same narrow genre label for both books.

### 6.5 Community refinement direction

The user wants smaller, more interpretable communities over time,
especially subgenre/theme labels.

The accepted direction is:

-   Keep the broad semantic neighborhood.
-   Add overlapping subgenre/theme concepts rather than forcing every
    book into one exclusive microgenre.
-   Use graded direct similarity between books.
-   Pilot finer splits inside fantasy-heavy Community 0.
-   Inspect whether proposed subcommunities are coherent before adopting
    them.
-   Generate candidate human-readable labels and review them rather than
    treating algorithmic clusters as self-explanatory.

A proposed next experiment was to test higher-resolution Leiden or
subclustering within Community 0 while retaining the current embedding
and graph baseline. Do not rebuild embeddings or the full graph for this
exploratory refinement unless the experiment demonstrates that it is
necessary.

## 7. Reader DNA: community-level reader signals

### 7.1 Purpose

Reader DNA translates a reader's book-level history into signals about
their relationship with semantic communities.

It is not intended to reduce a reader to one genre score. It separates:

-   **Preference:** Evidence of positive engagement with books in a
    community.
-   **Avoidance:** Evidence of negative engagement, only when there is
    enough negative evidence.
-   **Exploration:** Evidence that the reader has encountered or sampled
    a community without sufficient positive-preference evidence.

Evidence strength is surfaced separately so a reader profile can
distinguish a strong signal from a weakly supported one.

### 7.2 Frozen scoring contract

The user accepted one final Reader DNA iteration before freezing
scoring.

The frozen definitions are:

**Preference**

Smoothed positive preference multiplied by evidence strength.

**Avoidance**

`max(0, negative_rate - positive_rate) × negative_evidence_strength`

Avoidance requires at least two negative observations. A single low
rating or one negative interaction is not enough to establish an
avoidance signal.

**Exploration**

`exposure_only / (preference_evidence + exposure_only) × exploration_evidence_strength`

The signals remain separate. Do not create a combined
preference/avoidance/exploration score.

These are model-derived scores, not probabilities. Do not describe a
score of 0.8 as an 80% probability that the reader likes a genre.

### 7.3 Frozen experiment outputs

As of the October 22, 2026 review:

  Measure                                    Result
  ------------------------------------- -----------
  Reader/community observations                 132
  Distinct readers                                3
  Distinct communities represented               55
  Ranking rows                                   60
  Preference ranking rows                        30
  Exploration ranking rows                       30
  Preference score mean                       0.392
  Preference score maximum                    0.934
  Exploration score mean                      0.445
  Exploration score maximum                   0.950
  Evidence strength mean                      0.752
  Rows with preference evidence flag      109 / 132
  Rows with exploration evidence flag     123 / 132
  Rows with supported avoidance flag        0 / 132

The ranking output contained 10 communities per reader per signal: 30
preference rankings and 30 exploration rankings across three readers.

The experiment produced no supported avoidance signals. This is a valid
result, not a defect to fix by weakening the threshold.

### 7.4 Missing reader/community combinations

There are 55 communities and 3 readers, so a full reader-by-community
grid would contain 165 combinations. The experiment had 132
observations, leaving 33 combinations unrepresented.

Do not automatically fill those missing combinations with zero. First
determine whether absence means:

-   no exposure,
-   no evidence in the source data,
-   a missing join or coverage issue,
-   or a community with no relevant books for that reader.

The profile should distinguish "no evidence" from "evidence of no
preference." This distinction is essential to avoid misleading reader
profiles.

### 7.5 Known artifacts

``` text
data/processed/canonical/reading_dna/
  reader_community_reading_dna_experiment.csv
  reader_community_evidence.csv
  [reader-community ranking output]
```

The exact filename of the ranking output should be verified in the
repository rather than guessed.

### 7.6 Freeze and validation decisions

-   One final scoring iteration was accepted on October 6, 2026.
-   The scoring contract was frozen after validation.
-   The October 22 results were considered sufficient for the prototype.
-   Do not rebuild ingestion, embeddings, Leiden clustering, or scoring
    as the next step.
-   Build reader profiles and explainable outputs from the existing
    artifacts.
-   Investigate the 33 missing combinations before deciding how to
    represent them.
-   Keep preference, exploration, avoidance, evidence strength, and
    community descriptions distinct.

## 8. Privacy, consent, and data handling

The October 15--22 work included a Reader DNA privacy review.

The operative privacy direction is:

-   Keep raw reader-level data local.
-   Do not commit identifiable reading histories or reader profiles to
    GitHub.
-   Do not publish raw Goodreads exports, reader-level evidence tables,
    embeddings tied to identifiable readers, or other sensitive
    intermediate data by default.
-   Use explicit consent for any use that exposes or shares reader-level
    data.
-   Provide a deletion path for reader data.
-   Separate public/reusable code and documentation from
    private/generated data.
-   Use synthetic, anonymized, or aggregate examples in public portfolio
    materials where possible.
-   Avoid implying that pseudonymous reader IDs alone make a dataset
    safe to publish; reading histories can be identifying.

The October 22 review recommended keeping raw and reader-level data
local, with consent and deletion safeguards, and excluding identifiable
histories/profiles from GitHub.

**Implementation status:** These are established privacy requirements
and recommendations from the review. This handoff does not verify that
every safeguard has already been implemented. Before a public release or
onboarding other readers, inspect `.gitignore`, tracked files,
repository history, storage locations, access controls, consent
language, and deletion behavior.

## 9. AI role and sentence embeddings

The project's AI tie-in is not simply "use an LLM to recommend books."

The concrete AI/ML foundation is semantic representation:

1.  Build a text representation from book metadata and description.
2.  Convert that text into a 384-dimensional embedding using
    `all-MiniLM-L6-v2`.
3.  Compare books using cosine similarity.
4.  Build a weighted similarity graph.
5.  Detect semantic communities using Leiden.
6.  Combine the reader's observed interactions with community membership
    to derive reader-level signals.
7.  Use those signals and semantic relationships as inputs to
    explainable recommendations and reader-facing summaries.

Sentence embeddings are useful because they encode semantic
relationships beyond exact keyword matching. They can help identify
books with similar themes, tone, setting, narrative patterns, or subject
matter even when metadata labels differ.

The embedding itself does not know whether a reader likes a book. Reader
preference comes from the reader's observed data and the separate Reader
DNA scoring contract.

The project has discussed using AI prompts to help generate seasonal
reading suggestions, new-book recommendations, unfinished-series
suggestions, and Instagram-ready content. Treat generative AI as a later
interpretation/content layer over validated data and model outputs, not
as a replacement for the ingestion, evidence, or scoring logic.

## 10. User experience and product outputs

The planned dashboard should translate technical results into useful
reader-facing experiences.

Potential product areas already established in project discussions:

-   Reading overview and reading history.
-   Shelf/status review, including **Needs confirmation**.
-   Clean Your Reading Data.
-   Reader DNA / reader profile.
-   Semantic communities with understandable descriptions.
-   Preference and exploration rankings.
-   Avoidance only when evidence meets the threshold.
-   Recommendations based on reader signals and book similarity.
-   Unfinished-series awareness.
-   Seasonal reading prompts.
-   Instagram-ready shareable summaries or posts.

Do not expose raw model scores without context. Explain what a signal
means, what evidence supports it, and when the system has insufficient
evidence.

The project is intended to be reusable by other Goodreads readers, not
hard-coded to the original user's profile.

## 11. Git, release, and documentation history

Known version history includes:

-   `v0.1.0`
-   `v0.2.0`

The v0.2.0 milestone was associated with reusable Goodreads RSS
ingestion and reading-status classification, supported by
`docs/goodreads-ingestion-findings.md`.

A Reader DNA / semantic-community baseline commit was prepared with the
message:

``` text
docs: baseline semantic communities and reading DNA
```

The related guidance was to stage documentation, reader-community
analytics/scripts/tests, and exclude generated CSV and embedding
artifacts from Git.

Do not assume the commit was successfully created or pushed unless Git
history confirms it.

Known modified/untracked paths discussed on October 15 included:

-   `data/processed/canonical/semantic_books.csv`
-   `scripts/inspect_book.py`
-   `src/analytics/metadata_normalization.py`
-   untracked theme-profile scripts/module/tests

The precise current branch, HEAD commit, tags, working-tree state, and
GitHub synchronization status must be checked at the next session.

## 12. Current project state as of the latest known work

### Established / validated

-   Goodreads RSS ingestion prototype validated across three public
    profiles.
-   Pagination tested for the original 359-record profile.
-   Canonical reader/book/reading-record/shelf model established.
-   Reading status is derived separately from raw Goodreads data.
-   Unknown records are retained and surfaced as Needs confirmation.
-   Semantic embeddings generated with `all-MiniLM-L6-v2`.
-   Semantic similarity graph and Leiden baseline established.
-   Baseline includes 3,321 books, 55 communities, and 12 singletons.
-   Reader DNA scoring definitions frozen.
-   Reader DNA experiment produced 132 reader/community observations
    across 3 readers and 55 communities.
-   Preference and exploration rankings generated.
-   No avoidance signal met the evidence threshold.
-   Privacy review established that raw and identifiable reader-level
    data should remain local and not be published to GitHub.

### Not verified as complete

-   Full dashboard/interface implementation.
-   Reusable onboarding and consent flow for additional readers.
-   Complete privacy controls, deletion implementation, and repository
    audit.
-   Final community labels and finer-grained fantasy subcommunities.
-   Reader profile presentation built from the frozen Reader DNA
    outputs.
-   Handling and explanation of the 33 missing reader/community
    combinations.
-   Final recommendation ranking and user-facing explanation layer.
-   Unfinished-series and seasonal recommendation features.
-   Instagram content generation workflow.
-   Production deployment, reliability, and multi-user testing.

## 13. Recommended next steps

The next work should build on the validated experiment rather than
reopen settled foundations.

### Priority 1 --- Inspect and baseline the actual repository

Before coding:

1.  Check current branch, latest commit, tags, and uncommitted changes.
2.  Inspect the actual repository tree and current documentation.
3.  Confirm the exact Reader DNA ranking artifact filename.
4.  Confirm which generated files are tracked and which are ignored.
5.  Reconcile this Session Bible against the source files and latest
    test outputs.

### Priority 2 --- Resolve Reader DNA coverage semantics

Investigate the 33 missing reader/community combinations. Determine
whether each represents no exposure, no usable evidence, or a data
coverage/join issue. Define explicit output states. Do not zero-fill by
default.

### Priority 3 --- Build interpretable reader profiles

Use the existing frozen scores and evidence artifacts to create one
profile per reader. The profile should separately show:

-   strongest supported preferences,
-   strongest exploration areas,
-   avoidance only if supported,
-   evidence strength and coverage,
-   communities with no evidence or insufficient evidence,
-   readable descriptions of the communities.

Do not change the scoring formulas as part of this step.

### Priority 4 --- Improve semantic community interpretation

Pilot smaller subcommunities inside fantasy-heavy Community 0 using the
existing embeddings/graph as the starting point. Inspect coherence and
generate candidate labels. Keep broad communities and overlapping themes
available; do not force a single narrow genre per book.

### Priority 5 --- Connect profiles to recommendations and dashboard UX

Once the profiles are interpretable, define recommendation logic and
user-facing explanations. Keep model evidence visible and avoid claiming
certainty beyond the data.

### Priority 6 --- Complete privacy and multi-reader product safeguards

Before inviting more readers or publishing outputs, verify local
storage, consent, deletion, `.gitignore`, repository history, and safe
aggregate output behavior.

## 14. Working agreements for future AI sessions

A new AI collaborator should follow these instructions:

1.  Read this Session Bible and the current repository documentation
    before proposing implementation changes.
2.  Treat source code, tests, and current data outputs as the authority
    for implementation state; this document is a handoff and may become
    stale.
3.  Never claim a feature is implemented solely because it appears in
    the roadmap.
4.  Do not rebuild Goodreads ingestion, embeddings, Leiden clustering,
    or Reader DNA scoring without a concrete defect or approved change.
5.  Preserve raw Goodreads source data and keep derived interpretations
    separate.
6.  Never use `date_added` as evidence of when a book was read.
7.  Retain uncertain books and surface them as **Needs confirmation**.
8.  Keep preference, avoidance, and exploration as separate signals.
9.  Do not describe Reader DNA scores as probabilities.
10. Do not infer avoidance without the minimum evidence threshold of two
    negative observations.
11. Do not turn missing reader/community observations into zero without
    investigating their meaning.
12. Keep raw and identifiable reader-level data out of GitHub unless
    there is explicit, informed consent and a reviewed reason to share.
13. Keep the work appropriately scoped; prefer small, testable
    increments.
14. Give clear, step-by-step Git instructions when Git operations are
    needed.
15. At the end of a substantial session, update this Bible's current
    state, decisions, unresolved issues, and next-session instructions.

## 15. New-session startup checklist

At the beginning of the next session:

-   [ ] Read this Session Bible.
-   [ ] Inspect the current repository and Git status.
-   [ ] Read `docs/goodreads-ingestion-findings.md`.
-   [ ] Inspect the canonical transformation and database code.
-   [ ] Inspect semantic book generation and community artifacts.
-   [ ] Inspect Reader DNA scoring code, tests, and generated outputs.
-   [ ] Verify privacy exclusions and tracked generated data.
-   [ ] Reconcile any differences between this document and the
    repository.
-   [ ] Confirm the next task before changing code.

## 16. Session closeout template

Append a concise entry to `SESSION_HISTORY.md` after each substantial
work session:

``` markdown
## YYYY-MM-DD — Session title

### Objective
What we set out to accomplish.

### Completed
- Verified work and outputs.

### Decisions
- Decision and rationale.

### Files changed
- `path/to/file` — what changed.

### Validation
- Commands/tests run and actual results.

### Open issues
- Unresolved questions, risks, or failures.

### Next session
- Exact first task.
- Relevant files.
- Expected deliverable and validation criteria.
```

Update `CURRENT_STATE.md` whenever the verified implementation state
changes. Update this Session Bible when project-wide decisions,
architecture, constraints, or roadmap priorities change.

------------------------------------------------------------------------

## 17. Important distinctions and unresolved facts

This handoff intentionally does not invent details that were not
established in the available project history.

The next session must verify:

-   Exact current repository tree and current branch/commit.
-   Exact names of all Reader DNA ranking and profile outputs.
-   Whether the proposed Reader DNA baseline commit was actually
    committed and pushed.
-   Whether the October 15 theme-profile scripts/module/tests were
    subsequently completed or remain untracked.
-   Whether privacy requirements have been implemented in code and
    repository settings or are still design requirements.
-   Whether a dashboard framework or deployment target has been
    selected.
-   Whether recommendation logic has progressed beyond the semantic and
    Reader DNA foundations.

**Bottom line:** The validated foundation is Goodreads ingestion +
canonical reading records + semantic book communities + evidence-aware
Reader DNA. The next meaningful step is to turn those validated
artifacts into interpretable reader profiles and product experiences,
while closing the coverage and privacy questions. Do not restart the
foundational experiments without a demonstrated reason.
