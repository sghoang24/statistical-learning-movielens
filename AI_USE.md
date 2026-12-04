# Generative AI use

The team used generative AI to support development of the MovieLens project.

| Area | How AI assisted | What to check |
| --- | --- | --- |
| Data preprocessing | Drafting Python code for data loading, temporal splits, eligibility filters, and analysis-ready outputs | Check UTC boundaries, counts, filters, and dataset checksums against the reference manifest. |
| Model development | Prototyping and debugging recommendation model code and the shared scoring pipeline | Check baseline behavior, candidate exclusion, score fallback, and hybrid endpoints with synthetic checks. |
| Evaluation | Drafting metric calculations, evaluation diagnostics, and ways to summarize results | Recalculate ranking and rating metrics from saved outputs, check paired user alignment, and verify bootstrap results. |

Representative prompts (paraphrased):

- Help implement a chronological MovieLens split and reproducible eligibility filters.
- Help debug the standalone recommenders and check that all models rank the same eligible candidates.
- Review NDCG@10, Recall@10, coverage, and paired-bootstrap calculations for the frozen holdout.

## Recorded session

On **2026-12-04**, **OpenAI Codex** reviewed the repository against the course brief and assisted with diagnostic refactoring, retrieval and data-audit scripts, reproduction tooling, and figure export code. The course-brief review recalculated archived ranking and rating metrics and the bootstrap interval from saved files.

Prompts from this session, translated and shortened: “Compare the project source and deliverables against the course checklist and rubric” and “Refactor the code for submission and document AI use in model development, evaluation, and preprocessing.”

The table summarizes earlier use as reported by the team. Add the original tool names, dates, and material AI-assisted files or sections from those sessions once confirmed. The team is responsible for reviewing, testing, and explaining the submitted analysis.
