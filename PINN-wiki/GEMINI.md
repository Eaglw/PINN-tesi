# PINN Wiki Schema

This file defines the protocols for the LLM-managed Wiki within this vault.

## Directory Structure
- `Reference/`: Raw source materials (PDFs, scripts, data). Immutable.
- `Runs/`: Historical Obsidian run notes exported prior to September 2026 (`All-runs.base`).
- `archive/`: Archived checklists, early project notes, and superseded recaps.
- `scripts/`: Vault maintenance helper scripts (e.g., `check_links.py`).
- `Wiki/`: The LLM-managed knowledge layer.
  - `00_Index.md`: High-level navigation and catalog.
  - `01_Log.md`: Chronological history of actions.
  - `Daily_Logs.md` & `Daily_Logs/`: Chronological engineering logs (`YYYY-MM-DD.md`).
  - `Assets/`: Static figures and diagnostic plots referenced by Wiki pages (e.g., `Assets/Mesh_Convergence/`).
  - `Literature/`: Detailed summaries of external papers, textbooks, and lectures from `Reference/`.
  - `Topics/`: Synthesis of physical and mathematical concepts.
  - `Methods/`: Technical and algorithmic implementations.
  - `Systems/`: Domain-specific analysis (4-Roll Mill, legacy Prep-tests).

## Maintenance Protocols

### 1. Ingestion Workflow
When a new source is added to `Reference/`:
1. **Read**: Analyze the source content.
2. **Log**: Add entry to `Wiki/01_Log.md` (e.g., `## [YYYY-MM-DD] ingest | Source Name`).
3. **Summarize**: Create a page in `Wiki/Literature/Source_Name.md` using the **Literature Template**.
4. **Integrate**: Use surgical edits to update existing pages in `Wiki/` to reflect new information.
5. **Index**: Ensure the new literature page and any new topic/method pages are listed in `Wiki/00_Index.md`.

### 2. Surgical Updates
- Never overwrite a consolidated `Topic` or `Method` page entirely unless refactoring.
- Use targeted edits to append new findings or refine existing definitions.
- If a new paper confirms an existing theory, add a citation (e.g., `... also validated in [[Source_Name]]`).

### 3. Conflict Resolution
- If two sources contradict (e.g., one prefers Tanh, another SiLU for the same problem):
  - Document both perspectives.
  - Create a `## Comparative Analysis` or `## Conflicts` section in the relevant `Topic` page.
  - State the context of each study (e.g., "For stiff equations, [[Source_A]] suggests X, while for smooth flows [[Source_B]] suggests Y").

## Page Templates

### Literature Template
- `## Summary`: High-level purpose of the work.
- `## Key Methodology`: Specific algorithms or PINN architectures used.
- `## Key Findings`: Results, accuracy metrics, and unique insights.
- `## Related`: Mandatory links to `[[Topics]]`, `[[Methods]]`, and `[[Systems]]`.

### Topic/Method/System Template
- `## Overview`: Definition and core theory.
- `## Technical Implementation`: How it is applied in the project.
- `## References`: Back-links to `[[Literature]]` sources.

## Formatting Rules
- Use `[[Wikilinks]]` for all internal references.
- Use standard Markdown headers (with `# Title` H1 at top).
- Include LaTeX for math: `$ ... $` for inline, `$$ ... $$` for blocks.
- Standardize nondimensional notation: `*` ALWAYS denotes dimensionless quantities (e.g., $\boldsymbol{\tau}^*, \mu_p^*, \mathbf{u}^*$); bare symbols denote dimensional quantities.
- Every claim in a `Topic` or `Method` page must cite its source.

## Health Checks (Linting)
Periodically run the following Python check from the workspace root (Windows PowerShell) to verify 0 broken wikilinks (handling `|alias` and `#anchor`) and 100% `00_Index.md` coverage:
```powershell
.\venv\Scripts\python -c "import os,re; w=r'PINN-wiki\Wiki'; pages={f[:-3] for r,_,fs in os.walk(w) for f in fs if f.endswith('.md')}; assets={f for r,_,fs in os.walk('PINN-wiki') for f in fs}; broken=[(os.path.relpath(os.path.join(r,f),w),m.group(1)) for r,_,fs in os.walk(w) for f in fs if f.endswith('.md') for m in re.finditer(r'\[\[([^\]]+)\]\]',open(os.path.join(r,f),encoding='utf-8').read()) if (t:=m.group(1).split('|')[0].split('#')[0].strip()) and t not in pages and t not in assets and os.path.basename(t) not in assets]; print('BROKEN:', broken)"
```
- **Action**: Create missing pages or fix broken wikilinks immediately.
