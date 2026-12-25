---
name: infini-wiki
description: Curated, schema-validated hardware, architecture, and empirical RLCR knowledge base (L1/L2/L3 cards) for InfiniEvoAgent v5.4.
version: 5.4.0
---

# InfiniWiki Skill (Modeled on NVlabs/kda `KernelWiki`)

`skills/infini_wiki/` maintains structured, schema-validated engineering cards tagged with explicit evidence levels:
- **`L1`** — Directly measured hardware behavior or benchmark telemetry.
- **`L2`** — Verified upstream engine / operator architecture mechanics.
- **`L3`** — Automatically distilled empirical lessons from SHA-256 verified RLCR promotions and rollbacks (`skills/infini_wiki/distill.py`).

Every card is strictly general-purpose engineering knowledge — **never** a canned target diff or hardcoded winning patch.

## Commands

```bash
# Search cards by hardware, metric, or architecture topic
python3 -m skills.infini_wiki.wiki_cli search --query "nvidia vram paged"

# Retrieve a specific card by ID
python3 -m skills.infini_wiki.wiki_cli get --id arch_paged_kv_cache

# Distill an L3 empirical card from a SHA-256 verified RLCR ledger
python3 -m skills.infini_wiki.wiki_cli distill --run-dir records/v54_live_pro6000 --out-dir /tmp/distilled_wiki

# Validate YAML frontmatter schema, L1/L2/L3 tags, and zero dead cross-card links
python3 -m skills.infini_wiki.wiki_cli validate
```
