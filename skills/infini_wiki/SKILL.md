---
name: infini-wiki
description: Curated, schema-validated hardware and inference-engine knowledge base (L1 measured vs L2 source cards) for InfiniEvoAgent v5.0.
version: 5.0.0
---

# InfiniWiki Skill (Modeled on NVlabs/kda `KernelWiki`)

`skills/infini_wiki/` maintains structured, schema-validated engineering cards tagged with explicit evidence levels:
- **`L1`** — Directly measured hardware behavior or benchmark telemetry.
- **`L2`** — Verified upstream engine / operator architecture mechanics.

Every card is strictly general-purpose engineering knowledge (hardware roofs, memory layout mechanics, quantization constraints, and profiler signal interpretations) — **never** a canned target diff or hardcoded winning patch.

## Commands

```bash
# Search cards by hardware, metric, or architecture topic
python3 -m skills.infini_wiki.wiki_cli search --query "nvidia vram paged"

# Retrieve a specific card by ID
python3 -m skills.infini_wiki.wiki_cli get --id arch_paged_kv_cache

# Validate YAML frontmatter schema, L1/L2 tags, and zero dead cross-card links
python3 -m skills.infini_wiki.wiki_cli validate
```
