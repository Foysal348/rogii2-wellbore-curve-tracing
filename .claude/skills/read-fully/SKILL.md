---
name: read-fully
description: Rule for any research or reading task in this project — always read source material in full (every line of write-ups, code, logs, notebooks), never rely on summaries or skims. Use whenever reading write-ups, code, discussions, logs or docs, and whenever delegating reading to subagents.
---

# Always read in full

The user's firm rule: do NOT read summaries, headings, excerpts or partial files. Read the original material completely.

- **Write-ups, discussions, notebooks, code, logs:** read every line. If a file is long, read it in chunks (offset/limit) until the end. Never stop at "the gist".
- **Do not substitute:** our own summary files (`*_summary.md`, `*_catalog.md`, deep-dive docs) are never a substitute for the originals. Use them only as an index.
- **Delegated reading:** when a subagent reads for you, the prompt must say "read COMPLETELY, every line, no skimming, no summaries". The subagent must report line counts read per file and list anything it could not read.
- **Missing sources:** if something is missing (code in a Kaggle dataset, an uncloned repo), download it and read it. Do not write "could not verify" without trying to fetch it first.
- **Reporting:** state plainly what was read in full and what was not. A partial read is reported as partial, never presented as complete.
