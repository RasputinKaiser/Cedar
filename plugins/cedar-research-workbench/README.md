# Cedar Research Workbench

Developer: **RasputinKaiser**. This package is private in the Cedar repository. It does not contain checkpoints, training data, live receipts, recorded paths, registry credentials, or user identities.

## Portable review tools

Requirements: Node.js 20+, zero npm dependencies. Run `npm test` from this folder. Generic MCP clients can launch `node /absolute/path/to/stdio.mjs` over standard input/output. Use the stdio block in `mcp.json` as the starting point; replace `${PLUGIN_ROOT}` with the actual path if your harness doesn't expand it. Tested with both `server/discover` and `initialize`, and with plain-text plus structured results. MCP App-capable clients can show the optional `ui://` console; clients without app views still get the same three tools.

- `open_research_console`: describes the scoped capabilities.
- `review_manifest_metadata`: audits dataset stages, missing digest evidence, exact digest overlaps, and shared train/dev/held sources or groups. Maximum 1,000 rows per call; this checks supplied metadata, not underlying files, licenses or semantic overlap.
- `compare_run_receipts`: compares aggregate receipts with identical protocol, dataset, holdout, conditions, mode, and case counts. Rejects a native receipt with recorded assistance. Does not prove any claimed run actually occurred.

The server provides a Cloudflare-compatible Worker entry at `worker/index.js` for private ChatGPT Sites or comparable infrastructure. The HTTP transport trusts a Site-authenticated identity header only behind the private Sites gateway. Do **not** put this Worker straight on a public URL: the gateway is the boundary. Cloud review uses only sanitized JSON supplied by the caller; it cannot reach a local computer, enqueue training, or read model weights. On-platform hosting and connection are separate from cloning this repo.

## Optional local worker

Run `local-worker/server/main.py` with Python 3.10+ from any compatible MCP host. Set `CEDAR_WORKBENCH_ROOT` to an operator-controlled registry directory. See `local-mcp.example.json` and `local-worker/README.md`. No server depends on a ChatGPT extension to work. ChatGPT/Codex can add the embedded panel, and supported clients can pass the same JSON to the core tools. Keep the Windows worker local. Never publish a shell or pipe raw logs into the hosted plugin.

Receipts are ordinary JSON and all assertions label their scope. A simulator receipt is not gameplay; an initialized checkpoint is not trained.

## ChatGPT or Codex sidebar

The no-argument console opener declares an OpenAI global entrypoint. Supporting clients can show it in the main sidebar after the plugin is connected; this metadata is optional for other MCP harnesses. The installed Windows-local worker and hosted read-only console are intentionally separate trust boundaries.
