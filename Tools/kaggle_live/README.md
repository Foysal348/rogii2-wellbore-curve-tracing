# Kaggle live session (adapted from D:\ARC AGI 2\resources\Kaggle Live Session, first used there 2026-11-04)

Claude Code sends Python to a running Kaggle interactive session and gets outputs back in seconds. The kernel stays alive, so data and models loaded once stay loaded.

Use it for: GPU dry-runs (2 steps on 2×T4), debugging inference and decoders, timing, and small measurements. Long training stays a batch push (it survives disconnects and the 12 h idle limit).

## Pieces
- `run_cell.py` runs a code string or `--file` in the live kernel.
- `run_nb.py` runs the cells of a local .ipynb in order, logging each cell (`--from/--to/--set "a=>b"`).
- Python: the ARC venv `D:/ARC AGI 2/_scratch/jmcp_venv/Scripts/python.exe`, which provides `code_sandboxes...KaggleKernelClient`.
- `channels_url.txt` (git-ignored) holds the session URL.
  - **SECRET**, a signed JWT. Never print it, paste it in chat or commit it.
  - Auth is the signed proxy URL only (`token=None`). No API token is used.

## Every session (user, about 2 minutes)
1. Open the notebook editor, e.g. `kaggle.com/code/foysalemonshanto/rogii2-e19-train-smoke/edit`. Its data inputs are already attached. Set Accelerator to **GPU T4 x2** and start the session.
2. Get the session URL with one of these methods:
   - **Official, try first:** Run → Kaggle Jupyter Server → Manually connect → **VS Code compatible URL** (ends in `/proxy`).
   - **Proven fallback:** run a cell, then F12 → Network → **Socket** button → entry `channels?session_id=...` with status 101 / Pending → Copy URL.
3. Save it as `Tools/kaggle_live/channels_url.txt` (Notepad, Save as type "All files").
4. Claude checks the file without printing it, then runs:
   ```bash
   "D:/ARC AGI 2/_scratch/jmcp_venv/Scripts/python.exe" Tools/kaggle_live/run_cell.py "print(1)"
   "D:/ARC AGI 2/_scratch/jmcp_venv/Scripts/python.exe" Tools/kaggle_live/run_cell.py --file cell.py --timeout 1800
   ```
5. When done, stop the session (⏻). It burns GPU quota while open.

## Known pitfalls (from ARC)
- Kaggle MCP `create_notebook_session` is a batch run, not a live kernel.
- The DevTools text filter "WS" shows Firebase traffic. Use the **Socket** button.
- A saved URL may lose `://`, `/` or `?`. Claude repairs it (in ARC it was rebuilt as `wss://kkb-production.jupyter-proxy.kaggle.net/k/<n>/<jwt>/proxy/api/kernels/<uuid>/channels?session_id=...`).
- One URL per session. Sessions end after 12 h or when idle. Interactive sessions use Kaggle's current image.

## Colab
Not set up yet. ARC only mentions the official Google Colab MCP; it never set it up there. To do: research and set it up, then write the steps here.
