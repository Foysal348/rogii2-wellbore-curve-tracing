# GPT second opinion (ChatGPT project "ROGII Wellbore curves recognition", chat "Curve tracing second opinion", 2026-12-04)
Input: repo/Write-up/analysis_brief_for_gpt.md. Summary of its answer (it states it did not verify our numbers or code):
- Bottleneck = curve identity reconstruction, not segmentation. Stop semantic U-Net screens.
- P0 (GPU): instance embeddings + local AFFINITY heads (same curve at +1/+4/+8/+16 rows) + tangent head, from the E7
  checkpoint. Crop 1024x512 native res, emb dim 8, loss L_E7 + 0.5 L_emb + 0.5 L_aff + 0.2 L_tan, discriminative loss
  pull 0.5 / push 1.5, reg 0.001, per-instance balanced; LR encoder 3e-5, heads 3e-4; 50 % dense/crossing crops;
  ignore ambiguous crossing pixels; do not put absolute x,y into the embedding distance.
- P0 (CPU): supervised graph tracker on E7 maps: tracklets + LightGBM "same curve" linker + min-cost path cover;
  wrap-around edges (dx + kW, k in {-1,0,1}); run a wrap-around oracle first.
- Cross-window linking: overlap 256-400 rows, Hungarian on geometry/appearance; embeddings are not comparable across tiles.
- Private-LB guard: train linkers/filters out-of-fold, untouched holdout, paired bootstrap, per-regime (dense, black,
  crossing, wrapped) reporting, no threshold tuning on public LB.
- Kill gates: CPU tracker +0.025 local; embedding +0.04 dense-window PQ with a fixed decoder; hybrid >= 0.80 local.
