"""Core figures A-E for writeup/v1_1125. Stacks existing panels (writeup/fig*.png, themselves drawn from results/*.json) with labels.
No new analysis, no Test read. Run: .venv/bin/python3 code/make_writeup_v1_figs_1125.py"""
from PIL import Image, ImageDraw
from pathlib import Path
W = Path("writeup"); O = W / "v1_1125"; O.mkdir(exist_ok=True)
PLAN = {
 "figA_controls_models": ["fig2_controls", "fig7_baseline_vs_models", "fig14_models_vs_baseline_1122"],
 "figB_local_vs_public": ["fig16_local_vs_public_1123", "fig4_gap", "fig8_sim_to_real_inversion"],
 "figC_sim_vs_real": ["fig12_adversarial_1122", "fig17_input_shift_1124", "fig9_shift_missing_peak_1121b"],
 "figD_error_sources": ["fig15_decomp_1123", "fig18_error_by_target_1124", "fig6_error_breakdown"],
 "figE_real_map": ["fig3_real_map_ci", "fig5_st_francis"],
}
WID = 1600
for name, parts in PLAN.items():
    ims = []
    for i, p in enumerate(parts):
        im = Image.open(W / f"{p}.png").convert("RGB"); h = int(im.height * WID / im.width)
        im = im.resize((WID, h), Image.LANCZOS)
        bar = Image.new("RGB", (WID, 34), "white"); ImageDraw.Draw(bar).text((8, 10), f"({'abc'[i]}) source: writeup/{p}.png", fill="black")
        ims += [bar, im]
    H = sum(i.height for i in ims); out = Image.new("RGB", (WID, H), "white"); y = 0
    for i in ims: out.paste(i, (0, y)); y += i.height
    out.save(O / f"{name}.png"); print(name, out.size)
