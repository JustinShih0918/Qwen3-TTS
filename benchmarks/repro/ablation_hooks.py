"""post_install hooks used only by suite_ablation.json (leave-one-out ablations)."""
import kopt_cp


def kopt_cp_only(tts):
    """kopt for the Code Predictor only; the Talker keeps the quant_lab W8 path."""
    return kopt_cp.install(tts, talker=False)
