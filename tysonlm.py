"""TysonLM v0.3.6 — lancer TysonLM.cmd pour le chat local. Utiliser v031 pour les modèles étendus et v03 pour l’essai historique.
Les commandes historiques restent compatibles avec les poids v0.2.
"""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__" and sys.argv[1:2] == ["v031"]:
    import psutil
    if psutil.virtual_memory().available < 2_320_000_000:
        raise SystemExit("TysonLM en pause. Il faut 2,32 Go libres avant le chargement de PyTorch.")

from configuration import Config, ROOT, VERSION, resources
from donnees import Corpus, read_text
from experience import Experiment, dump_json, load_model
from mesures import evaluate, sample
from modele import Block, TysonLM  # imports v0.1 conservés
import torch

DEFAULT_MODEL = ROOT / "runs" / "essai-001" / "tysonlm.pt"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="0.3.6")
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("baseline", "train", "generate", "evaluate"):
        cmd = modes.add_parser(mode)
        cmd.add_argument("--config", type=Path, default=ROOT / "profil_cpu.json")
        if mode in ("baseline", "train"):
            cmd.add_argument("--corpus", type=Path, default=ROOT / "donnees/apprentissage.txt")
            cmd.add_argument("--validation", type=Path, default=ROOT / "donnees/validation.txt")
        if mode == "baseline":
            cmd.add_argument("--report", type=Path, help="Nouveau fichier JSON de mesure")
        else:
            cmd.add_argument("--output", type=Path, help="Checkpoint .pt à lire ou à créer")
        if mode == "train":
            cmd.add_argument("--steps", type=int, required=True, help="Cible absolue, 1 à 100")
            cmd.add_argument("--resume", action="store_true")
        if mode == "generate":
            cmd.add_argument("--prompt", default="La ")
            cmd.add_argument("--length", type=int, default=250)
            cmd.add_argument("--temperature", type=float, default=.85)
            cmd.add_argument("--seed", type=int, default=42)
        if mode == "evaluate":
            cmd.add_argument("--validation", type=Path, default=ROOT / "donnees/validation.txt")
    return parser.parse_args()


def main():
    args = arguments()
    cfg = Config.read(args.config)
    torch.set_num_threads(cfg.threads)
    print(resources(cfg.min_free_mib), file=sys.stderr)
    if args.mode in ("generate", "evaluate"):
        default = DEFAULT_MODEL if DEFAULT_MODEL.exists() else Path("tysonlm.pt")
        model, tokenizer, state = load_model(args.output or default)
        if args.mode == "generate":
            print(sample(model, tokenizer, args.prompt, args.length, args.seed, args.temperature))
        else:
            data = tokenizer.encode(read_text(args.validation))
            print(json.dumps(dict(step=state.get("step"), characters=len(data),
                                  nll=evaluate(model, data, cfg.batch))))
        return

    corpus = Corpus.open(args.corpus, args.validation, cfg.context)
    exp = Experiment(cfg, corpus)
    print(json.dumps({k: v for k, v in exp.meta.items() if k != "chars"}), flush=True)
    if args.mode == "baseline":
        if args.report and (args.report.exists() or args.report.suffix.lower() != ".json"):
            raise ValueError("Choisir un nouveau fichier .json.")
        exp.report()
        if args.report:
            dump_json(args.report, exp.summary())
    else:
        exp.train(args.output or DEFAULT_MODEL, args.steps, args.resume)


if __name__ == "__main__":
    # La console Windows peut sinon refuser les caractères typographiques.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        if sys.argv[1:2] == ["v031"]:
            from commande031 import cli
            cli(sys.argv[2:])
        elif sys.argv[1:2] == ["v03"]:
            from litteraire import cli
            cli(sys.argv[2:])
        else:
            main()
    except KeyboardInterrupt:
        raise SystemExit("Interruption. Le dernier checkpoint complet reste utilisable.")
    except (ValueError, KeyError, OSError, FloatingPointError, MemoryError, RuntimeError) as error:
        raise SystemExit(f"TysonLM : {error}") from None
