"""Inject a binary black hole into any supported network. Preview unless --sample is set."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from gwpt_cuda import preview, run
from gwpt_cuda.detectors import ET, parse
from gwpt_cuda.injection import inject
from gwpt_cuda.observation import BBH, save


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--detectors", default="HL", help="e.g. V1, ET, H1+V1, ET+LVK")
    cli.add_argument("--waveform", choices=BBH, default="IMRPhenomXPHM", help="injection model")
    cli.add_argument("--recover", choices=BBH, help="recovery model, defaults to injection model")
    cli.add_argument("--backend", choices=("cpu", "cuda", "split"), default="cpu",
                     help="recovery waveform backend. Sampling always requires CUDA")
    cli.add_argument("--noise-seed", type=int, help="add Gaussian noise, omitted for zero noise")
    cli.add_argument("--seed", type=int, default=42, help="sampler seed")
    cli.add_argument("--save", type=Path, metavar="FILE.npz", help="keep a reusable observation")
    cli.add_argument("--sample", type=Path, metavar="DIR", help="run inference in a new directory")
    args = cli.parse_args()
    if args.save and args.save.suffix.lower() != ".npz":
        cli.error("--save requires a new .npz path")

    # Reuse the binary, analysis band and priors from the editable YAML.
    cfg = yaml.safe_load(Path(__file__).with_name("hl.yaml").read_text())
    channels = parse(args.detectors)
    event = dict(cfg["event"], name="BBH-" + "-".join(channels), detectors=args.detectors)
    event["f_min"] = {k: 10.0 if k in ET else 20.0 for k in channels}
    data = inject(event, cfg["source"], waveform=args.waveform, noise_seed=args.noise_seed)

    options = dict(seed=args.seed, waveform=args.recover or args.waveform,
                   waveform_backend=args.backend, profile="long", steps=10000,
                   workers=4, walkers=32, candidates=512)
    with TemporaryDirectory() as tmp:
        observation = args.save or Path(tmp) / "signal.npz"
        save(observation, data)
        checked = preview(observation, **options)
        info = checked["config"]
        print(json.dumps({
            "detectors": info["detectors"],
            "dimension": info["dimension"],
            "injection": args.waveform,
            "recovery": info["waveform"],
            "backend": info["backend"],
            "retained_sweeps": checked["plan"]["retained"],
            "seed": args.seed,
            "observation": str(args.save) if args.save else None,
        }, indent=2))
        if args.sample:
            report = run(observation, out=args.sample, **options)
            print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
