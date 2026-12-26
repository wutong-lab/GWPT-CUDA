"""Generate a simulated binary, prepare an observation, or run inference."""
import argparse
import shlex
import subprocess
from . import __version__, inject, prepare, run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gwpt-hl", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="action", required=True)
    sim = sub.add_parser("inject", help="Create a synthetic H1/L1 event with LALSimulation")
    sim.add_argument("--out", required=True, help="New event directory")
    sim.add_argument("--noise-seed", type=int, help="Add Gaussian noise (default: zero noise)")
    prep = sub.add_parser("prepare", help="Bundle an existing frequency-domain observation")
    prep.add_argument("--prepared", required=True, help="Input NPZ")
    prep.add_argument("--preparation", required=True, help="Preparation JSON")
    prep.add_argument("--out", required=True, help="New event directory")
    job = sub.add_parser("run", help="Run 10,000 sweeps, resume, or preview the command")
    job.add_argument("event", help="Local event directory or EVENTS.json")
    job.add_argument("--out", required=True, help="New run directory, or a previous run with --resume")
    job.add_argument("--seed", required=True, type=int, help="Independent sampler seed")
    job.add_argument("--resume", action="store_true")
    job.add_argument("--dry-run", action="store_true", help="Check inputs and print command without sampling")
    args = parser.parse_args(argv)
    try:
        if args.action == "inject":
            print(inject(args.out, noise_seed=args.noise_seed))
        elif args.action == "prepare":
            print(prepare(args.prepared, args.preparation, args.out))
        else:
            result = run(args.event, args.out, seed=args.seed, resume=args.resume, dry_run=args.dry_run)
            if args.dry_run:
                print(shlex.join(result))
            else:
                print(result["status"], "retained sweeps", result["retained_sweeps"])
                if result["status"] == "NOT_READY":
                    parser.exit(2, "Warmup did not meet the criteria. Inspect REPORT.json.\n")
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, ImportError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"gwpt-hl: {error}\n")


if __name__ == "__main__":
    main()
