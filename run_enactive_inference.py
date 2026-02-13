"""Main entry point for lean meditation model training and simulation.

Usage:
    python run_enactive_inference.py run --timesteps 1000 --phenotypes expert novice
    python run_enactive_inference.py plot --tail-steps 500
"""

import argparse
import sys
import os
# Workaround for OpenMP conflict on macOS
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import logging
import matplotlib
matplotlib.use('Agg')  # Force headless backend to prevent hangs
from pathlib import Path
from typing import List, Tuple, Optional, Dict

from model.training_loop import train_meditation
from viz.analysis import print_summary
from viz.analysis_utils import (
    get_tail_window,
    compute_network_profiles,
    compute_thoughtseed_means,
    compute_tail_statistics,
    TAIL_STEPS as DEFAULT_TAIL_STEPS,
)
from utils.config import STATES, NETWORKS, THOUGHTSEEDS

from viz.convergence import plot_convergence
from viz.radar_plot import plot_comparison
from viz.hierarchy import plot_hierarchy
from viz.attractors import plot_attractor_pca
from viz.diagnostics import plot_fe_and_dwell, plot_transitions
from viz.animations import animate_attractor_dynamics

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def run_training_and_simulation(
    timesteps: int,
    seed: int,
    phenotypes: List[str],
    output_dir: Path,
    save_results: bool = True,
) -> Dict[str, Dict]:
    """Train specified phenotypes and return results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for phenotype in phenotypes:
        logger.info("=" * 70)
        logger.info(f"PHASE: TRAINING {phenotype.upper()} PHENOTYPE")
        logger.info("=" * 70)
        
        try:
            res = train_meditation(
                experience_level=phenotype,
                timesteps=timesteps,
                seed=seed,
                save_results=save_results,
                output_dir=str(output_dir),
            )
            print_summary(res)
            
            # Log detailed dwell stats
            if 'detailed_dwell_times' in res:
                logger.info("Detailed Dwell Time Statistics:")
                for state, stats in res['detailed_dwell_times'].items():
                    logger.info(f"  {state:<20}: mean={stats['mean']:.1f}, std={stats['std']:.1f}, "
                                f"min={stats['min']:.1f}, max={stats['max']:.1f}, count={stats['count']}")
            
            results[phenotype] = res
        except Exception as e:
            logger.error(f"Failed to train phenotype {phenotype}: {e}", exc_info=True)

    logger.info("=" * 70)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 70)
    if save_results:
        logger.info(f"Results saved to: {output_dir}/")
        for phenotype in results.keys():
            logger.info(f"  - training_results_{phenotype}_seed{seed}.json")

    return results


def generate_plots(
    results: Dict[str, Dict],
    plot_dir: Path,
    tail_steps: int,
    animation_dir: Optional[Path] = None,
) -> None:
    """Generate all comparison and individual plots and animations."""
    if not results:
        logger.warning("No results to plot.")
        return

    plot_dir.mkdir(parents=True, exist_ok=True)
    if animation_dir:
        animation_dir.mkdir(parents=True, exist_ok=True)
    
    # Needs at least expert and novice for full comparison plots
    expert_results = results.get("expert")
    novice_results = results.get("novice")

    if not expert_results or not novice_results:
        logger.warning("Specialized comparison plots require both 'expert' and 'novice' results.")
        logger.warning(f"Available: {list(results.keys())}")
        logger.info("Creating individual plots where possible...")

    logger.info("=" * 70)
    logger.info("GENERATING PLOTS")
    logger.info("=" * 70)

    # Process individual results first
    processed_tails = {}
    
    for phenotype, res in results.items():
        logger.info(f"  - Processing {phenotype} tail data...")
        try:
            tail = get_tail_window(res, tail_steps)
            
            # Enrich tail with analytics
            tail_stats = compute_tail_statistics(res, STATES, tail_steps)
            tail.update(tail_stats)
            
            logger.info(f"  - Plotting convergence for {phenotype}...")
            plot_convergence(res, str(plot_dir / f"FigS1_Convergence_{phenotype.title()}.pdf"))
            
            processed_tails[phenotype] = tail
        except Exception as e:
            logger.error(f"Error processing stats/plots for {phenotype}: {e}", exc_info=True)

    # Comparative plots (Hardcoded 2-way comparison for now as per viz modules)
    if "expert" in processed_tails and "novice" in processed_tails:
        try:
            expert_tail = processed_tails["expert"]
            novice_tail = processed_tails["novice"]
            
            # Pre-compute profiles for radar plot
            expert_res = results["expert"]
            novice_res = results["novice"]
            expert_network_profiles = compute_network_profiles(expert_res, STATES, NETWORKS, tail_steps)
            novice_network_profiles = compute_network_profiles(novice_res, STATES, NETWORKS, tail_steps)
            
            expert_tail["network_profiles_mean"] = expert_network_profiles
            novice_tail["network_profiles_mean"] = novice_network_profiles
            
            logger.info(f"    Tail analysis window: {tail_steps} steps")

            logger.info("  - fig2a.pdf (Radar Comparison)")
            plot_comparison(novice_tail, expert_tail, str(plot_dir / "fig2a.pdf"))

            logger.info("  - fig2b.pdf (Free Energy & Dwell)")
            plot_fe_and_dwell(novice_tail, expert_tail, str(plot_dir / "fig2b.pdf"))

            logger.info("  - fig2c.pdf (Transitions)")
            plot_transitions(novice_tail, expert_tail, str(plot_dir / "fig2c.pdf"))

            logger.info("  - fig3a/b.pdf (Hierarchy)")
            plot_hierarchy(novice_tail, str(plot_dir / "fig3a.pdf"), "Novice")
            plot_hierarchy(expert_tail, str(plot_dir / "fig3b.pdf"), "Expert")

            logger.info("  - fig4.pdf (Attractor PCA)")
            plot_attractor_pca(novice_tail, expert_tail, str(plot_dir / "fig4.pdf"))
        except Exception as e:
            logger.error(f"Error generating comparative plots: {e}", exc_info=True)

    # Animations (Post-processing, last step)
    if animation_dir:
        logger.info("  - Generating animations...")
        for phenotype in processed_tails:
            tail = processed_tails[phenotype]
            try:
                logger.info(f"    ... {phenotype} (this may take a moment)")
                animate_attractor_dynamics(
                    tail, 
                    str(animation_dir / f"attractor_dynamics_{phenotype}.gif"),
                    tail_steps=tail_steps,
                    interval=50,
                    decimate=5
                )
            except Exception as e:
                logger.error(f"    ERROR generating animation for {phenotype}: {e}")

    logger.info("=" * 70)
    logger.info("PLOTTING COMPLETE")
    logger.info("=" * 70)
    logger.info(f"All plots: {plot_dir}/")
    if animation_dir:
        logger.info(f"All animations: {animation_dir}/")


def _load_results(output_dir: Path, seed: int, phenotypes: List[str]) -> Optional[Dict[str, Dict]]:
    results = {}
    missing = []
    
    logger.info(f"Loading results from {output_dir}/...")
    
    for phenotype in phenotypes:
        path = output_dir / f"training_results_{phenotype}_seed{seed}.json"
        if not path.exists():
            missing.append(path)
            continue
            
        with open(path, "r") as f:
            try:
                results[phenotype] = json.load(f)
            except json.JSONDecodeError:
                logger.error(f"ERROR: Could not parse {path}")
                return None

    if missing:
        logger.error("ERROR: Could not find saved results:")
        for path in missing:
            logger.error(f"  Missing: {path}")
        logger.info("Run with 'run' command first to generate results.")
        return None

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Enactive Inference Model Orchestrator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")
    
    # Shared arguments
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parent_parser.add_argument("--data-dir", type=str, default="output/data", help="Directory for data output/input")
    parent_parser.add_argument("--plot-dir", type=str, default="output/figures", help="Directory for plot output")
    parent_parser.add_argument("--animation-dir", type=str, default="output/animations", help="Directory for animation output")
    parent_parser.add_argument("--phenotypes", nargs="+", default=["expert", "novice"], help="Phenotypes to process")
    parent_parser.add_argument("--tail-steps", type=int, default=DEFAULT_TAIL_STEPS, help="Steps at end of run to analyze")
    parent_parser.add_argument("--no-animations", action="store_true", help="Skip animation generation")

    # Run command
    run_parser = subparsers.add_parser("run", parents=[parent_parser], help="Train phenotypes and generate plots")
    run_parser.add_argument("--timesteps", type=int, default=10000, help="Simulation timesteps per run")
    run_parser.add_argument("--no-plots", action="store_true", help="Skip plot generation after run")

    # Plot command
    plot_parser = subparsers.add_parser("plot", parents=[parent_parser], help="Generate plots from existing data")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    data_dir = Path(args.data_dir)
    plot_dir = Path(args.plot_dir)
    anim_dir = Path(args.animation_dir) if not args.no_animations else None

    if args.command == "run":
        results = run_training_and_simulation(
            timesteps=args.timesteps,
            seed=args.seed,
            phenotypes=args.phenotypes,
            output_dir=data_dir,
            save_results=True
        )
        if not args.no_plots:
            generate_plots(results, plot_dir, args.tail_steps, animation_dir=anim_dir)
            
    elif args.command == "plot":
        results = _load_results(data_dir, args.seed, args.phenotypes)
        if results:
            generate_plots(results, plot_dir, args.tail_steps, animation_dir=anim_dir)


if __name__ == "__main__":
    main()
