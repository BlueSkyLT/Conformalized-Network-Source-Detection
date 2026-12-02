#!/usr/bin/env python3
"""
Learn Then Test (LTT) Framework for CPNet-CLM

This module implements the LTT framework with Pareto Testing for finding valid
lambda configurations that provide statistical guarantees on recall.

The LTT approach treats lambda selection as a multiple hypothesis testing problem:
1. Define a candidate grid Λ of lambda configurations
2. Split calibration data into optimization (D_opt) and validation (D_val) sets
3. Use Pareto testing to efficiently search for optimal configurations
4. Perform fixed sequence testing with FWER control

Reference: https://doi.org/10.48550/arXiv.2306.10193
"""

import os
import sys
import logging
import multiprocessing as mp
import numpy as np
from scipy.stats import binom
from typing import List, Tuple, Dict, Set, Optional
import networkx as nx
from dataclasses import dataclass


MAX_N_GRID = 10


_POOL_SAMPLES = None
_POOL_GRAPH = None
_POOL_GAMMA = 1.0
_POOL_SAMPLE_WEIGHTS = None

# Handle imports for both direct execution and module import
try:
    from lambda_rules import LambdaRules, generate_lambda_grid
except ImportError:
    from clm.lambda_rules import LambdaRules, generate_lambda_grid


@dataclass
class LambdaCandidate:
    """Data class for a lambda configuration candidate."""
    lambda1: float
    lambda2: float
    lambda3: float
    risk: float = 0.0  # 1 - recall
    efficiency: float = 0.0  # 1 / set_size or negative set_size
    p_value: float = 1.0
    
    @property
    def config(self) -> Tuple[float, float, float]:
        return (self.lambda1, self.lambda2, self.lambda3)


def _resolve_n_jobs(n_jobs: Optional[int]) -> int:
    """Resolve process count from user input.

    None or 0 means auto. Negative values follow joblib-style semantics,
    e.g. -1 means all CPUs, -2 means all but one.
    """
    cpu_count = os.cpu_count() or 1
    if n_jobs is None or n_jobs == 0:
        return max(1, min(cpu_count, 8))
    if n_jobs < 0:
        return max(1, cpu_count + 1 + n_jobs)
    return max(1, int(n_jobs))


def _init_candidate_pool(samples: List[Dict], G: nx.Graph, gamma: float,
                         sample_weights: Optional[np.ndarray]) -> None:
    """Initializer for multiprocessing pool worker state."""
    global _POOL_SAMPLES, _POOL_GRAPH, _POOL_GAMMA, _POOL_SAMPLE_WEIGHTS
    _POOL_SAMPLES = samples
    _POOL_GRAPH = G
    _POOL_GAMMA = gamma
    _POOL_SAMPLE_WEIGHTS = sample_weights


def _evaluate_candidate_pool(lambda_config: Tuple[float, float, float]) -> Tuple[Tuple[float, float, float], float, float]:
    """Evaluate one lambda candidate inside worker process."""
    summary = compute_candidate_summary(
        lambda_config,
        _POOL_SAMPLES,
        _POOL_GRAPH,
        _POOL_GAMMA,
        sample_weights=_POOL_SAMPLE_WEIGHTS
    )
    return lambda_config, summary['risk'], summary['efficiency']


def compute_candidate_summary(lambda_config: Tuple[float, float, float],
                              samples: List[Dict], G: nx.Graph,
                              gamma: float = 1.0,
                              sample_weights: Optional[np.ndarray] = None) -> Dict:
    """Compute risk and efficiency statistics in a single pass over samples."""
    rules = LambdaRules(lambda_config[0], lambda_config[1], lambda_config[2], gamma)

    n_samples = len(samples)
    n_gt_rejected = 0
    n_full_recall = 0
    recalls = []
    sizes = []
    total_fp_removed = 0
    total_fp_remaining = 0
    weighted_mode = sample_weights is not None

    if sample_weights is None:
        sample_weights = np.ones(n_samples, dtype=float)
    else:
        sample_weights = np.asarray(sample_weights, dtype=float)
        if len(sample_weights) != n_samples:
            raise ValueError("sample_weights length must match samples length")
        sample_weights = np.clip(sample_weights, 0.0, None)

    weight_sum = float(np.sum(sample_weights))
    if weight_sum <= 0.0:
        sample_weights = np.ones(n_samples, dtype=float)
        weight_sum = float(n_samples)

    for sample in samples:
        refined = rules.refine_cp_set(
            sample['cp_set'], sample['probs'], G, sample.get('infected_nodes')
        )

        true_sources = set(np.nonzero(sample['ground_truths'])[0])
        n_true = len(true_sources)
        n_hit = len(refined & true_sources)

        if n_true == 0:
            recall = 1.0
        else:
            recall = n_hit / n_true

        set_size = len(refined)

        recalls.append(recall)
        sizes.append(set_size)

        if recall == 1.0:
            n_full_recall += 1
        else:
            n_gt_rejected += (n_true - n_hit)

        fp_in_cp = sample['cp_set'] - true_sources
        fp_in_refined = refined - true_sources
        total_fp_removed += len(fp_in_cp) - len(fp_in_refined)
        total_fp_remaining += len(fp_in_refined)

    avg_recall = float(np.dot(sample_weights, np.asarray(recalls))) / weight_sum if n_samples > 0 else 0.0
    empirical_risk = 1.0 - avg_recall
    avg_size = float(np.dot(sample_weights, np.asarray(sizes))) / weight_sum if n_samples > 0 else 0.0

    return {
        'risk': empirical_risk,
        'efficiency': -avg_size,
        'risk_details': {
            'avg_recall': avg_recall,
            'n_full_recall': n_full_recall,
            'n_samples': n_samples,
            'n_gt_rejected': n_gt_rejected,
            'recall_std': np.std(recalls) if recalls else 0.0,
            'recall_min': np.min(recalls) if recalls else 0.0,
            'weighted': weighted_mode,
        },
        'eff_details': {
            'avg_size': avg_size,
            'size_std': np.std(sizes) if sizes else 0.0,
            'size_min': np.min(sizes) if sizes else 0.0,
            'size_max': np.max(sizes) if sizes else 0.0,
            'total_fp_removed': total_fp_removed,
            'total_fp_remaining': total_fp_remaining,
        }
    }


def compute_empirical_risk(lambda_config: Tuple[float, float, float],
                           samples: List[Dict], G: nx.Graph,
                           gamma: float = 1.0,
                           logger: Optional[logging.Logger] = None) -> Tuple[float, Dict]:
    """
    Compute empirical risk (1 - recall) for a lambda configuration.
    
    Args:
        lambda_config: (λ₁, λ₂, λ₃) tuple
        samples: List of sample dictionaries with keys:
                 'probs', 'ground_truths', 'cp_set', 'infected_nodes'
        G: NetworkX graph
        gamma: Distance decay parameter
        logger: Optional logger for detailed output
    
    Returns:
        Tuple of (empirical_risk, details_dict)
    """
    summary = compute_candidate_summary(lambda_config, samples, G, gamma)
    return summary['risk'], summary['risk_details']


def compute_efficiency(lambda_config: Tuple[float, float, float],
                       samples: List[Dict], G: nx.Graph,
                       gamma: float = 1.0) -> Tuple[float, Dict]:
    """
    Compute efficiency metric (negative average set size).
    
    Lower set size = higher efficiency (more negative).
    
    Args:
        lambda_config: (λ₁, λ₂, λ₃) tuple
        samples: List of sample dictionaries
        G: NetworkX graph
        gamma: Distance decay parameter
    
    Returns:
        Tuple of (negative_avg_size, details_dict)
    """
    summary = compute_candidate_summary(lambda_config, samples, G, gamma)
    return summary['efficiency'], summary['eff_details']


def is_pareto_dominated(candidate: LambdaCandidate, 
                        others: List[LambdaCandidate]) -> bool:
    """
    Check if a candidate is Pareto-dominated by any other candidate.
    
    A candidate is dominated if there exists another candidate that is:
    - At least as good in all objectives (risk, efficiency)
    - Strictly better in at least one objective
    
    Args:
        candidate: Candidate to check
        others: List of other candidates
    
    Returns:
        True if candidate is dominated
    """
    for other in others:
        # Check if other dominates candidate
        # Lower risk is better, higher (less negative) efficiency is worse
        at_least_as_good = (other.risk <= candidate.risk and 
                           other.efficiency >= candidate.efficiency)
        strictly_better = (other.risk < candidate.risk or 
                          other.efficiency > candidate.efficiency)
        if at_least_as_good and strictly_better:
            return True
    
    return False


def find_pareto_frontier(candidates: List[LambdaCandidate]) -> List[LambdaCandidate]:
    """
    Find the Pareto frontier among candidates.
    
    The Pareto frontier contains all non-dominated candidates.
    
    Args:
        candidates: List of all candidates with computed risk and efficiency
    
    Returns:
        List of candidates on the Pareto frontier
    """
    pareto_frontier = []
    
    for candidate in candidates:
        if not is_pareto_dominated(candidate, candidates):
            pareto_frontier.append(candidate)

    return pareto_frontier



def compute_binomial_pvalue(n_samples: int, empirical_risk: float, 
                            epsilon: float) -> float:
    """
    Compute binomial tail p-value for risk control.
    
    Tests H₀: true risk ≤ ε (configuration is safe).
    
    p = P(X >= k | X ~ Binom(n, ε))
      = 1 - P(X <= k-1 | X ~ Binom(n, ε))
      = 1 - binom.cdf(k - 1, n, ε)
    
    A configuration PASSES (is accepted as safe) when p_value > delta,
    meaning we cannot reject H₀ at level delta.
    A configuration FAILS when p_value <= delta, meaning the observed
    failures are statistically unlikely under H₀: risk <= epsilon.
    
    Args:
        n_samples: Number of validation samples
        empirical_risk: Observed empirical risk (fraction of failures)
        epsilon: Target risk level (e.g., 0.1)
    
    Returns:
        P-value (probability of observing >= k failures under H₀)
    """
    k = int(np.ceil(n_samples * empirical_risk))
    if k == 0:
        return 1.0  # Zero failures → clearly safe
    p_value = 1.0 - binom.cdf(k - 1, n_samples, epsilon)
    return p_value

class LTTCalibrator:
    """
    Learn Then Test Calibrator for finding valid lambda configurations.
    
    Implements Pareto Testing to efficiently search the lambda space while
    controlling the family-wise error rate (FWER).
    
    Attributes:
        alpha: Recall error tolerance (we want recall >= 1 - alpha)
        delta: Statistical failure probability
        epsilon: Target risk level
        gamma: Distance decay parameter for lambda rules
        n_grid_points: Number of points per dimension in lambda grid
    """
    
    def __init__(self, alpha: float = 0.1, delta: float = 0.1,
                 epsilon: float = 0.1, gamma: float = 1.0,
                 n_grid_points: int = 10,
                 n_jobs: Optional[int] = None,
                 reweight_opt: bool = False,
                 reweight_strength: float = 1.0):
        """
        Initialize LTT calibrator.
        
        Args:
            alpha: Recall error tolerance
            delta: Statistical failure probability (controls FWER)
            epsilon: Target risk level
            gamma: Distance decay for lambda rules
            n_grid_points: Grid resolution per dimension
            n_jobs: Number of worker processes for Stage 1 candidate scoring.
                None/0 uses auto, -1 uses all CPUs.
            reweight_opt: Whether to reweight optimization samples in Stage 1.
            reweight_strength: Strength of optimization reweighting (>=0).
        """
        self.alpha = alpha
        self.delta = delta
        self.epsilon = epsilon
        self.gamma = gamma
        self.n_grid_points = int(np.clip(n_grid_points, 2, MAX_N_GRID))
        self.n_jobs = _resolve_n_jobs(n_jobs)
        self.reweight_opt = reweight_opt
        self.reweight_strength = max(0.0, float(reweight_strength))

    def _compute_opt_sample_weights(self, samples: List[Dict]) -> np.ndarray:
        """Compute optimization-split sample weights from CP residual misses.

        Weight_i = 1 + s * normalized(1 - CP_recall_i), then normalized to mean 1.
        This only affects Stage 1 ranking; Stage 2 testing remains unchanged.
        """
        n_samples = len(samples)
        if n_samples == 0 or not self.reweight_opt:
            return np.ones(n_samples, dtype=float)

        misses = np.zeros(n_samples, dtype=float)
        for i, sample in enumerate(samples):
            gt_sources = set(np.nonzero(sample['ground_truths'])[0])
            if len(gt_sources) == 0:
                misses[i] = 0.0
                continue

            cp_set = sample['cp_set']
            cp_recall = len(cp_set & gt_sources) / len(gt_sources)
            misses[i] = 1.0 - cp_recall

        denom = float(np.max(misses)) if n_samples > 0 else 0.0
        if denom <= 0.0:
            return np.ones(n_samples, dtype=float)

        normalized = misses / denom
        weights = 1.0 + self.reweight_strength * normalized
        mean_w = float(np.mean(weights))
        if mean_w > 0.0:
            weights = weights / mean_w
        return weights
    
    def _prepare_samples(self, probs_list: List[np.ndarray],
                         ground_truths_list: List[np.ndarray],
                         cp_sets_list: List[Set[int]],
                         infected_nodes_list: Optional[List[Set[int]]] = None) -> List[Dict]:
        """
        Prepare sample dictionaries for evaluation.
        
        Args:
            probs_list: List of probability arrays
            ground_truths_list: List of ground truth arrays
            cp_sets_list: List of original CP sets
            infected_nodes_list: Optional list of infected node sets
        
        Returns:
            List of sample dictionaries
        """
        samples = []
        n_samples = len(probs_list)
        
        for i in range(n_samples):
            sample = {
                'probs': probs_list[i],
                'ground_truths': ground_truths_list[i],
                'cp_set': cp_sets_list[i]
            }
            if infected_nodes_list is not None:
                sample['infected_nodes'] = infected_nodes_list[i]
            samples.append(sample)
        
        return samples
    
    def _create_candidates(self, samples: List[Dict], G: nx.Graph,
                           sample_weights: Optional[np.ndarray] = None) -> List[LambdaCandidate]:
        """
        Create candidate list with computed risk and efficiency.
        
        Args:
            samples: List of sample dictionaries
            G: NetworkX graph
        
        Returns:
            List of LambdaCandidate objects
        """
        grid = generate_lambda_grid(self.n_grid_points)
        candidates = []

        if len(grid) == 0:
            return candidates

        use_parallel = self.n_jobs > 1 and len(grid) > 1

        if use_parallel:
            n_workers = min(self.n_jobs, len(grid))
            chunksize = max(1, len(grid) // (n_workers * 4))
            with mp.Pool(
                processes=n_workers,
                initializer=_init_candidate_pool,
                initargs=(samples, G, self.gamma, sample_weights)
            ) as pool:
                eval_results = pool.map(_evaluate_candidate_pool, grid, chunksize=chunksize)

            for config, risk, efficiency in eval_results:
                candidates.append(
                    LambdaCandidate(
                        lambda1=config[0],
                        lambda2=config[1],
                        lambda3=config[2],
                        risk=risk,
                        efficiency=efficiency,
                    )
                )
        else:
            for config in grid:
                summary = compute_candidate_summary(
                    config, samples, G, self.gamma, sample_weights=sample_weights
                )
                candidates.append(
                    LambdaCandidate(
                        lambda1=config[0],
                        lambda2=config[1],
                        lambda3=config[2],
                        risk=summary['risk'],
                        efficiency=summary['efficiency'],
                    )
                )
        
        return candidates
    
    def calibrate(self, calibration_data: Dict, G: nx.Graph,
                  opt_ratio: float = 0.5,
                  verbose: bool = True,
                  logger: Optional[logging.Logger] = None) -> Tuple[Optional[Tuple[float, float, float]], 
                                                  List[Tuple[float, float, float]],
                                                  Dict]:
        """
        Run LTT calibration to find valid lambda configurations.
        
        Args:
            calibration_data: Dictionary with keys:
                - 'probs': List of probability arrays
                - 'ground_truths': List of ground truth arrays
                - 'cp_sets': List of original CP sets
                - 'infected_nodes': Optional list of infected node sets
            G: NetworkX graph
            opt_ratio: Fraction of data for optimization (rest for validation)
            verbose: Print progress information
            logger: Optional logger for detailed output
        
        Returns:
            Tuple of (best_lambda, valid_lambdas_list, details_dict)
            best_lambda is None if no valid configuration found
        """
        probs_list = calibration_data['probs']
        ground_truths_list = calibration_data['ground_truths']
        cp_sets_list = calibration_data['cp_sets']
        infected_nodes_list = calibration_data.get('infected_nodes')
        
        n_total = len(probs_list)
        n_opt = int(n_total * opt_ratio)
        n_val = n_total - n_opt
        
        log = logger.info if logger else print
        log_debug = logger.debug if logger else (lambda x: None)
        
        if verbose:
            log(f"LTT Calibration: {n_total} samples")
            log(f"  Optimization set: {n_opt}, Validation set: {n_val}")
        
        # Split data
        opt_samples = self._prepare_samples(
            probs_list[:n_opt], ground_truths_list[:n_opt],
            cp_sets_list[:n_opt], 
            infected_nodes_list[:n_opt] if infected_nodes_list else None
        )
        val_samples = self._prepare_samples(
            probs_list[n_opt:], ground_truths_list[n_opt:],
            cp_sets_list[n_opt:],
            infected_nodes_list[n_opt:] if infected_nodes_list else None
        )
        
        # Stage 1: Find Pareto frontier on optimization set
        if verbose:
            log("Stage 1: Finding Pareto frontier on optimization set...")
            log(f"  Stage 1 workers: {self.n_jobs}")

        opt_weights = self._compute_opt_sample_weights(opt_samples)
        if verbose and self.reweight_opt:
            log(
                f"  Stage 1 reweighting: enabled (strength={self.reweight_strength:.2f}, "
                f"w_min={np.min(opt_weights):.3f}, w_max={np.max(opt_weights):.3f})"
            )
        
        candidates = self._create_candidates(opt_samples, G, sample_weights=opt_weights)
        pareto_candidates = find_pareto_frontier(candidates)
        
        if verbose:
            log(f"  Grid size: {len(candidates)}, Pareto candidates: {len(pareto_candidates)}")
        
        # Sort by risk (ascending) for sequential testing
        pareto_candidates.sort(key=lambda c: c.risk)
        
        # Stage 2: Fixed sequence testing on validation set with detailed logging
        if verbose:
            log("Stage 2: Sequential testing on validation set...")
            log(f"  {'Lambda Config':<30} {'Val Risk':>10} {'P-value':>10} {'Recall':>10} {'Size':>10} {'Status':>10}")
            log("  " + "-" * 80)
        
        valid_lambdas = []
        test_details = []
        
        for candidate in pareto_candidates:
            # Compute detailed empirical risk on validation set
            summary = compute_candidate_summary(candidate.config, val_samples, G, self.gamma)
            val_risk = summary['risk']
            risk_details = summary['risk_details']
            eff_details = summary['eff_details']
            
            # Compute p-value
            p_value = compute_binomial_pvalue(n_val, val_risk, self.epsilon)
            candidate.p_value = p_value
            
            status = "PASS" if p_value >= self.delta else "FAIL"
            
            detail = {
                'config': candidate.config,
                'val_risk': val_risk,
                'p_value': p_value,
                'avg_recall': risk_details['avg_recall'],
                'avg_size': eff_details['avg_size'],
                'n_gt_rejected': risk_details['n_gt_rejected'],
                'n_full_recall': risk_details['n_full_recall'],
                'total_fp_removed': eff_details['total_fp_removed'],
                'total_fp_remaining': eff_details['total_fp_remaining'],
                'status': status
            }
            test_details.append(detail)
            
            if verbose:
                config_str = f"({candidate.lambda1:.3f}, {candidate.lambda2:.3f}, {candidate.lambda3:.3f})"
                log(f"  {config_str:<30} {val_risk:>10.4f} {p_value:>10.4f} {risk_details['avg_recall']:>10.4f} {eff_details['avg_size']:>10.2f} {status:>10}")
                
                # Log warnings for GT rejections
                if risk_details['n_gt_rejected'] > 0 and logger:
                    logger.warning(f"    ⚠️  GT sources rejected: {risk_details['n_gt_rejected']}, "
                                  f"Full recall samples: {risk_details['n_full_recall']}/{n_val}")
            
            # Test: accept if p-value >= delta
            if p_value >= self.delta:
                valid_lambdas.append(candidate)
            else:
                # Fixed sequence testing: stop at first failure (FWER control)
                if verbose:
                    log(f"  ⛔ Stopping at first failure (FWER control)")
                break
        
        if verbose:
            log(f"\nFound {len(valid_lambdas)} valid configurations")
        
        # Compile details
        details = {
            'grid_size': len(candidates),  # Use candidates length as grid size
            'n_pareto': len(pareto_candidates),
            'n_valid': len(valid_lambdas),
            'n_opt': n_opt,
            'n_val': n_val,
            'test_details': test_details
        }
        
        # Select best (most efficient) among valid configurations
        if len(valid_lambdas) == 0:
            if verbose:
                log("⚠️  Warning: No valid lambda found. Using default.")
            return None, [], details
        
        # Select most efficient (largest negative efficiency = smallest set)
        best_candidate = min(valid_lambdas, key=lambda c: -c.efficiency)
        
        if verbose:
            log(f"Best λ: ({best_candidate.lambda1:.4f}, {best_candidate.lambda2:.4f}, "
                  f"{best_candidate.lambda3:.4f})")
        
        return best_candidate.config, [c.config for c in valid_lambdas], details


def calibrate_ltt(calibration_data: Dict, G: nx.Graph,
                  alpha: float = 0.1, delta: float = 0.1, 
                  epsilon: float = 0.1, gamma: float = 1.0,
                  n_grid_points: int = 10,
                  n_jobs: Optional[int] = None,
                  reweight_opt: bool = False,
                  reweight_strength: float = 1.0,
                  verbose: bool = True,
                  logger: Optional[logging.Logger] = None) -> Tuple[Optional[Tuple[float, float, float]], 
                                                  List[Tuple[float, float, float]],
                                                  Dict]:
    """
    Convenience function for LTT calibration.
    
    Args:
        calibration_data: Dictionary with calibration samples
        G: NetworkX graph
        alpha: Recall error tolerance
        delta: Statistical failure probability
        epsilon: Target risk level
        gamma: Distance decay parameter
        n_grid_points: Grid resolution
        n_jobs: Number of worker processes for Stage 1 (None/0 auto, -1 all CPUs)
        reweight_opt: Enable optimization-only residual reweighting in Stage 1.
        reweight_strength: Strength of Stage 1 residual reweighting.
        verbose: Print progress
        logger: Optional logger for detailed output
    
    Returns:
        Tuple of (best_lambda, valid_lambdas_list, details_dict)
    """
    effective_n_grid = int(np.clip(n_grid_points, 2, MAX_N_GRID))
    if logger and effective_n_grid != n_grid_points:
        logger.warning(
            f"Requested n_grid={n_grid_points} exceeds budget policy. "
            f"Clipping to {effective_n_grid}."
        )
    calibrator = LTTCalibrator(
        alpha,
        delta,
        epsilon,
        gamma,
        effective_n_grid,
        n_jobs=n_jobs,
        reweight_opt=reweight_opt,
        reweight_strength=reweight_strength,
    )
    return calibrator.calibrate(calibration_data, G, verbose=verbose, logger=logger)


if __name__ == '__main__':
    # Example usage
    print("LTT Framework for CPNet-CLM")
    print("=" * 50)
    
    # Create test graph
    G = nx.karate_club_graph()
    n_nodes = G.number_of_nodes()
    
    # Generate synthetic calibration data
    np.random.seed(42)
    n_samples = 100
    
    calibration_data = {
        'probs': [],
        'ground_truths': [],
        'cp_sets': [],
        'infected_nodes': []
    }
    
    for _ in range(n_samples):
        # Random probabilities
        probs = np.random.rand(n_nodes)
        probs = probs / probs.sum()
        
        # Random ground truth (1-3 sources)
        n_sources = np.random.randint(1, 4)
        gt_sources = np.random.choice(n_nodes, n_sources, replace=False)
        ground_truths = np.zeros(n_nodes)
        ground_truths[gt_sources] = 1
        
        # Random CP set (top 15 nodes)
        top_nodes = np.argsort(-probs)[:15]
        cp_set = set(top_nodes)
        
        # Infected nodes (superset of sources)
        infected = set(gt_sources)
        infected.update(np.random.choice(n_nodes, 10, replace=False))
        
        calibration_data['probs'].append(probs)
        calibration_data['ground_truths'].append(ground_truths)
        calibration_data['cp_sets'].append(cp_set)
        calibration_data['infected_nodes'].append(infected)
    
    # Run LTT calibration
    best_lambda, valid_lambdas, details = calibrate_ltt(
        calibration_data, G,
        alpha=0.1, delta=0.1, epsilon=0.1,
        n_grid_points=5,  # Small for demo
        verbose=True
    )
    
    print(f"\nResult:")
    print(f"  Best λ: {best_lambda}")
    print(f"  Valid λ count: {len(valid_lambdas)}")
    print(f"  Grid size: {details['grid_size']}")
    print(f"  Pareto candidates: {details['n_pareto']}")
