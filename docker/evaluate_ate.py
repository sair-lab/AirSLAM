#!/usr/bin/env python3
"""Translational ATE of an AirVO trajectory against UMA-VI ground truth.

Same computation as the authors' `evo_ape tum <gt> <traj> -a` call in
run_batch.py: timestamp association (max 0.01 s), SE(3) Umeyama alignment
without scale, RMSE of the translation part. Prints `[demo] RESULT: PASS|FAIL`.
"""
import argparse
import math
import sys

from evo.core import metrics, sync
from evo.tools import file_interface


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt", help="ground truth, TUM format")
    parser.add_argument("traj", help="AirVO keyframe trajectory, TUM format")
    parser.add_argument("--max-rmse", type=float, required=True)
    parser.add_argument("--paper", type=float, default=float("nan"))
    parser.add_argument("--name", default="sequence")
    parser.add_argument("--max-diff", type=float, default=0.01)
    parser.add_argument("--report-only", action="store_true",
                        help="print the ATE without a PASS/FAIL verdict")
    args = parser.parse_args()

    traj_ref = file_interface.read_tum_trajectory_file(args.gt)
    traj_est = file_interface.read_tum_trajectory_file(args.traj)
    n_est = traj_est.num_poses
    traj_ref, traj_est = sync.associate_trajectories(traj_ref, traj_est, args.max_diff)
    n_matched = traj_est.num_poses
    if n_matched < 3:
        print(f"[demo] only {n_matched} poses matched the ground truth")
        if not args.report_only:
            print("[demo] RESULT: FAIL")
        return 1
    traj_est.align(traj_ref, correct_scale=False)

    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((traj_ref, traj_est))
    stats = ape.get_all_statistics()
    rmse = stats["rmse"]

    span = traj_ref.timestamps[-1] - traj_ref.timestamps[0]
    print(f"[demo] {args.name}: {n_est} keyframes, {n_matched} matched to ground truth "
          f"over {span:.1f} s")
    print(f"[demo] ATE (SE(3)-aligned) rmse={rmse:.4f} m mean={stats['mean']:.4f} m "
          f"max={stats['max']:.4f} m")
    if args.report_only:
        return 0
    paper = "n/a" if math.isnan(args.paper) else f"{args.paper:.4f} m"
    print(f"[demo] paper Table II: {paper}; threshold {args.max_rmse:.4f} m")
    verdict = "PASS" if rmse <= args.max_rmse else "FAIL"
    print(f"[demo] RESULT: {verdict} (rmse {rmse:.4f} m, threshold {args.max_rmse:.4f} m)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
