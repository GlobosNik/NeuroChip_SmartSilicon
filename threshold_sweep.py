"""Tune the Tier 1 decision threshold and class-weight multipliers using validation data only.

In the DataTrainer notebook, either run this file with ``%run -i threshold_sweep.py``
or import ``sweep_tier1_thresholds`` / ``sweep_tier1_weights`` and pass the notebook's
model, validation loader, device, ``forward_batch``, and ``graph_targets`` objects.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np


def _metrics_from_predictions(
	predictions: np.ndarray,
	targets: np.ndarray,
) -> dict[str, float]:
	positive = targets == 1
	negative = ~positive

	true_positive = int(np.count_nonzero(predictions & positive))
	false_negative = int(np.count_nonzero(~predictions & positive))
	true_negative = int(np.count_nonzero(~predictions & negative))
	false_positive = int(np.count_nonzero(predictions & negative))

	faulty_recall = true_positive / max(true_positive + false_negative, 1)
	clean_recall = true_negative / max(true_negative + false_positive, 1)
	faulty_precision = true_positive / max(true_positive + false_positive, 1)
	f1_denominator = 2 * true_positive + false_positive + false_negative

	return {
		"accuracy": (true_positive + true_negative) / max(targets.size, 1),
		"balanced_accuracy": (faulty_recall + clean_recall) / 2,
		"faulty_recall": faulty_recall,
		"clean_recall": clean_recall,
		"faulty_precision": faulty_precision,
		"f1": 2 * true_positive / f1_denominator if f1_denominator else 0.0,
		"predicted_faulty_rate": float(predictions.mean()),
		"true_positive": float(true_positive),
		"false_negative": float(false_negative),
		"true_negative": float(true_negative),
		"false_positive": float(false_positive),
	}


def _metrics_at_threshold(
	probabilities: np.ndarray,
	targets: np.ndarray,
	threshold: float,
) -> dict[str, float]:
	metrics = _metrics_from_predictions(probabilities >= threshold, targets)
	metrics["threshold"] = float(threshold)
	return metrics


def _metrics_at_weight_ratio(
	probabilities: np.ndarray,
	targets: np.ndarray,
	faulty_to_clean_ratio: float,
) -> dict[str, float]:
	# Scaling class probabilities [1 - p, p] by [w_clean, w_faulty] and taking argmax
	# is equivalent to predicting faulty when p * w_faulty >= (1 - p) * w_clean.
	w_faulty = 2.0 * faulty_to_clean_ratio / (1.0 + faulty_to_clean_ratio)
	w_clean = 2.0 - w_faulty
	predictions = (probabilities * w_faulty) >= ((1.0 - probabilities) * w_clean)
	metrics = _metrics_from_predictions(predictions, targets)
	metrics["weight_ratio"] = float(faulty_to_clean_ratio)
	metrics["w_clean"] = float(w_clean)
	metrics["w_faulty"] = float(w_faulty)
	return metrics


def _best_row(rows: list[dict[str, float]], metric: str, key: str = "threshold", neutral: float = 0.5) -> dict[str, float]:
	return max(rows, key=lambda row: (row[metric], -abs(row[key] - neutral)))


def _collect_validation_probabilities(
	model: Any,
	validation_loader: Iterable[Any],
	device: Any,
	forward_batch_fn: Callable[..., Any],
	graph_targets_fn: Callable[[Any], tuple[Any, Any]],
	*,
	use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
	import torch

	device = torch.device(device)
	was_training = model.training
	probabilities: list[float] = []
	targets: list[int] = []
	amp_enabled = bool(use_amp and device.type == "cuda")

	model.eval()
	try:
		with torch.no_grad():
			for batch in validation_loader:
				batch = batch.to(device, non_blocking=True)
				_, tier1_targets = graph_targets_fn(batch)
				with torch.amp.autocast(
					device_type=device.type,
					dtype=torch.float16,
					enabled=amp_enabled,
				):
					outputs = forward_batch_fn(
						batch,
						train_loc=False,
						compute_reg=False,
					)
				tier1_logits = outputs[0].float()
				batch_probabilities = torch.softmax(tier1_logits, dim=1)[:, 1]
				probabilities.extend(batch_probabilities.cpu().tolist())
				targets.extend(tier1_targets.view(-1).long().cpu().tolist())
	finally:
		model.train(was_training)

	probability_array = np.asarray(probabilities, dtype=np.float64)
	target_array = np.asarray(targets, dtype=np.int64)
	if probability_array.size == 0:
		raise ValueError("validation_loader produced no examples")
	if not np.isin(target_array, (0, 1)).all():
		raise ValueError("graph_targets_fn must return binary Tier 1 targets containing only 0 and 1")
	if np.unique(target_array).size < 2:
		raise ValueError("validation data must contain both clean and faulty examples")

	return probability_array, target_array


def sweep_tier1_weights(
	probabilities: np.ndarray,
	targets: np.ndarray,
	*,
	weight_ratios: Iterable[float] | None = None,
	min_clean_recall: float = 0.80,
	min_faulty_recall: float = 0.0,
	min_tier1_accuracy: float = 0.0,
	min_faulty_precision: float = 0.0,
) -> dict[str, Any]:
	"""Sweep post-hoc class-weight multipliers [w_clean, w_faulty] on validation probabilities."""
	if not 0.0 <= min_faulty_precision <= 1.0:
		raise ValueError("min_faulty_precision must be between 0 and 1")
	if weight_ratios is None:
		ratios_array = np.geomspace(0.25, 4.0, 81)
	else:
		ratios_array = np.asarray(list(weight_ratios), dtype=np.float64)
	if ratios_array.ndim != 1 or ratios_array.size == 0:
		raise ValueError("weight_ratios must contain at least one value")
	if not np.isfinite(ratios_array).all() or np.any(ratios_array <= 0):
		raise ValueError("all weight_ratios must be finite positive values")

	rows = [
		_metrics_at_weight_ratio(probabilities, targets, float(ratio))
		for ratio in ratios_array
	]
	best_accuracy = _best_row(rows, "accuracy", key="weight_ratio", neutral=1.0)
	best_balanced_accuracy = _best_row(rows, "balanced_accuracy", key="weight_ratio", neutral=1.0)
	recall_candidates = [row for row in rows if row["clean_recall"] >= min_clean_recall]
	best_faulty_recall = (
		_best_row(recall_candidates, "faulty_recall", key="weight_ratio", neutral=1.0)
		if recall_candidates
		else None
	)
	constrained_candidates = [
		row for row in rows
		if row["clean_recall"] >= min_clean_recall
		and row["faulty_recall"] >= min_faulty_recall
		and row["accuracy"] >= min_tier1_accuracy
		and row["faulty_precision"] >= min_faulty_precision
	]
	best_constrained = (
		_best_row(constrained_candidates, "balanced_accuracy", key="weight_ratio", neutral=1.0)
		if constrained_candidates
		else None
	)
	balanced_row = min(rows, key=lambda row: abs(row["weight_ratio"] - 1.0))

	def show(label: str, row: dict[str, float] | None) -> None:
		if row is None:
			print(f"{label}: no candidate meets clean recall >= {min_clean_recall:.1%}")
			return
		print(
			f"{label}: weights=[{row['w_clean']:.3f}, {row['w_faulty']:.3f}] (ratio={row['weight_ratio']:.3f}) | "
			f"accuracy={row['accuracy']:.3%} | balanced accuracy={row['balanced_accuracy']:.3%} | "
			f"faulty recall={row['faulty_recall']:.3%} | clean recall={row['clean_recall']:.3%} | "
			f"faulty precision={row['faulty_precision']:.3%}"
		)

	print(f"\nTier 1 class-weight sweep on validation data ({targets.size:,} examples)")
	show("Equal weights [1.0, 1.0]", balanced_row)
	show("Best validation accuracy", best_accuracy)
	show("Best balanced accuracy", best_balanced_accuracy)
	show(f"Best faulty recall (clean recall >= {min_clean_recall:.0%})", best_faulty_recall)
	if min_faulty_recall > 0.0 or min_tier1_accuracy > 0.0:
		show(
			f"Best constrained (clean>={min_clean_recall:.0%}, faulty>={min_faulty_recall:.0%}, acc>={min_tier1_accuracy:.0%})",
			best_constrained,
		)

	return {
		"rows": rows,
		"equal_weights": balanced_row,
		"best_accuracy": best_accuracy,
		"best_balanced_accuracy": best_balanced_accuracy,
		"best_faulty_recall": best_faulty_recall,
		"best_constrained": best_constrained,
		"min_clean_recall": min_clean_recall,
		"min_faulty_recall": min_faulty_recall,
		"min_tier1_accuracy": min_tier1_accuracy,
		"min_faulty_precision": min_faulty_precision,
	}


def plot_tier1_sweeps(
	threshold_results: dict[str, Any],
	weight_results: dict[str, Any],
	*,
	save_path: str | None = None,
) -> list[Any]:
	"""Plot threshold sweep, precision-recall curve, and class-weight sweep as separate figures."""
	import os
	import matplotlib.pyplot as plt

	t_rows = threshold_results["rows"]
	w_rows = weight_results["rows"]

	thresholds = [r["threshold"] for r in t_rows]
	ratios = [r["weight_ratio"] for r in w_rows]

	def _save_fig(fig: Any, suffix: str) -> None:
		if not save_path:
			return
		stem, ext = os.path.splitext(save_path)
		ext = ext or ".png"
		out = f"{stem}_{suffix}{ext}"
		fig.savefig(out, dpi=150, bbox_inches="tight")
		print(f"Saved {out}")

	figs = []

	# 1. Threshold sweep
	fig1, ax = plt.subplots(figsize=(6.5, 5))
	ax.plot(thresholds, [r["accuracy"] for r in t_rows], label="Accuracy", lw=2)
	ax.plot(thresholds, [r["balanced_accuracy"] for r in t_rows], label="Balanced Acc", lw=2)
	ax.plot(thresholds, [r["faulty_recall"] for r in t_rows], label="Faulty Recall", lw=2)
	ax.plot(thresholds, [r["clean_recall"] for r in t_rows], label="Clean Recall", lw=2, ls="--")
	ax.plot(thresholds, [r["f1"] for r in t_rows], label="Faulty F1", lw=1.5, ls=":")
	ax.axvline(0.5, color="gray", ls="--", alpha=0.6, label="Default (0.50)")
	ax.axvline(
		threshold_results["best_accuracy"]["threshold"],
		color="tab:blue",
		ls="-.",
		alpha=0.8,
		label=f"Best Acc ({threshold_results['best_accuracy']['threshold']:.2f})",
	)
	if threshold_results["best_faulty_recall"] is not None:
		ax.axvline(
			threshold_results["best_faulty_recall"]["threshold"],
			color="tab:green",
			ls="-.",
			alpha=0.8,
			label=f"Best Recall ({threshold_results['best_faulty_recall']['threshold']:.2f})",
		)
	ax.set_title("Tier 1: Threshold Sweep")
	ax.set_xlabel("Decision Threshold (P(Faulty) >= t)")
	ax.set_ylabel("Score")
	ax.set_ylim(0.0, 1.02)
	ax.grid(alpha=0.3)
	ax.legend(fontsize=8, loc="lower left")
	fig1.tight_layout()
	_save_fig(fig1, "threshold")
	figs.append(fig1)

	# 2. Precision-Recall curve
	fig2, ax = plt.subplots(figsize=(6.5, 5))
	recalls = [r["faulty_recall"] for r in t_rows]
	precisions = [r["faulty_precision"] for r in t_rows]
	ax.plot(recalls, precisions, color="tab:purple", lw=2, label="PR Curve")
	for key, label, color in (
		("default", "Default (0.50)", "gray"),
		("best_accuracy", "Best Acc", "tab:blue"),
		("best_faulty_recall", "Best Recall", "tab:green"),
	):
		pt = threshold_results.get(key)
		if pt is not None:
			ax.scatter([pt["faulty_recall"]], [pt["faulty_precision"]], color=color, s=60, zorder=5, label=label)
	ax.set_title("Tier 1: Faulty Precision-Recall Tradeoff")
	ax.set_xlabel("Faulty Recall")
	ax.set_ylabel("Faulty Precision")
	ax.set_xlim(0.0, 1.02)
	ax.set_ylim(0.0, 1.02)
	ax.grid(alpha=0.3)
	ax.legend(fontsize=8, loc="lower left")
	fig2.tight_layout()
	_save_fig(fig2, "pr_curve")
	figs.append(fig2)

	# 3. Class-weight sweep
	fig3, ax = plt.subplots(figsize=(6.5, 5))
	ax.plot(ratios, [r["accuracy"] for r in w_rows], label="Accuracy", lw=2)
	ax.plot(ratios, [r["balanced_accuracy"] for r in w_rows], label="Balanced Acc", lw=2)
	ax.plot(ratios, [r["faulty_recall"] for r in w_rows], label="Faulty Recall", lw=2)
	ax.plot(ratios, [r["clean_recall"] for r in w_rows], label="Clean Recall", lw=2, ls="--")
	ax.axvline(1.0, color="gray", ls="--", alpha=0.6, label="Equal [1.0, 1.0]")
	ax.axvline(
		weight_results["best_accuracy"]["weight_ratio"],
		color="tab:blue",
		ls="-.",
		alpha=0.8,
		label=f"Best Acc (ratio={weight_results['best_accuracy']['weight_ratio']:.2f})",
	)
	if weight_results["best_faulty_recall"] is not None:
		ax.axvline(
			weight_results["best_faulty_recall"]["weight_ratio"],
			color="tab:green",
			ls="-.",
			alpha=0.8,
			label=f"Best Recall (ratio={weight_results['best_faulty_recall']['weight_ratio']:.2f})",
		)
	ax.set_xscale("log")
	ax.set_title("Tier 1: Class-Weight Sweep (w_faulty / w_clean)")
	ax.set_xlabel("Weight Ratio (w_faulty / w_clean, log scale)")
	ax.set_ylabel("Score")
	ax.set_ylim(0.0, 1.02)
	ax.grid(alpha=0.3, which="both")
	ax.legend(fontsize=8, loc="lower left")
	fig3.tight_layout()
	_save_fig(fig3, "weights")
	figs.append(fig3)

	plt.show()
	return figs


def sweep_tier1_thresholds(
	model: Any,
	validation_loader: Iterable[Any],
	device: Any,
	forward_batch_fn: Callable[..., Any],
	graph_targets_fn: Callable[[Any], tuple[Any, Any]],
	*,
	use_amp: bool = True,
	thresholds: Iterable[float] | None = None,
	weight_ratios: Iterable[float] | None = None,
	min_clean_recall: float = 0.80,
	min_faulty_recall: float = 0.0,
	min_tier1_accuracy: float = 0.0,
	min_faulty_precision: float = 0.0,
	plot: bool = True,
	save_path: str | None = None,
) -> dict[str, Any]:
	"""Evaluate candidate Tier 1 thresholds and class weights on validation batches."""
	if not 0.0 <= min_clean_recall <= 1.0:
		raise ValueError("min_clean_recall must be between 0 and 1")
	if not 0.0 <= min_faulty_recall <= 1.0:
		raise ValueError("min_faulty_recall must be between 0 and 1")
	if not 0.0 <= min_tier1_accuracy <= 1.0:
		raise ValueError("min_tier1_accuracy must be between 0 and 1")
	if not 0.0 <= min_faulty_precision <= 1.0:
		raise ValueError("min_faulty_precision must be between 0 and 1")

	if thresholds is None:
		thresholds_array = np.linspace(0.05, 0.95, 91)
	else:
		thresholds_array = np.asarray(list(thresholds), dtype=np.float64)
	if thresholds_array.ndim != 1 or thresholds_array.size == 0:
		raise ValueError("thresholds must contain at least one value")
	if not np.isfinite(thresholds_array).all() or np.any((thresholds_array < 0) | (thresholds_array > 1)):
		raise ValueError("all thresholds must be finite values between 0 and 1")

	probability_array, target_array = _collect_validation_probabilities(
		model,
		validation_loader,
		device,
		forward_batch_fn,
		graph_targets_fn,
		use_amp=use_amp,
	)

	rows = [
		_metrics_at_threshold(probability_array, target_array, float(threshold))
		for threshold in thresholds_array
	]
	best_accuracy = _best_row(rows, "accuracy")
	best_balanced_accuracy = _best_row(rows, "balanced_accuracy")
	recall_candidates = [row for row in rows if row["clean_recall"] >= min_clean_recall]
	best_faulty_recall = _best_row(recall_candidates, "faulty_recall") if recall_candidates else None
	constrained_candidates = [
		row for row in rows
		if row["clean_recall"] >= min_clean_recall
		and row["faulty_recall"] >= min_faulty_recall
		and row["accuracy"] >= min_tier1_accuracy
		and row["faulty_precision"] >= min_faulty_precision
	]
	best_constrained = _best_row(constrained_candidates, "balanced_accuracy") if constrained_candidates else None
	default_row = min(rows, key=lambda row: abs(row["threshold"] - 0.5))

	def show(label: str, row: dict[str, float] | None) -> None:
		if row is None:
			print(f"{label}: no candidate meets clean recall >= {min_clean_recall:.1%}")
			return
		print(
			f"{label}: threshold={row['threshold']:.3f} | "
			f"accuracy={row['accuracy']:.3%} | balanced accuracy={row['balanced_accuracy']:.3%} | "
			f"faulty recall={row['faulty_recall']:.3%} | clean recall={row['clean_recall']:.3%} | "
			f"faulty precision={row['faulty_precision']:.3%}"
		)

	print(f"Tier 1 threshold sweep on validation data only ({target_array.size:,} examples)")
	show("Nearest to 0.500", default_row)
	show("Best validation accuracy", best_accuracy)
	show("Best balanced accuracy", best_balanced_accuracy)
	show(f"Best faulty recall (clean recall >= {min_clean_recall:.0%})", best_faulty_recall)
	if min_faulty_recall > 0.0 or min_tier1_accuracy > 0.0:
		show(
			f"Best constrained (clean>={min_clean_recall:.0%}, faulty>={min_faulty_recall:.0%}, acc>={min_tier1_accuracy:.0%})",
			best_constrained,
		)

	threshold_results = {
		"probabilities": probability_array,
		"targets": target_array,
		"rows": rows,
		"default": default_row,
		"best_accuracy": best_accuracy,
		"best_balanced_accuracy": best_balanced_accuracy,
		"best_faulty_recall": best_faulty_recall,
		"best_constrained": best_constrained,
		"min_clean_recall": min_clean_recall,
		"min_faulty_recall": min_faulty_recall,
		"min_tier1_accuracy": min_tier1_accuracy,
		"min_faulty_precision": min_faulty_precision,
	}

	weight_results = sweep_tier1_weights(
		probability_array,
		target_array,
		weight_ratios=weight_ratios,
		min_clean_recall=min_clean_recall,
		min_faulty_recall=min_faulty_recall,
		min_tier1_accuracy=min_tier1_accuracy,
		min_faulty_precision=min_faulty_precision,
	)

	if plot:
		plot_tier1_sweeps(threshold_results, weight_results, save_path=save_path)

	threshold_results["weight_sweep"] = weight_results
	return threshold_results


def _load_notebook_context(
	notebook_path: str = "DataTrainer.ipynb",
	checkpoint_path: str | None = None,
) -> dict[str, Any]:
	"""Load model, val loader, DEVICE, forward_batch, and graph_targets from DataTrainer.ipynb."""
	import glob
	import json
	import os
	import torch

	with open(notebook_path, "r", encoding="utf-8") as fh:
		nb = json.load(fh)

	ns: dict[str, Any] = {}
	# Execute setup cells up through the GNN Architecture section and the
	# model/helper cell in GNN Training (before any training loop).
	for cell in nb["cells"]:
		if cell.get("cell_type") != "code":
			continue
		src = "".join(cell.get("source", []))
		if not src.strip():
			continue
		# Stop once we hit the actual training loop or phase cells
		if "train_model(" in src and "def train_model" not in src:
			break
		if "for epoch in range(" in src and "def " not in src:
			break
		exec(compile(src, notebook_path, "exec"), ns)
		if all(k in ns for k in ("model", "val", "DEVICE", "forward_batch", "graph_targets")):
			break

	missing = [k for k in ("model", "val", "DEVICE", "forward_batch", "graph_targets") if k not in ns]
	if missing:
		raise RuntimeError(f"Could not initialize notebook context; missing: {', '.join(missing)}")

	if checkpoint_path is None:
		candidates = sorted(glob.glob("NeuroChip_V*_best.pt"), key=os.path.getmtime)
		if candidates:
			checkpoint_path = candidates[-1]

	if checkpoint_path:
		print(f"Loading checkpoint: {checkpoint_path}")
		ckpt = torch.load(checkpoint_path, map_location=ns["DEVICE"], weights_only=False)
		state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
		ns["model"].load_state_dict(state_dict)

	return ns


def _run_with_notebook_globals(namespace: dict[str, Any]) -> None:
	required = ("model", "val", "DEVICE", "forward_batch", "graph_targets")
	if all(name in namespace for name in required):
		sweep_tier1_thresholds(
			namespace["model"],
			namespace["val"],
			namespace["DEVICE"],
			namespace["forward_batch"],
			namespace["graph_targets"],
			use_amp=namespace.get("USE_AMP", True),
		)
		return

	import argparse

	parser = argparse.ArgumentParser(
		description="Run Tier 1 threshold & class-weight sweeps on validation data."
	)
	parser.add_argument(
		"--notebook",
		default="DataTrainer.ipynb",
		help="Path to DataTrainer.ipynb (default: DataTrainer.ipynb)",
	)
	parser.add_argument(
		"--checkpoint",
		default=None,
		help="Path to model checkpoint (.pt). Defaults to latest NeuroChip_V*_best.pt.",
	)
	parser.add_argument(
		"--min-clean-recall",
		type=float,
		default=0.90,
		help="Minimum clean recall constraint for best faulty recall (default: 0.90)",
	)
	parser.add_argument(
		"--min-faulty-recall",
		type=float,
		default=0.90,
		help="Minimum faulty recall constraint for constrained sweep (default: 0.90)",
	)
	parser.add_argument(
		"--min-tier1-accuracy",
		type=float,
		default=0.90,
		help="Minimum Tier 1 accuracy constraint for constrained sweep (default: 0.90)",
	)
	parser.add_argument(
		"--save-plot",
		default="tier1_sweep.png",
		help="Path to save the sweep plot (default: tier1_sweep.png)",
	)
	parser.add_argument(
		"--no-plot",
		action="store_true",
		help="Disable plotting",
	)
	args = parser.parse_args()

	ns = _load_notebook_context(args.notebook, args.checkpoint)
	sweep_tier1_thresholds(
		ns["model"],
		ns["val"],
		ns["DEVICE"],
		ns["forward_batch"],
		ns["graph_targets"],
		use_amp=ns.get("USE_AMP", True),
		min_clean_recall=args.min_clean_recall,
		min_faulty_recall=args.min_faulty_recall,
		min_tier1_accuracy=args.min_tier1_accuracy,
		plot=not args.no_plot,
		save_path=args.save_plot,
	)


if __name__ == "__main__":
	_run_with_notebook_globals(globals())
