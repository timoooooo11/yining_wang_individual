from scripts.visualization import plot_metrics_comparison

plot_metrics_comparison(
    files=[
        "/home/paperspace/my_project/individual_project/evaluation_results/eval_summary_20250709_171019.json",
        "/home/paperspace/my_project/individual_project/evaluation_results/eval_summary_20250709_171151.json"
    ],
    labels=["Original Model", "Fine-tuned Model"],
    save_path="evaluation_results/comparison_plot.png")