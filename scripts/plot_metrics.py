import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path

def plot_metrics(csv_path, output_image):
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        print("Error: CSV is empty.")
        return

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    # Plot Loss
    ax1.plot(df['step'], df['loss'], alpha=0.3, color='blue', label='Raw Loss')
    # Rolling average for smoothness
    if len(df) > 5:
        ax1.plot(df['step'], df['loss'].rolling(window=5).mean(), color='red', linewidth=2, label='Moving Average (5)')
    
    ax1.set_ylabel('Loss', fontsize=12, fontweight='bold')
    ax1.set_title('MOSS-TTS Fine-Tuning: Loss & Learning Rate', fontsize=14, fontweight='bold', pad=20)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()

    # Plot Learning Rate
    ax2.plot(df['step'], df['lr'], color='green', linewidth=2, label='Learning Rate')
    ax2.set_ylabel('Learning Rate', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Global Training Steps', fontsize=12, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()

    # Final styling
    plt.tight_layout()
    plt.savefig(output_image, dpi=150, bbox_inches='tight')
    print(f"Plot successfully saved to: {output_image}")

if __name__ == "__main__":
    METRICS_PATH = "output/last/metrics.csv"
    OUTPUT_PATH = "output/last/training_progress.png"
    plot_metrics(METRICS_PATH, OUTPUT_PATH)
