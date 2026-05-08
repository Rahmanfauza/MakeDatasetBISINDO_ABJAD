"""
BISINDO Landmark Visualization Tool
Visualizes hand landmarks in 2D and 3D to assess data quality
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
from pathlib import Path
import json

# MediaPipe hand connections for drawing skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Palm
]

def parse_landmarks(data):
    """
    Parse the 131-feature array into left and right hand landmarks
    
    Structure:
    - [0:64]: Left hand (1 code + 21 landmarks × 3 coords)
    - [64:128]: Right hand (1 code + 21 landmarks × 3 coords)
    - [128:131]: Metadata (num_hands, left_present, right_present)
    """
    left_hand_data = data[0:64]
    right_hand_data = data[64:128]
    metadata = data[128:131]
    
    # Parse left hand
    left_hand_code = left_hand_data[0]
    left_landmarks = None
    if left_hand_code != 0:  # Hand is present
        left_coords = left_hand_data[1:64]
        left_landmarks = left_coords.reshape(21, 3)
    
    # Parse right hand
    right_hand_code = right_hand_data[0]
    right_landmarks = None
    if right_hand_code != 0:  # Hand is present
        right_coords = right_hand_data[1:64]
        right_landmarks = right_coords.reshape(21, 3)
    
    return {
        'left': left_landmarks,
        'right': right_landmarks,
        'left_code': left_hand_code,
        'right_code': right_hand_code,
        'num_hands': int(metadata[0]),
        'left_present': bool(metadata[1]),
        'right_present': bool(metadata[2])
    }

def plot_hand_2d(ax, landmarks, hand_type="Hand", color='blue'):
    """Plot hand landmarks in 2D (X-Y plane)"""
    if landmarks is None:
        return
    
    # Filter out missing landmarks (-1.0 values)
    valid_mask = landmarks[:, 0] != -1.0
    
    # Plot landmarks
    ax.scatter(landmarks[valid_mask, 0], landmarks[valid_mask, 1], 
              c=color, s=50, alpha=0.8, label=hand_type)
    
    # Draw connections
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        if valid_mask[start_idx] and valid_mask[end_idx]:
            x_coords = [landmarks[start_idx, 0], landmarks[end_idx, 0]]
            y_coords = [landmarks[start_idx, 1], landmarks[end_idx, 1]]
            ax.plot(x_coords, y_coords, c=color, alpha=0.6, linewidth=2)
    
    # Label key landmarks
    if valid_mask[0]:  # Wrist
        ax.annotate('Wrist', (landmarks[0, 0], landmarks[0, 1]), 
                   fontsize=8, alpha=0.7)
    if valid_mask[4]:  # Thumb tip
        ax.annotate('Thumb', (landmarks[4, 0], landmarks[4, 1]), 
                   fontsize=8, alpha=0.7)
    if valid_mask[8]:  # Index tip
        ax.annotate('Index', (landmarks[8, 0], landmarks[8, 1]), 
                   fontsize=8, alpha=0.7)

def plot_hand_3d(ax, landmarks, hand_type="Hand", color='blue'):
    """Plot hand landmarks in 3D"""
    if landmarks is None:
        return
    
    # Filter out missing landmarks
    valid_mask = landmarks[:, 0] != -1.0
    
    # Plot landmarks
    ax.scatter(landmarks[valid_mask, 0], 
              landmarks[valid_mask, 1], 
              landmarks[valid_mask, 2],
              c=color, s=50, alpha=0.8, label=hand_type)
    
    # Draw connections
    for connection in HAND_CONNECTIONS:
        start_idx, end_idx = connection
        if valid_mask[start_idx] and valid_mask[end_idx]:
            x_coords = [landmarks[start_idx, 0], landmarks[end_idx, 0]]
            y_coords = [landmarks[start_idx, 1], landmarks[end_idx, 1]]
            z_coords = [landmarks[start_idx, 2], landmarks[end_idx, 2]]
            ax.plot(x_coords, y_coords, z_coords, c=color, alpha=0.6, linewidth=2)

def visualize_single_sample(filepath, save_path=None, show=False):
    """Visualize a single sample in both 2D and 3D"""
    # Load data
    data = np.load(filepath)
    parsed = parse_landmarks(data)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 8))
    fig.suptitle(f'BISINDO Landmark Visualization: {os.path.basename(filepath)}', 
                fontsize=14, fontweight='bold')
    
    # 2D Plot (X-Y plane)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_title('2D View (X-Y Plane)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('X Coordinate')
    ax1.set_ylabel('Y Coordinate')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.invert_yaxis()  # Invert Y to match image coordinates
    
    if parsed['left'] is not None:
        plot_hand_2d(ax1, parsed['left'], 'Left Hand', 'red')
    if parsed['right'] is not None:
        plot_hand_2d(ax1, parsed['right'], 'Right Hand', 'blue')
    
    ax1.legend()
    
    # 3D Plot
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    ax2.set_title('3D View', fontsize=12, fontweight='bold')
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z (Depth)')
    
    if parsed['left'] is not None:
        plot_hand_3d(ax2, parsed['left'], 'Left Hand', 'red')
    if parsed['right'] is not None:
        plot_hand_3d(ax2, parsed['right'], 'Right Hand', 'blue')
    
    ax2.legend()
    
    # Set viewing angle
    ax2.view_init(elev=20, azim=45)
    
    # Add info text
    info_text = f"""
    Hands Detected: {parsed['num_hands']}
    Left Hand: {'✓' if parsed['left_present'] else '✗'}
    Right Hand: {'✓' if parsed['right_present'] else '✗'}
    """
    fig.text(0.02, 0.02, info_text, fontsize=10, 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ Saved visualization to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return parsed

def visualize_all_samples(class_path, max_samples=8, show=False):
    """Visualize multiple samples in a grid"""
    # Get all .npy files
    npy_files = sorted([f for f in os.listdir(class_path) if f.endswith('.npy')])
    
    if not npy_files:
        print(f"❌ No .npy files found in {class_path}")
        return
    
    # Limit to max_samples
    npy_files = npy_files[:max_samples]
    n_samples = len(npy_files)
    
    # Calculate grid size
    n_cols = min(4, n_samples)
    n_rows = (n_samples + n_cols - 1) // n_cols
    
    # Create figure
    fig = plt.figure(figsize=(5*n_cols, 5*n_rows))
    fig.suptitle(f'All Samples - Class: {os.path.basename(class_path)}', 
                fontsize=16, fontweight='bold')
    
    for idx, filename in enumerate(npy_files):
        filepath = os.path.join(class_path, filename)
        data = np.load(filepath)
        parsed = parse_landmarks(data)
        
        # Create subplot
        ax = fig.add_subplot(n_rows, n_cols, idx + 1)
        ax.set_title(f'Sample {idx+1}', fontsize=10)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()
        
        # Plot hands
        if parsed['left'] is not None:
            plot_hand_2d(ax, parsed['left'], 'Left', 'red')
        if parsed['right'] is not None:
            plot_hand_2d(ax, parsed['right'], 'Right', 'blue')
        
        # Add sample info
        info = f"Hands: {parsed['num_hands']}"
        ax.text(0.02, 0.98, info, transform=ax.transAxes, 
               fontsize=8, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    plt.tight_layout()
    
    # Save
    save_path = os.path.join(class_path, 'all_samples_visualization.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved grid visualization to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)

def analyze_hand_consistency(class_path, show=False):
    """Analyze consistency of hand detection across samples"""
    npy_files = [f for f in os.listdir(class_path) if f.endswith('.npy')]
    
    if not npy_files:
        print(f"❌ No samples found in {class_path}")
        return
    
    print(f"\n{'='*60}")
    print(f"HAND CONSISTENCY ANALYSIS: {os.path.basename(class_path)}")
    print(f"{'='*60}\n")
    
    hand_configs = []
    left_count = 0
    right_count = 0
    both_count = 0
    none_count = 0
    
    for filename in npy_files:
        filepath = os.path.join(class_path, filename)
        data = np.load(filepath)
        parsed = parse_landmarks(data)
        
        config = []
        if parsed['left_present']:
            config.append('L')
            left_count += 1
        if parsed['right_present']:
            config.append('R')
            right_count += 1
        
        if len(config) == 2:
            both_count += 1
        elif len(config) == 0:
            none_count += 1
        
        hand_configs.append(''.join(config) if config else 'None')
    
    total = len(npy_files)
    
    print(f"Total samples: {total}")
    print(f"\nHand Detection Summary:")
    print(f"  Both hands (L+R): {both_count:2d} ({both_count/total*100:5.1f}%)")
    print(f"  Left only:        {left_count-both_count:2d} ({(left_count-both_count)/total*100:5.1f}%)")
    print(f"  Right only:       {right_count-both_count:2d} ({(right_count-both_count)/total*100:5.1f}%)")
    print(f"  No hands:         {none_count:2d} ({none_count/total*100:5.1f}%)")
    
    print(f"\nConsistency Check:")
    unique_configs = set(hand_configs)
    print(f"  Unique configurations: {unique_configs}")
    
    if len(unique_configs) == 1:
        print(f"  ✅ EXCELLENT: All samples have the same hand configuration!")
    elif len(unique_configs) == 2 and 'None' in unique_configs:
        print(f"  ⚠️  GOOD: Mostly consistent, but some samples missing hands")
    else:
        print(f"  ⚠️  WARNING: Inconsistent hand configurations detected")
    
    # Visualize distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Hand Configuration Analysis: {os.path.basename(class_path)}', 
                fontsize=14, fontweight='bold')
    
    # Bar chart
    categories = ['Both Hands', 'Left Only', 'Right Only', 'No Hands']
    counts = [both_count, left_count-both_count, right_count-both_count, none_count]
    colors = ['green', 'orange', 'blue', 'red']
    
    ax1.bar(categories, counts, color=colors, alpha=0.7)
    ax1.set_ylabel('Number of Samples')
    ax1.set_title('Hand Detection Distribution')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (cat, count) in enumerate(zip(categories, counts)):
        if count > 0:
            ax1.text(i, count, str(count), ha='center', va='bottom', fontweight='bold')
    
    # Sample-by-sample view
    sample_nums = list(range(1, len(hand_configs) + 1))
    config_codes = []
    for config in hand_configs:
        if config == 'LR':
            config_codes.append(2)
        elif config == 'L':
            config_codes.append(1)
        elif config == 'R':
            config_codes.append(1)
        else:
            config_codes.append(0)
    
    ax2.scatter(sample_nums, config_codes, c=config_codes, cmap='RdYlGn', 
               s=100, alpha=0.7, edgecolors='black')
    ax2.set_xlabel('Sample Number')
    ax2.set_ylabel('Hand Count')
    ax2.set_title('Hand Detection per Sample')
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(['None', 'One Hand', 'Both Hands'])
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    save_path = os.path.join(class_path, 'hand_consistency_analysis.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Saved analysis to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return {
        'total': total,
        'both_hands': both_count,
        'left_only': left_count - both_count,
        'right_only': right_count - both_count,
        'no_hands': none_count,
        'consistency': len(unique_configs) == 1
    }

def compare_samples_3d(class_path, sample_indices=[0, 1, 2, 3], show=False):
    """Compare multiple samples in 3D view"""
    npy_files = sorted([f for f in os.listdir(class_path) if f.endswith('.npy')])
    
    if not npy_files:
        print(f"❌ No samples found")
        return
    
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle(f'3D Comparison - Class: {os.path.basename(class_path)}', 
                fontsize=16, fontweight='bold')
    
    for plot_idx, sample_idx in enumerate(sample_indices):
        if sample_idx >= len(npy_files):
            continue
        
        filepath = os.path.join(class_path, npy_files[sample_idx])
        data = np.load(filepath)
        parsed = parse_landmarks(data)
        
        ax = fig.add_subplot(2, 2, plot_idx + 1, projection='3d')
        ax.set_title(f'Sample {sample_idx + 1}', fontsize=12, fontweight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z (Depth)')
        
        if parsed['left'] is not None:
            plot_hand_3d(ax, parsed['left'], 'Left', 'red')
        if parsed['right'] is not None:
            plot_hand_3d(ax, parsed['right'], 'Right', 'blue')
        
        ax.legend()
        ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    
    save_path = os.path.join(class_path, '3d_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved 3D comparison to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)

def visualize_dataset_overview(train_path, show=False):
    """Visualize one sample from each class in a single grid"""
    classes = sorted([d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))])
    
    if not classes:
        print(f"❌ No classes found in {train_path}")
        return

    n_classes = len(classes)
    n_cols = 6
    n_rows = (n_classes + n_cols - 1) // n_cols
    
    fig = plt.figure(figsize=(4*n_cols, 4*n_rows))
    fig.suptitle(f'BISINDO Dataset Overview ({n_classes} Classes)', fontsize=20, fontweight='bold')
    
    print(f"Generating overview for {n_classes} classes...")
    
    for idx, class_name in enumerate(classes):
        class_path = os.path.join(train_path, class_name)
        npy_files = sorted([f for f in os.listdir(class_path) if f.endswith('.npy')])
        
        ax = fig.add_subplot(n_rows, n_cols, idx + 1)
        ax.set_title(f'Class: {class_name}', fontsize=12, fontweight='bold')
        ax.set_aspect('equal')
        ax.axis('off') # Hide axes for cleaner look
        
        if npy_files:
            # Use first sample
            filepath = os.path.join(class_path, npy_files[0])
            data = np.load(filepath)
            parsed = parse_landmarks(data)
            
            # Invert Y for correct visualization
            ax.invert_yaxis()
            
            if parsed['left'] is not None:
                plot_hand_2d(ax, parsed['left'], color='red')
            if parsed['right'] is not None:
                plot_hand_2d(ax, parsed['right'], color='blue')
                
            status = "L+R" if parsed['left_present'] and parsed['right_present'] else \
                     ("L" if parsed['left_present'] else ("R" if parsed['right_present'] else "None"))
            
            ax.text(0.5, -0.1, f"Hands: {status}", transform=ax.transAxes, 
                   ha='center', fontsize=10)
        else:
            ax.text(0.5, 0.5, "No Samples", transform=ax.transAxes, ha='center')
            
    plt.tight_layout()
    plt.subplots_adjust(top=0.95)
    
    save_path = os.path.join(train_path, 'dataset_overview.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Saved global dataset overview to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)

def main():
    """Main visualization function"""
    print("="*60)
    print("BISINDO LANDMARK VISUALIZATION")
    print("="*60)
    
    # Root train path
    train_path = "dataset_bisindo/train"
    
    if not os.path.exists(train_path):
        print(f"❌ Path not found: {train_path}")
        return
        
    classes = sorted([d for d in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, d))])
    
    if not classes:
        print(f"❌ No classes found in {train_path}")
        return

    print(f"Found {len(classes)} classes: {', '.join(classes)}")
    
    # 1. Generate Global Overview
    print("\n1️⃣  CREATING GLOBAL DATASET OVERVIEW...")
    visualize_dataset_overview(train_path, show=False)

    # Note: Per-class detailed processing is disabled for now as per user request
    # for class_name in classes:
    #     class_path = os.path.join(train_path, class_name)
    #     ...
    
    print("\n" + "="*60)
    print("✅ GLOBAL VISUALIZATION COMPLETE!")
    print(f"📁 Overview saved to: {os.path.join(train_path, 'dataset_overview.png')}")
    print("="*60)

if __name__ == "__main__":
    main()
