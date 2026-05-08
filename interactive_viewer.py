"""
Interactive BISINDO Sample Viewer
Allows you to view and compare individual samples interactively
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os

# Hand connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Palm
]

# Landmark names
LANDMARK_NAMES = [
    'Wrist',
    'Thumb_CMC', 'Thumb_MCP', 'Thumb_IP', 'Thumb_Tip',
    'Index_MCP', 'Index_PIP', 'Index_DIP', 'Index_Tip',
    'Middle_MCP', 'Middle_PIP', 'Middle_DIP', 'Middle_Tip',
    'Ring_MCP', 'Ring_PIP', 'Ring_DIP', 'Ring_Tip',
    'Pinky_MCP', 'Pinky_PIP', 'Pinky_DIP', 'Pinky_Tip'
]

def parse_landmarks(data):
    """Parse 131-feature array into hand landmarks"""
    left_hand_data = data[0:64]
    right_hand_data = data[64:128]
    metadata = data[128:131]
    
    left_hand_code = left_hand_data[0]
    left_landmarks = None
    if left_hand_code != 0:
        left_coords = left_hand_data[1:64]
        left_landmarks = left_coords.reshape(21, 3)
    
    right_hand_code = right_hand_data[0]
    right_landmarks = None
    if right_hand_code != 0:
        right_coords = right_hand_data[1:64]
        right_landmarks = right_coords.reshape(21, 3)
    
    return {
        'left': left_landmarks,
        'right': right_landmarks,
        'metadata': metadata
    }

def plot_hand_detailed(ax, landmarks, hand_type, color, view='2d'):
    """Plot hand with detailed annotations"""
    if landmarks is None:
        return
    
    valid_mask = landmarks[:, 0] != -1.0
    
    if view == '2d':
        # Plot landmarks
        ax.scatter(landmarks[valid_mask, 0], landmarks[valid_mask, 1], 
                  c=color, s=100, alpha=0.8, edgecolors='black', linewidths=2,
                  label=f'{hand_type} Hand', zorder=3)
        
        # Draw connections
        for connection in HAND_CONNECTIONS:
            start_idx, end_idx = connection
            if valid_mask[start_idx] and valid_mask[end_idx]:
                x_coords = [landmarks[start_idx, 0], landmarks[end_idx, 0]]
                y_coords = [landmarks[start_idx, 1], landmarks[end_idx, 1]]
                ax.plot(x_coords, y_coords, c=color, alpha=0.6, linewidth=3, zorder=2)
        
        # Label key points
        key_points = [0, 4, 8, 12, 16, 20]  # Wrist, thumb tip, index tip, middle tip, ring tip, pinky tip
        for idx in key_points:
            if valid_mask[idx]:
                ax.annotate(LANDMARK_NAMES[idx], 
                           (landmarks[idx, 0], landmarks[idx, 1]),
                           fontsize=7, alpha=0.8,
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))
    
    else:  # 3D
        ax.scatter(landmarks[valid_mask, 0], 
                  landmarks[valid_mask, 1], 
                  landmarks[valid_mask, 2],
                  c=color, s=100, alpha=0.8, edgecolors='black', linewidths=2,
                  label=f'{hand_type} Hand', zorder=3)
        
        for connection in HAND_CONNECTIONS:
            start_idx, end_idx = connection
            if valid_mask[start_idx] and valid_mask[end_idx]:
                x_coords = [landmarks[start_idx, 0], landmarks[end_idx, 0]]
                y_coords = [landmarks[start_idx, 1], landmarks[end_idx, 1]]
                z_coords = [landmarks[start_idx, 2], landmarks[end_idx, 2]]
                ax.plot(x_coords, y_coords, z_coords, c=color, alpha=0.6, linewidth=3, zorder=2)

def view_sample_detailed(filepath):
    """View a single sample with detailed information"""
    data = np.load(filepath)
    parsed = parse_landmarks(data)
    
    filename = os.path.basename(filepath)
    
    # Create figure with multiple views
    fig = plt.figure(figsize=(20, 10))
    fig.suptitle(f'Detailed Sample Analysis: {filename}', fontsize=16, fontweight='bold')
    
    # 2D View - Front
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.set_title('2D View - Front (X-Y)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('X Coordinate')
    ax1.set_ylabel('Y Coordinate')
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.invert_yaxis()
    
    if parsed['left'] is not None:
        plot_hand_detailed(ax1, parsed['left'], 'Left', 'red', '2d')
    if parsed['right'] is not None:
        plot_hand_detailed(ax1, parsed['right'], 'Right', 'blue', '2d')
    ax1.legend(loc='upper right')
    
    # 2D View - Top (X-Z)
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_title('2D View - Top (X-Z)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('X Coordinate')
    ax2.set_ylabel('Z Coordinate (Depth)')
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    if parsed['left'] is not None:
        valid_mask = parsed['left'][:, 0] != -1.0
        ax2.scatter(parsed['left'][valid_mask, 0], parsed['left'][valid_mask, 2], 
                   c='red', s=100, alpha=0.8, label='Left Hand')
    if parsed['right'] is not None:
        valid_mask = parsed['right'][:, 0] != -1.0
        ax2.scatter(parsed['right'][valid_mask, 0], parsed['right'][valid_mask, 2], 
                   c='blue', s=100, alpha=0.8, label='Right Hand')
    ax2.legend()
    
    # 2D View - Side (Y-Z)
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_title('2D View - Side (Y-Z)', fontsize=12, fontweight='bold')
    ax3.set_xlabel('Y Coordinate')
    ax3.set_ylabel('Z Coordinate (Depth)')
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.3, linestyle='--')
    ax3.invert_xaxis()
    
    if parsed['left'] is not None:
        valid_mask = parsed['left'][:, 0] != -1.0
        ax3.scatter(parsed['left'][valid_mask, 1], parsed['left'][valid_mask, 2], 
                   c='red', s=100, alpha=0.8, label='Left Hand')
    if parsed['right'] is not None:
        valid_mask = parsed['right'][:, 0] != -1.0
        ax3.scatter(parsed['right'][valid_mask, 1], parsed['right'][valid_mask, 2], 
                   c='blue', s=100, alpha=0.8, label='Right Hand')
    ax3.legend()
    
    # 3D View - Angle 1
    ax4 = fig.add_subplot(2, 3, 4, projection='3d')
    ax4.set_title('3D View - Angle 1', fontsize=12, fontweight='bold')
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_zlabel('Z (Depth)')
    
    if parsed['left'] is not None:
        plot_hand_detailed(ax4, parsed['left'], 'Left', 'red', '3d')
    if parsed['right'] is not None:
        plot_hand_detailed(ax4, parsed['right'], 'Right', 'blue', '3d')
    ax4.legend()
    ax4.view_init(elev=20, azim=45)
    
    # 3D View - Angle 2
    ax5 = fig.add_subplot(2, 3, 5, projection='3d')
    ax5.set_title('3D View - Angle 2', fontsize=12, fontweight='bold')
    ax5.set_xlabel('X')
    ax5.set_ylabel('Y')
    ax5.set_zlabel('Z (Depth)')
    
    if parsed['left'] is not None:
        plot_hand_detailed(ax5, parsed['left'], 'Left', 'red', '3d')
    if parsed['right'] is not None:
        plot_hand_detailed(ax5, parsed['right'], 'Right', 'blue', '3d')
    ax5.legend()
    ax5.view_init(elev=10, azim=135)
    
    # Statistics Panel
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    ax6.set_title('Statistics', fontsize=12, fontweight='bold')
    
    # Calculate statistics
    stats_text = f"📊 SAMPLE STATISTICS\n\n"
    stats_text += f"Filename: {filename}\n\n"
    
    stats_text += f"Hand Detection:\n"
    stats_text += f"  • Total Hands: {int(parsed['metadata'][0])}\n"
    stats_text += f"  • Left Hand: {'✓ Yes' if parsed['metadata'][1] else '✗ No'}\n"
    stats_text += f"  • Right Hand: {'✓ Yes' if parsed['metadata'][2] else '✗ No'}\n\n"
    
    if parsed['left'] is not None:
        valid_left = np.sum(parsed['left'][:, 0] != -1.0)
        stats_text += f"Left Hand:\n"
        stats_text += f"  • Valid landmarks: {valid_left}/21\n"
        stats_text += f"  • X range: [{parsed['left'][:, 0].min():.3f}, {parsed['left'][:, 0].max():.3f}]\n"
        stats_text += f"  • Y range: [{parsed['left'][:, 1].min():.3f}, {parsed['left'][:, 1].max():.3f}]\n"
        stats_text += f"  • Z range: [{parsed['left'][:, 2].min():.3f}, {parsed['left'][:, 2].max():.3f}]\n\n"
    
    if parsed['right'] is not None:
        valid_right = np.sum(parsed['right'][:, 0] != -1.0)
        stats_text += f"Right Hand:\n"
        stats_text += f"  • Valid landmarks: {valid_right}/21\n"
        stats_text += f"  • X range: [{parsed['right'][:, 0].min():.3f}, {parsed['right'][:, 0].max():.3f}]\n"
        stats_text += f"  • Y range: [{parsed['right'][:, 1].min():.3f}, {parsed['right'][:, 1].max():.3f}]\n"
        stats_text += f"  • Z range: [{parsed['right'][:, 2].min():.3f}, {parsed['right'][:, 2].max():.3f}]\n\n"
    
    stats_text += f"Data Quality:\n"
    stats_text += f"  • Total features: {len(data)}\n"
    stats_text += f"  • Missing values: {np.sum(data == -1.0)}\n"
    stats_text += f"  • Data completeness: {(1 - np.sum(data == -1.0)/len(data))*100:.1f}%\n"
    
    ax6.text(0.1, 0.9, stats_text, transform=ax6.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()

def compare_two_samples(filepath1, filepath2):
    """Compare two samples side by side"""
    data1 = np.load(filepath1)
    data2 = np.load(filepath2)
    
    parsed1 = parse_landmarks(data1)
    parsed2 = parse_landmarks(data2)
    
    fig = plt.figure(figsize=(18, 8))
    fig.suptitle('Sample Comparison', fontsize=16, fontweight='bold')
    
    # Sample 1 - 2D
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.set_title(f'Sample 1: {os.path.basename(filepath1)}', fontsize=10)
    ax1.set_aspect('equal')
    ax1.grid(True, alpha=0.3)
    ax1.invert_yaxis()
    
    if parsed1['left'] is not None:
        plot_hand_detailed(ax1, parsed1['left'], 'Left', 'red', '2d')
    if parsed1['right'] is not None:
        plot_hand_detailed(ax1, parsed1['right'], 'Right', 'blue', '2d')
    
    # Sample 2 - 2D
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.set_title(f'Sample 2: {os.path.basename(filepath2)}', fontsize=10)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.3)
    ax2.invert_yaxis()
    
    if parsed2['left'] is not None:
        plot_hand_detailed(ax2, parsed2['left'], 'Left', 'red', '2d')
    if parsed2['right'] is not None:
        plot_hand_detailed(ax2, parsed2['right'], 'Right', 'blue', '2d')
    
    # Overlay comparison
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.set_title('Overlay Comparison', fontsize=10)
    ax3.set_aspect('equal')
    ax3.grid(True, alpha=0.3)
    ax3.invert_yaxis()
    
    if parsed1['left'] is not None:
        valid = parsed1['left'][:, 0] != -1.0
        ax3.scatter(parsed1['left'][valid, 0], parsed1['left'][valid, 1], 
                   c='red', s=50, alpha=0.5, label='Sample 1 Left')
    if parsed1['right'] is not None:
        valid = parsed1['right'][:, 0] != -1.0
        ax3.scatter(parsed1['right'][valid, 0], parsed1['right'][valid, 1], 
                   c='blue', s=50, alpha=0.5, label='Sample 1 Right')
    
    if parsed2['left'] is not None:
        valid = parsed2['left'][:, 0] != -1.0
        ax3.scatter(parsed2['left'][valid, 0], parsed2['left'][valid, 1], 
                   c='darkred', s=50, alpha=0.5, marker='x', label='Sample 2 Left')
    if parsed2['right'] is not None:
        valid = parsed2['right'][:, 0] != -1.0
        ax3.scatter(parsed2['right'][valid, 0], parsed2['right'][valid, 1], 
                   c='darkblue', s=50, alpha=0.5, marker='x', label='Sample 2 Right')
    
    ax3.legend(fontsize=8)
    
    # Sample 1 - 3D
    ax4 = fig.add_subplot(2, 3, 4, projection='3d')
    ax4.set_title('Sample 1 - 3D', fontsize=10)
    
    if parsed1['left'] is not None:
        plot_hand_detailed(ax4, parsed1['left'], 'Left', 'red', '3d')
    if parsed1['right'] is not None:
        plot_hand_detailed(ax4, parsed1['right'], 'Right', 'blue', '3d')
    ax4.view_init(elev=20, azim=45)
    
    # Sample 2 - 3D
    ax5 = fig.add_subplot(2, 3, 5, projection='3d')
    ax5.set_title('Sample 2 - 3D', fontsize=10)
    
    if parsed2['left'] is not None:
        plot_hand_detailed(ax5, parsed2['left'], 'Left', 'red', '3d')
    if parsed2['right'] is not None:
        plot_hand_detailed(ax5, parsed2['right'], 'Right', 'blue', '3d')
    ax5.view_init(elev=20, azim=45)
    
    # Difference analysis
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    ax6.set_title('Difference Analysis', fontsize=10)
    
    diff_text = "📊 COMPARISON METRICS\n\n"
    
    # Calculate differences
    if parsed1['left'] is not None and parsed2['left'] is not None:
        diff_left = np.abs(parsed1['left'] - parsed2['left'])
        avg_diff_left = np.mean(diff_left[diff_left != -1.0])
        diff_text += f"Left Hand Avg Difference: {avg_diff_left:.4f}\n"
    
    if parsed1['right'] is not None and parsed2['right'] is not None:
        diff_right = np.abs(parsed1['right'] - parsed2['right'])
        avg_diff_right = np.mean(diff_right[diff_right != -1.0])
        diff_text += f"Right Hand Avg Difference: {avg_diff_right:.4f}\n"
    
    diff_text += f"\nSimilarity: "
    if 'avg_diff_left' in locals() or 'avg_diff_right' in locals():
        avg_total = np.mean([d for d in [locals().get('avg_diff_left', 0), 
                                         locals().get('avg_diff_right', 0)] if d > 0])
        if avg_total < 0.05:
            diff_text += "✅ Very Similar"
        elif avg_total < 0.1:
            diff_text += "✓ Similar"
        else:
            diff_text += "⚠️ Different"
    
    ax6.text(0.1, 0.9, diff_text, transform=ax6.transAxes,
            fontsize=10, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.tight_layout()
    plt.show()

def main():
    """Interactive menu"""
    print("="*60)
    print("BISINDO INTERACTIVE SAMPLE VIEWER")
    print("="*60)
    
    class_path = "dataset_bisindo/train/A"
    
    if not os.path.exists(class_path):
        print(f"❌ Path not found: {class_path}")
        return
    
    npy_files = sorted([f for f in os.listdir(class_path) if f.endswith('.npy')])
    
    if not npy_files:
        print(f"❌ No .npy files found in {class_path}")
        return
    
    print(f"\n📁 Found {len(npy_files)} samples in {class_path}\n")
    
    while True:
        print("\n" + "="*60)
        print("OPTIONS:")
        print("1. View detailed analysis of a single sample")
        print("2. Compare two samples")
        print("3. List all samples")
        print("4. Exit")
        print("="*60)
        
        choice = input("\nChoose option (1-4): ").strip()
        
        if choice == '1':
            print("\nAvailable samples:")
            for i, f in enumerate(npy_files):
                print(f"  {i+1}. {f}")
            
            try:
                idx = int(input(f"\nSelect sample (1-{len(npy_files)}): ")) - 1
                if 0 <= idx < len(npy_files):
                    filepath = os.path.join(class_path, npy_files[idx])
                    view_sample_detailed(filepath)
                else:
                    print("❌ Invalid selection")
            except ValueError:
                print("❌ Invalid input")
        
        elif choice == '2':
            print("\nAvailable samples:")
            for i, f in enumerate(npy_files):
                print(f"  {i+1}. {f}")
            
            try:
                idx1 = int(input(f"\nSelect first sample (1-{len(npy_files)}): ")) - 1
                idx2 = int(input(f"Select second sample (1-{len(npy_files)}): ")) - 1
                
                if 0 <= idx1 < len(npy_files) and 0 <= idx2 < len(npy_files):
                    filepath1 = os.path.join(class_path, npy_files[idx1])
                    filepath2 = os.path.join(class_path, npy_files[idx2])
                    compare_two_samples(filepath1, filepath2)
                else:
                    print("❌ Invalid selection")
            except ValueError:
                print("❌ Invalid input")
        
        elif choice == '3':
            print("\nAll samples:")
            for i, f in enumerate(npy_files):
                print(f"  {i+1}. {f}")
        
        elif choice == '4':
            print("\n👋 Goodbye!")
            break
        
        else:
            print("❌ Invalid option")

if __name__ == "__main__":
    main()
