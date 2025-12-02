"""
Script to remap Construction-PPE dataset labels.
Original classes: 0: helmet, 1: gloves, 2: vest, 3: boots, 4: goggles, 5: none, 6: Person, 7-10: missing items
We only want: 0: person, 1: helmet, 2: vest

Remapping:
- 6 (Person) -> 0 (person)
- 0 (helmet) -> 1 (helmet)
- 2 (vest) -> 2 (vest)
- All other classes are removed
"""

import os
from pathlib import Path

# Define paths
DATA_DIR = Path("D:/Helmet-Vest/data")
LABELS_DIRS = [
    DATA_DIR / "labels" / "train",
    DATA_DIR / "labels" / "val", 
    DATA_DIR / "labels" / "test"
]

# Mapping from old class IDs to new class IDs
# Original: 0=helmet, 2=vest, 6=Person
# New: 0=person, 1=helmet, 2=vest
CLASS_MAPPING = {
    6: 0,  # Person -> person
    0: 1,  # helmet -> helmet
    2: 2,  # vest -> vest
}

def fix_label_file(label_path):
    """Fix a single label file by remapping classes."""
    if not label_path.exists():
        return 0, 0
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
    
    new_lines = []
    removed_count = 0
    kept_count = 0
    
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        
        old_class = int(parts[0])
        
        if old_class in CLASS_MAPPING:
            new_class = CLASS_MAPPING[old_class]
            parts[0] = str(new_class)
            new_lines.append(' '.join(parts) + '\n')
            kept_count += 1
        else:
            removed_count += 1
    
    with open(label_path, 'w') as f:
        f.writelines(new_lines)
    
    return kept_count, removed_count


def main():
    total_kept = 0
    total_removed = 0
    total_files = 0
    
    for labels_dir in LABELS_DIRS:
        if not labels_dir.exists():
            print(f"Directory not found: {labels_dir}")
            continue
        
        print(f"\nProcessing: {labels_dir}")
        
        label_files = list(labels_dir.glob("*.txt"))
        
        for label_file in label_files:
            kept, removed = fix_label_file(label_file)
            total_kept += kept
            total_removed += removed
            total_files += 1
        
        print(f"  Processed {len(label_files)} files")
    
    print(f"\n=== Summary ===")
    print(f"Total files processed: {total_files}")
    print(f"Total annotations kept: {total_kept}")
    print(f"Total annotations removed: {total_removed}")
    print(f"\nNew class mapping:")
    print(f"  0: person")
    print(f"  1: helmet")
    print(f"  2: vest")


if __name__ == "__main__":
    main()
