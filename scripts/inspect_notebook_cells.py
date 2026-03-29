import json
from pathlib import Path


def main() -> None:
    p = Path(r"d:\Majd\Study\Image Colorization\notebooks\Image Colorization notebook.ipynb")
    nb = json.loads(p.read_text(encoding="utf-8"))

    needles = [
        "ResNet18Colorizer",
        "torchvision.models",
        "train_augment",
        "val_augment",
        "training_state.pt",
        "best_colorizer.pt",
        "load_state_dict(",
    ]

    for i, c in enumerate(nb.get("cells", [])):
        if c.get("cell_type") != "code":
            continue
        s = "".join(c.get("source", []))
        if any(n in s for n in needles):
            print("=" * 80)
            print(f"CELL {i}")
            print("-" * 80)
            lines = s.splitlines()
            for j, line in enumerate(lines[:120], start=1):
                print(f"{j:03d} {line}")


if __name__ == "__main__":
    main()

