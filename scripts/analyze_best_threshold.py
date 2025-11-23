import csv
from pathlib import Path
from pyblurry import analyze, load_image


data_path = Path("//tests/data")
csv_filepath = data_path / "best_threshold.csv"
blurry_image_filepaths = [
    item.resolve()
    for item in data_path.joinpath("blurry").iterdir()
    if item.is_file() and item.name.startswith("blu")
]
non_blurry_image_filepaths = [
    item.resolve()
    for item in data_path.joinpath("not-blurry").iterdir()
    if item.is_file() and item.name.startswith("not")
]
filepaths_by_expected = ((blurry_image_filepaths, True),
                         (non_blurry_image_filepaths, False))
cached_numpy_arrays = {}
with open(csv_filepath, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["Threshold", "Success Ratio"])
    for increment in range(1, 61, 3):
        threshold = 0.1 + (increment * 0.01)
        success_count = 0
        total_count = 0
        for filepaths, expected_blurry in filepaths_by_expected:
            for image_filepath in filepaths:
                if image_filepath.name not in cached_numpy_arrays:
                    print(f"Loading image '{image_filepath.name}'...")
                    cached_numpy_arrays[image_filepath.name] = load_image(image_filepath=str(image_filepath),
                                                                          grayscale=True)
                    print(f"Cached image '{image_filepath.name}'.")
                analysis = analyze(image=cached_numpy_arrays[image_filepath.name],
                                   threshold=threshold)
                if analysis["is_blurry"] == expected_blurry:
                    success_count += 1
            total_count += len(filepaths)
        writer.writerow([threshold, success_count / total_count])
