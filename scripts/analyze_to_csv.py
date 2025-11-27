import csv
from pathlib import Path
from pyblurry import analyzer_classes
from pyblurry.utils import load_image


data_path = Path("../tests/data")
csv_filepath = data_path / "analysis.csv"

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
analyzers = [analyzer_class() for analyzer_class in analyzer_classes]

with open(csv_filepath, "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    header_row = ["Filename"]
    header_row.extend(" ".join(analyzer.ALGORITHM_NAME.split("-")).title() for analyzer in analyzers)
    writer.writerow(header_row)
    all_filepaths = blurry_image_filepaths + non_blurry_image_filepaths
    for image_filepath in all_filepaths:
        row = [image_filepath.name]
        try:
            img = load_image(image_filepath=str(image_filepath),
                             grayscale=True)
        except Exception as ex:
            print(ex)
            img = None
        for analyzer in analyzers:
            if img is not None:
                analyzer.image = img
                analysis = analyzer.analyze()
                row.append(analysis["is_blurry"])
            else:
                row.append("-")
        writer.writerow(row)
