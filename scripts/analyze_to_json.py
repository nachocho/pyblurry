from json import dump as json_dump
from pathlib import Path
from pyblurry import analyzer_classes
from pyblurry.utils import format_seconds_to_m_s_ms, load_image


data_path = Path("../tests/data")
json_filepath = data_path / "analysis.json"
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
cached_numpy_arrays = {}

filepaths_by_expected = ((blurry_image_filepaths, True),
                         (non_blurry_image_filepaths, False))
blurry_keys = ("is_blurry", "not_blurry")
analyzers_data = {}
for analyzer in analyzers:
    analyzer_data = {
        "confidence": 0.0,
        "elapsed_time": 0.0,
        blurry_keys[0]: {
            "efficiency": 0.0,
            "success_count": 0,
            "failed_count": 0,
            "failed_images": [],
        },
        blurry_keys[1]: {
            "efficiency": 0.0,
            "success_count": 0,
            "failed_count": 0,
            "failed_images": [],
        }
    }
    for filepaths, expected_blurry in filepaths_by_expected:
        for image_filepath in filepaths:
            if image_filepath.name not in cached_numpy_arrays:
                print(f"Loading image '{image_filepath.name}'...")
                cached_numpy_arrays[image_filepath.name] = load_image(image_filepath=str(image_filepath),
                                                                      grayscale=True)
                print(f"Cached image '{image_filepath.name}'.")
            print(f"{analyzer.ALGORITHM_NAME}: Analyzing cached image '{image_filepath.name}'...")
            analyzer.image = cached_numpy_arrays[image_filepath.name]
            analysis = analyzer.analyze()
            success = expected_blurry == analysis["is_blurry"]
            key = blurry_keys[0 if expected_blurry else 1]
            analyzer_data["elapsed_time"] += analysis["elapsed_time"]
            analyzer_data[key]["success_count" if success else "failed_count"] += 1
            blurry_text = "IS blurry" if analysis["is_blurry"] else "NOT blurry"
            expected_text = "AS expected" if expected_blurry else "NOT as expected"
            analysis_msg = f"{analyzer.ALGORITHM_NAME}: Analyzed cached image '{image_filepath.name}'. {blurry_text} {expected_text}."
            if not success:
                analyzer_data[key]["failed_images"].append(image_filepath.name)
        key = blurry_keys[0 if expected_blurry else 1]
        analyzer_data[key]["efficiency"] = analyzer_data[key]["success_count"] / len(filepaths)
    analyzer_data["confidence"] = sum(analyzer_data[sk]["efficiency"] for sk in blurry_keys) / len(blurry_keys)
    analyzer_data["elapsed_time"] = format_seconds_to_m_s_ms(total_seconds=analyzer_data["elapsed_time"])
    analyzers_data[analyzer.ALGORITHM_NAME] = analyzer_data
with open(json_filepath, "w") as json_file:
    json_dump(analyzers_data, json_file, indent=2)