import csv
from itertools import product
from pathlib import Path
from pyblurry._base import BaseAnalysis
from pyblurry.fourier import FastFourierTransformAnalysis
from pyblurry.laplacian_face_detection import LaplacianDetectingFaces
from pyblurry.laplacian_local_blur import LaplacianDetectingLocalizedBlur
from pyblurry.laplacian_simple import LaplacianSimpleAnalysis
from pyblurry.perceptual import PerceptualRobustAnalysis
from pyblurry.utils import load_image
from typing import Generator, Any

data_path = Path("//tests/data")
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

analyzer_methods_defaults = {
    "laplacian-simple": {
        "class": LaplacianSimpleAnalysis,
        "skip": False,
        "parameters": {
            "laplacian_threshold": {
                "start_value": 5.0,
                "end_value": 35.0,
                "step": 0.1
            }
        }
    },
    "fast-fourier-transform": {
        "class": FastFourierTransformAnalysis,
        "skip": False,
        "parameters": {
            "fft_mean_threshold": {
                "start_value": 5.0,
                "end_value": 15.0,
                "step": 0.5
            },
            "fft_center_radius_size": {
                "start_value": 10,
                "end_value": 30,
                "step": 5
            },
        }
    },
    "laplacian-local-blur": {
        "class": LaplacianDetectingLocalizedBlur,
        "skip": False,
        "parameters": {
            "laplacian_threshold": {
                "start_value": 55.0,
                "end_value": 75.0,
                "step": 0.2
            },
            "roi_threshold": {
                "start_value": 10.0,
                "end_value": 25.0,
                "step": 0.2
            },
            "roi_weight": {
                "start_value": 0.8,
                "end_value": 0.9,
                "step": 0.05
            }
        }
    },
    "laplacian-face-detection": {
        "class": LaplacianDetectingFaces,
        "skip": False,
        "parameters": {
            "laplacian_threshold": {
                "start_value": 17.0,
                "end_value": 23.0,
                "step": 0.2

            },
            "face_detection_scale_factor": {
                "start_value": 1.1,
                "end_value": 1.1,
                "step": 0.01
            },
            "face_detection_min_neighbors": {
                "start_value": 4,
                "end_value": 7,
                "step": 1
            },
            "face_detection_min_size": {
                "start_value": 30,
                "end_value": 30,
                "step": 5,
                "is_tuple": True
            }
        }
    },
    "perceptual-robust": {
        "class": PerceptualRobustAnalysis,
        "skip": False,
        "parameters": {
            "perceptual_threshold": {
                "start_value": 0.2,
                "end_value": 0.6,
                "step": 0.03
            }
        }
    }
}
cached_numpy_arrays = {}

def get_analyzer_values_array(method: str) -> Generator[tuple[str, ...] | tuple[Any, ...], None, None]:
    """ Assembles an array of values used by an analyzer where the first row contains the names of the attributes in
    each analyzer's class and each of the rest of the rows represents the values of those attributes to be set for each
    run of the analyze method.

    :param method: The name of the method used to analyze for blurriness.
    :return: A generator of tuples where the first yielded tuple contains attribute names and the rest of the yielded
             tuples contain the attribute values.
    """
    if method not in analyzer_methods_defaults:
        raise Exception(f"Method '{method}' not recognized.")
    yield tuple(analyzer_methods_defaults[method]["parameters"].keys())
    values_list = []
    for param_name, range_values_dict in analyzer_methods_defaults[method]["parameters"].items():
        val = range_values_dict["start_value"]
        values = []
        while val <= range_values_dict["end_value"]:
            values.append(
                (val, val)
                if ("is_tuple" in range_values_dict and range_values_dict["is_tuple"]) else
                val
            )
            val += range_values_dict["step"]
        values_list.append(values)
    for array_row in product(*values_list):
        yield array_row

def run_analyzer(analyzer_instance: BaseAnalysis) -> float:
    """ Runs a blurry analysis against all test images and returns a success rate based on the analysis vs expected.

    :param analyzer_instance: An analyzer instance.
    :return: A success rate from 0.0 to 1.0.
    """
    success_count = 0
    total_files = 0
    for filepaths, expected_blurry in filepaths_by_expected:
        total_files += len(filepaths)
        for image_filepath in filepaths:
            if image_filepath.name not in cached_numpy_arrays:
                print(f"Loading image '{image_filepath.name}'...")
                cached_numpy_arrays[image_filepath.name] = load_image(image_filepath=str(image_filepath),
                                                                      grayscale=True)
                print(f"Cached image '{image_filepath.name}'.")
            print(f"{analyzer.ALGORITHM_NAME}: Analyzing cached image '{image_filepath.name}'...")
            analyzer_instance.image = cached_numpy_arrays[image_filepath.name]
            analysis = analyzer_instance.analyze()
            blurry_text = "IS blurry" if analysis["is_blurry"] else "NOT blurry"
            expected_text = "AS expected" if expected_blurry else "NOT as expected"
            analysis_msg = f"{analyzer.ALGORITHM_NAME}: Analyzed cached image '{image_filepath.name}'. {blurry_text} {expected_text}."
            if analysis["is_blurry"] == expected_blurry:
                success_count += 1
            print(analysis_msg)
    return success_count / total_files

for method_name, method_dict in analyzer_methods_defaults.items():
    if method_dict["skip"]:
        print(f"Skipping {method_name}...")
        continue
    print(f"=== Starting analysis for {method_name}... ===")
    analyzer = method_dict["class"]()
    values_array_generator = get_analyzer_values_array(method=method_name)
    csv_filepath = data_path / "defaults" / f"{method_name}.csv"
    with open(csv_filepath, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        attr_names = next(values_array_generator)
        writer.writerow(["Success Rate"] + list(attr_names))
        for values_row in values_array_generator:
            for i, v in enumerate(values_row):
                attr_name = attr_names[i]
                analyzer.__setattr__(attr_name, v)
            success_rate = run_analyzer(analyzer_instance=analyzer)
            writer.writerow([success_rate] + list(values_row))
    print(f"=== Finished analysis for {method_name}. ===")
