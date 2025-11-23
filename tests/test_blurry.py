import os
import unittest
from json import loads as json_loads
from numpy import ndarray
from os import (
    path,
    remove,
    walk,
)
from pathlib import Path
from pyblurry import (
    is_blurry,
    remove_images,
)
from pyblurry.fourier import FastFourierTransformAnalysis
from pyblurry.laplacian_face_detection import LaplacianDetectingFaces
from pyblurry.laplacian_local_blur import LaplacianDetectingLocalizedBlur
from pyblurry.laplacian_simple import LaplacianSimpleAnalysis
from pyblurry.perceptual import PerceptualRobustAnalysis
from pyblurry.utils import (
    DEFAULT_RESIZE_WIDTH,
    CorruptImageError,
    corrupt_image,
    format_seconds_to_m_s_ms,
    is_dir_empty,
    is_file_image,
    load_image,
    remove_corrupt_data_rows_from_end,
    resize_image,
    time_format_to_seconds,
)
from random import (
    choice as random_choice,
    randint as random_int,
    shuffle,
)
from re import search as re_search
from shutil import copy2
from tempfile import TemporaryDirectory
from typing import Union


class BaseTest(unittest.TestCase):
    """Base test class."""
    incomplete_blurry_file_indexes = (1, 2, 5, 19, 22, 23, 28, 48, 50, 51, 52, 53, 54, 55, 57, 59, 60)
    corruptible_non_blurry_image_indexes = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

    @staticmethod
    def get_file_index(file: Union[Path, str]):
        """ Returns the file index of the given file.

        :param file: A Path instance or string representing the file path.
        :return: An integer representing the file index.
        """
        if isinstance(file, str):
            file = Path(file)
        match = re_search(pattern=r"(\d+)", string=file.name)
        return int(match.group(1))

    @classmethod
    def setUpClass(cls):
        if cls.__name__ == "BaseTest":
            return
        cls.data_path = Path(__file__).parent.joinpath("data")
        analysis_file = cls.data_path / "analysis.json"
        cls.blurry_image_filepaths = [
            item.resolve()
            for item in cls.data_path.joinpath("blurry").iterdir()
            if item.is_file() and item.name.startswith("blu")
        ]
        cls.non_blurry_image_filepaths = [
            item.resolve()
            for item in cls.data_path.joinpath("not-blurry").iterdir()
            if item.is_file() and item.name.startswith("not")
        ]
        cls.corruptible_image_filepaths = [
            item.resolve()
            for item in cls.non_blurry_image_filepaths
            if cls.get_file_index(file=item.name) in cls.corruptible_non_blurry_image_indexes
        ]
        cls.non_images_filepaths = [
            item.resolve()
            for item in cls.data_path.joinpath("defaults").iterdir()
            if item.is_file() and item.name.endswith(".csv")
        ]
        with open(analysis_file) as json_file:
            cls.analysis_all = json_loads(json_file.read())


class BaseAnalysisTest(BaseTest):
    """Base class for testing blurry analysis classes."""
    TEST_CLASS = None

    def test_analyze(self):
        """Tests the analyze method."""
        if self.TEST_CLASS is None:
            print("No test class defined")
            return
        analyzer = self.TEST_CLASS()
        for blurry_image_filepath in self.blurry_image_filepaths:
            with self.subTest(f"Test blurry image: {blurry_image_filepath.name}"):
                analyzer.image = load_image(image_filepath=str(blurry_image_filepath), grayscale=True)
                self.assertIsNotNone(analyzer.image)
                analysis = analyzer.analyze()
                self.assertIsInstance(analysis, dict)
                if not blurry_image_filepath.name in self.analysis_all[analyzer.ALGORITHM_NAME]["is_blurry"]["failed_images"]:
                    self.assertTrue(analysis["is_blurry"])
        for non_blurry_image_filepath in self.non_blurry_image_filepaths:
            with self.subTest(f"Test non-blurry image: {non_blurry_image_filepath.name}"):
                analyzer.image = load_image(image_filepath=str(non_blurry_image_filepath), grayscale=True)
                self.assertIsNotNone(analyzer.image)
                analysis = analyzer.analyze()
                self.assertIsInstance(analysis, dict)
                if not non_blurry_image_filepath.name in self.analysis_all[analyzer.ALGORITHM_NAME]["not_blurry"]["failed_images"]:
                    self.assertFalse(analysis["is_blurry"])


class TestLaplacianSimpleAnalysis(BaseAnalysisTest):
    """Tests the LaplacianSimpleAnalysis class."""
    TEST_CLASS = LaplacianSimpleAnalysis


class TestFastFourierTransformAnalysis(BaseAnalysisTest):
    """Tests the FastFourierTransformAnalysis class."""
    TEST_CLASS = FastFourierTransformAnalysis


class TestLaplacianDetectingLocalizedBlur(BaseAnalysisTest):
    """Tests the LaplacianDetectingLocalizedBlur class."""
    TEST_CLASS = LaplacianDetectingLocalizedBlur


class TestLaplacianDetectingFaces(BaseAnalysisTest):
    """Tests the LaplacianDetectingFaces class."""
    TEST_CLASS = LaplacianDetectingFaces


class TestPerceptualRobustAnalysis(BaseAnalysisTest):
    """Tests the PerceptualRobustAnalysis class."""
    TEST_CLASS = PerceptualRobustAnalysis


class TestUtils(BaseTest):
    """Tests the utils module."""
    def test_corrupt_image(self):
        """Tests the corrupt_image function."""
        existing_filepath = str(self.non_blurry_image_filepaths[0])
        dummy_target = str(self.non_blurry_image_filepaths[0].parent.joinpath("dummy.jpg"))
        for empty_filepath in (None, ""):
            with self.subTest(f"Empty filepath: {empty_filepath}"):
                with self.assertRaises(ValueError):
                    corrupt_image(source_image_filepath=empty_filepath,
                                  target_image_filepath=dummy_target)
                with self.assertRaises(ValueError):
                    corrupt_image(source_image_filepath=existing_filepath,
                                  target_image_filepath=empty_filepath)
        for invalid_filepath in ("no-file", str(Path(".", "invalid.txt"))):
            with self.subTest(f"Invalid filepath: {invalid_filepath}"):
                with self.assertRaises(FileNotFoundError):
                    corrupt_image(source_image_filepath=invalid_filepath,
                                  target_image_filepath=dummy_target)
        for corruptible_image_filepath in self.corruptible_image_filepaths:
            with self.subTest(f"Identical source and target images: {corruptible_image_filepath.name}"):
                with self.assertRaises(ValueError):
                    filepath = str(corruptible_image_filepath)
                    corrupt_image(source_image_filepath=filepath,
                                  target_image_filepath=filepath)
        with TemporaryDirectory() as temp_dir:
            for corruptible_image_filepath in self.corruptible_image_filepaths:
                with self.subTest(f"Corrupting image: {corruptible_image_filepath.name}"):
                    target_image_filepath = path.join(
                        temp_dir,
                        corruptible_image_filepath.name.replace("not_blurry", "corrupted")
                    )
                    self.assertFalse(path.exists(target_image_filepath))
                    corrupt_image(source_image_filepath=str(corruptible_image_filepath),
                                  target_image_filepath=target_image_filepath,
                                  at_percentage=random_int(57, 83))
                    self.assertTrue(path.exists(target_image_filepath))
                    with self.assertRaises(CorruptImageError):
                        load_image(image_filepath=target_image_filepath,
                                   except_if_corrupt=True)

    def test_format_seconds_to_m_s_ms(self):
        """Tests the format_seconds_to_m_s_ms function."""
        for seconds, expected_text in (
            (0, "00:00.000"),
            (15.6, "00:15.599"),
            (59.12345, "00:59.123"),
            (74.8999, "01:14.899"),
        ):
            formatted = format_seconds_to_m_s_ms(total_seconds=seconds)
            self.assertEqual(formatted, expected_text)

    def test_is_dir_empty(self):
        """Tests the is_dir_empty function."""
        for empty_dirpath in (None, ""):
            with self.subTest(f"Empty dirpath: {empty_dirpath}"):
                with self.assertRaises(ValueError):
                    is_dir_empty(dirpath=empty_dirpath)
        for invalid_dirpath in ("no-dir", str(Path(".", "invalid_dir"))):
            with self.subTest(f"Invalid dirpath: {invalid_dirpath}"):
                with self.assertRaises(NotADirectoryError):
                    is_dir_empty(dirpath=invalid_dirpath)
        with TemporaryDirectory() as temp_dir:
            with self.subTest(f"Empty temp dirpath: {temp_dir}"):
                self.assertTrue(is_dir_empty(dirpath=temp_dir))
            with self.subTest("Temp directory with Thumbs.db"):
                thumbs_db_filepath = path.join(temp_dir, "Thumbs.db")
                self.assertFalse(path.isfile(thumbs_db_filepath))
                with open(thumbs_db_filepath, 'w'):
                    pass  # No content is written, so the file remains empty.
                self.assertTrue(path.isfile(thumbs_db_filepath))
                self.assertTrue(is_dir_empty(dirpath=temp_dir))
            with self.subTest("Temp directory with just .DS_Store"):
                remove(thumbs_db_filepath)
                self.assertFalse(path.isfile(thumbs_db_filepath))
                ds_store_filepath = path.join(temp_dir, ".DS_Store")
                self.assertFalse(path.isfile(ds_store_filepath))
                with open(ds_store_filepath, 'w'):
                    pass  # No content is written, so the file remains empty.
                self.assertTrue(path.isfile(ds_store_filepath))
                self.assertTrue(is_dir_empty(dirpath=temp_dir))
            with self.subTest("Temp directory with some file"):
                remove(ds_store_filepath)
                self.assertFalse(path.isfile(ds_store_filepath))
                readme_filepath = path.join(temp_dir, "README.md")
                self.assertFalse(path.isfile(readme_filepath))
                with open(readme_filepath, 'w') as f:
                    f.write("Some text")
                self.assertTrue(path.isfile(readme_filepath))
                self.assertFalse(is_dir_empty(dirpath=temp_dir))

    def test_is_file_image(self):
        """Tests the is_file_image function."""
        for empty_filepath in (None, ""):
            with self.subTest(f"Empty filepath: {empty_filepath}"):
                with self.assertRaises(ValueError):
                    is_file_image(filepath=empty_filepath)
        for invalid_filepath in ("no-file", str(Path(".", "invalid.txt"))):
            with self.subTest(f"Invalid filepath: {invalid_filepath}"):
                with self.assertRaises(FileNotFoundError):
                    is_file_image(filepath=invalid_filepath)
        for blurry_image_filepath in self.blurry_image_filepaths:
            with self.subTest(f"Image file: {blurry_image_filepath.name}"):
                self.assertTrue(is_file_image(filepath=str(blurry_image_filepath)))
        for non_blurry_image_filepath in self.non_blurry_image_filepaths:
            with self.subTest(f"Image file: {non_blurry_image_filepath.name}"):
                self.assertTrue(is_file_image(filepath=str(non_blurry_image_filepath)))
        for non_image_filepath in Path("../src/pyblurry").glob("*.py"):
            with self.subTest(f"Non-image file: {non_image_filepath.name}"):
                self.assertFalse(is_file_image(filepath=str(non_image_filepath)))

    def test_load_image(self):
        """Tests the load_image function."""
        for empty_filepath in (None, ""):
            with self.subTest(f"Empty filepath: {empty_filepath}"):
                with self.assertRaises(ValueError):
                    load_image(image_filepath=empty_filepath)
        for invalid_filepath in ("no-file", str(Path(".", "invalid.txt"))):
            with self.subTest(f"Invalid filepath: {invalid_filepath}"):
                with self.assertRaises(FileNotFoundError):
                    load_image(image_filepath=invalid_filepath)
        for blurry_image_filepath in self.blurry_image_filepaths:
            with self.subTest(f"Image file: {blurry_image_filepath.name}"):
                for grayscale in (False, True):
                    image_array = load_image(image_filepath=str(blurry_image_filepath),
                                             grayscale=grayscale)
                    self.assertIsInstance(image_array, ndarray)
                    self.assertEqual(image_array.ndim, 2 if grayscale else 3)
        for non_blurry_image_filepath in self.non_blurry_image_filepaths:
            with self.subTest(f"Image file: {non_blurry_image_filepath.name}"):
                for grayscale in (False, True):
                    image_array = load_image(image_filepath=str(non_blurry_image_filepath),
                                             grayscale=grayscale)
                    self.assertIsInstance(image_array, ndarray)
                    self.assertEqual(image_array.ndim, 2 if grayscale else 3)
        for non_image_filepath in Path("../src/pyblurry").glob("*.py"):
            with self.subTest(f"Non-image file: {non_image_filepath.name}"):
                with self.assertRaises(Exception):
                    load_image(image_filepath=str(non_image_filepath))
        for blurry_image_filepath in self.blurry_image_filepaths:
            is_incomplete = self.get_file_index(file=blurry_image_filepath) in self.incomplete_blurry_file_indexes
            if not is_incomplete:
                continue
            for grayscale in (False, True):
                grayscale_text = "grayscale" if grayscale else "original"
                with self.subTest(f"Corrupt {grayscale_text} image: {blurry_image_filepath.name}"):
                    with self.assertRaises(CorruptImageError):
                        load_image(image_filepath=str(blurry_image_filepath),
                                   grayscale=grayscale,
                                   except_if_corrupt=True)

    def test_remove_corrupt_data_rows_from_end(self):
        """Tests the remove_corrupt_data_rows_from_end function."""
        for blurry_image_filepath in self.blurry_image_filepaths:
            is_incomplete = self.get_file_index(blurry_image_filepath) in self.incomplete_blurry_file_indexes
            complete_text = "Incomplete" if is_incomplete else "Complete"
            for grayscale in (False, True):
                grayscale_text = "grayscale" if grayscale else "original"
                with self.subTest(f"{complete_text} {grayscale_text} image: {blurry_image_filepath.name}"):
                    try:
                        load_image(image_filepath=str(blurry_image_filepath),
                                   grayscale=grayscale,
                                   except_if_corrupt=True)
                        self.assertFalse(is_incomplete)
                    except CorruptImageError:
                        image_array = load_image(image_filepath=str(blurry_image_filepath),
                                                 grayscale=grayscale,
                                                 except_if_corrupt=False,
                                                 remove_corrupt_data_from_end=False)
                        new_ndarray, removed_rows = remove_corrupt_data_rows_from_end(image=image_array)
                        self.assertTrue(is_incomplete)
                        self.assertGreater(removed_rows, 0)
                        self.assertNotEqual(image_array.shape, new_ndarray.shape)

    def test_resize_image(self):
        """Tests the resize_image function."""
        with self.subTest(f"Empty filepath: {None}"):
            with self.assertRaises(ValueError):
                # noinspection PyTypeChecker
                resize_image(image=None)
        resize_width = DEFAULT_RESIZE_WIDTH
        for blurry_image_filepath in self.blurry_image_filepaths:
            with self.subTest(f"Image file: {blurry_image_filepath.name}"):
                image_array = load_image(image_filepath=str(blurry_image_filepath),
                                         grayscale=random_choice([True, False]))
                resized_image, resized = resize_image(image=image_array,
                                                      resize_width=resize_width)
                if image_array.shape[1] > resize_width:
                    self.assertTrue(resized)
                    self.assertNotEqual(image_array.shape, resized_image.shape)
                    self.assertEqual(resized_image.shape[1], resize_width)
                else:
                    self.assertFalse(resized)
                    self.assertEqual(image_array.shape, resized_image.shape)
        resize_width = int(DEFAULT_RESIZE_WIDTH / 2)
        for non_blurry_image_filepath in self.non_blurry_image_filepaths:
            with self.subTest(f"Image file: {non_blurry_image_filepath.name}"):
                image_array = load_image(image_filepath=str(non_blurry_image_filepath),
                                         grayscale=random_choice([True, False]))
                resized_image, resized = resize_image(image=image_array,
                                                      resize_width=resize_width)
                if image_array.shape[1] > resize_width:
                    self.assertTrue(resized)
                    self.assertNotEqual(image_array.shape, resized_image.shape)
                    self.assertEqual(resized_image.shape[1], resize_width)
                else:
                    self.assertFalse(resized)
                    self.assertEqual(image_array.shape, resized_image.shape)

    def test_time_format_to_seconds(self):
        """Tests the time_format_to_seconds function."""
        for formatted, expected_seconds in (
            ("00:00.000", 0),
            ("00:15.599", 15.599),
            ("00:59.123", 59.123),
            ("01:14.899", 74.899),
        ):
            seconds = time_format_to_seconds(time_format=formatted)
            self.assertEqual(seconds, expected_seconds)


class TestIntegration(BaseTest):
    """Tests the main functions."""
    @staticmethod
    def _print_dir_structure(dir_path: str):
        """Prints the structure of a given directory."""
        if not path.isdir(dir_path):
            return
        level = 0
        for root, dirs, files in walk(dir_path):
            print(root)
            for filename in files:
                print(f"{' ' * level}├── {filename}")
            level += 1

    def test_is_blurry(self):
        """Tests the is_blurry function."""
        for blurry_image_filepath in self.blurry_image_filepaths:
            with self.subTest(f"Test blurry image: {blurry_image_filepath.name}"):
                self.assertTrue(is_blurry(image=str(blurry_image_filepath)))
        for non_blurry_image_filepath in self.non_blurry_image_filepaths:
            with self.subTest(f"Test non-blurry image: {non_blurry_image_filepath.name}"):
                self.assertFalse(is_blurry(image=str(non_blurry_image_filepath)))

    def test_remove_images(self):
        """Tests the remove_images function."""
        non_image_filepaths = [
            item.resolve()
            for item in self.data_path.joinpath("defaults").iterdir()
            if item.is_file() and item.name.endswith(".csv")
        ]
        self.assertEqual(len(non_image_filepaths), 5)
        for trash in (True, False):
            for single_file in (True, False):
                for do_blurry in (True, False):
                    for with_non_blurry in (True, False):
                        for with_non_images in (True, False):
                            for do_corrupt in (True, False):
                                for do_sub_folders in (True, False):
                                    for recursive in (True, False):
                                        if single_file and (do_sub_folders or recursive):
                                            continue
                                        with TemporaryDirectory() as temp_dir:
                                            copy_dir_paths = {
                                                "root": temp_dir,
                                            }
                                            if do_sub_folders:
                                                child_sub_path = path.join(temp_dir, "mixed")
                                                os.mkdir(child_sub_path)
                                                copy_dir_paths["mixed"] = child_sub_path
                                                blurry_sub_path = path.join(child_sub_path, "blurry")
                                                os.mkdir(blurry_sub_path)
                                                copy_dir_paths["blurry"] = blurry_sub_path
                                                if with_non_blurry:
                                                    non_blurry_sub_path = path.join(child_sub_path, "non_blurry")
                                                    os.mkdir(non_blurry_sub_path)
                                                    copy_dir_paths["non_blurry"] = non_blurry_sub_path
                                                if do_corrupt:
                                                    corrupt_sub_path = path.join(child_sub_path, "corrupt")
                                                    os.mkdir(corrupt_sub_path)
                                                    copy_dir_paths["corrupt"] = corrupt_sub_path
                                            copied_dir_paths = {
                                                "blurry": {},
                                                "blurry_corrupt": {},
                                                "non_blurry": {},
                                                "corrupt": {},
                                                "non_images": {},
                                            }

                                            # Copy some test blurry files to this directory and some subdirectories
                                            blurry_qty = len(self.blurry_image_filepaths)
                                            blurry_files = self.blurry_image_filepaths[:]
                                            shuffle(blurry_files)
                                            blurry_corrupt_files = [
                                                bf for bf in blurry_files
                                                if self.get_file_index(file=bf) in self.incomplete_blurry_file_indexes
                                            ]
                                            copy_plan = ({
                                                "blurry": blurry_files[ : int(blurry_qty * 0.5)],
                                                "mixed": blurry_files[int(blurry_qty * 0.5) : int(blurry_qty * 0.8)],
                                                "root": blurry_files[int(blurry_qty * 0.8) : ],
                                            } if do_sub_folders else {
                                                "root": blurry_files,
                                            })
                                            self.assertEqual(blurry_qty,
                                                             sum(len(v) for v in copy_plan.values()))
                                            for key, files in copy_plan.items():
                                                target_dir = copy_dir_paths[key]
                                                if key not in copied_dir_paths["blurry"]:
                                                    copied_dir_paths["blurry"][key] = []
                                                if key not in copied_dir_paths["blurry_corrupt"]:
                                                    copied_dir_paths["blurry_corrupt"][key] = []
                                                for file in files:
                                                    copy2(file, target_dir)
                                                    target_filepath = Path(target_dir, file.name)
                                                    copied_dir_paths["blurry"][key].append(target_filepath)
                                                    if file in blurry_corrupt_files:
                                                        copied_dir_paths["blurry_corrupt"][key].append(target_filepath)

                                            # Copy some test non-blurry files to this directory and some subdirectories
                                            non_blurry_qty = 0
                                            if with_non_blurry:
                                                non_blurry_qty = len(self.non_blurry_image_filepaths)
                                                non_blurry_files = self.non_blurry_image_filepaths[:]
                                                shuffle(non_blurry_files)
                                                copy_plan = ({
                                                    "non_blurry": non_blurry_files[ : int(non_blurry_qty * 0.5)],
                                                    "mixed": non_blurry_files[int(non_blurry_qty * 0.5)
                                                                              : int(non_blurry_qty * 0.8)],
                                                    "root": non_blurry_files[int(non_blurry_qty * 0.8) : ],
                                                } if do_sub_folders else {
                                                    "root": non_blurry_files,
                                                })
                                                self.assertEqual(non_blurry_qty,
                                                                 sum(len(v) for v in copy_plan.values()))
                                                for key, files in copy_plan.items():
                                                    target_dir = copy_dir_paths[key]
                                                    if key not in copied_dir_paths["non_blurry"]:
                                                        copied_dir_paths["non_blurry"][key] = []
                                                    for file in files:
                                                        copy2(file, target_dir)
                                                        target_filepath = Path(target_dir, file.name)
                                                        copied_dir_paths["non_blurry"][key].append(target_filepath)

                                            # Copy some files that are not images to this directory and some
                                            # subdirectories
                                            non_images_qty = 0
                                            if with_non_images:
                                                non_images_qty = len(self.non_images_filepaths)
                                                non_image_files = self.non_images_filepaths[:]
                                                shuffle(non_image_files)
                                                copy_plan = ({
                                                    "mixed": non_image_files[ : int(non_images_qty * 0.5)],
                                                    "root": non_image_files[int(non_images_qty * 0.5) : ],
                                                } if do_sub_folders else {
                                                    "root": non_image_files,
                                                })
                                                self.assertEqual(non_images_qty,
                                                                 sum(len(v) for v in copy_plan.values()))
                                                for key, files in copy_plan.items():
                                                    target_dir = copy_dir_paths[key]
                                                    if key not in copied_dir_paths["non_images"]:
                                                        copied_dir_paths["non_images"][key] = []
                                                    for file in files:
                                                        copy2(file, target_dir)
                                                        target_filepath = Path(target_dir, file.name)
                                                        copied_dir_paths["non_images"][key].append(target_filepath)

                                            # Copy some corrupt non-blurry files to this directory and some
                                            # subdirectories
                                            corrupt_qty = 0
                                            if do_corrupt:
                                                corrupt_qty = len(self.corruptible_image_filepaths)
                                                corruptible_files = self.corruptible_image_filepaths[:]
                                                shuffle(corruptible_files)
                                                copy_plan = ({
                                                    "corrupt": corruptible_files[ : int(corrupt_qty * 0.5)],
                                                    "mixed": corruptible_files[int(corrupt_qty * 0.5)
                                                                               : int(corrupt_qty * 0.7)],
                                                    "root": corruptible_files[int(corrupt_qty * 0.7) : ],
                                                } if do_sub_folders else {
                                                    "root": corruptible_files,
                                                })
                                                self.assertEqual(corrupt_qty,
                                                                 sum(len(v) for v in copy_plan.values()))
                                                for key, files in copy_plan.items():
                                                    target_dir = copy_dir_paths[key]
                                                    if key not in copied_dir_paths["corrupt"]:
                                                        copied_dir_paths["corrupt"][key] = []
                                                    for file in files:
                                                        new_name = file.name.replace("not_blurry", "corrupted")
                                                        target_filepath = Path(target_dir, new_name)
                                                        corrupt_image(
                                                            source_image_filepath=str(file),
                                                            target_image_filepath=str(target_filepath),
                                                            at_percentage=random_int(57, 84)
                                                        )
                                                        copied_dir_paths["corrupt"][key].append(target_filepath)
                                            del_text = "Trashing" if trash else "Deleting"
                                            if single_file:
                                                if with_non_blurry:
                                                    file = random_choice(copied_dir_paths["non_blurry"]["root"])
                                                    with self.subTest(f"Keeping non-blurry file: {file.name}"):
                                                        self.assertTrue(file.is_file())
                                                        result = remove_images(in_path=str(file),
                                                                               recursive=recursive,
                                                                               if_blurry=do_blurry,
                                                                               if_corrupt=do_corrupt,
                                                                               send_to_recycle_bin=trash)
                                                        self.assertTrue(file.is_file())
                                                        self.assertEqual(result["directories"], 0)
                                                        self.assertEqual(result["files"], 1)
                                                        self.assertEqual(result["images"], 1)
                                                        self.assertEqual(result["blurry"], 0)
                                                        self.assertEqual(result["corrupt"], 0)
                                                        self.assertEqual(result["removed"], 0)
                                                        self.assertEqual(result["errors"], 0)
                                                if with_non_images:
                                                    file = random_choice(copied_dir_paths["non_images"]["root"])
                                                    with self.subTest(f"Keeping non-image file: {file.name}"):
                                                        self.assertTrue(file.is_file())
                                                        result = remove_images(in_path=str(file),
                                                                               recursive=recursive,
                                                                               if_blurry=do_blurry,
                                                                               if_corrupt=do_corrupt,
                                                                               send_to_recycle_bin=trash)
                                                        self.assertTrue(file.is_file())
                                                        self.assertEqual(result["directories"], 0)
                                                        self.assertEqual(result["files"], 1)
                                                        self.assertEqual(result["images"], 0)
                                                        self.assertEqual(result["blurry"], 0)
                                                        self.assertEqual(result["corrupt"], 0)
                                                        self.assertEqual(result["removed"], 0)
                                                file = (random_choice(copied_dir_paths["corrupt"]["root"])
                                                        if do_corrupt else
                                                        random_choice(copied_dir_paths["blurry"]["root"]))
                                                test_msg = (
                                                    (f"{del_text} single {'corrupt' if do_corrupt else 'blurry'} image:"
                                                     f" {file.name}")
                                                    if do_blurry else
                                                    f"Keeping single blurry image: {file.name} (if_blurry=False)"
                                                )
                                                is_blurry_corrupt = (
                                                        self.get_file_index(file=file)
                                                        in self.incomplete_blurry_file_indexes
                                                )
                                                with self.subTest(test_msg):
                                                    self.assertTrue(file.is_file())
                                                    result = remove_images(in_path=str(file),
                                                                           recursive=recursive,
                                                                           if_blurry=do_blurry,
                                                                           if_corrupt=do_corrupt,
                                                                           send_to_recycle_bin=trash)
                                                    self.assertEqual(file.is_file(), not do_corrupt and not do_blurry)
                                                    self.assertEqual(result["directories"], 0)
                                                    self.assertEqual(result["files"], 1)
                                                    self.assertEqual(result["images"], 1)
                                                    self.assertEqual(result["blurry"],
                                                                     0 if do_corrupt else 1)
                                                    self.assertEqual(result["corrupt"],
                                                                     1 if do_corrupt or is_blurry_corrupt else 0)
                                                    self.assertEqual(result["removed"],
                                                                     1 if do_corrupt or do_blurry else 0)
                                                    self.assertEqual(result["errors"], 0)
                                                if do_corrupt and len(copied_dir_paths["blurry_corrupt"]["root"]) > 0:
                                                    file = random_choice(copied_dir_paths["blurry_corrupt"]["root"])
                                                    with self.subTest(f"{del_text} single blurry-corrupt file: "
                                                                      f"{file.name}"):
                                                        self.assertTrue(file.is_file())
                                                        result = remove_images(in_path=str(file),
                                                                               recursive=recursive,
                                                                               if_blurry=True,
                                                                               if_corrupt=True,
                                                                               send_to_recycle_bin=trash)
                                                        self.assertFalse(file.is_file())
                                                        self.assertEqual(result["directories"], 0)
                                                        self.assertEqual(result["files"], 1)
                                                        self.assertEqual(result["images"], 1)
                                                        self.assertEqual(result["blurry"], 0)
                                                        self.assertEqual(result["corrupt"], 1)
                                                        self.assertEqual(result["removed"], 1)
                                                        self.assertEqual(result["errors"], 0)
                                            else:
                                                what_text = (
                                                    "all blurry+corrupt"
                                                    if do_blurry and do_corrupt else
                                                    "all corrupt"
                                                    if do_corrupt else
                                                    "all blurry"
                                                    if do_blurry else
                                                    "no images"
                                                )
                                                with self.subTest(f"{del_text} {what_text} in directory {temp_dir} "
                                                                  f"{'with' if do_sub_folders else 'without'} "
                                                                  f"subdirectories "
                                                                  f"({'' if recursive else 'non-'}recursive), "
                                                                  f"{'with' if with_non_blurry else 'without'} "
                                                                  f"non-blurry files, "
                                                                  f"{'with' if with_non_images else 'without'} "
                                                                  f"non-image files"):
                                                    result = remove_images(in_path=temp_dir,
                                                                           recursive=recursive,
                                                                           if_blurry=do_blurry,
                                                                           if_corrupt=do_corrupt,
                                                                           send_to_recycle_bin=trash)
                                                    dirs_qty = len(copy_dir_paths) if recursive else 1
                                                    blurry_qty = (
                                                        (sum(len(v) for v in copied_dir_paths["blurry"].values())
                                                         if do_sub_folders and recursive else
                                                         len(copied_dir_paths["blurry"]["root"]))
                                                        if len(copied_dir_paths["blurry"]) > 0 else 0
                                                    )
                                                    blurry_corrupt_qty = (
                                                        (sum(len(v) for v in copied_dir_paths["blurry_corrupt"].values())
                                                         if do_sub_folders and recursive else
                                                         len(copied_dir_paths["blurry_corrupt"]["root"]))
                                                        if len(copied_dir_paths["blurry_corrupt"]) > 0 else 0
                                                    )
                                                    non_blurry_qty = (
                                                        (sum(len(v) for v in copied_dir_paths["non_blurry"].values())
                                                         if do_sub_folders and recursive else
                                                         len(copied_dir_paths["non_blurry"]["root"]))
                                                        if len(copied_dir_paths["non_blurry"]) > 0 else 0
                                                    )
                                                    corrupt_qty = (
                                                        (sum(len(v) for v in copied_dir_paths["corrupt"].values())
                                                         if do_sub_folders and recursive else
                                                         len(copied_dir_paths["corrupt"]["root"]))
                                                        if len(copied_dir_paths["corrupt"]) > 0 else 0
                                                    )
                                                    non_images_qty = (
                                                        (sum(len(v) for v in copied_dir_paths["non_images"].values())
                                                         if do_sub_folders and recursive else
                                                         len(copied_dir_paths["non_images"]["root"]))
                                                        if len(copied_dir_paths["non_images"]) > 0 else 0
                                                    )
                                                    self.assertEqual(result["directories"],
                                                                     dirs_qty)
                                                    self.assertEqual(
                                                        result["files"],
                                                        blurry_qty + non_blurry_qty + corrupt_qty + non_images_qty
                                                    )
                                                    self.assertEqual(
                                                        result["images"],
                                                        blurry_qty + non_blurry_qty + corrupt_qty
                                                    )
                                                    self.assertEqual(
                                                        result["blurry"],
                                                        blurry_qty - (blurry_corrupt_qty if do_corrupt else 0)
                                                    )
                                                    total_corrupt_qty = corrupt_qty + blurry_corrupt_qty
                                                    self.assertEqual(
                                                        result["corrupt"],
                                                        corrupt_qty + blurry_corrupt_qty
                                                    )
                                                    self.assertEqual(result["errors"],0)
                                                    root_deleted = (
                                                            (do_blurry
                                                             or (do_corrupt and do_blurry))
                                                            and not with_non_blurry
                                                            and not with_non_images
                                                            and ((do_sub_folders
                                                                  and recursive)
                                                                 or not do_sub_folders)
                                                    )
                                                    try:
                                                        self.assertEqual(
                                                            result["removed"],
                                                            ((blurry_qty if do_blurry else 0)
                                                             - (blurry_corrupt_qty if do_blurry and do_corrupt else 0)
                                                             + (total_corrupt_qty if do_corrupt else 0)
                                                             + (1 if do_sub_folders         # blurry dir
                                                                     and recursive
                                                                     and do_blurry
                                                                else 0)
                                                             + (1 if do_sub_folders         # corrupt dir
                                                                     and recursive
                                                                     and do_corrupt
                                                                else 0)
                                                             + (1 if do_sub_folders         # mixed dir
                                                                     and recursive
                                                                     and (do_blurry
                                                                          or (do_corrupt and do_blurry))
                                                                     and not with_non_blurry
                                                                     and not with_non_images
                                                                else 0)
                                                             + (1 if root_deleted else 0)   # root temp dir
                                                             )
                                                        )
                                                        self.assertEqual(
                                                            path.isdir(temp_dir),
                                                            not root_deleted
                                                        )
                                                    except AssertionError:
                                                        self._print_dir_structure(dir_path=temp_dir)
                                                        raise
