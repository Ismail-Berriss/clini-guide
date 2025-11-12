import os

from setuptools import setup, find_packages
from typing import List

HYPHEN_E_DOT = "-e ."


def get_requirements(file_path: str) -> List[str]:
    """
    This function will return the list of required packages.
    """

    requirements: List[str] = []

    try:
        with open(file_path, "r") as file_obj:
            requirements = file_obj.readlines()
            requirements = [req.replace("\n", "") for req in requirements]

            if HYPHEN_E_DOT in requirements:
                requirements.remove(HYPHEN_E_DOT)

    except FileNotFoundError:
        print("Requirement file not found")

    return requirements


setup(
    name="clini-guide",
    version="0.0.1",
    author="Ismail Berriss",
    author_email="berriss.contact@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements("requirements.txt"),
)
