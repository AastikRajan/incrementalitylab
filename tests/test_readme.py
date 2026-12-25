import re
import os
import pytest

def test_readme_numbers_match():
    if not os.path.exists("reports/results.md") or not os.path.exists("README.md"):
        pytest.skip("reports/results.md or README.md is missing")

    with open("reports/results.md", "r") as f:
        results_content = f.read()

    with open("README.md", "r") as f:
        readme_content = f.read()

    # Extract all numbers from results.md
    # Using a regex that captures floats, negative floats, and scientific notation
    number_pattern = re.compile(r'-?\d+\.\d+(?:e[+-]\d+)?')
    results_numbers = number_pattern.findall(results_content)

    # We want to check if all these numbers appear in the README.md
    # Specifically, they should appear in the exact same order in the ## Results section

    if "## Results" in readme_content:
        results_section_in_readme = readme_content.split("## Results")[1]
        readme_numbers = number_pattern.findall(results_section_in_readme)

        # Check if the extracted numbers match exactly
        assert results_numbers == readme_numbers, "Numbers in README.md do not match reports/results.md"
