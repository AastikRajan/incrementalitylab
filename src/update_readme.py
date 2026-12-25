import re

def update_readme():
    with open("reports/results.md", "r") as f:
        results_content = f.read()

    # Remove the first top level heading: # Model Evaluation Results
    results_content = re.sub(r'^# [^\n]*\n+', '', results_content)
    # The report's sections sit under the README's Results heading
    results_content = re.sub(r'^## ', '### ', results_content, flags=re.M)

    with open("README.md", "r") as f:
        readme_content = f.read()

    limits_run = """
## Limits
- The results above reproduce exactly with the versions pinned in `requirements.txt`. With older libraries the same pipeline gave similar normalised AUUC. What holds in both runs is that every model beats random targeting and none clearly beats the response model.
- The average effect is tiny, so 1,000,000 rows still give wide intervals.
- Criteo published the data after a non-uniform subsampling, so the conversion counts compare the policies with each other; they are not what a real campaign would earn.
- All targeting numbers are estimates on held-out rows (30% of the sample). No policy was run live.

## Run
1. Set up the environment and install dependencies:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the pipeline:
   ```bash
   make all
   ```
3. Results are saved in `reports/results.md` and `reports/qini.png`.

## Licence
The code is under the MIT licence. The Criteo data keep their own licence (CC BY-NC-SA, non-commercial).

Built with AI coding agents (Jules, Claude Code) under my direction.
"""

    results_section = f"{results_content}\n{limits_run}"

    if "## Results" in readme_content:
        # Replace existing results section
        # Basically append from ## Results to end.
        readme_content = re.sub(r"## Results\n.*", f"## Results\n{results_section}", readme_content, flags=re.DOTALL)
    else:
        # Append to the end if missing
        readme_content += f"\n## Results\n{results_section}"

    with open("README.md", "w") as f:
        f.write(readme_content)

if __name__ == "__main__":
    update_readme()
