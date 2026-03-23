# Project Data
To download large files, please use the Zenodo [link](https://doi.org/10.5281/zenodo.19003761).

## To obtain data using Python
First, ensure you are in the correct directory of `papers-code-global-topology-hexagonal-framework`.
Activate the current environment using your manager of choice (we use `uv`).
Then, install the package [`zenodo-get`](https://github.com/dvolgyes/zenodo_get) using the command in your terminal:
```bash
uv pip install zenodo-get
```

Then, the simplest way to download the data is through the command line to ensure all files are downloaded in the current directory.
```bash
zenodo_get 19003761 -o ./data
```

Or, if you would like to use a script to download the data, you can run the following commands:

```python
from zenodo_get import download
download("10.5281/zenodo.19003761", output_dir="./data")
```

For any confusion or errors, we refer you to the [`zenodo-get`](https://github.com/dvolgyes/zenodo_get) package documentation.

## After download
Once the data is downloaded, run the following command over the data directory to unzip any zipped files and remove the .zip files:
```bash
unzip -o ./data/*.zip -d ./data/ && rm ./data/*.zip
```
