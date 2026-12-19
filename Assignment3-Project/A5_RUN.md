# Assignment 5 – run and recording checklist

## Before you start (Windows PowerShell in VS Code)

Open the course repository's Assignment3-Project folder. Keep the original PLUTO 24v2 CSV or ZIP in data/raw. Do not commit the raw or generated data.

If you have a fresh clone of the repo, run these commands in its root first:

```powershell
git fetch origin
git switch assignment-5
cd Assignment3-Project
```

If you already have an active A3/A4 virtual environment, keep it instead of creating a new one; the saved model was produced with scikit-learn 1.10.0. To set up a separate environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-serving.txt
```

Check the saved model's required scikit-learn version:

```powershell
.\.venv\Scripts\python.exe -c "import sklearn; print(sklearn.__version__)"
```

## 1. Import the dataset and show a bad record

If your raw file is the original ZIP (as in A4):

```powershell
.\.venv\Scripts\python.exe import_pluto.py --source data/raw/nyc_pluto_24v2_csv.zip --demo-bad
```

If you downloaded the extracted CSV instead:

```powershell
.\.venv\Scripts\python.exe import_pluto.py --source data/raw/pluto_24v2.csv --demo-bad
```

```powershell
Import-Csv data/serving/rejects.csv | Where-Object source_row -eq 'DEMO_BAD' | Format-List
```

The bad record has ZIP ABC and is rejected. The raw file is not edited. Rerun the same import command if you want to show that the row count does not increase.

## 2. Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests require the real clean CSV from the import. The data-contract test uses an isolated tiny fixture rather than changing the real CSV.

## 3. Run the Docker container

Start Docker Desktop and wait until Docker is running. In Assignment3-Project:

```powershell
docker build -t queens-a5 .
docker run --rm -p 8000:8000 --mount "type=bind,source=$($PWD.Path)\data\serving,target=/app/data/serving,readonly" queens-a5
```

Open http://localhost:8000/docs and expand POST /predict. Click Try it out, enter the following JSON and click Execute.

Good request:

```json
{"address":"115-02 222 St, Queens, NY 11411","sale_date":"2025-01-02"}
```

Expected HTTP 200:

```json
{"probability":0.59647,"class":1,"model_version":"1.0","pluto_version":"24v2","bbl":"4112850036"}
```

Address not found, HTTP 404:

```json
{"address":"999999 NEVER EXISTS STREET","sale_date":"2025-01-02"}
```

Ambiguous address, HTTP 409:

```json
{"address":"36-25 166 Street","sale_date":"2025-01-02"}
```

Invalid date, HTTP 422:

```json
{"address":"115-02 222 St, Queens, NY 11411","sale_date":"2025-02-30"}
```

Stop the container with Ctrl+C.

## 4. Record your demonstration (maximum eight minutes)

Use your own words. The points below are cues, not a script.

- 0:00–0:45: Explain the model's purpose and why probability and class are useful.
- 0:45–2:00: Run the import, show count and DEMO_BAD in rejects.csv; explain why the CSV is replaced.
- 2:00–3:00: Show address_lookup.py, serving.py and the unchanged A4 features.py. Explain feature parity and the saved pipeline.
- 3:00–5:00: Start the Docker container (build the image before recording), open /docs and call the good request and at least one problem request; preferably show all three errors.
- 5:00–6:30: Run tests; point out feature parity and data contract.
- 6:30–7:30: Explain the storage and Docker decisions, limitations, and what a new PLUTO release would require.

Make sure your face, voice and screen are included. Submit the recording separately.

## 5. Submission

- Review A5.md and make sure the design decisions are yours and you can explain them.
- Submit the public course repo link to the branch containing A5, or merge the reviewed assignment-5 branch into main and use the main repo link.
- Do not upload the raw 368 MB data file or generated CSVs into Git.
