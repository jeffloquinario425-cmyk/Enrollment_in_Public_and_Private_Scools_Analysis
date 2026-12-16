# Enrollment Insights & Prediction Website

## Files
- `app.py` — complete Streamlit website
- `enrollment_in_private_and_public.csv` — your supplied dataset
- `requirements.txt` — required Python packages

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies:
   `pip install -r requirements.txt`
4. Start the website:
   `streamlit run app.py`
5. Open the local URL shown in the terminal ([usually http://localhost:8501](https://github.com/jeffloquinario425-cmyk/Enrollment_in_Public_and_Private_Scools_Analysis/archive/refs/heads/main.zip)).

You can optionally upload another CSV from the sidebar. It must contain:
`Type_Code`, `Level_Code`, `Year_Code`, `Enrollment`.

The dashboard includes dataset filtering, summary metrics, a line chart, bar chart, pie chart, histogram, scatter plot, classification model comparison, confusion matrix, classification report, SVR metrics, and five-year predicted enrollment categories.

The provided dataset has numeric codes but no codebook, so the website keeps those codes rather than assigning unsupported labels. Forecast years follow the notebook's mapping: codes 10–14 correspond to 2024-2025 through 2028-2029.
