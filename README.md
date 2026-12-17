# 🎵 Turkish Music Emotion Classifier

**Programming for Data Science – Term Project: Build & Deploy a Classification App with Streamlit**

| | |
|---|---|
| **Name** | _Your name and surname_ |
| **Student number** | _Your student number_ |
| **App link** | _https://YOUR-APP-NAME.streamlit.app_ |
| **Repository** | _https://github.com/YOUR-USERNAME/pds-streamlit-STUDENTNUMBER_ |

## Project

Streaming platforms organise much of their music into mood-based playlists, but labelling millions of songs by hand
does not scale. Most music emotion recognition research is based on Western music. This project asks whether
the emotion of a **Turkish** song (*happy*, *relax*, *sad* or *angry*) can be predicted from acoustic features of
its audio.

The Streamlit app walks through the complete workflow in six tabs:

1. **Data Overview**: problem, relevance, source, preview, data types, `describe()`, class distribution
2. **Visualization**: histogram, box plot and scatter plot (selectable variables) with interpretations
3. **Pre-processing**: missing values, duplicate removal, correlation heatmap, scale check and z-score
   standardisation, outlier check (IQR), tempo discretization and a chi-squared test
4. **Feature Importance & Selection**: Random Forest importance and RFE on the training set, plus a cross-validated
   top-k feature selection experiment
5. **Model**: stratified 80/20 split, kNN vs. Random Forest comparison (5-fold CV on the training set), leakage-free
   Random Forest pipeline, test accuracy / error rate, confusion matrix
6. **Make a Prediction**: enter feature values (or load a random test-set song) and get the predicted emotion
   with class probabilities

## Dataset

- **Name:** Turkish Music Emotion
- **Creator:** Mehmet Bilal Er (Harran University)
- **Source:** UCI Machine Learning Repository – https://archive.ics.uci.edu/dataset/862/turkish+music+emotion
- **DOI:** https://doi.org/10.24432/C5JG93
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **File in this repo:** `data/turkish_music_emotion.csv` (the original file `Acoustic Features.csv`, renamed)

**One row = one song.** Verbal and instrumental pieces from different genres of Turkish music were selected
(100 per emotion), and a 30-second excerpt of each was analysed with the MIR Toolbox.

- **Target:** `Class` with 4 classes: happy, relax, sad, angry (100 each in the original file)
- **Predictors:** 50 continuous acoustic features: RMS energy, low energy, fluctuation, tempo, 13 MFCCs,
  roughness, zero-crossing rate, attack time, roll-off, event density, pulse clarity, brightness, spectral
  centroid / spread / skewness / kurtosis / flatness / entropy, 12 chromagram bins and 6 harmonic change detection
  function (HCDF) statistics
- **Size:** 400 rows × 51 columns, no missing values. 12 exact duplicate rows are removed in the app → 388 songs.

## Results (test set, 78 songs)

| Model | Test accuracy | Test error rate | 5-fold CV accuracy (training set) |
|---|---|---|---|
| Random Forest (500 trees, all 50 features) | 87.2 % | 12.8 % | 77.1 % |

The test set is small (one song = 1.3 percentage points), so the cross-validated accuracy is reported as well.

## How to run locally

```bash
git clone https://github.com/YOUR-USERNAME/pds-streamlit-STUDENTNUMBER.git
cd pds-streamlit-STUDENTNUMBER
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The first start takes about 30 seconds because the models are trained
and cross-validated; after that the results are cached.

## Repository structure

```
app.py                          Streamlit application
requirements.txt                Python packages
data/turkish_music_emotion.csv  Dataset (UCI, CC BY 4.0)
README.md                       This file
```

## References

**Dataset and domain**
- Er, M. (2019). *Turkish Music Emotion* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5JG93
- Er, M. B., & Aydilek, I. B. (2019). Music emotion recognition by using chroma spectrogram and deep visual features.
  *International Journal of Computational Intelligence Systems, 12*(2), 1622–1634.
- Lartillot, O., & Toiviainen, P. (2007). A Matlab toolbox for musical feature extraction from audio.
  *Proceedings of the 10th International Conference on Digital Audio Effects (DAFx-07)*.
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology, 39*(6),
  1161–1178. (valence–arousal model used to interpret the box plot)

**Software and documentation**
- Streamlit documentation: https://docs.streamlit.io (`st.tabs`, `st.sidebar`, `st.columns`, `st.form`,
  `st.session_state`, caching)
- scikit-learn documentation: https://scikit-learn.org/stable/
  - Pipelines: https://scikit-learn.org/stable/modules/compose.html
  - `RandomForestClassifier`, `KNeighborsClassifier`, `StandardScaler`, `GridSearchCV`, `cross_val_score`
  - `RFE`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFE.html
  - `SelectFromModel`: https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectFromModel.html
- pandas (https://pandas.pydata.org), NumPy, Matplotlib, seaborn (https://seaborn.pydata.org),
  SciPy (`chi2_contingency`, `spearmanr`)
- Course material: *Programming for Data Science – Term Project instructions* (leakage-free pipeline example)

## AI Use Statement

> ✏️ **Edit this section so that it describes exactly what you did.** The course requires an honest statement,
> and you must understand every part of the code you submit.

I used **Claude (Anthropic)** as an assistant in this project:

- **Which parts:** choosing the dataset, writing the first version of `app.py` (data loading, charts,
  pre-processing analyses, feature importance, model pipeline, prediction form), drafting the explanatory texts
  in the app, and drafting this README.
- **How I checked the output:** I read and ran the code locally (`streamlit run app.py`) and went through every tab.
  I checked that every data-dependent step (feature ranking, RFE, k-selection, kNN scaling, model fitting) is fitted
  on the training set only and that the test set is used only for the final evaluation. I compared the explanations
  next to the charts with the charts themselves, and I verified the dataset information on the UCI page.
  _[Add anything you changed or verified yourself.]_
- The reported accuracy and error rate are the values the code actually produces; nothing was tuned on the test set.
