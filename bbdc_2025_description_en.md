# Bremen Big Data Challenge 2026

## Task Description

The Bremen Big Data Challenge (BBDC) 2026 focuses on the detection of age-related diseases based on multiple physiological signals recorded in everyday situations. In addition to disease detection, participants in the Professional Track are also required to estimate the severity levels of the detected diseases. The physiological data were recorded while study participants performed everyday tasks in a virtual reality environment simulating various diseases.

Participants in the competition receive data from “healthy” individuals as well as data from six different diseases with varying severity levels. Disease severity ranges from 0 (no disease) to 4 (severe disease). The dataset includes electrodermal activity (EDA), electroencephalography (EEG), and electrocardiogram (ECG) data. EDA data captures changes in skin conductance, EEG data measures brain activity, and ECG data records the electrical activity of the heart. Together, these signals provide insights into diverse physiological states of the human body. The task of BBDC 2026 is to identify these states.

Participants of BBDC 2026 are required to read and comply with the data license agreement (see `Data_Licence_Agreement.txt`).

The dataset is divided into a training set (`train`) and a test set (`test`).

---

## Training

The training directory contains seven subdirectories. Six of them correspond to the different diseases, and the seventh contains data from “healthy” individuals. Each subdirectory includes two files:

1. `data.csv`  
2. `labels.csv`

Thus, one pair of files is provided for each class to be predicted. In addition, we provide example code that combines the data from all classes into a single table (see `combine_files.py`).

The structure of the individual files is described below.



1. `data.csv`: This file contains all raw EEG, ECG, and EDA training data for the respective class. All signals are sampled at a frequency of 250 Hz and segmented into 10-second windows. Each segment has a unique identification number.

| Column | Description |
|-------|-------------|
| ID | Unique segment ID |
| EEG_CZ, EEG_FP2, EEG_F3, EEG_FZ, EEG_F4, EEG_T7, EEG_C3, EEG_FP1, EEG_C4, EEG_T8, EEG_P3, EEG_PZ, EEG_P4, EEG_PO7, EEG_PO8, EEG_OZ | The 16 EEG channels. Naming and positioning follows the international 10–20 system. |
| ECG | ECG data |
| EDA | EDA data |


2. `labels.csv`: This file specifies the disease type and severity level for each segment. These values serve as the target variables for the prediction task.

| Column | Description |
|-------|-------------|
| ID | Unique segment ID |
| impairment_type | An integer in the interval [0, 6], where 0 represents the “healthy” class and 1–6 represent the disease types |
| impairment_stage | An integer in the interval [0, 4], where 0 represents the “healthy” class and 1–4 represent disease severity levels |

---

## Test

The test directory contains two files:

3. `data.csv`  
4. `professional_skeleton.csv`

The details of these files are described below.

3. `data.csv`: This file contains the raw EEG, ECG, and EDA test data for all classes combined into a single table. All signals are sampled at a frequency of 250 Hz and segmented into 10-second windows. Each segment has a unique identification number. The fields correspond to those described in (1).

4. `professional_skeleton.csv`: This file must be filled with the predicted disease types and severity levels. The fields correspond to those described in (2). The number of rows and the order of the `ID`s must not be changed.

---

## Submission

Once the file `professional_skeleton.csv` has been filled, it can be uploaded to the BBDC 2026 submission portal (https://bbdc.csl.uni-bremen.de/submission/). The score will be calculated automatically and displayed, and the leaderboard will be updated accordingly.

---

## Evaluation

The final score is calculated as a combination of the macro F1-score for disease classification and a balanced variant of the Mean Absolute Error for severity estimation. Accordingly, predicting a severity level of 3 is better than predicting 2 when the ground truth is 4. The final score is scaled such that the minimum score is 0.0 (0%) and the maximum score is 1.0 (100%), with higher scores indicating better performance.

In addition, the scores for the two individual components are displayed separately on the website. Here as well, the minimum score is 0.0 (0%) and the maximum score is 1.0 (100%). For the Severity balanced MAE this normalization results from subtracting the MAE value to 4.0.

