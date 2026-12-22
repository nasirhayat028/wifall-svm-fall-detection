# Nigraan recording experiment

Nasir Hayat · CS463 · Supplement to the original packet SVM study

## Classroom demonstration

Open **Nigraan.html** in Chrome and select **Present**. The single file works offline.

1. Play Forward fall 01. The line shows mean normalized CSI strength over a recording, sampled by packet order. The cue indicates when the participant was asked to move. The classifier uses the whole recording.
2. Choose Walking 01 to contrast the two classes. The figure illustrates the prediction. The radio measurements do not reconstruct a person's pose.
3. Select Forward fall 05 and Sitting down 03 to show the missed fall and the false alarm. Open Results to discuss the difference between a new repetition and a new participant.
4. Optionally import a 10-second S01 CSV. The browser calculates the features locally. Recognized clips use the appropriate held-out model. Other clips use the model fitted to all 20 examples. A signed decision score is not a probability.

## Experimental results

| Test | Balanced accuracy | Interpretation |
|---|---:|---|
| Original packet model with voting | 54.28% | Mean of ten WiFall participant scores |
| Recording SVM trained on WiFall | 78.52% | Same ten held-out participants |
| Recording SVM trained with S01 added | 77.22% | Same ten held-out participants |
| WiFall recording SVM transferred to S01 | 43.33% | S01 absent from training |
| S01 only, one repetition held out | 86.67% | One person in one room, five folds |

The WiFall recording model improved the average across people by 24.23 percentage points using unrounded values. Its pooled accuracy decreased from 79.53% to 72.63% (674/928). ID2 supplied 640 recordings. Reporting both metrics highlights the impact of unequal participant sizes. Adding S01 to training did not improve the average. Separate models are retained for the two formats.

S01 includes five examples each of falling forward, sitting down, walking and an empty room. The same repetition number for all four activities was held out together. Each fold trained on 16 recordings and tested four. The model detected four falls, missed one, correctly rejected 14 non-falls and produced one false alarm. Accuracy was 90% (18/20), recall and precision were 80%, and specificity was 93.33%. The sample is small and the session is shared. Neither this result nor the separate empty-room test demonstrates reliability with new people.

A continuous empty-room capture supplied 59 complete ten-second windows after removing the first three seconds, one malformed packet and the final partial interval. There were zero positive predictions. The windows share a room and recording. This test cannot measure fall recall.

## Implementation and evidence

The 104-value and 384-value packets are summarized separately. Adjacent numerical pairs are reduced to their Euclidean lengths and divided by the clip mean. This operation does not require verified I/Q ordering. A second representation normalizes each packet by its own mean. Each representation supplies 18 change statistics at lags of one packet, 5% and 25% of clip length, plus two channel dispersion statistics. Three level statistics give 43 features. Labels, file names and cue times are excluded from model inputs.

A weighted StandardScaler and RBF SVC with C = 3 and gamma set to scale are fitted within each training fold. Weights equalize participants and then classes within each participant. The comparison is exploratory because model selection used the available dataset. An independent cohort would be needed to validate the selected approach.

The original PDF and slides describe the packet model. This supplement and the website present the subsequent experiments. In outputs/recording_svm/predictions.json, wifiScore refers to the WiFall-only folds, score to the combined experiment and sessionScore to the S01 repetition folds. The two joblib files are full-data fits for their respective domains.
