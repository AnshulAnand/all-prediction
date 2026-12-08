# Figure index

Existing experimental PNG files are copied byte-for-byte at their original resolution (typically 160 or 200 dpi); source pixels are not enlarged to simulate higher fidelity. Newly derived charts and methodology diagrams are exported at 300 dpi. SVG diagrams are vector files. Captions distinguish observed performance from clinical claims.

## 1. `dataset_class_distribution.png`

**Suggested title:** Original dataset source-class distribution

**Caption:** Counts are 504 Benign, 985 Early, 963 Pre and 804 Pro. All malignant source categories map to ALL.

**Demonstrates:** Counts are 504 Benign, 985 Early, 963 Pre and 804 Pro. All malignant source categories map to ALL.

**Key observations:** ALL contributes 2,752 of 3,256 images; this imbalance motivates class-specific metrics.

**Recommended section:** Dataset

**Source:** `outputs/plots/class_distribution.png`

## 2. `dataset_samples.png`

**Suggested title:** Representative original microscopic images

**Caption:** One original image from each source folder is shown with its binary mapping.

**Demonstrates:** One original image from each source folder is shown with its binary mapping.

**Key observations:** Visible stain, background and cell-density variation motivates cautious generalization; these are examples, not localization annotations.

**Recommended section:** Dataset

**Source:** `outputs/plots/sample_images.png`

## 3. `efficientnet_accuracy.png`

**Suggested title:** EfficientNet-B0 recorded accuracy

**Caption:** Training and validation accuracy over the three completed head-training epochs.

**Demonstrates:** Training and validation accuracy over the three completed head-training epochs.

**Key observations:** Validation accuracy reaches 98.3607%; the selected checkpoint is determined by loss, not this accuracy.

**Recommended section:** Training results

**Source:** `outputs/plots/training_accuracy.png`

## 4. `efficientnet_loss.png`

**Suggested title:** EfficientNet-B0 recorded cross-entropy loss

**Caption:** Training and validation cross-entropy decrease over three epochs.

**Demonstrates:** Training and validation cross-entropy decrease over three epochs.

**Key observations:** The minimum recorded validation loss is 0.082006 at epoch 3; later epochs were not tested.

**Recommended section:** Training results

**Source:** `outputs/plots/training_loss.png`

## 5. `efficientnet_confusion_matrix.png`

**Suggested title:** EfficientNet-B0 held-out confusion matrix

**Caption:** Actual rows and predicted columns follow Benign, ALL ordering: [[69,6],[1,413]].

**Demonstrates:** Actual rows and predicted columns follow Benign, ALL ordering: [[69,6],[1,413]].

**Key observations:** One of 414 ALL images is missed, and six of 75 Benign images are flagged.

**Recommended section:** Evaluation

**Source:** `outputs/plots/confusion_matrix.png`

## 6. `efficientnet_predictions.png`

**Suggested title:** EfficientNet-B0 selected held-out predictions

**Caption:** Selected real test predictions include errors first, with dataset labels and uncalibrated model confidence.

**Demonstrates:** Selected real test predictions include errors first, with dataset labels and uncalibrated model confidence.

**Key observations:** A wrong prediction can still carry a substantial score; confidence is not clinical certainty.

**Recommended section:** Error analysis

**Source:** `outputs/predictions/sample_predictions.png`

## 7. `cnn_accuracy.png`

**Suggested title:** Custom CNN recorded accuracy

**Caption:** Accuracy curves from the randomly initialized CNN on the same manifest.

**Demonstrates:** Accuracy curves from the randomly initialized CNN on the same manifest.

**Key observations:** The first two epochs are near majority-class accuracy; validation accuracy rises to 88.9344% at epoch 3. This is not evidence of convergence.

**Recommended section:** Baseline training

**Source:** `outputs/custom_cnn/plots/training_accuracy.png`

## 8. `cnn_loss.png`

**Suggested title:** Custom CNN recorded cross-entropy loss

**Caption:** Training and validation loss for three from-scratch CNN epochs.

**Demonstrates:** Training and validation loss for three from-scratch CNN epochs.

**Key observations:** Validation loss falls to 0.288134; the short initial run does not establish maximum achievable CNN performance.

**Recommended section:** Baseline training

**Source:** `outputs/custom_cnn/plots/training_loss.png`

## 9. `cnn_confusion_matrix.png`

**Suggested title:** Custom CNN held-out confusion matrix

**Caption:** Actual rows and predicted columns follow Benign, ALL: [[27,48],[1,413]].

**Demonstrates:** Actual rows and predicted columns follow Benign, ALL: [[27,48],[1,413]].

**Key observations:** ALL recall is high but 48 false positives yield only 36% specificity.

**Recommended section:** Comparative evaluation

**Source:** `outputs/custom_cnn/plots/confusion_matrix.png`

## 10. `cnn_predictions.png`

**Suggested title:** Custom CNN selected held-out predictions

**Caption:** Real test examples show CNN correct predictions and errors, without hiding the false negative.

**Demonstrates:** Real test examples show CNN correct predictions and errors, without hiding the false negative.

**Key observations:** Its false-negative image differs from EfficientNet’s false-negative image even though the counts agree.

**Recommended section:** Error analysis

**Source:** `outputs/custom_cnn/plots/sample_predictions.png`

## 11. `comparison_metrics.png`

**Suggested title:** Held-out classification performance comparison

**Caption:** Six metrics compare the two selected checkpoints on exactly the same 489 images.

**Demonstrates:** Six metrics compare the two selected checkpoints on exactly the same 489 images.

**Key observations:** Identical 99.7585% ALL recall coexists with 92% versus 36% specificity.

**Recommended section:** Comparative evaluation

**Source:** `outputs/comparison/metric_comparison.png`

## 12. `comparison_confusion_matrices.png`

**Suggested title:** Side-by-side held-out confusion matrices

**Caption:** Both models have 413 TP and one FN; Benign predictions differ strongly.

**Demonstrates:** Both models have 413 TP and one FN; Benign predictions differ strongly.

**Key observations:** EfficientNet has 42 fewer false positives. Matrices are descriptive image-level results.

**Recommended section:** Comparative evaluation

**Source:** `outputs/comparison/confusion_matrices.png`

## 13. `comparison_training_curves.png`

**Suggested title:** Recorded training and validation curves

**Caption:** Loss and accuracy compare both three-epoch runs with separate train/validation curves.

**Demonstrates:** Loss and accuracy compare both three-epoch runs with separate train/validation curves.

**Key observations:** The models begin from different initial knowledge; equal epochs do not equal equal optimization difficulty.

**Recommended section:** Training comparison

**Source:** `outputs/comparison/training_curves.png`

## 14. `gradcam_true_negative.png`

**Suggested title:** Correct Benign with Grad-CAM

**Caption:** Ground truth Benign; predicted and explained class Benign; model confidence 96.9881%. Original, heatmap and overlay share the original dimensions.

**Demonstrates:** Ground truth Benign; predicted and explained class Benign; model confidence 96.9881%. Original, heatmap and overlay share the original dimensions.

**Key observations:** The map is spatially coarse and does not delineate cells. Benign prediction score is 96.9881%.

**Recommended section:** Explainability and error analysis

**Source:** `outputs\gradcam\report_examples\report_examples_20261208T145927_t7prpo9u\true_negative\WBC-Benign-014_20261208T145928_lpk0g6jh\visualization.png`

## 15. `gradcam_true_positive.png`

**Suggested title:** Correct ALL with Grad-CAM

**Caption:** Ground truth ALL; predicted and explained class ALL; model confidence 99.9425%. Original, heatmap and overlay share the original dimensions.

**Demonstrates:** Ground truth ALL; predicted and explained class ALL; model confidence 99.9425%. Original, heatmap and overlay share the original dimensions.

**Key observations:** The ALL score is 99.9425%, but bright attribution at peripheral/background regions does not prove medically meaningful reasoning.

**Recommended section:** Explainability and error analysis

**Source:** `outputs\gradcam\report_examples\report_examples_20261208T145927_t7prpo9u\true_positive\WBC-Malignant-Early-009_20261208T145928_9kv05au5\visualization.png`

## 16. `gradcam_false_positive.png`

**Suggested title:** False positive with Grad-CAM

**Caption:** Ground truth Benign; predicted and explained class ALL; model confidence 58.4051%. Original, heatmap and overlay share the original dimensions.

**Demonstrates:** Ground truth Benign; predicted and explained class ALL; model confidence 58.4051%. Original, heatmap and overlay share the original dimensions.

**Key observations:** Benign is predicted ALL at 58.4051%. Attribution near a peripheral region is descriptive and does not diagnose the cause of the error.

**Recommended section:** Explainability and error analysis

**Source:** `outputs\gradcam\report_examples\report_examples_20261208T145927_t7prpo9u\false_positive\WBC-Benign-059_20261208T145928_nsnp4c63\visualization.png`

## 17. `gradcam_false_negative.png`

**Suggested title:** False negative with Grad-CAM

**Caption:** Ground truth ALL; predicted and explained class Benign; model confidence 58.6592%. Original, heatmap and overlay share the original dimensions.

**Demonstrates:** Ground truth ALL; predicted and explained class Benign; model confidence 58.6592%. Original, heatmap and overlay share the original dimensions.

**Key observations:** ALL (Pre source) is predicted Benign at 58.6592%; the explanation targets Benign, the model decision, not the ground truth.

**Recommended section:** Explainability and error analysis

**Source:** `outputs\gradcam\report_examples\report_examples_20261208T145927_t7prpo9u\false_negative\WBC-Malignant-Pre-153_20261208T145929_7mdmdvtm\visualization.png`

## 18. `gradcam_four_cases.png`

**Suggested title:** Four verified held-out Grad-CAM cases

**Caption:** Four actual test examples cover correct Benign, correct ALL, false positive and false negative decisions. Figures annotate ground truth, prediction, explained class and model confidence.

**Demonstrates:** Four actual test examples cover correct Benign, correct ALL, false positive and false negative decisions. Figures annotate ground truth, prediction, explained class and model confidence.

**Key observations:** All maps are attribution evidence; no localization ground truth or clinical validity is established.

**Recommended section:** Explainability and error analysis

**Source:** `outputs\gradcam\report_examples\report_examples_20261208T145927_t7prpo9u\report_examples.png`

## 19. `dataset_split_distribution.png`

**Suggested title:** Source-stratified image split

**Caption:** The unchanged seed-42 manifest assigns 2,279 training, 488 validation and 489 test images, preserving all four source categories.

**Demonstrates:** The unchanged seed-42 manifest assigns 2,279 training, 488 validation and 489 test images, preserving all four source categories.

**Key observations:** Stratification preserves source proportions but does not establish patient independence.

**Recommended section:** Dataset and split methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 20. `computational_efficiency.png`

**Suggested title:** Descriptive computational efficiency comparison

**Caption:** Total parameters, recorded train-plus-validation epoch seconds and checkpoint MiB compare the completed runs. Parameter and storage panels use logarithmic axes.

**Demonstrates:** Total parameters, recorded train-plus-validation epoch seconds and checkpoint MiB compare the completed runs. Parameter and storage panels use logarithmic axes.

**Key observations:** CNN is smaller and has lower recorded time, but CPU sessions and training regimes differ; this is not an inference speed benchmark.

**Recommended section:** Computational efficiency

**Source:** `Generated from verified numerical artifacts during final audit`

## 21. `architecture_01_end_to_end.png`

**Suggested title:** Complete project architecture

**Caption:** Implementation-derived workflow for complete project architecture; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for complete project architecture; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 22. `architecture_01_end_to_end.svg`

**Suggested title:** Complete project architecture

**Caption:** Implementation-derived workflow for complete project architecture; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for complete project architecture; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 23. `architecture_02_dataset.png`

**Suggested title:** Dataset and preprocessing

**Caption:** Implementation-derived workflow for dataset and preprocessing; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for dataset and preprocessing; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 24. `architecture_02_dataset.svg`

**Suggested title:** Dataset and preprocessing

**Caption:** Implementation-derived workflow for dataset and preprocessing; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for dataset and preprocessing; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 25. `architecture_03_efficientnet.png`

**Suggested title:** EfficientNet-B0 transfer learning

**Caption:** Implementation-derived workflow for efficientnet-b0 transfer learning; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for efficientnet-b0 transfer learning; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 26. `architecture_03_efficientnet.svg`

**Suggested title:** EfficientNet-B0 transfer learning

**Caption:** Implementation-derived workflow for efficientnet-b0 transfer learning; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for efficientnet-b0 transfer learning; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 27. `architecture_04_cnn.png`

**Suggested title:** Custom CNN verified tensor dimensions

**Caption:** Implementation-derived workflow for custom cnn verified tensor dimensions; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for custom cnn verified tensor dimensions; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 28. `architecture_04_cnn.svg`

**Suggested title:** Custom CNN verified tensor dimensions

**Caption:** Implementation-derived workflow for custom cnn verified tensor dimensions; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for custom cnn verified tensor dimensions; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 29. `architecture_05_training.png`

**Suggested title:** Training and validation workflow

**Caption:** Implementation-derived workflow for training and validation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for training and validation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 30. `architecture_05_training.svg`

**Suggested title:** Training and validation workflow

**Caption:** Implementation-derived workflow for training and validation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for training and validation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 31. `architecture_06_evaluation.png`

**Suggested title:** Held-out evaluation workflow

**Caption:** Implementation-derived workflow for held-out evaluation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for held-out evaluation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 32. `architecture_06_evaluation.svg`

**Suggested title:** Held-out evaluation workflow

**Caption:** Implementation-derived workflow for held-out evaluation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for held-out evaluation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 33. `architecture_07_gradcam.png`

**Suggested title:** Native PyTorch Grad-CAM computation

**Caption:** Implementation-derived workflow for native pytorch grad-cam computation; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for native pytorch grad-cam computation; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 34. `architecture_07_gradcam.svg`

**Suggested title:** Native PyTorch Grad-CAM computation

**Caption:** Implementation-derived workflow for native pytorch grad-cam computation; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for native pytorch grad-cam computation; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 35. `architecture_08_cli.png`

**Suggested title:** Unified CLI inference and explainability

**Caption:** Implementation-derived workflow for unified cli inference and explainability; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for unified cli inference and explainability; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 36. `architecture_08_cli.svg`

**Suggested title:** Unified CLI inference and explainability

**Caption:** Implementation-derived workflow for unified cli inference and explainability; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for unified cli inference and explainability; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 37. `architecture_09_comparison.png`

**Suggested title:** Comparative model evaluation

**Caption:** Implementation-derived workflow for comparative model evaluation; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for comparative model evaluation; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`

## 38. `architecture_09_comparison.svg`

**Suggested title:** Comparative model evaluation

**Caption:** Implementation-derived workflow for comparative model evaluation; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Implementation-derived workflow for comparative model evaluation; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Architecture and methodology

**Source:** `Generated from verified numerical artifacts during final audit`
