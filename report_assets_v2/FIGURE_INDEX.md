# Figure index

Every entry identifies measured evidence or an implemented workflow. Original binary figures are retained with historical scope.

## 1. `dataset_class_distribution.png`

**Suggested title:** Original dataset source-class distribution

**Caption:** Historical binary mini-project evidence. Counts are 504 Benign, 985 Early, 963 Pre and 804 Pro. All malignant source categories map to ALL.

**Demonstrates:** Historical binary mini-project evidence. Counts are 504 Benign, 985 Early, 963 Pre and 804 Pro. All malignant source categories map to ALL.

**Key observations:** ALL contributes 2,752 of 3,256 images; this imbalance motivates class-specific metrics.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\dataset_class_distribution.png`

## 2. `dataset_samples.png`

**Suggested title:** Representative original microscopic images

**Caption:** Historical binary mini-project evidence. One original image from each source folder is shown with its binary mapping.

**Demonstrates:** Historical binary mini-project evidence. One original image from each source folder is shown with its binary mapping.

**Key observations:** Visible stain, background and cell-density variation motivates cautious generalization; these are examples, not localization annotations.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\dataset_samples.png`

## 3. `efficientnet_accuracy.png`

**Suggested title:** EfficientNet-B0 recorded accuracy

**Caption:** Historical binary mini-project evidence. Training and validation accuracy over the three completed head-training epochs.

**Demonstrates:** Historical binary mini-project evidence. Training and validation accuracy over the three completed head-training epochs.

**Key observations:** Validation accuracy reaches 98.3607%; the selected checkpoint is determined by loss, not this accuracy.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\efficientnet_accuracy.png`

## 4. `efficientnet_loss.png`

**Suggested title:** EfficientNet-B0 recorded cross-entropy loss

**Caption:** Historical binary mini-project evidence. Training and validation cross-entropy decrease over three epochs.

**Demonstrates:** Historical binary mini-project evidence. Training and validation cross-entropy decrease over three epochs.

**Key observations:** The minimum recorded validation loss is 0.082006 at epoch 3; later epochs were not tested.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\efficientnet_loss.png`

## 5. `efficientnet_confusion_matrix.png`

**Suggested title:** EfficientNet-B0 held-out confusion matrix

**Caption:** Historical binary mini-project evidence. Actual rows and predicted columns follow Benign, ALL ordering: [[69,6],[1,413]].

**Demonstrates:** Historical binary mini-project evidence. Actual rows and predicted columns follow Benign, ALL ordering: [[69,6],[1,413]].

**Key observations:** One of 414 ALL images is missed, and six of 75 Benign images are flagged.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\efficientnet_confusion_matrix.png`

## 6. `efficientnet_predictions.png`

**Suggested title:** EfficientNet-B0 selected held-out predictions

**Caption:** Historical binary mini-project evidence. Selected real test predictions include errors first, with dataset labels and uncalibrated model confidence.

**Demonstrates:** Historical binary mini-project evidence. Selected real test predictions include errors first, with dataset labels and uncalibrated model confidence.

**Key observations:** A wrong prediction can still carry a substantial score; confidence is not clinical certainty.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\efficientnet_predictions.png`

## 7. `cnn_accuracy.png`

**Suggested title:** Custom CNN recorded accuracy

**Caption:** Historical binary mini-project evidence. Accuracy curves from the randomly initialized CNN on the same manifest.

**Demonstrates:** Historical binary mini-project evidence. Accuracy curves from the randomly initialized CNN on the same manifest.

**Key observations:** The first two epochs are near majority-class accuracy; validation accuracy rises to 88.9344% at epoch 3. This is not evidence of convergence.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\cnn_accuracy.png`

## 8. `cnn_loss.png`

**Suggested title:** Custom CNN recorded cross-entropy loss

**Caption:** Historical binary mini-project evidence. Training and validation loss for three from-scratch CNN epochs.

**Demonstrates:** Historical binary mini-project evidence. Training and validation loss for three from-scratch CNN epochs.

**Key observations:** Validation loss falls to 0.288134; the short initial run does not establish maximum achievable CNN performance.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\cnn_loss.png`

## 9. `cnn_confusion_matrix.png`

**Suggested title:** Custom CNN held-out confusion matrix

**Caption:** Historical binary mini-project evidence. Actual rows and predicted columns follow Benign, ALL: [[27,48],[1,413]].

**Demonstrates:** Historical binary mini-project evidence. Actual rows and predicted columns follow Benign, ALL: [[27,48],[1,413]].

**Key observations:** ALL recall is high but 48 false positives yield only 36% specificity.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\cnn_confusion_matrix.png`

## 10. `cnn_predictions.png`

**Suggested title:** Custom CNN selected held-out predictions

**Caption:** Historical binary mini-project evidence. Real test examples show CNN correct predictions and errors, without hiding the false negative.

**Demonstrates:** Historical binary mini-project evidence. Real test examples show CNN correct predictions and errors, without hiding the false negative.

**Key observations:** Its false-negative image differs from EfficientNet’s false-negative image even though the counts agree.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\cnn_predictions.png`

## 11. `comparison_metrics.png`

**Suggested title:** Held-out classification performance comparison

**Caption:** Historical binary mini-project evidence. Six metrics compare the two selected checkpoints on exactly the same 489 images.

**Demonstrates:** Historical binary mini-project evidence. Six metrics compare the two selected checkpoints on exactly the same 489 images.

**Key observations:** Identical 99.7585% ALL recall coexists with 92% versus 36% specificity.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\comparison_metrics.png`

## 12. `comparison_confusion_matrices.png`

**Suggested title:** Side-by-side held-out confusion matrices

**Caption:** Historical binary mini-project evidence. Both models have 413 TP and one FN; Benign predictions differ strongly.

**Demonstrates:** Historical binary mini-project evidence. Both models have 413 TP and one FN; Benign predictions differ strongly.

**Key observations:** EfficientNet has 42 fewer false positives. Matrices are descriptive image-level results.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\comparison_confusion_matrices.png`

## 13. `comparison_training_curves.png`

**Suggested title:** Recorded training and validation curves

**Caption:** Historical binary mini-project evidence. Loss and accuracy compare both three-epoch runs with separate train/validation curves.

**Demonstrates:** Historical binary mini-project evidence. Loss and accuracy compare both three-epoch runs with separate train/validation curves.

**Key observations:** The models begin from different initial knowledge; equal epochs do not equal equal optimization difficulty.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\comparison_training_curves.png`

## 14. `gradcam_true_negative.png`

**Suggested title:** Correct Benign with Grad-CAM

**Caption:** Historical binary mini-project evidence. Ground truth Benign; predicted and explained class Benign; model confidence 96.9881%. Original, heatmap and overlay share the original dimensions.

**Demonstrates:** Historical binary mini-project evidence. Ground truth Benign; predicted and explained class Benign; model confidence 96.9881%. Original, heatmap and overlay share the original dimensions.

**Key observations:** The map is spatially coarse and does not delineate cells. Benign prediction score is 96.9881%.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\gradcam_true_negative.png`

## 15. `gradcam_true_positive.png`

**Suggested title:** Correct ALL with Grad-CAM

**Caption:** Historical binary mini-project evidence. Ground truth ALL; predicted and explained class ALL; model confidence 99.9425%. Original, heatmap and overlay share the original dimensions.

**Demonstrates:** Historical binary mini-project evidence. Ground truth ALL; predicted and explained class ALL; model confidence 99.9425%. Original, heatmap and overlay share the original dimensions.

**Key observations:** The ALL score is 99.9425%, but bright attribution at peripheral/background regions does not prove medically meaningful reasoning.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\gradcam_true_positive.png`

## 16. `gradcam_false_positive.png`

**Suggested title:** False positive with Grad-CAM

**Caption:** Historical binary mini-project evidence. Ground truth Benign; predicted and explained class ALL; model confidence 58.4051%. Original, heatmap and overlay share the original dimensions.

**Demonstrates:** Historical binary mini-project evidence. Ground truth Benign; predicted and explained class ALL; model confidence 58.4051%. Original, heatmap and overlay share the original dimensions.

**Key observations:** Benign is predicted ALL at 58.4051%. Attribution near a peripheral region is descriptive and does not diagnose the cause of the error.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\gradcam_false_positive.png`

## 17. `gradcam_false_negative.png`

**Suggested title:** False negative with Grad-CAM

**Caption:** Historical binary mini-project evidence. Ground truth ALL; predicted and explained class Benign; model confidence 58.6592%. Original, heatmap and overlay share the original dimensions.

**Demonstrates:** Historical binary mini-project evidence. Ground truth ALL; predicted and explained class Benign; model confidence 58.6592%. Original, heatmap and overlay share the original dimensions.

**Key observations:** ALL (Pre source) is predicted Benign at 58.6592%; the explanation targets Benign, the model decision, not the ground truth.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\gradcam_false_negative.png`

## 18. `gradcam_four_cases.png`

**Suggested title:** Four verified held-out Grad-CAM cases

**Caption:** Historical binary mini-project evidence. Four actual test examples cover correct Benign, correct ALL, false positive and false negative decisions. Figures annotate ground truth, prediction, explained class and model confidence.

**Demonstrates:** Historical binary mini-project evidence. Four actual test examples cover correct Benign, correct ALL, false positive and false negative decisions. Figures annotate ground truth, prediction, explained class and model confidence.

**Key observations:** All maps are attribution evidence; no localization ground truth or clinical validity is established.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\gradcam_four_cases.png`

## 19. `dataset_split_distribution.png`

**Suggested title:** Source-stratified image split

**Caption:** Historical binary mini-project evidence. The unchanged seed-42 manifest assigns 2,279 training, 488 validation and 489 test images, preserving all four source categories.

**Demonstrates:** Historical binary mini-project evidence. The unchanged seed-42 manifest assigns 2,279 training, 488 validation and 489 test images, preserving all four source categories.

**Key observations:** Stratification preserves source proportions but does not establish patient independence.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\dataset_split_distribution.png`

## 20. `computational_efficiency.png`

**Suggested title:** Descriptive computational efficiency comparison

**Caption:** Historical binary mini-project evidence. Total parameters, recorded train-plus-validation epoch seconds and checkpoint MiB compare the completed runs. Parameter and storage panels use logarithmic axes.

**Demonstrates:** Historical binary mini-project evidence. Total parameters, recorded train-plus-validation epoch seconds and checkpoint MiB compare the completed runs. Parameter and storage panels use logarithmic axes.

**Key observations:** CNN is smaller and has lower recorded time, but CPU sessions and training regimes differ; this is not an inference speed benchmark.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\computational_efficiency.png`

## 21. `architecture_01_end_to_end.png`

**Suggested title:** Historical v1: Complete project architecture

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for complete project architecture; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for complete project architecture; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_01_end_to_end.png`

## 22. `architecture_01_end_to_end.svg`

**Suggested title:** Historical v1: Complete project architecture

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for complete project architecture; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for complete project architecture; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_01_end_to_end.svg`

## 23. `architecture_02_dataset.png`

**Suggested title:** Historical v1: Dataset and preprocessing

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for dataset and preprocessing; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for dataset and preprocessing; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_02_dataset.png`

## 24. `architecture_02_dataset.svg`

**Suggested title:** Historical v1: Dataset and preprocessing

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for dataset and preprocessing; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for dataset and preprocessing; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_02_dataset.svg`

## 25. `architecture_03_efficientnet.png`

**Suggested title:** Historical v1: EfficientNet-B0 transfer learning

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for efficientnet-b0 transfer learning; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for efficientnet-b0 transfer learning; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_03_efficientnet.png`

## 26. `architecture_03_efficientnet.svg`

**Suggested title:** Historical v1: EfficientNet-B0 transfer learning

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for efficientnet-b0 transfer learning; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for efficientnet-b0 transfer learning; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_03_efficientnet.svg`

## 27. `architecture_04_cnn.png`

**Suggested title:** Historical v1: Custom CNN verified tensor dimensions

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for custom cnn verified tensor dimensions; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for custom cnn verified tensor dimensions; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_04_cnn.png`

## 28. `architecture_04_cnn.svg`

**Suggested title:** Historical v1: Custom CNN verified tensor dimensions

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for custom cnn verified tensor dimensions; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for custom cnn verified tensor dimensions; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_04_cnn.svg`

## 29. `architecture_05_training.png`

**Suggested title:** Historical v1: Training and validation workflow

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for training and validation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for training and validation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_05_training.png`

## 30. `architecture_05_training.svg`

**Suggested title:** Historical v1: Training and validation workflow

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for training and validation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for training and validation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_05_training.svg`

## 31. `architecture_06_evaluation.png`

**Suggested title:** Historical v1: Held-out evaluation workflow

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for held-out evaluation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for held-out evaluation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_06_evaluation.png`

## 32. `architecture_06_evaluation.svg`

**Suggested title:** Historical v1: Held-out evaluation workflow

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for held-out evaluation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for held-out evaluation workflow; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_06_evaluation.svg`

## 33. `architecture_07_gradcam.png`

**Suggested title:** Historical v1: Native PyTorch Grad-CAM computation

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for native pytorch grad-cam computation; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for native pytorch grad-cam computation; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_07_gradcam.png`

## 34. `architecture_07_gradcam.svg`

**Suggested title:** Historical v1: Native PyTorch Grad-CAM computation

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for native pytorch grad-cam computation; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for native pytorch grad-cam computation; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_07_gradcam.svg`

## 35. `architecture_08_cli.png`

**Suggested title:** Historical v1: Unified CLI inference and explainability

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for unified cli inference and explainability; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for unified cli inference and explainability; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_08_cli.png`

## 36. `architecture_08_cli.svg`

**Suggested title:** Historical v1: Unified CLI inference and explainability

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for unified cli inference and explainability; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for unified cli inference and explainability; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_08_cli.svg`

## 37. `architecture_09_comparison.png`

**Suggested title:** Historical v1: Comparative model evaluation

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for comparative model evaluation; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for comparative model evaluation; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_09_comparison.png`

## 38. `architecture_09_comparison.svg`

**Suggested title:** Historical v1: Comparative model evaluation

**Caption:** Historical binary mini-project evidence. Implementation-derived workflow for comparative model evaluation; boxes and arrows follow the repository functions and verified tensor shapes.

**Demonstrates:** Historical binary mini-project evidence. Implementation-derived workflow for comparative model evaluation; boxes and arrows follow the repository functions and verified tensor shapes.

**Key observations:** The graph has no unimplemented processing stage. Test data do not select checkpoints, and explanations do not train the model.

**Recommended section:** Original binary experiments

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\report_assets\figures\architecture_09_comparison.svg`

## 39. `subtype_confusion_matrix.png`

**Suggested title:** Subtype: Held-out confusion matrix

**Caption:** Rows are ground truth and columns predictions where applicable; ordered classes: Early, Pre, Pro. Evaluation uses 414 images.

**Demonstrates:** Rows are ground truth and columns predictions where applicable; ordered classes: Early, Pre, Pro. Evaluation uses 414 images.

**Key observations:** Accuracy 99.2754%; balanced accuracy 99.3197%; macro F1 99.3174%. Images are selected from actual prediction records, including available errors.

**Recommended section:** Subtype evaluation

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\subtype\experiment_20261210\evaluations\subtype_20261210T110049_2afecd97\plots\confusion_matrix.png`

## 40. `subtype_per_class_metrics.png`

**Suggested title:** Subtype: Per-class precision, recall and F1

**Caption:** Rows are ground truth and columns predictions where applicable; ordered classes: Early, Pre, Pro. Evaluation uses 414 images.

**Demonstrates:** Rows are ground truth and columns predictions where applicable; ordered classes: Early, Pre, Pro. Evaluation uses 414 images.

**Key observations:** Accuracy 99.2754%; balanced accuracy 99.3197%; macro F1 99.3174%. Images are selected from actual prediction records, including available errors.

**Recommended section:** Subtype evaluation

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\subtype\experiment_20261210\evaluations\subtype_20261210T110049_2afecd97\plots\per_class_metrics.png`

## 41. `subtype_sample_predictions.png`

**Suggested title:** Subtype: Actual representative predictions

**Caption:** Rows are ground truth and columns predictions where applicable; ordered classes: Early, Pre, Pro. Evaluation uses 414 images.

**Demonstrates:** Rows are ground truth and columns predictions where applicable; ordered classes: Early, Pre, Pro. Evaluation uses 414 images.

**Key observations:** Accuracy 99.2754%; balanced accuracy 99.3197%; macro F1 99.3174%. Images are selected from actual prediction records, including available errors.

**Recommended section:** Subtype evaluation

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\subtype\experiment_20261210\evaluations\subtype_20261210T110049_2afecd97\plots\sample_predictions.png`

## 42. `hierarchical_confusion_matrix.png`

**Suggested title:** Hierarchical: Held-out confusion matrix

**Caption:** Rows are ground truth and columns predictions where applicable; ordered classes: Benign, Early, Pre, Pro. Evaluation uses 489 images.

**Demonstrates:** Rows are ground truth and columns predictions where applicable; ordered classes: Benign, Early, Pre, Pro. Evaluation uses 489 images.

**Key observations:** Accuracy 97.9550%; balanced accuracy 97.3173%; macro F1 97.6941%. Images are selected from actual prediction records, including available errors.

**Recommended section:** Hierarchical evaluation

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\plots\confusion_matrix.png`

## 43. `hierarchical_per_class_metrics.png`

**Suggested title:** Hierarchical: Per-class precision, recall and F1

**Caption:** Rows are ground truth and columns predictions where applicable; ordered classes: Benign, Early, Pre, Pro. Evaluation uses 489 images.

**Demonstrates:** Rows are ground truth and columns predictions where applicable; ordered classes: Benign, Early, Pre, Pro. Evaluation uses 489 images.

**Key observations:** Accuracy 97.9550%; balanced accuracy 97.3173%; macro F1 97.6941%. Images are selected from actual prediction records, including available errors.

**Recommended section:** Hierarchical evaluation

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\plots\per_class_metrics.png`

## 44. `hierarchical_sample_predictions.png`

**Suggested title:** Hierarchical: Actual representative predictions

**Caption:** Rows are ground truth and columns predictions where applicable; ordered classes: Benign, Early, Pre, Pro. Evaluation uses 489 images.

**Demonstrates:** Rows are ground truth and columns predictions where applicable; ordered classes: Benign, Early, Pre, Pro. Evaluation uses 489 images.

**Key observations:** Accuracy 97.9550%; balanced accuracy 97.3173%; macro F1 97.6941%. Images are selected from actual prediction records, including available errors.

**Recommended section:** Hierarchical evaluation

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\plots\sample_predictions.png`

## 45. `hierarchical_error_propagation.png`

**Suggested title:** Stage-wise hierarchical outcomes

**Caption:** Mutually exclusive outcomes separate Stage 1 routing errors, subtype errors after correct routing and correct final decisions.

**Demonstrates:** Mutually exclusive outcomes separate Stage 1 routing errors, subtype errors after correct routing and correct final decisions.

**Key observations:** {'stage1_false_positive': 6, 'stage1_false_negative': 1, 'stage2_subtype_error': 3, 'correct': 479}; Stage 2 invocation count 419

**Recommended section:** Error propagation

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\plots\error_propagation.png`

## 46. `subtype_head_initial_accuracy.png`

**Suggested title:** Subtype head_initial accuracy

**Caption:** Saved train/validation accuracy over 3 epochs in this phase. Selection uses validation loss.

**Demonstrates:** Saved train/validation accuracy over 3 epochs in this phase. Selection uses validation loss.

**Key observations:** Minimum phase validation loss: 0.13899778. This phase is part of a bounded single-seed protocol.

**Recommended section:** Training methodology

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\subtype\experiment_20261210\head_initial\plots\training_accuracy.png`

## 47. `subtype_head_initial_loss.png`

**Suggested title:** Subtype head_initial loss

**Caption:** Saved train/validation loss over 3 epochs in this phase. Selection uses validation loss.

**Demonstrates:** Saved train/validation loss over 3 epochs in this phase. Selection uses validation loss.

**Key observations:** Minimum phase validation loss: 0.13899778. This phase is part of a bounded single-seed protocol.

**Recommended section:** Training methodology

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\subtype\experiment_20261210\head_initial\plots\training_loss.png`

## 48. `subtype_head_continuation_accuracy.png`

**Suggested title:** Subtype head_continuation accuracy

**Caption:** Saved train/validation accuracy over 7 epochs in this phase. Selection uses validation loss.

**Demonstrates:** Saved train/validation accuracy over 7 epochs in this phase. Selection uses validation loss.

**Key observations:** Minimum phase validation loss: 0.05343805. This phase is part of a bounded single-seed protocol.

**Recommended section:** Training methodology

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\subtype\experiment_20261210\head_continuation\plots\training_accuracy.png`

## 49. `subtype_head_continuation_loss.png`

**Suggested title:** Subtype head_continuation loss

**Caption:** Saved train/validation loss over 7 epochs in this phase. Selection uses validation loss.

**Demonstrates:** Saved train/validation loss over 7 epochs in this phase. Selection uses validation loss.

**Key observations:** Minimum phase validation loss: 0.05343805. This phase is part of a bounded single-seed protocol.

**Recommended section:** Training methodology

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\subtype\experiment_20261210\head_continuation\plots\training_loss.png`

## 50. `subtype_fine_tune_accuracy.png`

**Suggested title:** Subtype fine_tune accuracy

**Caption:** Saved train/validation accuracy over 5 epochs in this phase. Selection uses validation loss.

**Demonstrates:** Saved train/validation accuracy over 5 epochs in this phase. Selection uses validation loss.

**Key observations:** Minimum phase validation loss: 0.03086247. This phase is part of a bounded single-seed protocol.

**Recommended section:** Training methodology

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\subtype\experiment_20261210\fine_tune\plots\training_accuracy.png`

## 51. `subtype_fine_tune_loss.png`

**Suggested title:** Subtype fine_tune loss

**Caption:** Saved train/validation loss over 5 epochs in this phase. Selection uses validation loss.

**Demonstrates:** Saved train/validation loss over 5 epochs in this phase. Selection uses validation loss.

**Key observations:** Minimum phase validation loss: 0.03086247. This phase is part of a bounded single-seed protocol.

**Recommended section:** Training methodology

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\subtype\experiment_20261210\fine_tune\plots\training_loss.png`

## 52. `hierarchical_gradcam_correct_benign.png`

**Suggested title:** Measured attribution: correct_benign

**Caption:** Ground truth Benign; final predicted category Benign. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Demonstrates:** Ground truth Benign; final predicted category Benign. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Key observations:** Binary Benign score 96.9881%. Subtype inference and attribution are skipped by the gate. The maps do not establish localization or medically meaningful reasoning.

**Recommended section:** Explainability and error analysis

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\report_examples\cases_20261210T110223_acbbed96\correct_benign\WBC-Benign-014_20261210T110224_e4a32b95\visualization.png`

## 53. `hierarchical_gradcam_correct_early.png`

**Suggested title:** Measured attribution: correct_early

**Caption:** Ground truth Early; final predicted category Early. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Demonstrates:** Ground truth Early; final predicted category Early. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Key observations:** Binary ALL score 99.9425%. Conditional subtype Early score 61.8266%. The maps do not establish localization or medically meaningful reasoning.

**Recommended section:** Explainability and error analysis

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\report_examples\cases_20261210T110223_acbbed96\correct_early\WBC-Malignant-Early-009_20261210T110224_e38eedc2\visualization.png`

## 54. `hierarchical_gradcam_correct_pre.png`

**Suggested title:** Measured attribution: correct_pre

**Caption:** Ground truth Pre; final predicted category Pre. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Demonstrates:** Ground truth Pre; final predicted category Pre. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Key observations:** Binary ALL score 98.6198%. Conditional subtype Pre score 93.3002%. The maps do not establish localization or medically meaningful reasoning.

**Recommended section:** Explainability and error analysis

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\report_examples\cases_20261210T110223_acbbed96\correct_pre\WBC-Malignant-Pre-003_20261210T110225_c2a75ac7\visualization.png`

## 55. `hierarchical_gradcam_correct_pro.png`

**Suggested title:** Measured attribution: correct_pro

**Caption:** Ground truth Pro; final predicted category Pro. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Demonstrates:** Ground truth Pro; final predicted category Pro. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Key observations:** Binary ALL score 97.6243%. Conditional subtype Pro score 92.6099%. The maps do not establish localization or medically meaningful reasoning.

**Recommended section:** Explainability and error analysis

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\report_examples\cases_20261210T110223_acbbed96\correct_pro\WBC-Malignant-Pro-008_20261210T110226_39331048\visualization.png`

## 56. `hierarchical_gradcam_stage1_false_positive.png`

**Suggested title:** Measured attribution: stage1_false_positive

**Caption:** Ground truth Benign; final predicted category Early. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Demonstrates:** Ground truth Benign; final predicted category Early. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Key observations:** Binary ALL score 58.4051%. Conditional subtype Early score 64.6184%. The maps do not establish localization or medically meaningful reasoning.

**Recommended section:** Explainability and error analysis

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\report_examples\cases_20261210T110223_acbbed96\stage1_false_positive\WBC-Benign-059_20261210T110227_877e8dbf\visualization.png`

## 57. `hierarchical_gradcam_stage1_false_negative.png`

**Suggested title:** Measured attribution: stage1_false_negative

**Caption:** Ground truth Pre; final predicted category Benign. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Demonstrates:** Ground truth Pre; final predicted category Benign. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Key observations:** Binary Benign score 58.6592%. Subtype inference and attribution are skipped by the gate. The maps do not establish localization or medically meaningful reasoning.

**Recommended section:** Explainability and error analysis

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\report_examples\cases_20261210T110223_acbbed96\stage1_false_negative\WBC-Malignant-Pre-153_20261210T110228_7ec7002c\visualization.png`

## 58. `hierarchical_gradcam_subtype_error_early.png`

**Suggested title:** Measured attribution: subtype_error_early

**Caption:** Ground truth Early; final predicted category Pre. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Demonstrates:** Ground truth Early; final predicted category Pre. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Key observations:** Binary ALL score 99.6979%. Conditional subtype Pre score 90.3931%. The maps do not establish localization or medically meaningful reasoning.

**Recommended section:** Explainability and error analysis

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\report_examples\cases_20261210T110223_acbbed96\subtype_error_early\WBC-Malignant-Early-316_20261210T110229_74c908b9\visualization.png`

## 59. `hierarchical_gradcam_subtype_error_pre.png`

**Suggested title:** Measured attribution: subtype_error_pre

**Caption:** Ground truth Pre; final predicted category Early. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Demonstrates:** Ground truth Pre; final predicted category Early. Binary and subtype maps use separate model-logit gradients and independent normalization.

**Key observations:** Binary ALL score 91.9189%. Conditional subtype Early score 40.4333%. The maps do not establish localization or medically meaningful reasoning.

**Recommended section:** Explainability and error analysis

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\report_examples\cases_20261210T110223_acbbed96\subtype_error_pre\WBC-Malignant-Pre-243_20261210T110230_b625e209\visualization.png`

## 60. `hierarchical_gradcam_report_cases.png`

**Suggested title:** Actual hierarchical attribution examples

**Caption:** Measured correct categories and available routing/subtype errors; unavailable categories are listed in the experiment JSON.

**Demonstrates:** Measured correct categories and available routing/subtype errors; unavailable categories are listed in the experiment JSON.

**Key observations:** 8 selected cases; no assumed or synthetic error examples.

**Recommended section:** Explainability

**Source:** `C:\Users\anand\OneDrive\Desktop\Work Space\mini project 7th sem\all-detection\outputs\hierarchical\evaluation_20261210T110111_fd292ae7\report_examples\cases_20261210T110223_acbbed96\report_examples.png`

## 61. `subtype_class_distribution.png`

**Suggested title:** Ground-truth ALL subtype distribution

**Caption:** Counts derived directly from the preserved manifest.

**Demonstrates:** Counts derived directly from the preserved manifest.

**Key observations:** {'Early': 985, 'Pre': 963, 'Pro': 804}

**Recommended section:** Dataset

**Source:** `Derived from saved numerical artifacts`

## 62. `binary_class_distribution.png`

**Suggested title:** Original binary distribution

**Caption:** Counts derived directly from the preserved manifest.

**Demonstrates:** Counts derived directly from the preserved manifest.

**Key observations:** {'Benign': 504, 'ALL': 2752}

**Recommended section:** Dataset

**Source:** `Derived from saved numerical artifacts`

## 63. `subtype_split_distribution.png`

**Suggested title:** Unchanged subtype split allocation

**Caption:** Ground-truth ALL rows are filtered without repartitioning.

**Demonstrates:** Ground-truth ALL rows are filtered without repartitioning.

**Key observations:** Training 1926, validation 412, test 414. Patient independence remains unverified.

**Recommended section:** Dataset

**Source:** `Derived from saved numerical artifacts`

## 64. `subtype_training_curves.png`

**Suggested title:** Phase-aware subtype learning curves

**Caption:** Head continuation preserves training state; fine-tuning starts from the best head with a new low-rate optimizer.

**Demonstrates:** Head continuation preserves training state; fine-tuning starts from the best head with a new low-rate optimizer.

**Key observations:** Executed 15 total epochs; selected fine_tune epoch 4 by validation loss.

**Recommended section:** Training

**Source:** `Derived from saved numerical artifacts`

## 65. `hierarchical_computational_resources.png`

**Suggested title:** Model parameter and checkpoint-size comparison

**Caption:** Counts and saved file sizes; checkpoint files include optimizer state and metadata.

**Demonstrates:** Counts and saved file sizes; checkpoint files include optimizer state and metadata.

**Key observations:** Hierarchy retains two independent EfficientNet models; Stage 2 executes for 419 of 489 observed test images. File size is not inference latency.

**Recommended section:** Computational efficiency

**Source:** `Derived from saved numerical artifacts`

## 66. `architecture_10_hierarchical_system.png`

**Suggested title:** Complete hierarchical system

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 67. `architecture_10_hierarchical_system.svg`

**Suggested title:** Complete hierarchical system

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 68. `architecture_11_hierarchical_inference.png`

**Suggested title:** Hard-gated inference

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 69. `architecture_11_hierarchical_inference.svg`

**Suggested title:** Hard-gated inference

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 70. `architecture_12_subtype_architecture.png`

**Suggested title:** Subtype EfficientNet-B0

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 71. `architecture_12_subtype_architecture.svg`

**Suggested title:** Subtype EfficientNet-B0

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 72. `architecture_13_subtype_training.png`

**Suggested title:** Validation-only bounded training

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 73. `architecture_13_subtype_training.svg`

**Suggested title:** Validation-only bounded training

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 74. `architecture_14_subtype_evaluation.png`

**Suggested title:** Known-ALL evaluation

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 75. `architecture_14_subtype_evaluation.svg`

**Suggested title:** Known-ALL evaluation

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 76. `architecture_15_hierarchical_evaluation.png`

**Suggested title:** End-to-end evaluation

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 77. `architecture_15_hierarchical_evaluation.svg`

**Suggested title:** End-to-end evaluation

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 78. `architecture_16_paired_gradcam.png`

**Suggested title:** Paired model attribution

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 79. `architecture_16_paired_gradcam.svg`

**Suggested title:** Paired model attribution

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 80. `architecture_17_error_propagation.png`

**Suggested title:** Stage-wise error accounting

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 81. `architecture_17_error_propagation.svg`

**Suggested title:** Stage-wise error accounting

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 82. `architecture_18_dataset_projection.png`

**Suggested title:** Subtype labels without resplitting

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`

## 83. `architecture_18_dataset_projection.svg`

**Suggested title:** Subtype labels without resplitting

**Caption:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Demonstrates:** Actual implemented workflow; companion Mermaid source provided. Export renderer: Matplotlib.

**Key observations:** No patient-separated validation, clinical decision service or unexecuted optional comparator is represented.

**Recommended section:** Architecture

**Source:** `Derived from saved numerical artifacts`
