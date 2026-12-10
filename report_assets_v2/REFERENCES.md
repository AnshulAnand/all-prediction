# Verified academic and technical references

Verification date: 8 December 2026. These references support background, algorithms and implementation choices. Project performance comes from the saved local experiment artifacts, not from published performance in another study. Publication metadata are distinguished from unresolved local dataset provenance.

## R1. Matching public dataset citation — local provenance remains partially unverified

Mehrad Aria, Mustafa Ghaderzadeh, Davood Bashash, Hassan Abolghasemi, Farkhondeh Asadi, and Azamossadat Hosseini. **Acute Lymphoblastic Leukemia (ALL) image dataset**. Kaggle, 2021 (year and creator list corroborated by published data-availability statements). DOI: [10.34740/KAGGLE/DSV/2175623](https://doi.org/10.34740/KAGGLE/DSV/2175623). Dataset page: [mehradaria/leukemia](https://www.kaggle.com/datasets/mehradaria/leukemia).

**Verification:** the DOI resolved to the Kaggle version-1 dataset URL, but the page supplied no readable metadata in this audit. The explicit citation, author names, year and DOI are independently corroborated by R9. Public descriptions match the local Original/Segmented structure and the exact 504/985/963/804 source counts. This is the best-supported matching public source; it is not proof of byte-identical local archive provenance.

**Unavailable:** original download URL/receipt, local archive version/hash, primary-source license verification and authoritative patient-to-image mapping. Do not invent a license or present the public dataset's reported subject count as a verified local patient count. The local folder name `archive` alone is not a source identifier. If a formal institutional submission requires exact licensing/version confirmation, obtain the original download metadata and primary dataset record.

## R2. Clinical background

National Cancer Institute. **Definition of acute lymphoblastic leukemia**. NCI Dictionary of Cancer Terms, National Institutes of Health, n.d. [Official definition](https://www.cancer.gov/publications/dictionaries/cancer-terms/def/acute-lymphoblastic-leukemia). Accessed 8 December 2026.

Supports the limited background statement that ALL is a fast-growing leukemia involving excess immature lymphoblasts in blood and bone marrow. It does not validate this classifier or any clinical use of its output. No publication year was supplied by the dictionary entry, so no year is invented.

## R3. EfficientNet

Mingxing Tan and Quoc V. Le. **EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks**. Proceedings of the 36th International Conference on Machine Learning, Proceedings of Machine Learning Research, volume 97, pages 6105–6114, 2019. [Publisher proceedings](https://proceedings.mlr.press/v97/tan19a.html). [arXiv:1905.11946](https://arxiv.org/abs/1905.11946).

The publisher page verifies authors, title, year, venue, volume and pages. Used for compound scaling and EfficientNet's architecture context. This project's modified binary head and measured results are local implementation details; original ImageNet results are not substituted for this project's metrics. No publisher DOI is asserted.

## R4. Grad-CAM

Ramprasaath R. Selvaraju, Michael Cogswell, Abhishek Das, Ramakrishna Vedantam, Devi Parikh, and Dhruv Batra. **Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization**. IEEE International Conference on Computer Vision, pages 618–626, 2017. DOI: [10.1109/ICCV.2017.74](https://doi.org/10.1109/ICCV.2017.74). [arXiv:1610.02391](https://arxiv.org/abs/1610.02391). [Bibliographic record](https://dblp.org/rec/conf/iccv/SelvarajuCDVPB17.html).

Author/title/conference information and DOI are corroborated by the arXiv and bibliographic records. The DOI resolves to IEEE, whose page required browser verification. The arXiv first submission is 2016; the cited original conference publication is 2017. A later journal revision is a different publication and is not confused with the conference date. Supports selected-logit gradient weighting of spatial activations, not clinical validity of this project's heatmaps.

## R5. PyTorch

Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Kopf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. **PyTorch: An Imperative Style, High-Performance Deep Learning Library**. Advances in Neural Information Processing Systems, volume 32, 2019. [Publisher record](https://proceedings.neurips.cc/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html). [arXiv:1912.01703](https://arxiv.org/abs/1912.01703).

Publisher metadata verify the author list, year and venue. PyTorch is the implemented tensor, model-training and automatic-differentiation framework. Actual installed versions are recorded separately in `EXPERIMENT_DETAILS.json`; a framework paper is not a version lockfile.

## R6. Transfer learning

Jason Yosinski, Jeff Clune, Yoshua Bengio, and Hod Lipson. **How transferable are features in deep neural networks?** Advances in Neural Information Processing Systems, volume 27, 2014. [Publisher record](https://papers.neurips.cc/paper_files/paper/2014/hash/532a2f85b6977104bc93f8580abbb330-Abstract.html). [arXiv:1411.1792](https://arxiv.org/abs/1411.1792).

Supports the distinction between transferable representations and target-specific learning. It does not establish that pretraining alone caused the observed difference here; the compared architectures and training regimes also differ.

## R7. AdamW

Ilya Loshchilov and Frank Hutter. **Decoupled Weight Decay Regularization**. International Conference on Learning Representations, 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101). Repository DOI: [10.48550/arXiv.1711.05101](https://doi.org/10.48550/arXiv.1711.05101). [PyTorch 2.14 AdamW documentation](https://docs.pytorch.org/docs/2.14/generated/torch.optim.AdamW.html).

The arXiv record explicitly identifies the ICLR 2019 publication; the first preprint dates to 2017. The arXiv DOI is not represented as a conference-publisher DOI. The actual optimizer settings in this project were inspected from checkpoint parameter groups.

## R8. Torchvision implementation

Torchvision contributors. **efficientnet_b0 / EfficientNet model documentation**, Torchvision 0.29, n.d. [B0 constructor and weight enumeration](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html), [versioned EfficientNet documentation](https://docs.pytorch.org/vision/0.29/models/efficientnet.html). Accessed 8 December 2026.

The documentation verifies the model builder and IMAGENET1K_V1 enumeration. The installed torchvision version is 0.29.0+cpu during audit. The repository's direct 224×224 bilinear evaluation resize is its own configured preprocessing; it is **not** the weight enum's default resize-256/bicubic/center-crop pipeline. Use the repository transforms when reproducing these results. No standalone Torchvision publication year or paper authorship is invented.

## R9. Independent corroboration of the matching dataset citation

Sercan Yalcin, Zuhal Cetin Yalcin, Muhammed Yildirim, and Bilal Alatas. **Multi-task advanced convolutional neural network for robust lymphoblastic leukemia diagnosis, classification, and segmentation**. PeerJ Computer Science, volume 11, article e3043, 2025. DOI: [10.7717/peerj-cs.3043](https://doi.org/10.7717/peerj-cs.3043). [Full-text bibliographic/data-availability record](https://pmc.ncbi.nlm.nih.gov/articles/PMC12453769/).

The indexed full-text data-availability statement explicitly lists R1's dataset title, six creators, 2021 year and DOI. The publisher/full-text record may intermittently present an access challenge; this audit used the accessible indexed record. This reference is used only to corroborate dataset bibliography, not to claim that this project implements its multi-task architecture, segmentation method or reported accuracy.

## Citation discipline for the final report

- Cite R1 with its provenance qualification and distinguish observed local image counts from public source descriptions.
- Cite R2 only for medical background, with no diagnostic or treatment guidance inferred from the classifier.
- Cite R3/R4/R6/R7 for algorithmic foundations and R5/R8 for implementation context.
- Attribute this project's numbers to `source_data/`, checkpoint inspection and the audit, not to unrelated published experiments.
- No external validation, segmentation score, calibration result, disease-risk probability or significance result is supplied by these references for this implementation.


## R10. Associated dataset publication and author repository

Mustafa Ghaderzadeh, Mehrad Aria, Azamossadat Hosseini, Farkhondeh Asadi, Davood Bashash and Hassan Abolghasemi. “A fast and efficient CNN model for B-ALL diagnosis and its subtypes classification using peripheral blood smear images.” International Journal of Intelligent Systems, 37(8), 5113–5133, 2022; first published online 17 November 2021. DOI: https://doi.org/10.1002/int.22753. Publisher: https://onlinelibrary.wiley.com/doi/10.1002/int.22753. Author repository: https://github.com/MehradAria/ALL-Subtype-Classification.

The accessible abstract and author repository state 3562 images, differing from the local Original count of 3256. No reconciliation is established. Their published model results are not results of this project and are not compared as if evaluated on our split. The primary full subtype discussion and dynamic Kaggle metadata were not fully accessible during verification.

## R11. Corroboration of subtype terminology and local count pattern

“Explainable Ensemble Learning With Stain Normalization and Deep Feature Extraction for Acute Lymphoblastic Leukaemia Classification.” Full-text source: https://pmc.ncbi.nlm.nih.gov/articles/PMC13366783/. Its dataset discussion identifies the 3256-image dataset as 504 Benign, 985 Early Pre-B, 963 Pre-B and 804 Pro-B images. This is secondary corroboration, not proof of local archive byte identity, patient membership or license. Bibliographic fields not independently checked are deliberately not invented.
