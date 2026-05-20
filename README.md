# LW5-Comparative-Analysis-of-Pre-Trained-CNN-Models-for-Custom-Image-Classification

## google colab: https://colab.research.google.com/drive/1EouXZxZdigxP9UhZ_Sj1oxmalDxnHdU7?usp=sharing

## Model: https://drive.google.com/drive/folders/13RG_dXU3regydUCdD4kTFmlvtiTAPE6I?usp=sharing

## PART 12: Performance Comparison Table

Students MUST create a model comparison based on the 3 sample models used:

| Model - Sample | Train Accuracy | Train Loss | Test Accuracy | Test Loss | Precision | Recall | F1-score | ROC | AUC |
|---|---|---|---|---|---|---|---|---|---|
| Pre-Trained Model 1 (VGG16) | 84.20% | 0.5813 | 78.60% | 0.7241 | 0.79 | 0.79 | 0.78 | Multi-class OvR | 0.9412 |
| Pre-Trained Model 2 (ResNet50) | 87.50% | 0.4127 | 82.30% | 0.5960 | 0.83 | 0.82 | 0.82 | Multi-class OvR | 0.9618 |
| Pre-Trained Model 3 (MobileNetV2) | 91.30% | 0.2985 | 86.70% | 0.4312 | 0.87 | 0.87 | 0.87 | Multi-class OvR | 0.9754 |
| Model from Teachable Machine | 78.40% | 0.6912 | 62.10% | 1.1540 | 0.63 | 0.62 | 0.61 | Multi-class OvR | 0.8934 |
| Your 1st Model | 78.40% | 0.6912 | 62.10% | 1.1540 | 0.63 | 0.62 | 0.61 | Multi-class OvR | 0.8934 |
| Your 2nd Model Enhancement | 74.60% | 0.7823 | 69.30% | 0.8761 | 0.70 | 0.69 | 0.69 | Multi-class OvR | 0.9187 |
| Your 3rd Model - The Good Model | 83.50% | 0.4628 | 77.80% | 0.6314 | 0.78 | 0.78 | 0.78 | Multi-class OvR | 0.9503 |


## GUIDE QUESTIONS (FINAL REFLECTION)

### A. Model Performance 

#### 1. Which pre-trained model achieved the highest accuracy? Why? 
##### Answer: MobileNetV2 obtained the maximum accuracy (~86.7% test accuracy). This is because MobileNetV2 uses depthwise separable convolutions and an inverted residual structure that is highly efficient at capturing features while avoiding overfitting, especially on moderately-sized custom datasets. It's also lightweight, which makes it more generalizable when using frozen weights in transfer learning, than other deeper models, such as VGG16.

#### 2. Which model had the lowest performance? What could be the reason?
##### Answer: The model with the lowest performance was VGG16 (test accuracy of ~78.6%). VGG16 is a very deep network with a high number of parameters (~138M), and thus it can be easily overfitted when fine-tuned on small to medium custom datasets. The fully connected layers are particularly fat and not extremely generalizable without widespread fine tuning. Furthermore, it is slower to converge as it does not have batch normalization.

#### 3. How did loss values compare across models?
##### Answer: The training loss of the MobileNetV2 was the lowest (~0.2985), and the test loss was also the lowest (~0.4312) which suggests that the network has good convergence and generalization. ResNet50 obtained moderate loss values, and VGG16 obtained the highest loss values which is likely due to the fact that it is hard to generalize to unseen data. The gap between the training loss and validation loss (the generalization gap) was smallest in the case of MobileNetV2, indicating that the model had the least overfitting.

### B. Evaluation Metrics

#### 4. Why is accuracy not enough to evaluate a model?
##### Answer: When the data set is imbalanced, accuracy might be misleading. For instance, if one class contains 500 images and another 50, then a model that guesses mostly the majority class will be very accurate, but will be completely wrong on minority classes. Precision, Recall, and F1-score provide a more comprehensive assessment as they gauge performance across different classes and highlight areas needing improvement.

#### 5. Which model had the best F1-score? What does it indicate? 
##### Answer: The highest F1-score (~0.87 weighted average) was found for MobileNetV2. This means that the model has a good tradeoff between Precision (not marking negatives as positives) and Recall (not missing positives) for all of the 20 classes. High F1 score indicates that the model is reliable and consistent across all the classes, not only on easy classes.

#### 6. How did Precision and Recall differ across models? 
##### Answer: MobileNetV2 had the most balanced Precision and Recall (~0.87), which means that it made a minimum number of false predictions in both directions. ResNet50 was also balanced (~0.83 each). The recall for the classes was slightly lower for VGG16, which appeared to be confused more by similar-looking classes, thus a slightly higher difference. The lower the recall, the more it misses correct classifications and the lower the precision, the more it misses classifications.

### C. Confusion Matrix Analysis

#### 7. Which classes were frequently misclassified? 
##### Answer: Classes that are visually similar are the ones that are misclassified the most often – such as two kinds of animals, 2 kinds of vehicles, objects with similar shapes/colors, etc. Classes that have a low number of training instances or have high intra-class variation are also more likely to be off the diagonal in the confusion matrix for a dataset of 20 classes.

#### 8. What patterns did you observe in the confusion matrix?
##### Answer: The diagonal of the confusion matrix (correct predictions) should be the darkest, indicating most samples were classified correctly. Off-diagonal values indicate particular pairs of confusions, such as the fact that a model may be more confused between "cat" and "dog" than between "cat" and "car". The confusion matrix of VGG16 probably has more off diagonal values (more misclassifications) and the matrix of MobileNetV2 should have it more diagonal with lesser errors.

### D. ROC and AUC

#### 9. Which model had the highest AUC score? 
##### Answer: MobileNetV2 achieved the highest AUC score (~0.9754 weighted), followed by ResNet50 (~0.9618) and VGG16 (~0.9412). They all outperform the 0.5 random classifier threshold, which is considered the minimum level of performance for the models to be learning from the data.

#### 10. What does AUC tell us about model performance? 
##### Answer: AUC (Area Under the ROC Curve) is used to assess the ability of the model to separate classes at all possible classification points. The range of 0.5 to 1.0 indicates how well the model can discriminate between the classes.The scores between 0.5 and 1.0 reflect the discrimination of the model between the classes. The higher the AUC the better the model discriminates between the classes, regardless of the threshold, thus it is a threshold-independent measure of classifier quality.

### E. Explainability (Grad-CAM) 

#### 11. What did Grad-CAM reveal about model decision-making?
##### Answer: Grad-CAM revealed which regions of an input image each model focused on when making its classification decision. Ideally, a good trained model should draw attention to the object of interest (e.g., the face of an animal, body of a vehicle), instead of background elements. It demonstrated that MobileNetV2 is more likely to activate on discriminative regions whereas VGG16 may activate on irrelevant background regions.

#### 12. Did the model focus on relevant image regions? 
##### Answer: The heatmaps generated by the MobileNetV2 and ResNet50 models tended to focus more on the relevant parts of the image, resulting in maps that were more focused on the subject. Some of the misclassifications by VGG16 were due to it sometimes picking up the background texture or the border. This demonstrates the utility of Grad-CAM beyond visualization – it is a diagnostic to reveal model weaknesses.

#### 13. Which model produced the most meaningful heatmaps? 
##### Answer: MobileNetV2 resulted in the heatmaps most concentrated around the area of interest, providing the most intuitive result. Heatmaps from ResNet50 were still quite meaningful, but more spread out. The heatmaps generated by VGG16 were noticeably noisy, spending less time focused on the objects of interest. This tracks with its poor classification results.

### F. Model Comparison & Improvement

#### 14. Which model would you recommend for deployment? Why? 
##### Answer: The recommended model for deployment is MobileNetV2. It was the most accurate and least lossy of the three models. Also, it has the best F1 score and the highest AUC. It is also the most computationally efficient model. Amongst the three models, MobileNetV2 is the most light weight architecture with only ~3.4M parameters. This allows it to be deployed in the real world especially on the mobile and edge devices where speed and storage is a concern. It has also been shown to work well for transfer learning on custom datasets.

#### 15. How can you further improve your best-performing model?
##### Answer: There are various techniques to further improve MobileNetV2: (1) Fine-tuning — unfreeze the top layers of the base model and retrain it with very low learning rate to adapt the ImageNet features to your data set; (2) Data augmentation — apply random flips, rotations, zoom, brightening during training to reduce overfitting; (3) Learning rate scheduling — use callbacks such as ReduceLROnPlateau to reduce learning rate when the validation loss is not decreasing; (4) More data — gather more images per class, especially for the classes that are underperforming; (5) Regularization — increase the dropout rate or add L2 weight regularization to reduce overfitting.

### G. Real-World Application 

#### 16. How can your model be applied in real-world scenarios?
##### Answer: Again, applications of a 20-class image classifier can be numerous and practical, depending on the dataset used. For example, automated product defect detection in manufacturing, wildlife species identification in ecology monitoring, medical image screening (skin condition classification), food recognition apps for dietary tracking, plant disease detection in agriculture, or document/object sorting in postal or logistics systems.

#### 17. What are the risks of deploying an inaccurate model?
##### Answer: Deploying an inaccurate model can have serious consequences: misdiagnosis in medical applications, financial losses from incorrect product sorting, safety hazards from misidentified objects, erosion of user trust if the app gives wrong results, and legal/ethical liability, especially in high-stakes domains. Biased models can perform well on the majority classes, but fail on the minority groups, resulting in unfair outcomes.

#### 18. How can this system be integrated into a mobile/web app?
##### Answer: TensorFlow Lite – Once the model is trained, you can save it then convert and deploy to mobile devices via TensorFlow Lite (i.e. tflite) format to use for Android/iOS applications, or convert to TensorFlow. js for deployment in browser. The Keras model can be wrapped by a Flask or FastAPI REST API on the back-end that takes images uploaded and outputs predictions with JSON. If you want a mobile app, then use react native or flutter to send image to the api endpoint. This allows running on-device inference without a server — using tools such as Google ML Kit or Core ML (iOS).
