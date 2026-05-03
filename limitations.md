# Limitations

### 1. Gender is visually inferred

Gender is predicted from visual features and may not match self-identified gender.
→ Suitable only for aggregate analytics, not individual-level decisions.


### 2. Dataset bias

Pretrained models may be biased toward specific regions, skin tones, age groups, or facial features.
→ Accuracy varies across different populations.


### 3. Lighting conditions

Poor lighting, shadows, or backlight reduce detection and classification accuracy.
→ Performance drops in uncontrolled environments.


### 4. Occlusion

Masks, scarves, overlapping individuals, or partial faces reduce reliability.
→ Faces may be detected but not classified correctly.


### 5. Camera angle and distance

Side views, back-facing individuals, or distant faces limit usable features.
→ Predictions may be skipped or uncertain.


### 6. Real-time duplication

The same person may appear across multiple frames.
→ Counts can be inflated without tracking.


### 7. Dynamic scene changes

People continuously enter and leave the frame.
→ Counts fluctuate over time.


### 8. Computational constraints

Real-time processing is computationally intensive.
→ Lower-end systems may experience lag or dropped frames.


### 9. Hardware dependency

Performance depends on camera quality and system resources.
→ Results vary across devices.


### 10. Prediction uncertainty

The model may output predictions under low confidence.
→ Incorrect predictions can affect analytics.


### 11. Binary classification limitation

Model supports only male/female categories.
→ Non-binary identities are not represented.


### 12. Crowd density

Dense crowds cause overlapping detections and missed faces.
→ Best suited for small to medium groups.


### 13. Privacy considerations

The system processes live visual data.
→ No identity storage; only real-time inference is performed.


### 14. Cultural variation

Differences in appearance, clothing, and styling affect predictions.
→ Generalization is limited.


### 15. Controlled environment bias

Performance is highest in demo-like conditions.
→ Real-world variability reduces reliability.


## Summary

The system is designed for **real-time aggregate analysis**, not for precise individual-level classification.
