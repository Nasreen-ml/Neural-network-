# Neural Network - Diabetes Prediction

This project uses a Neural Network to predict whether a person has high blood sugar or not.

## What Does This Project Do?

It takes health data like age, BMI, blood pressure and predicts:
- **1** = High Sugar
- **0** = Normal

## Dataset Used

Diabetes Dataset from Sklearn

- 442 patients
- 10 health features
- Target converted to 0 / 1 using threshold 140

## How It Works

1. **Load Data:** Load diabetes dataset
2. **Convert Target:** `target > 140` becomes 1, otherwise 0
3. **Split Data:** 80% for Training, 20% for Testing
4. **Scale Data:** StandardScaler to bring all values to same scale
5. **Build Model:** MLPClassifier with 100 neurons in hidden layer
6. **Train & Test:** Train the model and check accuracy

## Code Used

- Python
- Scikit-learn
- Pandas

## Result

**Accuracy: 75.28%**

The model correctly predicted 75 out of 100 patients.

## How To Run

```bash
pip install scikit-learn pandas
python neural_network.py# Neural-network-
