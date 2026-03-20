import pandas as pd
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Load the dataset
file_path = "heart_attack_prediction_india.csv"  # Update the file path if needed
df = pd.read_csv(r"C:\Python\Expert System\Agri and Climate\heart-attack-prediction-dataset\heart_attack_prediction_india (2).csv")

# Basic Information
print("Dataset Info:")
print(df.info())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check for duplicates
print("\nDuplicate Rows:", df.duplicated().sum())

# Basic statistics
print("\nSummary Statistics:")
print(df.describe().round(2))

# Value counts for categorical variables
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"\nValue counts for {col}:")
    print(df[col].value_counts())

# Define input variables (based on key numerical features from the dataset)
age = ctrl.Antecedent(np.arange(0, 101, 1), 'age')
blood_pressure = ctrl.Antecedent(np.arange(0, 201, 1), 'blood_pressure')
cholesterol = ctrl.Antecedent(np.arange(0, 601, 1), 'cholesterol')
heart_rate = ctrl.Antecedent(np.arange(0, 201, 1), 'heart_rate')

# Define output variable
heart_attack_risk = ctrl.Consequent(np.arange(0, 101, 1), 'heart_attack_risk')

# Membership functions for Age
age['young'] = fuzz.trimf(age.universe, [0, 20, 40])
age['middle_aged'] = fuzz.trimf(age.universe, [30, 50, 70])
age['elderly'] = fuzz.trimf(age.universe, [60, 80, 100])

# Membership functions for Blood Pressure
blood_pressure['low'] = fuzz.trimf(blood_pressure.universe, [0, 50, 90])
blood_pressure['normal'] = fuzz.trimf(blood_pressure.universe, [80, 120, 140])
blood_pressure['high'] = fuzz.trimf(blood_pressure.universe, [130, 160, 200])

# Membership functions for Cholesterol
cholesterol['low'] = fuzz.trimf(cholesterol.universe, [0, 100, 200])
cholesterol['normal'] = fuzz.trimf(cholesterol.universe, [150, 250, 350])
cholesterol['high'] = fuzz.trimf(cholesterol.universe, [300, 400, 600])

# Membership functions for Heart Rate
heart_rate['low'] = fuzz.trimf(heart_rate.universe, [0, 60, 90])
heart_rate['normal'] = fuzz.trimf(heart_rate.universe, [80, 100, 120])
heart_rate['high'] = fuzz.trimf(heart_rate.universe, [110, 140, 200])

# Membership functions for Heart Attack Risk
heart_attack_risk['low'] = fuzz.trimf(heart_attack_risk.universe, [0, 25, 50])
heart_attack_risk['medium'] = fuzz.trimf(heart_attack_risk.universe, [40, 60, 80])
heart_attack_risk['high'] = fuzz.trimf(heart_attack_risk.universe, [70, 85, 100])

# Age-based primary rules
rule1 = ctrl.Rule(age['elderly'] & blood_pressure['high'] & cholesterol['high'], heart_attack_risk['high'])
rule2 = ctrl.Rule(age['young'] & blood_pressure['normal'] & cholesterol['normal'], heart_attack_risk['low'])
rule3 = ctrl.Rule(age['middle_aged'] & blood_pressure['high'] & cholesterol['high'], heart_attack_risk['high'])

# Blood pressure focused rules
rule4 = ctrl.Rule(blood_pressure['high'] & heart_rate['high'], heart_attack_risk['high'])
rule5 = ctrl.Rule(blood_pressure['low'] & heart_rate['low'], heart_attack_risk['medium'])
rule6 = ctrl.Rule(blood_pressure['normal'] & heart_rate['normal'], heart_attack_risk['low'])

# Cholesterol focused rules
rule7 = ctrl.Rule(cholesterol['high'] & heart_rate['high'], heart_attack_risk['high'])
rule8 = ctrl.Rule(cholesterol['normal'] & heart_rate['normal'], heart_attack_risk['low'])
rule9 = ctrl.Rule(cholesterol['high'] & age['elderly'], heart_attack_risk['high'])

# Combined factor rules
rule10 = ctrl.Rule(age['elderly'] & blood_pressure['high'] & heart_rate['high'], heart_attack_risk['high'])
rule11 = ctrl.Rule(age['middle_aged'] & blood_pressure['normal'] & heart_rate['normal'], heart_attack_risk['low'])
rule12 = ctrl.Rule(age['young'] & cholesterol['high'] & heart_rate['high'], heart_attack_risk['medium'])

# Create the control system
heart_attack_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, 
                                      rule7, rule8, rule9, rule10, rule11, rule12])
heart_attack_prediction = ctrl.ControlSystemSimulation(heart_attack_ctrl)

def predict_heart_attack_risk(age_val, bp_val, chol_val, hr_val):
    """
    Predict heart attack risk based on input values
    Returns risk score between 0-100
    """
    heart_attack_prediction.input['age'] = age_val
    heart_attack_prediction.input['blood_pressure'] = bp_val
    heart_attack_prediction.input['cholesterol'] = chol_val
    heart_attack_prediction.input['heart_rate'] = hr_val
    
    try:
        heart_attack_prediction.compute()
        risk = heart_attack_prediction.output['heart_attack_risk']
        return risk
    except:
        return "Error in prediction"

class BayesianHeartAttackPredictor:
    def __init__(self, df):
        self.df = df
        self.total_cases = len(df)
        # Calculate prior probabilities
        self.prior_heart_attack = len(df[df['Heart Attack Risk'] == 1]) / self.total_cases
        self.prior_no_heart_attack = 1 - self.prior_heart_attack

    def calculate_likelihood(self, feature_name, value, condition):
        """Calculate likelihood P(Feature|Condition)"""
        condition_data = self.df[self.df['Heart Attack Risk'] == condition]
        total_condition = len(condition_data)
        
        # Use a range for numerical features
        if feature_name in ['Age', 'Resting Blood Pressure', 'Cholesterol', 'Max Heart Rate Achieved']:
            feature_count = len(condition_data[
                (condition_data[feature_name] >= value - 10) & 
                (condition_data[feature_name] <= value + 10)
            ])
        else:
            feature_count = len(condition_data[condition_data[feature_name] == value])
        
        return (feature_count + 1) / (total_condition + 2)  # Laplace smoothing

    def predict(self, age, bp, chol, heart_rate):
        """Predict heart attack probability using Bayes' Theorem"""
        # Calculate likelihoods for heart attack
        l_age_ha = self.calculate_likelihood('Age', age, 1)
        l_bp_ha = self.calculate_likelihood('Resting Blood Pressure', bp, 1)
        l_chol_ha = self.calculate_likelihood('Cholesterol', chol, 1)
        l_hr_ha = self.calculate_likelihood('Max Heart Rate Achieved', heart_rate, 1)

        # Calculate likelihoods for no heart attack
        l_age_no = self.calculate_likelihood('Age', age, 0)
        l_bp_no = self.calculate_likelihood('Resting Blood Pressure', bp, 0)
        l_chol_no = self.calculate_likelihood('Cholesterol', chol, 0)
        l_hr_no = self.calculate_likelihood('Max Heart Rate Achieved', heart_rate, 0)

        # Calculate numerator and denominator for Bayes' theorem
        numerator = self.prior_heart_attack * l_age_ha * l_bp_ha * l_chol_ha * l_hr_ha
        denominator_1 = numerator
        denominator_2 = self.prior_no_heart_attack * l_age_no * l_bp_no * l_chol_no * l_hr_no
        
        # Calculate posterior probability
        posterior_probability = numerator / (denominator_1 + denominator_2)
        return posterior_probability * 100  # Convert to percentage

# Initialize Bayesian predictor
bayesian_predictor = BayesianHeartAttackPredictor(df)

def combined_risk_prediction(age_val, bp_val, chol_val, hr_val):
    """Combine fuzzy and Bayesian predictions"""
    fuzzy_risk = predict_heart_attack_risk(age_val, bp_val, chol_val, hr_val)
    bayesian_risk = bayesian_predictor.predict(age_val, bp_val, chol_val, hr_val)
    
    if isinstance(fuzzy_risk, str):  # Handle error case
        return bayesian_risk
    
    # Weighted average of both predictions
    combined_risk = (0.6 * fuzzy_risk + 0.4 * bayesian_risk)
    return combined_risk

if __name__ == "__main__":
    # Example prediction
    risk = predict_heart_attack_risk(65, 155, 380, 95)
    print(f"Heart Attack Risk Score: {risk:.2f}")
    
    # Test case
    age, bp, chol, hr = 65, 155, 380, 95
    fuzzy_risk = predict_heart_attack_risk(age, bp, chol, hr)
    bayesian_risk = bayesian_predictor.predict(age, bp, chol, hr)
    combined_risk = combined_risk_prediction(age, bp, chol, hr)
    
    print(f"Fuzzy Logic Risk Score: {fuzzy_risk:.2f}")
    print(f"Bayesian Risk Score: {bayesian_risk:.2f}")
    print(f"Combined Risk Score: {combined_risk:.2f}")