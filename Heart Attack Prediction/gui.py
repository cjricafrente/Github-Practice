import tkinter as tk
from tkinter import ttk, messagebox
from model import predict_heart_attack_risk, combined_risk_prediction, bayesian_predictor

class HeartAttackPredictionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Heart Attack Risk Prediction System")
        self.root.geometry("600x500")
        self.root.configure(bg='#e6f2ff')  # Light blue background for a fresher look
        
        # Style Configuration
        style = ttk.Style()
        style.configure('TLabel', font=('Arial', 11), background='#e6f2ff')
        style.configure('TButton', font=('Arial', 11, 'bold'), background='#0052cc')
        style.configure('Header.TLabel', font=('Arial', 18, 'bold'), background='#e6f2ff', foreground='#003366')
        style.configure('Result.TLabel', font=('Arial', 12, 'bold'), background='white')
        style.configure('TFrame', background='#e6f2ff')
        
        # Main Frame
        main_frame = ttk.Frame(root, padding="20", style='TFrame')
        main_frame.pack(fill='both', expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="Heart Attack Risk Prediction", style='Header.TLabel')
        title_label.pack(pady=(10, 5))
        
        subtitle_label = ttk.Label(main_frame, text="Enter Patient Information", font=('Arial', 10, 'italic'), background='#e6f2ff')
        subtitle_label.pack()
        
        # Input Section
        input_frame = ttk.LabelFrame(main_frame, text="Patient Details", padding="15")
        input_frame.pack(fill='both', padx=10, pady=10)
        
        self.entries = {}
        fields = ["Age (18-100):", "Blood Pressure (90-200):", "Cholesterol (100-600):", "Heart Rate (70-220):"]
        
        for idx, field in enumerate(fields):
            label = ttk.Label(input_frame, text=field)
            label.grid(row=idx, column=0, padx=10, pady=5, sticky='w')
            entry_var = tk.StringVar()
            entry = ttk.Entry(input_frame, textvariable=entry_var, width=10)
            entry.grid(row=idx, column=1, padx=10, pady=5)
            self.entries[field] = entry_var
        
        # Predict Button
        predict_button = ttk.Button(main_frame, text="Calculate Risk", command=self.predict)
        predict_button.pack(pady=10)
        
        # Results Frame
        results_frame = ttk.LabelFrame(main_frame, text="Risk Assessment Results", padding="15")
        results_frame.pack(fill='both', padx=10, pady=10)
        
        self.result_labels = {}
        result_fields = ["Fuzzy Logic Risk:", "Bayesian Risk:", "Combined Risk:"]
        
        for idx, field in enumerate(result_fields):
            label = ttk.Label(results_frame, text=f"{field} --", style='Result.TLabel')
            label.pack(anchor='w', pady=2)
            self.result_labels[field] = label
        
        # Final Risk Level
        self.risk_level_label = ttk.Label(results_frame, text="Risk Level: --", font=('Arial', 12, 'bold'))
        self.risk_level_label.pack(pady=10)
    
    def validate_inputs(self):
        try:
            age = float(self.entries["Age (18-100):"].get())
            bp = float(self.entries["Blood Pressure (90-200):"].get())
            chol = float(self.entries["Cholesterol (100-600):"].get())
            hr = float(self.entries["Heart Rate (70-220):"].get())
            
            if not (18 <= age <= 100):
                raise ValueError("Age must be between 18 and 100")
            if not (90 <= bp <= 200):
                raise ValueError("Blood Pressure must be between 90 and 200")
            if not (100 <= chol <= 600):
                raise ValueError("Cholesterol must be between 100 and 600")
            if not (70 <= hr <= 220):
                raise ValueError("Heart Rate must be between 70 and 220")
            
            return age, bp, chol, hr
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            return None
    
    def predict(self):
        inputs = self.validate_inputs()
        if inputs:
            age, bp, chol, hr = inputs
            
            fuzzy_risk = predict_heart_attack_risk(age, bp, chol, hr)
            bayesian_risk = bayesian_predictor.predict(age, bp, chol, hr)
            combined_risk = combined_risk_prediction(age, bp, chol, hr)
            
            self.result_labels["Fuzzy Logic Risk:"].config(text=f"Fuzzy Logic Risk: {fuzzy_risk:.2f}%")
            self.result_labels["Bayesian Risk:"].config(text=f"Bayesian Risk: {bayesian_risk:.2f}%")
            self.result_labels["Combined Risk:"].config(text=f"Combined Risk: {combined_risk:.2f}%")
            
            if combined_risk < 40:
                risk_text, color = "Low Risk", "green"
            elif combined_risk < 70:
                risk_text, color = "Medium Risk", "orange"
            else:
                risk_text, color = "High Risk", "red"
            
            self.risk_level_label.config(text=f"Risk Level: {risk_text}", foreground=color)

def main():
    root = tk.Tk()
    app = HeartAttackPredictionGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()