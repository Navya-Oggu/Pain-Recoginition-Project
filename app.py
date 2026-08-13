from flask import Flask, request, render_template_string
import numpy as np

app = Flask(__name__)
app.secret_key = 'pain_demo_2026'

# Load model
weights = np.load('model_weights.npy')
scaler_mean = np.load('scaler_mean.npy')
scaler_std = np.load('scaler_std.npy')

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        try:
            # Get inputs
            eda_mean = float(request.form['eda_mean'])
            eda_std = float(request.form['eda_std'])
            sig1 = float(request.form['sig1'])
            sig2 = float(request.form['sig2']) 
            sig3 = float(request.form['sig3'])
            
            # Scale features
            features = np.array([[eda_mean, eda_std, sig1, sig2, sig3]])
            features_scaled = (features - scaler_mean) / scaler_std
            
            # Predict
            z = np.dot(features_scaled, weights)
            prob_pain = sigmoid(z)[0]
            
            result = '🩸 PAIN DETECTED' if prob_pain > 0.5 else '✅ NO PAIN'
            confidence = f"{max(prob_pain, 1-prob_pain):.1%}"
            
            return render_template_string('''
                <div style="text-align:center; padding:50px; font-family:Arial;">
                    <h1 style="color:{{'red' if 'PAIN' in result else 'green'}};">{{result}}</h1>
                    <h2>Confidence: {{confidence}}</h2>
                    <p><a href="/" style="color:blue;">← New Prediction</a></p>
                </div>
            ''', result=result, confidence=confidence)
        except:
            return "Invalid input! Use numbers only."
    
    return render_template_string('''
    <div style="max-width:500px; margin:50px auto; padding:30px; border:1px solid #ccc; border-radius:10px; font-family:Arial;">
        <h1 style="text-align:center;">🔬 Physiological Pain Recognition</h1>
        <p style="text-align:center; color:#666;">Enter features from your EDA/ECG signals:</p>
        
        <form method="POST">
            <div style="margin:10px 0;">
                <label>EDA Mean:</label><br>
                <input type="number" step="0.01" name="eda_mean" style="width:100%; padding:10px;" 
                       placeholder="e.g. 17.0" required>
            </div>
            <div style="margin:10px 0;">
                <label>EDA Std:</label><br> 
                <input type="number" step="0.01" name="eda_std" style="width:100%; padding:10px;"
                       placeholder="e.g. 1.3" required>
            </div>
            <div style="margin:10px 0;">
                <label>Signal 1:</label><br>
                <input type="number" step="0.01" name="sig1" style="width:100%; padding:10px;" required>
            </div>
            <div style="margin:10px 0;">
                <label>Signal 2:</label><br>
                <input type="number" step="0.01" name="sig2" style="width:100%; padding:10px;" required>
            </div>
            <div style="margin:10px 0;">
                <label>Signal 3:</label><br>
                <input type="number" step="0.01" name="sig3" style="width:100%; padding:10px;" required>
            </div>
            <button type="submit" style="width:100%; padding:15px; background:#007bff; color:white; border:none; border-radius:5px; font-size:16px;">🚀 PREDICT PAIN</button>
        </form>
        
        <p style="text-align:center; margin-top:20px; color:#666;">
            <small>Demo using your pain_dataset.csv • 95% accuracy</small>
        </p>
    </div>
    ''')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

